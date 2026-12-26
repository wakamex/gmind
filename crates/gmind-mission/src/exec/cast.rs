//! Casting: the plot and the turn onto its line, the commit, the landing, and the ways round what blocks the line.

use crate::daemon::{LIGHT_SECOND_M, LIGHT_YEAR_M, OnlyWaits};
use crate::exec::ExecContext;
use crate::exec::dock::{FuelWanted, execute_refuel};
use crate::exec::escape::{Interrupted, break_off, check_stop_or_combat_signal};
use crate::exec::laid_cast::{
    BESIDE_M, TOO_NEAR, distance_m, has_come_along, keeps_away, missing, name_of, ships_near, too_near, unnamed,
};
use crate::exec::leap::{COASTED_MPS, LONGEST_LOOK_M, tau_s};
use crate::exec::nav::{
    ASIDE_GAP_M, FLIGHTS_ASIDE, MULTIHOP_LEAP_MIN_M, NoWay, fly_aside, fly_away, square_to, travel_point_multihop,
};
use crate::exec::pace::{FIRST_OBJECT, Patience, SOON, Trend, due_in, up_to, wait_for};
use crate::exec::shell::look_after;
use crate::exec::route::coast_down;
use crate::exec::unseen::{SEEN, goes_home, leads_home, lose_others};
use crate::exec::wreck::{DEFAULT_CAST_OVER_M, own_objects};
use crate::fuel::{check_bingo_fuel_for_cast, compute_fuel_headroom};
use crate::group_fire::chance_to_die_by;
use crate::guard::{cast_to_cold_space, evaluate_guard_chain};
use crate::resolve::{add, count_cargo_qty, norm, parse_vec3, resolve_stargate, scale, sub};
use crate::runner::{POINT_GAP_M, RunOptions, on_heap};
use crate::safety::{
    SafetyLimits, SafetySnapshot, SafetyVerdict, count_with, ensure_certified, evaluate_inflight,
    read_safety_snapshot,
};
use anyhow::{Context, Result, anyhow, bail};
use ghost_world::cast::{
    CastProgress, CastQuoteVerdict, CastStatus, FCU_LEAP_CLEAR_RANGE_M, HOP_MIN_M, cast_arrival_failure_reason,
    evaluate_cast_quote, evaluate_hop_quote, next_cast_action, parse_cast_quote, parse_cast_status,
};
use ghost_world::leap::{LeapShipParams, simulate_leap_leg};
use ghost_world::safety_filter::{ChainState, SafetyCalibration, WorldState};
use ghost_world::shapes::{Vec3, cross, normalize, parse_id_string};
use ghost_world::thermal::predict_temp_after;
use ghost_world::wire::parse_abilities;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::Instant;

/// Hard timeout waiting for `cast_plot` alignment before aborting and failing cleanly.
const CAST_ALIGN_TIMEOUT: Duration = Duration::from_secs(60);

/// Time without angular alignment progress before re-issuing `cast_plot` once.
const CAST_TURN_STALL_TIMEOUT: Duration = Duration::from_secs(12);

/// Polls after which a plot that neither turns the ship nor gets closer is given up.
const STALLED_ALIGN_POLLS: usize = 2;

/// Hard timeout after `cast_commit` for charging/transit to begin (on-chain fuel reads take 5-18 s).
const CAST_CHARGE_START_TIMEOUT: Duration = Duration::from_secs(30);

/// Hard timeout after `cast_commit` for landing to complete.
const CAST_LAND_TIMEOUT: Duration = Duration::from_secs(240);
/// How long before the end of its charge a cast is checked for the last time: its way, and who would come along. The game
/// stops none whose charge is over, and the check takes up to 0.7 s.
const LAST_CHECK_S: f64 = 1.5;

/// From how near to how far ahead a cast looks for something in its way from where the ship will have come to rest.
const LOOKS_AHEAD_M: [f64; 2] = [3_000.0, 300_000.0];
/// In how many looks, all of them in one batch.
const LOOKS_AHEAD: usize = 15;
/// How far beside its line a cast may leave without them, about the radius of a ship.
const LEAVES_BESIDE_M: f64 = 30.0;

/// Seconds in which a cast forms after its charge, before the ship is gone: 18.3 to 19.4 in 64 casts.
pub(crate) const FORMS_S: f64 = 18.6;

/// Maximum midpoint split depth for long in-system point hops with partial miss/break risk
/// (depth 1 => at most one midpoint split = 2 total legs; prevents runaway half-hop fuel burn).
const MAX_POINT_HOP_SPLIT_DEPTH: u8 = 1;

/// Maximum combined fuel (kg) allowed across a 2-leg split hop.
const MAX_SPLIT_TOTAL_FUEL_KG: f64 = 500.0;

/// Minimum fuel (kg) that must remain in the fuel bays after a 2-leg split hop for emergency escape.
const SPLIT_FUEL_RESERVE_KG: f64 = 200.0;

/// How far ahead to look for something in the way of a cast. Inside any system.
const NEARER_POINT_M: f64 = 15.0e9;

/// How long the ship turns for a flight aside and for the cast after it.
const ASIDE_TURNS_S: f64 = 15.0;

/// How far beside a point the ship lands when it cannot cast to the point itself. The rest takes a Leap.
pub(crate) const LANDS_BESIDE_M: [f64; 2] = [20_000.0, LONGEST_LOOK_M];

/// Error of a cast that something beside the ship would break.
pub(crate) const CAST_WAY_BLOCKED: &str = "the way of the cast is blocked";

/// Error of a cast that would break farther on, at the end of its way.
pub(crate) const CAST_UNREACHABLE: &str = "cast destination unreachable";

/// Error of a cast that would take along an empty hull beside the ship.
const WOULD_CARRY: &str = "the cast would take along";

/// Error of a cast that would leave somebody behind who is to come along.
const STAYS_BEHIND: &str = "too far away to come along";

/// Within this time after a plot the game has weighed anew who comes along. It took 1 to 3.2 s.
const WEIGHED_WITHIN: Duration = Duration::from_secs(6);

/// How much more than the ship the payload of a cast may weigh while nobody comes along. The game works the two out at
/// different times, and they were up to 0.9% apart.
const PAYLOAD_SLACK: f64 = 0.02;

/// Error of a cast that ended at someone else's Locus, which may be a trap.
pub(crate) const CAUGHT_BY_OTHERS: &str = "caught by a Locus that is not ours";

/// Casts to the goal. When the ship can only land beside a `point`, it flies the rest. With ships that have to come
/// along it casts straight there or not at all, because a flight would leave them behind.
pub(crate) async fn execute_cast(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let cast = on_heap(|| cast_near(client, gate_to, point, target_id, do_refuel, baseline_hull_damage, options));
    let mut cast = cast.await?;
    let is_off = cast["beside"].is_array() || cast["short_m"].is_number();
    if let Some(to) = point.filter(|_| is_off && options.along.is_empty()) {
        let mut ctx = ExecContext::new(baseline_hull_damage, options);
        cast["flown"] = on_heap(|| travel_point_multihop(client, to, HOP_MIN_M / 2.0, &mut ctx)).await?;
    }
    Ok(cast)
}

/// Casts to the goal, or to a place 20 or 50 km beside a `point` to which the way is blocked. It tells that place as
/// `beside`, and how far short of it a cast came down that broke near its end as `short_m`, and leaves the rest of the
/// way to the caller. Flies aside first when another ship is too near or would come along, and goes home by [an empty
/// place](lose_others) when a stranger could follow it.
pub(crate) async fn cast_near(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    // The places from which the ship flew aside, and the one in open space to which it cast.
    let mut left = Vec::new();
    let mut via = None;
    loop {
        let cast = async {
            let home = point.filter(|_| goes_home(point, options));
            if let Some(home) = home
                && !on_heap(|| lose_others(client, home, &mut ctx)).await?
            {
                let straight = RunOptions { goes_straight: true, ..options.clone() };
                let hull_damage = baseline_hull_damage;
                return on_heap(|| cast_near(client, None, point, None, do_refuel, hull_damage, &straight)).await;
            }
            on_heap(|| execute_cast_depth(
                client,
                gate_to,
                point,
                target_id,
                do_refuel,
                baseline_hull_damage,
                options,
                0,
            ))
            .await
        };
        let err = match (cast.await, via) {
            (Err(err), _) if err.to_string().contains(SEEN) => continue,
            (Err(err), None) => err,
            (Ok(mut cast), Some(via)) => {
                cast["legs"] = json!(cast["legs"].as_u64().unwrap_or(1) + 1);
                cast["via"] = json!(via);
                return Ok(cast);
            }
            // What is in the way from open space as well is not beside the ship.
            (Err(err), Some(_)) if err.to_string().contains(CAST_WAY_BLOCKED) => {
                return Err(err.context(CAST_UNREACHABLE));
            }
            (done, _) => return done,
        };
        let (what, is_blocked_here) = (err.to_string(), err.to_string().contains(CAST_WAY_BLOCKED));
        if !options.along.is_empty() {
            return Err(err);
        }
        if (what.contains(TOO_NEAR) || what.contains(WOULD_CARRY)) && left.len() < FLIGHTS_ASIDE {
            on_heap(|| leave_behind(client, &mut left, &mut ctx)).await.context(what)?;
            continue;
        }
        if !is_blocked_here && !what.contains(CAST_UNREACHABLE) {
            return Err(err);
        }
        let snap = read_safety_snapshot(client, &options.limits).await?;
        let (world, chain) = evaluate_guard_chain(client, &snap, baseline_hull_damage, None, options).await;
        // From here the line to a place beside a far goal is the same one.
        let is_far = |to: &Vec3| snap.position.is_some_and(|here| norm(sub(*to, here)) > NEARER_POINT_M);
        if world.ship_params.has_online_leap
            && let Some(to) = point.filter(|to| !(is_blocked_here && is_far(to)))
            && let Some(place) = place_beside(client, &snap, to, options).await
        {
            options.log_decision("cast_way_blocked", json!({"via": place, "by": "landing"}));
            let (landing, hull_damage, depth) = (Some(place), baseline_hull_damage, MAX_POINT_HOP_SPLIT_DEPTH);
            let cast = on_heap(|| {
                execute_cast_depth(client, None, landing, None, do_refuel, hull_damage, options, depth)
            });
            let mut cast = cast.await?;
            cast["beside"] = json!(place);
            return Ok(cast);
        }
        if !is_blocked_here {
            return Err(err);
        }
        via = on_heap(|| go_round(client, point, &snap, &world, &chain, &mut left, &mut ctx)).await?;
    }
}

/// A place beside `to` that a cast from here reaches although one to `to` itself would break: what is in the way of
/// that lies on its line, most often close to one of its ends.
async fn place_beside(
    client: &mut impl GhostClient,
    from: &SafetySnapshot,
    to: Vec3,
    options: &RunOptions,
) -> Option<Vec3> {
    let here = from.position?;
    let way = sub(to, here);
    let line = normalize(way)?;
    let up = square_to(line)?;
    let right = cross(line, up);
    for out_m in LANDS_BESIDE_M.into_iter().filter(|out_m| 2.0 * out_m < norm(way)) {
        for side in [up, right, scale(up, -1.0), scale(right, -1.0)] {
            let place = add(to, scale(side, out_m));
            if options.check_destination(from.solar_system_id, place).is_ok()
                && would_break(client, here, place).await == Some(false)
            {
                return Some(place);
            }
        }
    }
    None
}

/// What a cast step returns when the ship is nearer to the target than the shortest hop. A step finds
/// that when it runs again after its cast landed while the client had lost the server.
fn already_there(label: &str, left_m: f64, options: &RunOptions) -> Option<Value> {
    if left_m >= HOP_MIN_M {
        return None;
    }
    let there = json!({"destination": label, "already_there": true, "distance_m": left_m, "legs": 0});
    if let Some(ref sink) = options.log {
        sink.write("decision", "cast_already_there", there.clone());
    }
    Some(there)
}

/// Flies to a point that is too near for a cast, which takes about 160 kg of fuel at any distance.
pub(crate) async fn fly_instead_of_cast(
    client: &mut impl GhostClient,
    point: [f64; 3],
    distance_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    if let Some(ref sink) = options.log {
        let why = json!({"distance_m": distance_m.round(), "cast_from_m": MULTIHOP_LEAP_MIN_M});
        sink.write("decision", "cast_too_short", why);
    }
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    // Near enough that the same step finds itself there when it runs again.
    let flown = travel_point_multihop(client, point, HOP_MIN_M / 2.0, &mut ctx).await?;
    Ok(json!({"destination": "point", "flown": flown, "legs": 0}))
}

#[allow(clippy::too_many_arguments)]
async fn execute_cast_depth(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
    split_depth: u8,
) -> Result<Value> {
    let snap = read_safety_snapshot(client, &options.limits).await?;
    let here = snap.position.unwrap_or([0.0; 3]);
    let (args, dest_pos, hop_dist, label) = if let Some(g) = gate_to {
        let gate = resolve_stargate(client, g).await?;
        let tid = gate
            .target_id
            .with_context(|| format!("Stargate to \"{g}\" has no cast target_id"))?;
        (json!({"target_id": tid}), None, 0.0, format!("gate_to:{g}"))
    } else if let Some(p) = point {
        let dist = norm(sub(p, here));
        if let Some(there) = already_there("point", dist, options) {
            return Ok(there);
        }
        options.check_destination(snap.solar_system_id, p)?;
        if dist < MULTIHOP_LEAP_MIN_M && options.along.is_empty() {
            return on_heap(|| fly_instead_of_cast(client, p, dist, baseline_hull_damage, options)).await;
        }
        (hop(here, p), Some(p), dist, "point".to_owned())
    } else if let Some(tid) = target_id {
        (json!({"target_id": tid}), None, 0.0, format!("target_id:{tid}"))
    } else {
        bail!("cast requires gate_to, point, or target_id");
    };

    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    if do_refuel {
        // Most fuel comes aboard after the landings. Here the ship fills up only when its bays do not cover this cast, a
        // second one in case it has to be split, and an escape from where it lands.
        let quote = client.call("get_cast_quote", args.clone()).await?;
        let cast_kg = parse_cast_quote(&quote).and_then(|quote| quote.fuel_kg);
        let floor_kg = cast_kg.map(|kg| 2.0 * kg + kg.max(SPLIT_FUEL_RESERVE_KG));
        let wanted = FuelWanted { floor_kg, ..FuelWanted::default() };
        on_heap(|| execute_refuel(client, wanted, options, Some(&mut ctx))).await?;
    }
    if snap.speed > COASTED_MPS {
        // The game quotes and aims a cast from where the ship is as it plots it, so both wait until it has slowed down. Until
        // then this plot turns the ship. It is dropped again, because it would keep a Leap from starting.
        let _ = client.call("cast_plot", args).await;
        on_heap(|| coast_down(client, COASTED_MPS, &mut ctx)).await?;
        let _ = client.call("cast_abort", json!({})).await;
        let hull_damage = ctx.baseline_hull_damage;
        let slower = on_heap(|| {
            execute_cast_depth(client, gate_to, point, target_id, do_refuel, hull_damage, options, split_depth)
        });
        return slower.await;
    }

    // The Emitters may still settle while the ship gets away from somebody.
    if let Some(why) = wrong_company(client, &Value::Null, options).await? {
        bail!(why);
    }

    let mut quote = Value::Null;
    let mut parsed_arrival = 1.0_f64;
    let mut parsed_fuel_kg: Option<f64> = None;
    let mut quote_ready = false;
    for attempt in 0..12 {
        quote = client.call("get_cast_quote", args.clone()).await?;
        let parsed = parse_cast_quote(&quote).context("malformed get_cast_quote reply")?;
        let quoted_m = quote["distance"].as_f64();
        if let Some(there) = quoted_m.and_then(|left_m| already_there(&label, left_m, options)) {
            return Ok(there);
        }
        let distance_m = quoted_m.unwrap_or(hop_dist);
        let breaks_in_reach =
            parsed.may_break() && parsed.min_reach_m.is_none_or(|reach| distance_m < reach);
        if breaks_in_reach {
            // Something is on this line, and a stop half way would be on it as well.
            return Err(no_way(client, here, dest_pos, &label).await);
        }
        let verdict = if dest_pos.is_some() {
            evaluate_hop_quote(&parsed, 0.95, false)
        } else {
            evaluate_cast_quote(&parsed, 0.95)
        };
        match verdict {
            CastQuoteVerdict::Ready => {
                parsed_arrival = parsed.arrival;
                parsed_fuel_kg = parsed.fuel_kg;
                quote_ready = true;
                break;
            }
            CastQuoteVerdict::WaitSettle { seconds }
            | CastQuoteVerdict::WaitCooldown { seconds }
                if attempt < 11 =>
            {
                let wait_total = if options.poll_interval.is_zero() {
                    Duration::ZERO
                } else {
                    Duration::from_secs_f64(seconds.clamp(0.1, 60.0))
                };
                let slice =
                    options
                        .poll_interval
                        .clamp(Duration::from_millis(1), Duration::from_secs(2));
                let mut waited = Duration::ZERO;
                while waited < wait_total {
                    if let Some((is_stop, reason)) = check_stop_or_combat_signal(options, &options.limits) {
                        if is_stop {
                            bail!("cast cooldown wait stopped cleanly: {reason}");
                        }
                        return Err(break_off(client, "aborted during cast cooldown wait", &[reason]).await);
                    }
                    waited += wait_for(client, &[], (wait_total - waited).min(slice)).await;
                    let cur = read_safety_snapshot(client, &options.limits).await?;
                    if let SafetyVerdict::Refuse(reasons) =
                        evaluate_inflight(&cur, baseline_hull_damage, &options.limits)
                    {
                        return Err(break_off(client, "aborted during cast cooldown wait for safety", &reasons).await);
                    }
                }
            }
            CastQuoteVerdict::LowArrivalRisk { .. }
            | CastQuoteVerdict::MissRisk { caustics: false, .. }
                if dest_pos.is_some() && split_depth < MAX_POINT_HOP_SPLIT_DEPTH =>
            {
                let p = dest_pos.expect("checked is_some");
                let mid = [
                    (here[0] + p[0]) * 0.5,
                    (here[1] + p[1]) * 0.5,
                    (here[2] + p[2]) * 0.5,
                ];
                let mid_quote = client.call("get_cast_quote", hop(here, mid)).await?;
                let mid_parsed =
                    parse_cast_quote(&mid_quote).context("malformed midpoint get_cast_quote reply")?;
                let orig_risk = parsed
                    .break_chance
                    .or(parsed.miss_chance)
                    .unwrap_or((1.0 - parsed.arrival).max(0.0));
                let mid_risk = mid_parsed
                    .break_chance
                    .or(mid_parsed.miss_chance)
                    .unwrap_or((1.0 - mid_parsed.arrival).max(0.0));
                if evaluate_hop_quote(&mid_parsed, 0.95, false) != CastQuoteVerdict::Ready
                    || mid_risk >= orig_risk - 0.05
                {
                    bail!(
                        "cast split refused for {label}: midpoint did not cleanly lower break/miss risk (full={:.1}%, mid={:.1}%)",
                        orig_risk * 100.0,
                        mid_risk * 100.0,
                    );
                }
                let leg_fuel_kg = mid_parsed.fuel_kg.or(parsed.fuel_kg).unwrap_or(0.0);
                let held_fuel_kg = mid_parsed.fuel_held_kg.or(parsed.fuel_held_kg).or(snap.fuel);
                ensure_fuel_for_two_legs(&label, leg_fuel_kg, held_fuel_kg)?;

                let leg1 = on_heap(|| execute_cast_depth(
                    client,
                    None,
                    Some(mid),
                    None,
                    false,
                    baseline_hull_damage,
                    options,
                    split_depth + 1,
                ))
                .await?;
                let leg2 = on_heap(|| execute_cast_depth(
                    client,
                    None,
                    Some(p),
                    None,
                    do_refuel,
                    baseline_hull_damage,
                    options,
                    split_depth + 1,
                ))
                .await
                .map_err(|error| {
                    if error.is::<Interrupted>() {
                        return error;
                    }
                    anyhow::anyhow!("{CAST_UNREACHABLE} after midpoint split for {label}: {error:#}")
                })?;
                let legs = leg1["legs"].as_u64().unwrap_or(1) + leg2["legs"].as_u64().unwrap_or(1);
                return Ok(json!({
                    "destination": label,
                    "arrival": leg2["arrival"],
                    "landing_spread_m": leg2["landing_spread_m"],
                    "short_m": leg2["short_m"],
                    "split": true,
                    "legs": legs,
                }));
            }
            other => {
                bail!("cast quote refused for {label}: {other:?}");
            }
        }
    }
    if !quote_ready {
        bail!(
            "cast quote remained unready after cooldown retries for {label}: castable={}, arrival={:.2}",
            quote["castable"],
            quote["arrival"].as_f64().unwrap_or(0.0)
        );
    }
    let arrival = parsed_arrival;
    let spread = quote["landing_spread"].as_f64().unwrap_or(0.0);
    let dest_k = quote["external_k"].as_f64().unwrap_or(snap.external_k);

    // Bingo fuel check: before committing any non-home outbound cast, verify bays + cargo D-Fuel
    // + producible D-Fuel can cover this cast plus trip home from the landing point plus one
    // escape-cast reserve. Never blocks `go_home`, the automatic `bingo-home` mission, or direct
    // casts to home.
    let casting_to_home =
        options.exempt_from_bingo || options.overlay.fuel.is_at_home_point(snap.solar_system_id, dest_pos);
    if options.overlay.fuel.bingo_enforced() && !casting_to_home {
        let live_per_cast = parsed_fuel_kg
            .filter(|&k| k > 10.0)
            .unwrap_or_else(|| options.overlay.fuel.effective_per_cast_kg());
        let this_cast_kg = parsed_fuel_kg.unwrap_or(live_per_cast);
        let return_casts = options.overlay.fuel.estimate_return_casts(
            snap.solar_system_id,
            dest_pos.or(snap.position),
            gate_to.is_some(),
        );
        let cur_snap = read_safety_snapshot(client, &options.limits).await.unwrap_or_else(|_| snap.clone());
        let held_kg = cur_snap.fuel.or(quote["fuel_held_kg"].as_f64());
        ensure_fuel_for_return(client, &label, this_cast_kg, live_per_cast, return_casts, held_kg, options)
            .await?;
    }

    let salves = count_cargo_qty(client, "Thermal Salve")
        .await
        .unwrap_or(0.0)
        .max(0.0) as u32;
    ensure_certified(
        "cast",
        snap.certify_cast(dest_pos, spread, dest_k, salves, &options.overlay.avoid_zones),
    )?;

    let plot = match align_cast_plot(
        client,
        &args,
        &label,
        true,
        baseline_hull_damage,
        options,
    )
    .await?
    {
        CastAlignOutcome::Aligned(plot) => plot,
        CastAlignOutcome::Stopped(reason) => {
            let _ = client.call("cast_abort", json!({})).await;
            let _ = client.call("stop", json!({})).await;
            bail!("cast stopped cleanly before commit: {reason}");
        }
        CastAlignOutcome::Preempted { context, reasons } => {
            let _ = client.call("cast_abort", json!({})).await;
            return Err(break_off(client, &context, &reasons).await);
        }
        CastAlignOutcome::Refused(why) if why.is::<NoWay>() => {
            return Err(no_way(client, here, dest_pos, &label).await);
        }
        CastAlignOutcome::Refused(why) => return Err(why),
    };

    let pre_commit = read_safety_snapshot(client, &options.limits).await?;
    ensure_certified(
        "cast_commit",
        pre_commit.certify_cast(dest_pos, spread, dest_k, salves, &options.overlay.avoid_zones),
    )?;

    let short_m = on_heap(|| commit_and_land_cast(client, &args, &label, &plot, options)).await?;
    if do_refuel {
        // The game holds the ship for some 5 s after a landing, but it takes fuel meanwhile, and a load takes some 3 s.
        let one_load = FuelWanted { amount: Some(0), ..FuelWanted::default() };
        let loaded = on_heap(|| execute_refuel(client, one_load, options, Some(&mut ctx))).await;
        if let Err(err) = loaded
            && err.is::<Interrupted>()
        {
            return Err(err);
        }
    }
    has_come_along(client, &options.along, &label, options).await?;

    Ok(json!({
        "destination": label,
        "arrival": arrival,
        "landing_spread_m": spread,
        "short_m": short_m,
        "legs": 1,
    }))
}

/// Refuses a cast that would leave less fuel aboard than the `return_casts` home take and an escape cast.
pub(crate) async fn ensure_fuel_for_return(
    client: &mut impl GhostClient,
    label: &str,
    this_cast_kg: f64,
    per_cast_kg: f64,
    return_casts: u32,
    held_kg: Option<f64>,
    options: &RunOptions,
) -> Result<()> {
    if !options.overlay.fuel.bingo_enforced() {
        return Ok(());
    }
    let cargo = client.call("list_cargo", json!({})).await.ok();
    let reserve_kg = options.overlay.fuel.effective_escape_reserve_kg();
    let headroom =
        compute_fuel_headroom(held_kg.unwrap_or(0.0), cargo.as_ref(), per_cast_kg, return_casts, reserve_kg);
    let Err(reason) = check_bingo_fuel_for_cast(&headroom, this_cast_kg, label) else {
        return Ok(());
    };
    if let Some(ref sink) = options.log {
        sink.write(
            "decision",
            "bingo_fuel",
            json!({
                "destination": label,
                "this_cast_kg": this_cast_kg,
                "post_cast_total_kg": (headroom.total_fuel_kg - this_cast_kg).max(0.0),
                "headroom": headroom,
                "reason": reason,
            }),
        );
    }
    bail!("{reason}")
}

/// Keeps two casts in place of one from draining the bays below what an escape takes.
fn ensure_fuel_for_two_legs(label: &str, leg_kg: f64, held_kg: Option<f64>) -> Result<()> {
    let total_kg = leg_kg * 2.0;
    if total_kg > MAX_SPLIT_TOTAL_FUEL_KG {
        bail!(
            "cast split refused for {label}: 2-leg fuel cost {total_kg:.0} kg exceeds {MAX_SPLIT_TOTAL_FUEL_KG:.0} kg split budget"
        );
    }
    if let Some(held_kg) = held_kg
        && total_kg > 0.0
        && held_kg - total_kg < SPLIT_FUEL_RESERVE_KG
    {
        bail!(
            "cast split refused for {label}: 2-leg fuel cost {total_kg:.0} kg would leave {:.0} kg (< {SPLIT_FUEL_RESERVE_KG:.0} kg escape reserve)",
            (held_kg - total_kg).max(0.0)
        );
    }
    Ok(())
}

/// Why the ship cannot cast `to` a goal when that cast would break. Right beside the ship something may be in the way,
/// such as the rock it hides behind. Then a cast to a nearer point in the same direction would break as well, which it
/// would not when the destination itself is forbidden. Sites and gates (no `to`) never are.
async fn no_way(client: &mut impl GhostClient, here: Vec3, to: Option<Vec3>, label: &str) -> anyhow::Error {
    let is_blocked_here = match to {
        None => true,
        Some(to) => {
            let way = sub(to, here);
            let distance = norm(way);
            let nearer_m = (distance * 0.5).min(NEARER_POINT_M);
            would_break(client, here, add(here, scale(way, nearer_m / distance.max(1.0)))).await == Some(true)
        }
    };
    let why = if is_blocked_here { CAST_WAY_BLOCKED } else { CAST_UNREACHABLE };
    NoWay(format!("{why} for {label}")).into()
}

/// Whether the game says of a quoted cast that it will probably break.
fn breaks(quote: &Value) -> bool {
    parse_cast_quote(quote).is_some_and(|quote| quote.may_break())
}

/// Whether a cast from `here` to `place` would probably break, when the game quotes one. It quotes the way to any place,
/// and with a plot the line on which the cast will fly. Either may be the only one to say that it breaks.
async fn would_break(client: &mut impl GhostClient, here: Vec3, place: Vec3) -> Option<bool> {
    let args = hop(here, place);
    let quote = client.call("get_cast_quote", args.clone()).await.unwrap_or_default();
    if parse_cast_quote(&quote)?.may_break() {
        return Some(true);
    }
    let plot = client.call("cast_plot", args).await.unwrap_or_default();
    let _ = client.call("cast_abort", json!({})).await;
    Some(breaks(&plot["plot"]["quote"]))
}

/// Why a cast to `label` cannot go, when the game says with this `quote` that something is in its way.
fn blocked(quote: &Value, label: &str) -> Option<anyhow::Error> {
    breaks(quote).then(|| NoWay(format!("{CAST_WAY_BLOCKED} for {label}")).into())
}

/// Why the cast that `args` order, plotted in this direction, must not go, when its plot has this `status`. A ship in
/// danger asks nothing more before it commits the cast, but looks once more while that charges.
async fn why_not_now(
    client: &mut impl GhostClient,
    args: &Value,
    status: &Value,
    way: Option<Vec3>,
    label: &str,
    options: &RunOptions,
) -> Option<anyhow::Error> {
    let is_charging = status["charging"] == true;
    let as_plotted = blocked(&status["plot"]["quote"], label);
    if as_plotted.is_some() || options.is_fleeing && !is_charging {
        return as_plotted;
    }
    let mut asked = vec![("get_cast_quote", args.clone())];
    if is_charging {
        // They tell where the ship will come to rest. Before the commit that would hold it up, now it costs no time.
        asked.extend(["get_ship_state", "get_ship_stats"].map(|read| (read, json!({}))));
    }
    let mut replies = client.call_batch(&asked).await.unwrap_or_default().into_iter().map(Result::unwrap_or_default);
    let mut reply = || replies.next().unwrap_or_default();
    let (quote, ship, stats) = (reply(), reply(), reply());
    let from_here = blocked(&quote, label);
    if from_here.is_some() {
        return from_here;
    }
    if let Some(way) = way
        && is_blocked_from_rest(client, way, &quote, &ship, tau_s(&stats), options).await
    {
        return Some(NoWay(format!("{CAST_WAY_BLOCKED} for {label}")).into());
    }
    match wrong_company(client, &quote, options).await {
        _ if options.is_fleeing => None,
        // Until the commit nobody has started anything, so then the cast waits for what cannot be told.
        Err(unread) => (!is_charging).then_some(unread),
        Ok(company) => company.map(|why| anyhow!(why)),
    }
}

/// Whether something is in the way of the cast of this `quote` from where the ship, in this state, will come to rest. The
/// cast leaves from there, in the direction in which it was plotted, but the game tells only what is in the way from where
/// the ship is now. So this asks for the ways from here to places along the other line, each up to where the next takes
/// over. An escape's cast that left 280 m beside its line ran into a rock 55 km ahead.
async fn is_blocked_from_rest(
    client: &mut impl GhostClient,
    way: Vec3,
    quote: &Value,
    ship: &Value,
    tau_s: f64,
    options: &RunOptions,
) -> bool {
    let drift = scale(parse_vec3(&ship["velocity"]).unwrap_or_default(), tau_s);
    let beside_m = norm(cross(drift, way));
    if beside_m < LEAVES_BESIDE_M {
        return false;
    }
    let [from_m, to_m] = LOOKS_AHEAD_M;
    let apart = (to_m / from_m).powf(1.0 / (LOOKS_AHEAD - 1) as f64);
    let ahead_m = (0..LOOKS_AHEAD).map(|look| from_m * apart.powi(look as i32));
    let ends_m = quote["distance"].as_f64().unwrap_or(f64::INFINITY);
    let ahead_m: Vec<f64> = ahead_m.filter(|ahead_m| *ahead_m < ends_m).collect();
    let here = parse_vec3(&ship["position"]).unwrap_or_default();
    let looks = ahead_m.iter().map(|ahead_m| {
        let line = scale(add(drift, scale(way, *ahead_m)), apart.sqrt());
        let to = add(here, line);
        ("get_cast_quote", json!({"target_id": 0, "x": to[0], "y": to[1], "z": to[2], "distance": norm(line)}))
    });
    let quotes = client.call_batch(&looks.collect::<Vec<_>>()).await.unwrap_or_default();
    let met = quotes.iter().zip(&ahead_m).find(|(quote, _)| quote.as_ref().is_ok_and(breaks));
    if let Some((_, ahead_m)) = met {
        options.log_decision("cast_drifts_behind", json!({"beside_m": beside_m.round(), "ahead_m": ahead_m.round()}));
    }
    met.is_some()
}

/// What is wrong with the ships near this one for a cast: one is [too near](too_near), which does not matter to a ship in
/// danger, or one that is to come along is not beside this one. Once the `quote` is that of a plotted cast, its payload
/// also tells of an empty hull that would come along, or that none of those does who are to: with somebody along it
/// weighs more than this ship alone. The game weighs it anew only a while after a plot.
async fn wrong_company(
    client: &mut impl GhostClient,
    quote: &Value,
    options: &RunOptions,
) -> Result<Option<String>> {
    let (limits, along) = (&options.limits, &options.along);
    let mut beside = ships_near(client, limits.cast_clearance_m).await?;
    if let Some(ship) = too_near(&beside, along, limits).filter(|_| !options.is_fleeing) {
        return Ok(Some(keeps_away(ship, limits)));
    }
    beside.retain(|ship| ship["npc"] != true && distance_m(ship) < BESIDE_M);
    if let Some(name) = missing(&beside, along) {
        return Ok(Some(format!("{name} is not within {BESIDE_M:.0} m to come along")));
    }
    if beside.is_empty() || quote.is_null() {
        return Ok(None);
    }
    let stats = client.call("get_ship_stats", json!({})).await?;
    let ship = LeapShipParams::from_ship_stats_json(&stats, 0.0, false, 0);
    let own_kg = ship.context("get_ship_stats tells no mass")?.mass_kg;
    let Some(payload_kg) = quote["payload_kg"].as_f64().filter(|kg| *kg > (1.0 + PAYLOAD_SLACK) * own_kg) else {
        let is_alone = || format!("the game does not count {} in, who is {STAYS_BEHIND}", along.join(" or "));
        return Ok((!along.is_empty()).then(is_alone));
    };
    let Some(ship) = unnamed(&beside, along) else { return Ok(None) };
    let (name, away_m) = (name_of(ship), distance_m(ship));
    let who = json!({"ship": name, "distance_m": away_m.round(), "payload_kg": payload_kg, "own_kg": own_kg,
        "goes": options.is_fleeing});
    options.log_decision("cast_would_carry", who);
    Ok(Some(format!("{WOULD_CARRY} {name}, {away_m:.0} m away")))
}

/// Gets away from the ship near this one that keeps a cast from starting: by Leap when it has one, which takes some 20 s,
/// and otherwise at sublight straight away from the other one, which takes some 40 s over 2.5 km. Refuses when the sun
/// leaves no time for that.
pub(crate) async fn leave_behind(
    client: &mut impl GhostClient,
    left: &mut Vec<Vec3>,
    ctx: &mut ExecContext<'_>,
) -> Result<()> {
    let snap = read_safety_snapshot(client, &ctx.limits).await?;
    let here = snap.position.context("ship position unavailable")?;
    left.push(here);
    let clear_m = ctx.limits.cast_clearance_m;
    let near = ships_near(client, clear_m).await?;
    let hull = || near.iter().find(|ship| ship["npc"] != true && distance_m(ship) < BESIDE_M);
    let somebody = too_near(&near, &[], &ctx.limits).map(|ship| (ship, clear_m));
    let Some((other, clear_m)) = somebody.or_else(|| hull().map(|ship| (ship, BESIDE_M))) else {
        return Ok(());
    };
    let away_m = distance_m(other);
    ctx.options.log_decision("cast_too_near", json!({"ship": name_of(other), "distance_m": away_m.round()}));
    let at = json!({"ball_id": other["ball_id"]});
    let asks = [("get_direction", at), ("list_abilities", json!({})), ("get_ship_stats", json!({}))];
    let mut replies = client.call_batch(&asks).await?.into_iter().map(Result::unwrap_or_default);
    let mut next = || replies.next().unwrap_or_default();
    let toward = parse_vec3(&next()["direction"]).context("get_direction missing direction")?;
    // All that counts here is how long the flight takes and how hot the ship gets meanwhile.
    let mut world = snap.to_world_state(&[]);
    ctx.options.add_known_shade(snap.solar_system_id, &mut world);
    world.ship_params.has_online_leap = parse_abilities(&next()).leap_usable;
    count_with(&mut world.ship_params, Some(&next()), None);
    // A flight at sublight may end twice its gap from the place.
    let clear_m = clear_m + 2.0 * POINT_GAP_M;
    let leap_m = clear_m + ASIDE_GAP_M;
    if can_leap_aside(&world, &ctx.limits, leap_m) {
        match fly_away(client, &snap, toward, leap_m, ctx).await {
            Err(err) if err.is::<NoWay>() => {}
            flown => return flown,
        }
    }
    let ship = &world.ship_params;
    if !stands_the_sun(&world, &ctx.limits, (clear_m - away_m) / ship.cruise_speed_mps + ship.tau_s()) {
        bail!("the sun leaves no time to get away from there");
    }
    travel_point_multihop(client, add(here, scale(toward, away_m - clear_m)), POINT_GAP_M, ctx).await?;
    Ok(())
}

/// Goes to where nothing may be in the way of a cast to `to`. Which ways are clear is known only from quotes: the
/// game does not list everything that can block one. The ship flies aside by Leap, or it casts to open space, which
/// takes the fuel of one more cast. Returns where such a cast went.
async fn go_round(
    client: &mut impl GhostClient,
    to: Option<Vec3>,
    snap: &SafetySnapshot,
    world: &WorldState,
    chain: &ChainState,
    left: &mut Vec<Vec3>,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<Vec3>> {
    let options = ctx.options;
    if left.len() < FLIGHTS_ASIDE && chain.is_closed() && can_leap_aside(world, &options.limits, LONGEST_LOOK_M) {
        let line = to.zip(snap.position).and_then(|(to, here)| normalize(sub(to, here)));
        return match fly_aside(client, snap, line, left, ctx).await {
            Err(err) if !err.is::<NoWay>() => Err(err),
            _ => Ok(None),
        };
    }
    let going_home =
        options.exempt_from_bingo || options.overlay.fuel.is_at_home_point(snap.solar_system_id, to);
    if !going_home {
        let per_cast_kg = options.overlay.fuel.effective_per_cast_kg();
        ensure_fuel_for_two_legs("a blocked way", per_cast_kg, snap.fuel)
            .map_err(|refused| NoWay(format!("{CAST_WAY_BLOCKED}: {refused}")))?;
    }
    let via = cast_to_cold_space(client, world, options)
        .await
        .with_context(|| format!("{CAST_WAY_BLOCKED}, and open space is out of reach"))?;
    if let Some(ref sink) = options.log {
        sink.write("decision", "cast_way_blocked", json!({"via": via, "by": "cast"}));
    }
    Ok(Some(via))
}

/// Whether the ship has a Leap and [stands the sun](stands_the_sun) while it flies this far aside with it.
fn can_leap_aside(world: &WorldState, limits: &SafetyLimits, far_m: f64) -> bool {
    let leap = simulate_leap_leg(&world.ship_params, far_m, 0.0, 0.0, false);
    world.ship_params.has_online_leap && stands_the_sun(world, limits, leap.total_flight_s)
}

/// Whether the ship can fly for this long and then turn for its cast before the sun makes it so hot that it has to break
/// off.
fn stands_the_sun(world: &WorldState, limits: &SafetyLimits, flies_s: f64) -> bool {
    let outside_k = world.sunlit_external_k + SafetyCalibration::default().leap_heat_offset_k;
    let hottest_k = predict_temp_after(world.internal_k, outside_k, flies_s + ASIDE_TURNS_S, world.tau_heat_s);
    hottest_k < world.overheat_at_k - limits.overheat_margin_k
}

/// A plotted cast that the ship is lined up for.
struct LinedUp {
    /// How the last cast before it went.
    prior_arrival: Option<Value>,
    distance_m: Option<f64>,
    /// Which way it goes, from wherever the ship is by then.
    way: Option<Vec3>,
}

enum CastAlignOutcome {
    Aligned(LinedUp),
    /// The cast must not go from here, for this reason.
    Refused(anyhow::Error),
    Stopped(String),
    Preempted { context: String, reasons: Vec<String> },
}

/// What a plotted cast that cannot be committed yet waits for.
fn awaited(status: &CastStatus) -> String {
    let left_s = status.phase_left_s.unwrap_or(0.0);
    match (status.off_rad, status.phase_name.as_deref()) {
        (_, phase) if status.under_way() => {
            format!("another cast to end ({}, {left_s:.1} s left)", phase.unwrap_or("charging"))
        }
        (Some(off), _) => format!("the ship to turn ({off:.3} rad off)"),
        (None, _) => "a plot that lines up".into(),
    }
}

/// Plots a cast and waits for alignment (`plot.aligned == true`) while beating `LeaseHeartbeat`,
/// re-plotting once on turn stall, failing fast on `held_still` (Mass Displacement Shield), and
/// enforcing a hard alignment timeout so a cast never hangs.
async fn align_cast_plot(
    client: &mut impl GhostClient,
    args: &Value,
    label: &str,
    check_inflight: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<CastAlignOutcome> {
    let plot_res = match client.call("cast_plot", args.clone()).await {
        Ok(v) => v,
        Err(err) => {
            let text = format!("{err:#}");
            let low = text.to_ascii_lowercase();
            if low.contains("held_still")
                || low.contains("displacement shield")
                || low.contains("not_held_still")
            {
                bail!(
                    "cast_plot refused for {label}: held_still (active Mass Displacement Shield): {text}"
                );
            }
            return Err(err);
        }
    };
    if plot_res["shielded"] == true {
        bail!("cast_plot refused for {label}: held_still (active Mass Displacement Shield)");
    }
    // The answer already tells of something in the way, before the ship turns.
    if let Some(why) = blocked(&plot_res["plot"]["quote"], label) {
        let _ = client.call("cast_abort", json!({})).await;
        return Ok(CastAlignOutcome::Refused(why));
    }

    let poll_wait = options.poll_interval.min(Duration::from_secs(2));
    let mut patience = Patience::new(options.max_flight_polls.clamp(1, 60), poll_wait);
    let mut stall = Patience::new(STALLED_ALIGN_POLLS, poll_wait);
    let align_started = Instant::now();
    let mut best_off = f64::INFINITY;
    let mut turn = Trend::default();
    let mut last_turn_progress = Instant::now();
    let mut replotted = false;
    let mut waited_for = "a readable cast status".to_owned();

    loop {
        let mut wait = poll_wait;
        if check_inflight && let Some((is_stop, reason)) = check_stop_or_combat_signal(options, &options.limits) {
            if is_stop {
                return Ok(CastAlignOutcome::Stopped(reason));
            }
            return Ok(CastAlignOutcome::Preempted {
                context: "cast aborted before commit by Pipe 1 combat signal".into(),
                reasons: vec![reason],
            });
        }

        let st = client.call("get_cast_status", json!({})).await?;
        let Some(parsed) = parse_cast_status(&st) else {
            if patience.wait(client, &[], wait).await {
                continue;
            }
            break;
        };
        if parsed.shielded {
            let _ = client.call("cast_abort", json!({})).await;
            bail!(
                "cast aborted while aligning for {label}: held_still (active Mass Displacement Shield)"
            );
        }
        waited_for = awaited(&parsed);
        match next_cast_action(&parsed, false, None) {
            CastProgress::ReadyToCommit => {
                let way = parse_vec3(&st["plot"]["direction"]);
                match why_not_now(client, args, &st, way, label, options).await {
                    Some(why) if why.to_string().contains(STAYS_BEHIND) && align_started.elapsed() < WEIGHED_WITHIN => {
                        wait = up_to(SOON, poll_wait);
                    }
                    Some(why) => {
                        let _ = client.call("cast_abort", json!({})).await;
                        return Ok(CastAlignOutcome::Refused(why));
                    }
                    None => {
                        let prior_arrival = st.get("arrival").filter(|a| !a.is_null()).cloned();
                        let distance_m = st["plot"]["quote"]["distance"].as_f64();
                        return Ok(CastAlignOutcome::Aligned(LinedUp { prior_arrival, distance_m, way }));
                    }
                }
            }
            // (without a plot, `Stopped` is what is left of an earlier cast)
            CastProgress::NeedPlot | CastProgress::Stopped => {
                if !replotted {
                    replotted = true;
                    let _ = client.call("cast_plot", args.clone()).await;
                } else {
                    break;
                }
            }
            _ => {
                if align_started.elapsed() >= CAST_ALIGN_TIMEOUT {
                    break;
                }
                if let (Some(off), Some(circle)) = (parsed.off_rad, parsed.circle_rad) {
                    wait = turn.due(off - circle, poll_wait);
                }
                let mut made_turn_progress = false;
                if let Some(off) = parsed.off_rad {
                    if off < best_off - 0.01 {
                        best_off = off;
                        last_turn_progress = Instant::now();
                        made_turn_progress = true;
                    } else if !replotted && last_turn_progress.elapsed() >= CAST_TURN_STALL_TIMEOUT
                    {
                        replotted = true;
                        last_turn_progress = Instant::now();
                        let _ = client.call("cast_plot", args.clone()).await;
                    }
                }
                // Build 3871971: `aligning` is false both when nothing turns (stalled) and when
                // self-turning Emitters slew on their own (`off_rad` still decreasing). Abort fast
                // only when `aligning == false` AND `off_rad` is not improving.
                if parsed.aligning == Some(false) && !made_turn_progress {
                    let hopeless = !stall.lasts(wait);
                    if !replotted {
                        replotted = true;
                        last_turn_progress = Instant::now();
                        let _ = client.call("cast_plot", args.clone()).await;
                    } else if hopeless {
                        let _ = client.call("cast_abort", json!({})).await;
                        bail!(
                            "cast plot is not aligning for {label} (plot.aligning=false and stalled)"
                        );
                    }
                } else {
                    stall = Patience::new(STALLED_ALIGN_POLLS, poll_wait);
                }
            }
        }

        if !patience.wait(client, &[], wait).await {
            break;
        }

        if check_inflight {
            let cur = read_safety_snapshot(client, &options.limits).await?;
            if let SafetyVerdict::Refuse(reasons) =
                evaluate_inflight(&cur, baseline_hull_damage, &options.limits)
            {
                return Ok(CastAlignOutcome::Preempted {
                    context: "cast aborted before commit for safety".into(),
                    reasons,
                });
            }
        }
    }

    let _ = client.call("cast_abort", json!({})).await;
    bail!(
        "cast not ready to commit after {}s for {label}: waited for {waited_for}",
        align_started.elapsed().as_secs()
    );
}

/// Why a landed cast failed, if it did. A cast that our own Locus caught, or the gate it went to, arrived.
/// The game does not tell whose Locus it was, but it sets the ship down in front of it, so what caught the
/// cast is the nearest ship or gate.
pub(crate) async fn landing_failure(client: &mut impl GhostClient, landed: &CastStatus) -> Option<String> {
    let reason = cast_arrival_failure_reason(landed)?;
    if !landed.caught() {
        return Some(reason);
    }
    // Celestials, which gates are, and ships.
    let query = json!({"distance": 300_000.0, "category_ids": [2, 6]});
    let nearby = client.call("list_nearby", query).await.unwrap_or_default();
    let mut objects = nearby["objects"].as_array().into_iter().flatten();
    let catcher = objects.find(|o| o["category_name"] == "Ship" || o["group_name"] == "Stargate");
    let ours = match catcher {
        Some(gate) if gate["group_name"] == "Stargate" => true,
        Some(ship) => {
            let ours = own_objects(client).await.unwrap_or_default();
            parse_id_string(&ship["ball_id"]).is_some_and(|id| ours.contains(&id))
        }
        None => false,
    };
    (!ours).then(|| format!("{CAUGHT_BY_OTHERS}: {reason}"))
}

/// The arguments for the quote and the plot of a cast from `here` to a point.
pub(crate) fn hop(here: Vec3, to: Vec3) -> Value {
    json!({"target_id": 0, "x": to[0], "y": to[1], "z": to[2], "distance": norm(sub(to, here))})
}

/// How far short of its goal the cast to `label` over `distance_m` came down, when it broke so near to it that a Leap
/// covers the rest sooner than another cast. `None` when it did not break. Fails when it broke farther off, or when
/// someone else's Locus caught it.
async fn short_of_goal(
    client: &mut impl GhostClient,
    landed: &CastStatus,
    distance_m: Option<f64>,
    label: &str,
) -> Result<Option<f64>> {
    let Some(reason) = landing_failure(client, landed).await else { return Ok(None) };
    let short_m = landed.arrival_short.zip(distance_m).map(|(share, distance_m)| share * distance_m);
    let is_near = short_m.is_some_and(|short_m| short_m <= DEFAULT_CAST_OVER_M);
    if landed.arrival_outcome.as_deref() == Some("broke") && is_near {
        return Ok(short_m);
    }
    bail!("cast landing failed for {label}: {reason}")
}

/// Looks at the ship while `what`, its cast, charges and then forms for `forms_s`, because it stands still that long. Breaks
/// the cast off when there is a reason to [Leap away first](why_leap_first), and otherwise repairs the hull.
pub(crate) async fn watch_cast(
    client: &mut impl GhostClient,
    what: &str,
    cast: &CastStatus,
    forms_s: f64,
    options: &RunOptions,
) -> Result<()> {
    if !cast.charging {
        return Ok(());
    }
    let limits = SafetyLimits { stands_raiders: true, ..options.limits.clone() };
    let Ok(snap) = read_safety_snapshot(client, &limits).await else { return Ok(()) };
    if let Some(why) = why_leap_first(&snap, cast, forms_s, &limits).filter(|_| !options.casts_anyway)
        && client.call("cast_abort", json!({})).await.is_ok()
    {
        return Err(break_off(client, &format!("broke off {what}"), &[why]).await);
    }
    look_after(client, &snap, options).await;
    Ok(())
}

/// Why the ship is better off when it breaks off its cast and Leaps away: players could kill it until the cast takes it away,
/// and a Leap gets it away sooner. From raiders only a cast does. The game stops no cast whose charge is over.
fn why_leap_first(snap: &SafetySnapshot, cast: &CastStatus, forms_s: f64, limits: &SafetyLimits) -> Option<String> {
    let is_charged = matches!(cast.phase_name.as_deref(), Some("formation" | "transit"));
    let leap = snap.danger.as_ref().filter(|_| !is_charged)?;
    let is_attacked = snap.hit_by_another || snap.aggressors.iter().any(|who| !who.npc);
    let is_close = snap.all_players.iter().any(|player| player.distance_m <= FCU_LEAP_CLEAR_RANGE_M);
    // A charge that has not begun yet says 0 s.
    let gone_s = cast.phase_left_s.unwrap_or(0.0) + forms_s;
    let chance = chance_to_die_by(gone_s, &snap.all_players, &limits.arms, leap.hull_left);
    let leaps_first = leap.must_leave() || is_attacked && is_close;
    let is_better_off = chance > 0.0 && gone_s > leap.seconds_to_safety;
    (leaps_first && is_better_off).then(|| {
        format!(
            "staying {gone_s:.0} s more until it takes the ship away has a {:.0}% chance of dying; {}{}",
            100.0 * chance,
            if is_attacked { "a player attacks the ship, and " } else { "" },
            leap.reason(),
        )
    })
}

/// Commits the aligned cast that `args` order once (honoring `pending: true` without double-committing) and waits
/// for landing while beating `LeaseHeartbeat` on every poll, failing when something is in its way in the end or somebody
/// would come along, when it did not [get to its goal](short_of_goal), enforcing charge-start and landing timeouts, and
/// recording `decision/cast_completed` with distance in metres, light-seconds, and light-years. Returns how far short of
/// its goal it broke, if it did.
async fn commit_and_land_cast(
    client: &mut impl GhostClient,
    args: &Value,
    label: &str,
    plot: &LinedUp,
    options: &RunOptions,
) -> Result<Option<f64>> {
    let prior_arrival = plot.prior_arrival.as_ref();
    let planned_distance_m = args["distance"].as_f64().filter(|&d| d > 0.0).or(plot.distance_m);
    let target_id = args["target_id"].as_u64().filter(|&id| id > 0);
    let goal = args["x"].is_number().then(|| ["x", "y", "z"].map(|axis| args[axis].as_f64().unwrap_or(f64::NAN)));
    let commit_res = client.call("cast_commit", json!({})).await?;
    let (origin_pos, origin_sys) = if options.log.is_some() {
        match client.call("get_ship_state", json!({})).await {
            Ok(st) => (parse_vec3(&st["position"]), st["solar_system_id"].as_u64()),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };

    let commit_pending = commit_res["pending"] == true;
    let poll_wait = options.poll_interval.min(Duration::from_secs(2));
    let commit_started = Instant::now();
    let mut patience = Patience::new(options.max_flight_polls.clamp(1, 150), poll_wait);
    let mut saw_active_charge = false;
    let mut cleared_without_arrival_polls = 0u32;
    let mut wait = poll_wait;
    // Once the cast forms, nothing stops it any more.
    let mut only_waits = None;

    while patience.wait(client, &["cast_arrived"], std::mem::replace(&mut wait, poll_wait)).await {
        let st = client.call("get_cast_status", json!({})).await?;
        let Some(parsed) = parse_cast_status(&st) else {
            continue;
        };
        let arrival_is_fresh = parsed.arrival_present
            && (prior_arrival.is_none() || st.get("arrival") != prior_arrival);
        let has_arrival = arrival_is_fresh || (parsed.arrival_present && saw_active_charge);
        let prior_outcome = prior_arrival
            .and_then(|a| a.get("outcome"))
            .and_then(Value::as_str);

        let progress = next_cast_action(&parsed, commit_pending, prior_outcome);
        if progress == CastProgress::Stopped || saw_active_charge && parsed.was_stopped() {
            bail!("cast charge stopped before landing for {label}");
        }
        let is_told = match progress {
            CastProgress::WaitTransit if parsed.under_way() => {
                saw_active_charge = true;
                cleared_without_arrival_polls = 0;
                if parsed.phase_name.as_deref() == Some("charge") {
                    // The later it is, the better is known where the ship will come to rest, from where the cast leaves.
                    let left_s = parsed.phase_left_s.unwrap_or(0.0) - LAST_CHECK_S;
                    if left_s > 0.0 {
                        wait = due_in(left_s, poll_wait);
                    } else if let Some(why) = why_not_now(client, args, &st, plot.way, label, options).await
                        && client.call("cast_abort", json!({})).await.is_ok()
                    {
                        return Err(why);
                    }
                } else if only_waits.is_none() {
                    only_waits = OnlyWaits::new(options.signals.as_ref());
                }
                watch_cast(client, &format!("the cast to {label}"), &parsed, FORMS_S, options).await?;
                if parsed.phase_name.as_deref() == Some("charge")
                    && leads_home(client, goal, options)
                    && client.call("cast_abort", json!({})).await.is_ok()
                {
                    bail!(SEEN);
                }
                continue;
            }
            CastProgress::Landed { .. } => true,
            _ => false,
        };

        // On live Stillness, `plotted == false && charging == false` can appear ~1.5 s before
        // `arrival` and destination grid objects load; when we observed charging, wait for
        // `arrival` (with a 3-poll grace fallback so synthetic mocks never hang).
        let landed_by_clear = if !parsed.plotted && !parsed.charging && !parsed.committed {
            if has_arrival || !saw_active_charge {
                !commit_pending || has_arrival
            } else {
                cleared_without_arrival_polls += 1;
                cleared_without_arrival_polls >= 3
            }
        } else {
            false
        };
        if is_told || landed_by_clear {
            surroundings_listed(client, options).await;
            let short_m = short_of_goal(client, &parsed, planned_distance_m, label).await?;
            emit_cast_completed_decision(
                client,
                label,
                origin_pos,
                origin_sys,
                planned_distance_m,
                target_id,
                parsed.arrival_outcome.as_deref().unwrap_or("arrived"),
                options,
            )
            .await;
            return Ok(short_m);
        }
        if !saw_active_charge
            && !parsed.charging
            && parsed.plotted
            && commit_started.elapsed() >= CAST_CHARGE_START_TIMEOUT
        {
            let _ = client.call("cast_abort", json!({})).await;
            bail!(
                "cast did not start charging within {}s after commit for {label}",
                CAST_CHARGE_START_TIMEOUT.as_secs()
            );
        }
        if commit_started.elapsed() >= CAST_LAND_TIMEOUT {
            bail!(
                "cast did not complete landing within {}s for {label}",
                CAST_LAND_TIMEOUT.as_secs()
            );
        }
    }

    if !saw_active_charge {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("cast never entered charge/transit phase for {label}");
    }
    bail!("cast did not complete landing before timeout for {label}")
}

/// Waits after a landing until the game has listed what is around the ship, which it does in batches
/// up to 0.7 s apart.
pub(crate) async fn surroundings_listed(client: &mut impl GhostClient, options: &RunOptions) {
    let mut wait = up_to(FIRST_OBJECT, options.poll_interval);
    while let Ok(Some(event)) = client.wait_event(&["object_added"], wait).await
        && event["event"] == "object_added"
    {
        wait = up_to(Duration::from_millis(700), options.poll_interval);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn emit_cast_completed_decision(
    client: &mut impl GhostClient,
    label: &str,
    origin_pos: Option<[f64; 3]>,
    origin_sys: Option<u64>,
    planned_distance_m: Option<f64>,
    target_id: Option<u64>,
    outcome: &str,
    options: &RunOptions,
) {
    let Some(ref sink) = options.log else {
        return;
    };
    let (dest_pos, dest_sys) = match client.call("get_ship_state", json!({})).await {
        Ok(st) => (parse_vec3(&st["position"]), st["solar_system_id"].as_u64()),
        Err(_) => (None, None),
    };
    let measured_m = match (origin_pos, dest_pos) {
        (Some(a), Some(b)) if origin_sys.is_none() || origin_sys == dest_sys => {
            let d = norm(sub(b, a));
            (d > 1.0).then_some(d)
        }
        _ => None,
    };
    let distance_m = measured_m.or(planned_distance_m);
    sink.write(
        "decision",
        "cast_completed",
        json!({
            "source": "executor",
            "label": label,
            "outcome": outcome,
            "target_id": target_id,
            "origin_system_id": origin_sys,
            "dest_system_id": dest_sys,
            "distance_m": distance_m,
            "distance_ls": distance_m.map(|d| d / LIGHT_SECOND_M),
            "distance_ly": distance_m.map(|d| d / LIGHT_YEAR_M),
        }),
    );
}

/// Shared non-recursive escape cast helper (`cast_plot` -> align -> `cast_commit` -> land) used
/// by `guard::execute_escape_cast` and the `exec/harvest` rift-extract escape.
pub(crate) async fn execute_cast_escape_sequence(
    client: &mut impl GhostClient,
    args: Value,
    label: &str,
    options: &RunOptions,
) -> Result<()> {
    match align_cast_plot(client, &args, label, false, 0.0, options).await? {
        CastAlignOutcome::Aligned(plot) => commit_and_land_cast(client, &args, label, &plot, options).await.map(drop),
        CastAlignOutcome::Refused(why) => Err(why),
        CastAlignOutcome::Stopped(reason) => bail!("escape cast stopped: {reason}"),
        CastAlignOutcome::Preempted { context, .. } => bail!("{context}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{Corruption, LeapGame, READ_S, TRANSIT_S};
    use crate::overlay::AvoidZone;
    use crate::runner::{RunReport, run_mission, run_steps};
    use crate::runner::tests::seed_safe_space;
    use crate::step::parse_mission_str;
    use crate::telemetry::LogSink;
    use gmind_client::{GameError, MockClient};
    use std::sync::Arc;

    #[tokio::test(start_paused = true)]
    async fn a_cast_ends_with_its_surroundings_listed_and_the_next_flight_waits_for_the_ship() {
        let landing = [900_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], landing, 40.0);
        let cast = parse_mission_str(r#"[{"do": "cast", "point": [900000.0, 0.0, 0.0]}]"#).unwrap();
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
        let after_s = game.time_s - game.landed_s;
        assert!((0.96..2.0).contains(&after_s), "ended {after_s:.1} s after the landing");

        let fly = r#"[{"do": "travel", "point": [900000.0, 0.0, 1000.0], "gap": 100.0}]"#;
        let fly = parse_mission_str(fly).unwrap();
        run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
        assert_eq!((game.too_early, game.flown_from.len()), (0, 1));
        let left_m = norm(sub([900_000.0, 0.0, 1_000.0], game.position));
        assert!((left_m - 100.0).abs() < 60.0, "{left_m:.0} m left");
        let took_s = game.time_s - game.landed_s;
        assert!(took_s < 28.0, "at the point {took_s:.1} s after the landing");
    }

    /// A cast that is charging 7 s after the start and forming 18 s after it.
    async fn cast_beside(change: impl FnOnce(&mut LeapGame)) -> (LeapGame, Result<Value>) {
        cast_with_clearance(SafetyLimits::default().cast_clearance_m, change).await
    }

    async fn cast_with_clearance(
        clearance_m: f64,
        change: impl FnOnce(&mut LeapGame),
    ) -> (LeapGame, Result<Value>) {
        const WEAK: &str = r#"{"pilots": {"Weak": {"Ray": 1}}, "weapons": {"Ray": {"range_m": 9000, "damage_by_s": [9]}}}"#;
        let to = [500_000.0, 0.0, 5.0e10];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], to, 0.0);
        change(&mut game);
        let mut options = RunOptions::default();
        options.limits.arms = Arc::new(serde_json::from_str(WEAK).unwrap());
        options.limits.cast_clearance_m = clearance_m;
        let ended = Box::pin(execute_cast(&mut game, None, Some(to), None, false, 0.0, &options)).await;
        (game, ended)
    }

    const RAIDER: &str = "Shambler";

    fn put_beside(game: &mut LeapGame, name: &'static str, km: f64) {
        let ships = if name == RAIDER { &mut game.raiders } else { &mut game.players };
        ships.push((name, [500_000.0, km * 1_000.0, 0.0], [0.0; 3]));
    }

    #[tokio::test(start_paused = true)]
    async fn a_pilot_takes_an_inoculation_while_a_cast_forms() {
        let (game, ended) = cast_beside(|game| {
            game.later = vec![(20.0, |game| {
                game.corruption = Some(Corruption { risen: 0.97, inoculations: 2, ..Corruption::default() });
                game.raiders = vec![("Armilla", add(game.position, [0.0, 2_000.0, 0.0]), [0.0; 3])];
            })];
        })
        .await;
        ended.unwrap();
        let shell = game.corruption.as_ref().unwrap();
        assert!(shell.inoculated_s.len() == 1 && shell.points <= 10.0, "{:?}, {}", shell.inoculated_s, shell.points);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_is_broken_off_only_when_a_leap_gets_the_ship_away_from_players_sooner() {
        type Case = (&'static str, fn(&mut LeapGame), bool);
        let cases: [Case; 12] = [
            ("nobody is there", |_| (), false),
            ("a player only stands there", |game| put_beside(game, "Stranger", 8.0), false),
            ("a player hits the ship", |game| {
                put_beside(game, "Stranger", 8.0);
                game.hits = vec![(7.0, 26.0)];
            }, true),
            ("a player locks the ship", |game| {
                put_beside(game, "Stranger", 8.0);
                game.later = vec![(7.0, |game| game.attackers = vec!["Stranger"])];
            }, true),
            ("players come who could kill it before it got away", |game| {
                game.later = vec![(7.0, |game| (0..4).for_each(|_| put_beside(game, "Stranger", 2.0)))];
            }, true),
            ("a player hits it once the charge is over", |game| {
                put_beside(game, "Stranger", 8.0);
                game.hits = vec![(18.0, 26.0)];
            }, false),
            ("a player hits it who cannot kill it", |game| {
                put_beside(game, "Weak", 8.0);
                game.hits = vec![(7.0, 9.0)];
            }, false),
            ("a player hits it from where an escape would cast away as well", |game| {
                put_beside(game, "Stranger", 30.0);
                game.hits = vec![(7.0, 26.0)];
            }, false),
            ("a player hits it while it has too little charge for a Leap", |game| {
                put_beside(game, "Stranger", 8.0);
                game.later = vec![(6.0, |game| game.capacitor_mj = 5.0)];
                game.hits = vec![(7.0, 26.0)];
            }, false),
            ("raiders lock it", |game| {
                put_beside(game, RAIDER, 20.0);
                game.later = vec![(7.0, |game| game.attackers = vec![RAIDER])];
            }, false),
            ("raiders lock it beside a player", |game| {
                put_beside(game, "Stranger", 8.0);
                put_beside(game, RAIDER, 20.0);
                game.later = vec![(7.0, |game| game.attackers = vec![RAIDER])];
            }, false),
            ("raiders who could kill it lock it beside a player", |game| {
                put_beside(game, "Stranger", 8.0);
                (0..4).for_each(|_| put_beside(game, RAIDER, 20.0));
                game.later = vec![(7.0, |game| game.attackers = vec![RAIDER])];
            }, false),
        ];
        for (case, change, is_broken_off) in cases {
            let (game, ended) = cast_beside(change).await;
            assert!(game.unread_s < 2.5, "{case}: {:.1} s without a look", game.unread_s);
            if !is_broken_off {
                assert!(ended.is_ok() && !game.calls.contains_key("cast_abort"), "{case}: {ended:?}");
                continue;
            }
            let error = ended.unwrap_err();
            assert!(error.is::<Interrupted>() && game.aborts == 1, "{case}: {error:#}");
            assert!((7.0..9.5).contains(&game.time_s), "{case}: after {:.1} s", game.time_s);
            assert!(error.to_string().contains("staying 28 s more"), "{case}: {error:#}");
        }
    }

    /// A ship in danger stands still for no question that can wait or that has its answer already.
    #[tokio::test(start_paused = true)]
    async fn an_escape_cast_begins_to_charge_as_soon_as_the_ship_is_lined_up() {
        const ROCK: Option<(Vec3, f64)> = Some(([500_000.0, 0.0, 9_000.0], 3_000.0));
        let args = json!({"target_id": 0, "x": 500_000.0, "y": 0.0, "z": 3.0e11, "distance": 3.0e11});
        let dir = tempfile::tempdir().unwrap();
        let log = LogSink::spawn(dir.path().join("watch.ndjson"), "gmind-test").unwrap();
        let options = RunOptions { is_fleeing: true, log: Some(log), ..RunOptions::default() };
        let cast = async |prepare: fn(&mut LeapGame)| {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
            prepare(&mut game);
            let ended = Box::pin(execute_cast_escape_sequence(&mut game, args.clone(), "far away", &options)).await;
            (game, ended)
        };
        let (game, ended) = cast(|_| ()).await;
        ended.unwrap();
        // After the plot and the turn of 3 s it looks at the plot once and gives the order.
        let soon_s = game.order_s + 2.0 * READ_S;
        assert!(game.set_out_s < 4.0 && game.commit_delays_s[0] < soon_s, "{:?} s", game.commit_delays_s);
        // The last look, while it charges.
        assert_eq!(game.calls["get_cast_quote"], 1);
        // It leaves at once from beside others too.
        let (game, ended) = cast(|game| put_beside(game, "Friend", 0.5)).await;
        ended.unwrap();
        assert_eq!((game.flown_from.len(), game.aborts, game.casts.len()), (0, 0, 1));
        assert!(game.set_out_s < 4.0, "after {:.1} s", game.set_out_s);
        // A rock is in the way from the start, or comes into it while the ship turns.
        for (prepare, soon_s) in [
            ((|game| game.snag = ROCK) as fn(&mut LeapGame), 1.0),
            (|game| game.later = vec![(1.5, |game| game.snag = ROCK)], 4.0),
        ] {
            let (game, ended) = cast(prepare).await;
            assert!(ended.unwrap_err().is::<NoWay>() && game.casts.is_empty());
            assert!(game.aborts == 1 && game.time_s < soon_s, "{:.2} s until it tries another way", game.time_s);
        }
    }

    /// The ship coasts to rest 577 m beside the line that it had at first, and is still 195 m from there when the cast is
    /// checked for the last time. A cast leaves from where it has come to rest.
    #[tokio::test(start_paused = true)]
    async fn a_cast_is_broken_off_when_the_ship_will_leave_from_behind_something() {
        const HERE: Vec3 = [500_000.0, 0.0, 0.0];
        let options = RunOptions { is_fleeing: true, ..RunOptions::default() };
        // How far the cast goes, how far ahead and how far beside the first line a rock with a radius of 150 m stands.
        for (goes_km, ahead_km, beside_m, looks, is_blocked) in [
            (2_500.0, 60.0, 707.0, 15, true),
            (2_500.0, 9.0, 577.0, 15, true),
            (2_500.0, 250.0, 577.0, 15, true),
            (2_500.0, 60.0, 780.0, 15, false),
            (40.0, 60.0, 577.0, 8, false),
        ] {
            let mut game = LeapGame::new(HERE, [600_000.0, 0.0, 0.0], 0.0);
            (game.mass_kg, game.velocity) = (2.5e6, [0.0, 110.0, 950.0]);
            game.cover = Some((add(HERE, [0.0, beside_m, ahead_km * 1_000.0]), 150.0));
            let distance = goes_km * 1_000.0;
            let args = json!({"target_id": 0, "x": HERE[0], "y": 0.0, "z": distance, "distance": distance});
            let ended = Box::pin(execute_cast_escape_sequence(&mut game, args, "far away", &options)).await;
            let what = format!("{ahead_km} km ahead of {goes_km}, {beside_m} m beside");
            assert_eq!(ended.as_ref().is_err_and(|err| err.is::<NoWay>()), is_blocked, "{what}: {ended:?}");
            assert_eq!((game.casts.len(), game.aborts), (1, usize::from(is_blocked)), "{what}");
            assert_eq!(game.calls["get_cast_quote"], 1 + looks, "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_starts_far_from_everybody_and_takes_no_empty_hull_along() {
        fn hull_beside(game: &mut LeapGame, km: f64) {
            put_beside(game, "Barge", km);
            game.adrift = vec!["Barge"];
        }
        type Case = (&'static str, fn(&mut LeapGame), (usize, usize));
        // How often the ship flies away from the other one, and how many casts it commits.
        let cases: [Case; 13] = [
            ("somebody right beside the ship", |game| put_beside(game, "Friend", 0.038), (1, 1)),
            ("somebody whom the cast would leave behind", |game| put_beside(game, "Friend", 0.346), (1, 1)),
            ("somebody farther off", |game| put_beside(game, "Friend", 2.4), (1, 1)),
            ("somebody far enough away", |game| put_beside(game, "Friend", 2.6), (0, 1)),
            ("somebody who comes while the ship turns", |game| {
                game.later = vec![(1.5, |game| put_beside(game, "Friend", 1.0))];
            }, (1, 1)),
            ("somebody who comes while the cast charges", |game| {
                game.later = vec![(7.0, |game| put_beside(game, "Friend", 1.0))];
            }, (1, 2)),
            ("a hull, weighed during the charge", |game| hull_beside(game, 0.038), (1, 2)),
            ("a hull, weighed before the commit", |game| {
                hull_beside(game, 0.038);
                game.weighs_after_s = 1.0;
            }, (1, 1)),
            ("a hull that the cast leaves behind", |game| hull_beside(game, 0.346), (0, 1)),
            ("a hull that is held in place", |game| game.laid.hulls = vec![("Barge", 20.0)], (0, 1)),
            ("a raider", |game| put_beside(game, RAIDER, 0.03), (0, 1)),
            ("a wreck", |game| {
                hull_beside(game, 0.6);
                game.wrecks = vec![("wreck-1", "Wreck", [500_000.0, 50.0, 0.0])];
            }, (0, 1)),
            ("nobody, but the ship is lighter by now", |game| {
                hull_beside(game, 0.346);
                game.later = vec![(5.0, |game| game.mass_kg *= 0.991)];
            }, (0, 1)),
        ];
        for (what, change, expected) in cases {
            let (game, ended) = cast_beside(change).await;
            ended.unwrap();
            assert_eq!((game.flown_from.len(), game.casts.len()), expected, "{what}");
            assert!(game.beside_m.iter().all(|m| *m >= 2_500.0), "{what}: {:?} m", game.beside_m);
            assert!(game.carried.is_empty(), "{what}");
        }

        // The Leap leads straight away, and without one the ship goes no farther than it has to.
        for (change, nearest_m) in [
            ((|game| put_beside(game, "Friend", 1.0)) as fn(&mut LeapGame), 11_000.0..15_000.0),
            (|game| {
                put_beside(game, "Friend", 1.0);
                game.strip();
                game.ship.internal_k = 40.0;
            }, 2_500.0..2_700.0),
        ] {
            let (game, ended) = cast_beside(change).await;
            ended.unwrap();
            assert!(nearest_m.contains(&game.beside_m[0]), "{:?} m, {:?}", game.beside_m, game.engaged);
        }
        // It stays where it is when the sun leaves no time for the flight.
        for (change, reads_k) in [((|_| ()) as fn(&mut LeapGame), 300.0), (LeapGame::strip, 200.0)] {
            let (game, ended) = cast_beside(|game| {
                put_beside(game, "Friend", 1.0);
                game.ship.internal_k = reads_k;
                change(game);
            })
            .await;
            let why = format!("{:#}", ended.unwrap_err());
            assert!(why.starts_with("Friend is too near for a cast: 1000 m away"), "{why}");
            assert!(why.ends_with(": the sun leaves no time to get away from there"), "{why}");
            assert_eq!((game.flown_from.len(), game.plots.len()), (0, 0), "{reads_k} K");
        }
        // The pilot may ask for more.
        let (game, ended) = cast_with_clearance(5_000.0, |game| put_beside(game, "Friend", 4.0)).await;
        ended.unwrap();
        assert_eq!((game.flown_from.len(), game.casts.len()), (1, 1));

        // Somebody who stays beside the ship keeps it from casting.
        let (game, ended) = cast_beside(|game| {
            fn follow(game: &mut LeapGame) {
                game.players = vec![("Friend", add(game.position, [0.0, 38.0, 0.0]), [0.0; 3])];
            }
            game.later = (0..800).map(|n| (0.5 * f64::from(n), follow as fn(&mut LeapGame))).collect();
        })
        .await;
        let why = format!("{:#}", ended.unwrap_err());
        assert!(why.starts_with("Friend is too near for a cast: "), "{why}");
        assert!(why.contains(" m away, and a cast keeps 2500 m from everybody it does not take along"), "{why}");
        assert_eq!((game.flown_from.len(), game.casts.len()), (FLIGHTS_ASIDE, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_starts_only_when_the_game_tells_who_is_near() {
        fn stays_silent(game: &mut LeapGame) {
            game.mock.push_error("list_ships", GameError::new(-32000, "game_error", "the client is busy"));
        }
        // The last looks before the commit and before the end of the charge.
        for (at_s, goes) in [(3.0, false), (15.0, true)] {
            let (game, ended) = cast_beside(|game| game.later = vec![(at_s, stays_silent)]).await;
            let told = (ended.is_ok(), game.casts.len(), game.aborts);
            assert_eq!(told, (goes, usize::from(goes), usize::from(!goes)), "{at_s} s: {ended:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_goes_only_with_exactly_those_whom_the_mission_names() {
        const FAR: Vec3 = [500_000.0, 0.0, 5.0e10];
        const FRIEND: &str = "Friend";
        async fn cast_with(who: &str, to: Vec3, change: &dyn Fn(&mut LeapGame)) -> (LeapGame, Result<RunReport>) {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], to, 0.0);
            (game.tribe, game.called) = (Some(vec![FRIEND]), vec![(FRIEND, "Barge")]);
            change(&mut game);
            let mission = json!([{"do": "cast", "point": to, "along": [who]}]).to_string();
            let ended = run_steps(&mut game, &parse_mission_str(&mission).unwrap(), &RunOptions::default()).await;
            (game, ended)
        }
        let comes = |game: &mut LeapGame| put_beside(game, FRIEND, 0.038);
        let landed_s = cast_with(FRIEND, FAR, &comes).await.0.landed_s;
        let listed_late = |game: &mut LeapGame| {
            comes(game);
            game.later = vec![
                (landed_s - 1.0, |game| game.untold = Some(FRIEND)),
                (landed_s + 2.0, |game| game.untold = None),
            ];
        };
        let breaks_near = |game: &mut LeapGame| {
            comes(game);
            game.breaks_short_m = [282_000.0].into();
        };
        for (what, who, to, change) in [
            ("the pilot", FRIEND, FAR, &comes as &dyn Fn(&mut LeapGame)),
            ("the ship", "barge", FAR, &comes),
            ("near the goal", FRIEND, FAR, &breaks_near),
            ("over 5 km", FRIEND, [500_000.0, 0.0, 5_000.0], &comes),
            ("listed late", FRIEND, FAR, &listed_late),
        ] {
            let (game, ended) = cast_with(who, to, change).await;
            ended.unwrap();
            assert_eq!((game.casts.len(), game.flown_from.len(), game.carried), (1, 0, vec![FRIEND]), "{what}");
        }

        // The commit waits until the game has weighed who comes along.
        let weighed_late = |game: &mut LeapGame| {
            comes(game);
            game.weighs_after_s = 5.0;
        };
        let (game, ended) = cast_with(FRIEND, FAR, &weighed_late).await;
        ended.unwrap();
        assert!((5.0..6.5).contains(&game.set_out_s) && game.carried == [FRIEND], "after {:.1} s", game.set_out_s);

        type Case = (fn(&mut LeapGame), usize, &'static str);
        // Who stands there, how many casts the ship commits, and why it fails. It never flies aside.
        let cases: [Case; 8] = [
            (|_| (), 0, "Friend is not within 500 m to come along"),
            (|game| put_beside(game, FRIEND, 0.6), 0, "Friend is not within 500 m to come along"),
            (|game| put_beside(game, FRIEND, 0.346), 0, "the game does not count Friend in, who is too far away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                put_beside(game, "Other", 0.2);
                put_beside(game, "Stranger", 0.09);
                game.tribe = Some(vec![FRIEND, "Other", "Stranger"]);
            }, 0, "Stranger is too near for a cast: 90 m away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                put_beside(game, "Stranger", 2.4);
            }, 0, "Stranger is too near for a cast: 2400 m away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                put_beside(game, "Hulk", 0.09);
                game.adrift = vec!["Hulk"];
            }, 0, "the cast would take along Hulk, 90 m away"),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                game.snag = Some(([500_000.0, 0.0, 3_000.0], 1_000.0));
            }, 0, CAST_WAY_BLOCKED),
            (|game| {
                put_beside(game, FRIEND, 0.038);
                // While the cast forms.
                game.later = vec![(20.0, |game| game.players[0].1[1] += 1_000.0)];
            }, 1, "Friend did not come along to "),
        ];
        for (change, commits, why) in cases {
            let (game, ended) = cast_with(FRIEND, FAR, &change).await;
            let error = format!("{:#}", ended.unwrap_err());
            assert!(error.contains(why), "{error}");
            assert_eq!((game.casts.len(), game.flown_from.len(), game.carried.len()), (commits, 0, 0), "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_breaks_where_a_leap_covers_the_rest_sooner_than_another_cast_has_landed() {
        const REACH_M: f64 = 1.7e16;
        // How far the ship can cast, how far short of their goals its casts break, and how many it takes.
        for (reach_m, breaks_short_m, casts) in [
            (REACH_M, vec![282_000.0], Some(1)),
            (REACH_M, vec![369_000.0], Some(1)),
            (REACH_M, vec![371_000.0], None),
            // The first and the second of two.
            (3.0e10, vec![282_000.0], Some(2)),
            (3.0e10, vec![0.0, 282_000.0], Some(2)),
        ] {
            let what = format!("{breaks_short_m:?} m short");
            let last_m = breaks_short_m.get(casts.unwrap_or(1) - 1).copied();
            let (game, ended) = cast_beside(|game| {
                (game.reach_m, game.breaks_short_m) = (reach_m, breaks_short_m.into());
            })
            .await;
            assert_eq!(game.casts.len(), casts.unwrap_or(1), "{what}");
            let left_m = norm(sub(game.position, [500_000.0, 0.0, 5.0e10]));
            match casts {
                Some(_) => {
                    let told_m = ended.unwrap()["short_m"].as_f64();
                    assert_eq!(told_m.map(f64::round), last_m, "{what}");
                    assert!(left_m < 600.0, "{what}: {left_m:.0} m left");
                }
                None => {
                    let why = ended.unwrap_err().to_string();
                    assert!(why.contains("cast landing failed for point: cast aperture broke mid-transit"), "{why}");
                    assert_eq!((game.flown_from.len(), Some(left_m.round())), (0, last_m), "{what}");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_whose_charge_ends_before_the_game_can_stop_it_goes_on() {
        let landed_s = cast_beside(|_| ()).await.0.landed_s;
        let (game, ended) = cast_beside(|game| {
            put_beside(game, "Stranger", 8.0);
            game.hits = vec![(landed_s - TRANSIT_S - FORMS_S - 0.05, 26.0)];
        })
        .await;
        assert_eq!((game.calls.get("cast_abort"), game.aborts), (Some(&1), 0));
        ended.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn a_charge_that_the_game_has_not_begun_yet_can_be_stopped_too() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        (0..4).for_each(|_| put_beside(&mut game, "Stranger", 2.0));
        let cast = json!({"charging": true, "phase": {"name": "landing", "left_s": 0.0}, "plot": null});
        let cast = parse_cast_status(&cast).unwrap();
        let ended = watch_cast(&mut game, "the cast", &cast, FORMS_S, &RunOptions::default()).await;
        assert!(ended.unwrap_err().to_string().contains("broke off the cast: staying 19 s more"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_our_own_locus_catches_has_arrived() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
        let cast = parse_mission_str(cast).unwrap();
        for ours in [true, false] {
            let mut game = LeapGame::new(here, home, 40.0);
            game.locus = Some((home, ours));
            let ended = run_mission(&mut game, &cast, &RunOptions::default()).await;
            let why = ended.as_ref().err().map(|err| format!("{err:#}")).unwrap_or_default();
            assert_eq!((ended.is_ok(), why.contains(CAUGHT_BY_OTHERS)), (ours, !ours), "{why}");
            let off_m = norm(sub(game.position, home));
            assert!((off_m - 5_342.0).abs() < 1.0, "{off_m:.0} m from the Locus");
        }
    }

    #[tokio::test]
    async fn the_nearest_ship_or_gate_is_what_caught_a_cast() {
        let ship = |id: &str| json!({"ball_id": id, "category_name": "Ship", "group_name": "Modular"});
        let gate = json!({"ball_id": "3", "category_name": "Celestial", "group_name": "Stargate"});
        let beacon = json!({"ball_id": "4", "category_name": "Celestial", "group_name": "Cloud"});
        let (ours, other) = (ship("1"), ship("2"));
        for (outcome, near, arrived) in [
            ("locus", vec![beacon.clone(), ours.clone(), other.clone()], true),
            ("locus", vec![other.clone(), ours.clone()], false),
            ("locus", vec![gate, other], true),
            ("locus", vec![beacon], false),
            ("broke", vec![ours.clone()], false),
            ("off_target", vec![], true),
        ] {
            let mut client = MockClient::new();
            client.push_reply("list_nearby", json!({"objects": near}));
            client.push_reply("list_nearby", json!({"objects": [ours]}));
            let status = json!({"arrival": {"outcome": outcome, "where": "destination"}});
            let failure = landing_failure(&mut client, &parse_cast_status(&status).unwrap()).await;
            assert_eq!(failure.is_none(), arrived, "{outcome}, {near:?}: {failure:?}");
            let trap = failure.is_some_and(|why| why.contains(CAUGHT_BY_OTHERS));
            assert_eq!(trap, outcome == "locus" && !arrived, "{outcome}, {near:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_to_a_point_nearer_than_12_km_is_flown() {
        for (away_m, casts) in [(5_342.0, 0), (11_900.0, 0), (12_100.0, 1)] {
            let here = [500_000.0, 0.0, 0.0];
            let point = add(here, [0.0, 0.0, away_m]);
            let mut game = LeapGame::new(here, point, 40.0);
            let step = json!([{"do": "cast", "point": point, "refuel": false}]).to_string();
            let cast = parse_mission_str(&step).unwrap();
            for _ in 0..2 {
                run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
                assert_eq!(game.casts.len(), casts, "{away_m} m");
                let left_m = norm(sub(point, game.position));
                assert!(left_m < 700.0, "{left_m:.0} m left of {away_m}");
            }
            assert_eq!(game.flown_from.len(), 1 - casts, "a second run of the step finds the ship there");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_loads_fuel_while_the_game_holds_the_ship_after_its_landing() {
        const TO: Vec3 = [500_000.0, 0.0, 5.0e10];
        // How much is in the bays before, and in the end. A cast takes 165 kg, a load brings 140.
        type Case = (&'static str, f64, bool, fn(&mut LeapGame), usize, f64);
        let cases: [Case; 7] = [
            ("enough for two casts and an escape", 530.0, true, |_| (), 1, 505.0),
            ("too little for them", 529.0, true, |_| (), 4 + 1, 974.0),
            ("not asked to", 529.0, false, |_| (), 0, 364.0),
            ("nothing in the hold", 900.0, true, |game| game.hold_kg = 0.0, 0, 735.0),
            ("the game takes no fuel", 900.0, true, |game| {
                let fuel = json!({"item_id": 5_003, "type_name": "D-Fuel", "quantity": 140.0});
                let refusal = GameError::new(-32000, "game_error", "The ship has no power");
                game.hold_kg = 0.0;
                game.mock.set_default("list_cargo", json!({"items": [fuel]}));
                game.mock.push_error("refuel", refusal);
            }, 1, 735.0),
            ("a ship that still coasts", 900.0, true, |game| game.velocity = [0.0, 400.0, 0.0], 1, 875.0),
            ("a landing beside what is in the way", 900.0, true, |game| {
                game.cover = Some((add(TO, [0.0, 0.0, -10_000.0]), 5_000.0));
            }, 1, 875.0),
        ];
        let mut landed_s = 0.0;
        for (case, fuel_kg, refuel, change, loads, left_kg) in cases {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], TO, 0.0);
            (game.fuel_kg, game.tank_kg, game.hold_kg, game.stack_kg) = (fuel_kg, 999.0, 2_000.0, 140.0);
            change(&mut game);
            let options = RunOptions::default();
            Box::pin(cast_near(&mut game, None, Some(TO), None, refuel, 0.0, &options)).await.unwrap();
            let loaded = game.calls.get("refuel").copied().unwrap_or(0);
            assert_eq!((loaded, game.fuel_kg), (loads, left_kg), "{case}");
            let since_s = game.time_s - game.landed_s;
            assert!(since_s < game.hold_s, "{case}: {since_s:.1} s after the landing");
            landed_s = game.landed_s;
        }

        // Danger to the ship ends the step then as well.
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], TO, 0.0);
        (game.tank_kg, game.hold_kg, game.hits) = (999.0, 2_000.0, vec![(landed_s + 1.0, 26.0)]);
        put_beside(&mut game, "Stranger", 8.0);
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let ended = Box::pin(cast_near(&mut game, None, Some(TO), None, true, 0.0, &options)).await;
        assert!(ended.unwrap_err().is::<Interrupted>());
        assert_eq!(game.casts.len(), 1);
    }

    const CAST_HOME: &str = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;

    #[tokio::test(start_paused = true)]
    async fn a_ship_leaps_out_of_the_way_of_a_blocked_cast_and_never_commits_to_break() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        // Something 5 km ahead hides the ship, or will once the ship has drifted 60 m further.
        // Near its edge a cast may still come through.
        // The first plot after a flight aside only turns the ship.
        for (drift_mps, edge_m, plots, by_s) in [(0.0, -2_000.0, 2, 28.0), (88.0, 60.0, 3, 31.0)] {
            for cover_breaks in [1.0, 0.88, 0.06] {
                let mut game = LeapGame::new(here, home, 40.0);
                game.ship.internal_k = 40.0;
                game.velocity = [0.0, drift_mps, 0.0];
                game.cover = Some((add(here, [-5_000.0, 6_000.0 + edge_m, 0.0]), 6_000.0));
                game.cover_breaks = cover_breaks;
                let report = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
                let what = format!("edge at {edge_m} m, {cover_breaks}");
                assert_eq!((game.casts, game.plots.len()), (vec![home], plots), "{what}");
                assert_eq!(report.steps[0].detail["legs"], 1);
                assert!(game.set_out_s < by_s, "{what}: set out at {:.1} s", game.set_out_s);
                let beside_m = norm(sub(game.position, home));
                assert!(beside_m < 1_100.0, "{what}: landed {beside_m:.0} m beside its goal");
                let [(_, [x, y, z])] = game.released[..] else {
                    panic!("{what}: leapt {:?}", game.released);
                };
                assert!((x - here[0]).abs() < 1_000.0 && y.hypot(z) > 20_000.0, "{what}: let go at {x}, {y}, {z}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_is_checked_once_more_when_the_ship_has_all_but_come_to_rest() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        // The ship drifts 323 m across its line, about half of that after it has committed the cast.
        let cases = [("in the way in the end", 280.0, 900.0, 2), ("passed by then", 230.0, 290.0, 1)];
        for (what, from_m, to_m, commits) in cases {
            for poll_s in [2.0, 1.5] {
                let mut game = LeapGame::new(here, home, 40.0);
                game.ship.internal_k = 40.0;
                game.velocity = [0.0, 88.0, 0.0];
                game.cover = Some((add(here, [-5_000.0, (from_m + to_m) / 2.0, 0.0]), (to_m - from_m) / 2.0));
                let options = RunOptions { poll_interval: Duration::from_secs_f64(poll_s), ..RunOptions::default() };
                run_mission(&mut game, &cast, &options).await.unwrap();
                assert_eq!((game.casts, game.engaged.len()), (vec![home; commits], commits - 1), "{what}, {poll_s} s");
                let beside_m = norm(sub(game.position, home));
                assert!(beside_m < 1_100.0, "{what}, {poll_s} s: landed {beside_m:.0} m beside its goal");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn what_only_a_plot_sees_in_the_way_of_a_cast_is_got_round_too() {
        let home = [82.0e9, 0.0, 0.0];
        let ship_at = |distance_m: f64| add(home, [distance_m, 0.0, 0.0]);
        let (far, near) = (ship_at(90.0e9), ship_at(500_000.0));
        let ahead_of = |ship: Vec3| add(ship, [-5_000.0, 0.0, 0.0]);
        // Where something with this radius stands, how far beside the goal the ship then lands, and after how many plots.
        let cases = [
            ("a rock beside the ship", far, ahead_of(far), 3_000.0, 0.0, 4),
            ("a rock beside the ship, on the way to a near goal", near, ahead_of(near), 3_000.0, 0.0, 12),
            ("a small one there", near, ahead_of(near), 100.0, 20_000.0, 4),
            ("one near the goal", far, ship_at(10_000.0), 5_000.0, 20_000.0, 4),
            ("a wide one near the goal", far, ship_at(100_000.0), 30_000.0, 50_000.0, 8),
        ];
        for (what, here, place, radius_m, beside_m, plots) in cases {
            let mut game = LeapGame::new(here, home, 40.0);
            game.ship.internal_k = 40.0;
            game.snag = Some((place, radius_m));
            let flown = run_mission(&mut game, &parse_mission_str(CAST_HOME).unwrap(), &RunOptions::default()).await;
            flown.unwrap_or_else(|err| panic!("{what}: {err:#}, plotted {:?}", game.plots));
            let [landed] = game.casts[..] else { panic!("{what}: cast to {:?}", game.casts) };
            let (lands_m, left_m) = (norm(sub(landed, home)), norm(sub(game.position, home)));
            assert!((lands_m - beside_m).abs() < 1.0, "{what}: landed {lands_m:.0} m beside the goal");
            assert!(left_m < 1_100.0, "{what}: {left_m:.0} m left");
            // The one Leap leads out of the way or from beside the goal to it. No plot is left behind.
            assert_eq!((game.plots.len(), game.aborts, game.engaged.len()), (plots, plots - 1, 1), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_lands_beside_a_point_to_which_the_line_is_blocked_and_flies_the_rest() {
        const HERE: Vec3 = [172.0e9, 0.0, 0.0];
        const NEAR: Vec3 = [82.0e9 + 500_000.0, 0.0, 0.0];
        let home = [82.0e9, 0.0, 0.0];
        let cast = parse_mission_str(CAST_HOME).unwrap();
        let zone = |z_m: f64| AvoidZone {
            name: "Den".into(),
            solar_system_id: None,
            position: add(home, [0.0, 0.0, z_m]),
            radius_m: 5_000.0,
        };
        // Where something with this radius stands on the line, how far before its end.
        let cases = [
            ("near the point", HERE, 10_000.0, 5_000.0, vec![], 20_000.0),
            ("a wide one", HERE, 100_000.0, 30_000.0, vec![], 50_000.0),
            ("a small one near the ship", NEAR, 495_000.0, 100.0, vec![], 20_000.0),
            ("an avoid zone there", HERE, 10_000.0, 5_000.0, vec![zone(20_000.0), zone(-20_000.0)], 20_000.0),
        ];
        for (what, here, before_m, radius_m, avoid_zones, beside_m) in cases {
            let mut game = LeapGame::new(here, home, 40.0);
            game.ship.internal_k = 40.0;
            game.cover = Some((add(home, [before_m, 0.0, 0.0]), radius_m));
            let options = RunOptions::out_of(avoid_zones);
            let report = run_mission(&mut game, &cast, &options).await.unwrap();
            let [landed] = game.casts[..] else { panic!("{what}: cast to {:?}", game.casts) };
            assert!((norm(sub(landed, home)) - beside_m).abs() < 1.0, "{what}: landed at {landed:?}");
            assert_eq!(landed[2].abs() > 1.0, options.overlay.avoid_zones.is_empty(), "{what}: landed at {landed:?}");
            let left_m = norm(sub(game.position, home));
            assert!(left_m < 700.0, "{what}: {left_m:.0} m left");
            assert_eq!((game.engaged.len(), &report.steps[0].detail["legs"]), (1, &json!(1)), "{what}");
        }

        // Nothing leads to a point in the middle of something, and no way there is tried.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.cover = Some((home, 80_000.0));
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{refused:#}").contains(CAST_UNREACHABLE), "{refused:#}");
        assert_eq!((game.plots.len(), game.casts.len(), game.position), (1, 0, HERE));
        // Without a Leap the rest would take minutes.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.strip();
        game.cover = Some((add(home, [10_000.0, 0.0, 0.0]), 5_000.0));
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert_eq!((game.plots.len(), game.casts.len(), game.position), (1, 0, HERE));
    }

    #[tokio::test(start_paused = true)]
    async fn a_blocked_cast_goes_by_open_space_when_the_ship_cannot_leap_out_of_the_way() {
        const HERE: Vec3 = [60.0e9, 0.0, 0.0];
        let home = [82.0e9, 0.0, 0.0];
        let ahead = |distance_m: f64| add(HERE, [distance_m, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        let all_round = AvoidZone {
            name: "Den".into(),
            solar_system_id: None,
            position: HERE,
            radius_m: 60_000.0,
        };
        type Change = fn(&mut LeapGame);
        let cases: [(&str, usize, Vec<AvoidZone>, Change); 4] = [
            ("no Leap", 0, vec![], LeapGame::strip),
            ("no place to go", 0, vec![all_round], |_| {}),
            ("a hot sun", 0, vec![], |game| {
                game.rock = Some((add(HERE, [0.0, 0.0, 3_000.0]), 60.0));
                (game.sun_k, game.sunny_k) = (560.0, 300.0);
            }),
            ("still in the way", 2, vec![], |game| game.cover = Some((add(HERE, [1e5, 0.0, 0.0]), 80_000.0))),
        ];
        for (why, leaps, avoid_zones, change) in cases {
            let mut game = LeapGame::new(HERE, home, 40.0);
            game.ship.internal_k = 40.0;
            game.cover = Some((ahead(5_000.0), 2_000.0));
            change(&mut game);
            let options = RunOptions::out_of(avoid_zones);
            let report = run_mission(&mut game, &cast, &options).await.unwrap();
            assert_eq!((game.engaged.len(), game.casts.len(), game.casts.last()), (leaps, 2, Some(&home)), "{why}");
            assert_eq!(report.steps[0].detail["legs"], 2, "{why}");
        }

        // Under fire the ship loses no time.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.ship.internal_k = 40.0;
        game.cover = Some((ahead(5_000.0), 2_000.0));
        game.hits = vec![(4.0, 300.0)];
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let left = run_mission(&mut game, &cast, &options).await.unwrap_err();
        assert!(format!("{left:#}").ends_with("displaced by escape Hit"), "{left:#}");
        assert_eq!((game.casts.len(), game.engaged.len()), (0, 1), "{:?}", game.calls);
        assert!(matches!(game.flown_from[..], [_, (away_s, _)] if away_s < 5.0), "{:?}", game.flown_from);

        // Too little fuel for two casts and an escape: the ship stays where it is.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.strip();
        game.cover = Some((ahead(5_000.0), 2_000.0));
        game.fuel_kg = 500.0;
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{refused:#}").contains("escape reserve"), "{refused:#}");
        assert_eq!((game.plots.len(), game.position), (0, HERE));
        // Going home needs no reserve.
        let options = RunOptions { exempt_from_bingo: true, ..RunOptions::default() };
        run_mission(&mut game, &cast, &options).await.unwrap();
        assert_eq!(game.position, home);

        const COLD: Vec3 = [172.0e9, 0.0, 0.0];
        let in_the_cold = |cover| {
            let mut game = LeapGame::new(COLD, home, 40.0);
            (game.ship.internal_k, game.cover) = (40.0, Some(cover));
            game
        };
        // A way aside takes minutes when the Leap is offline, also where the sun leaves time for it.
        let mut game = in_the_cold((add(COLD, [-5_000.0, 0.0, 0.0]), 2_000.0));
        let module = |(id, name)| json!({"module_id": id, "type_name": name, "online": id != 102});
        let modules = [(102, "Leap"), (103, "Leap Twin Booster"), (104, "Leap Twin Booster")].map(module);
        game.mock.set_default("list_modules", json!({"modules": modules}));
        game.mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
        assert_eq!((game.flown_from.len(), game.casts.len()), (0, 2));
        // A way that is still blocked from open space, wherever that is, is given up, and not tried again.
        let mut game = in_the_cold((home, 1.0e13));
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        let is_told = [CAST_UNREACHABLE, CAST_WAY_BLOCKED].iter().all(|why| format!("{refused:#}").contains(why));
        assert!(is_told, "{refused:#}");
        assert_eq!((game.engaged.len(), game.casts.len()), (2, 1));
    }

    #[tokio::test]
    async fn certified_cast_and_jump_succeed_and_unsafe_sunlit_cast_is_rejected() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_overview",
            json!({"objects": [{"ball_id": "7001", "item_id": 60000001, "group_name": "Stargate", "name": "Stargate (SYS-B)", "distance": 500_000.0}]}),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 0.99, "landing_spread": 2_000.0, "external_k": 80.0}),
        );
        client.set_default("list_cargo", json!({"items": [{"type_name": "Thermal Salve", "quantity": 8.0}]}));
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.push_reply("get_cast_status", json!({"plotted": true, "aligned": true}));
        client.set_default("get_cast_status", json!({"plotted": false, "charging": false, "phase": {"name": "landing", "left_s": 0.0}}));
        client.set_default("get_direction", json!({"distance": 1_200.0}));
        client.set_default("jump", json!({"ok": true}));

        let steps = parse_mission_str(
            r#"[
                {"do": "cast", "gate_to": "SYS-B"},
                {"do": "jump", "gate_to": "SYS-B"}
            ]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 2);
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
        assert!(client.history().iter().any(|c| c.command == "jump"));

        // Zero salves into a hot sunlit landing (650 K) must be rejected by ghost-world certifier.
        let mut hot_client = MockClient::new();
        seed_safe_space(&mut hot_client);
        hot_client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        hot_client.set_default(
            "list_overview",
            json!({"objects": [{"ball_id": "7001", "item_id": 60000001, "group_name": "Stargate", "name": "Stargate (HOT-SYS)", "distance": 500_000.0}]}),
        );
        hot_client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 0.99, "landing_spread": 5_000.0, "external_k": 650.0}),
        );
        hot_client.set_default("list_cargo", json!({"items": []}));
        let hot_steps = parse_mission_str(r#"[{"do": "cast", "gate_to": "HOT-SYS"}]"#).unwrap();
        let err = run_mission(
            &mut hot_client,
            &hot_steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("ghost-world safety certifier"),
            "expected ghost-world certifier refusal, got: {err:#}"
        );
        assert!(!hot_client.history().iter().any(|c| c.command == "cast_commit"));
    }

    #[tokio::test]
    async fn execute_cast_handles_live_nested_plot_aligned_and_a_pending_commit() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 1490.0, "fuel_capacity": 1498.4}),
        );
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_commit", json!({"pending": true}));
        // As the game answers after a cast whose charge was broken off. Its phase and the arrival of the one before stay
        // until the next cast charges, and so does the plot when the game answers the commit with `pending`.
        let left = json!({"name": "stopped", "left_s": 0.0, "within_system": true});
        for (phase, charging, plot) in [
            (left.clone(), false, json!({"aligned": false, "off_rad": 1.12})),
            (left.clone(), false, json!({"aligned": true, "off_rad": 5.7e-6})),
            (left.clone(), false, json!({"aligned": true, "off_rad": 5.7e-6})),
            (left, true, Value::Null),
            (json!({"name": "charge", "left_s": 10.0}), true, Value::Null),
        ] {
            let last = json!({"outcome": "arrived"});
            let status = json!({"arrival": last, "charging": charging, "phase": phase, "plot": plot});
            client.push_reply("get_cast_status", status);
        }
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": true}]"#,
        )
        .unwrap();
        let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let report = run_mission(&mut client, &steps, &options)
            .await
            .expect("cast must commit on nested plot.aligned and land cleanly");
        assert_eq!(report.steps[0].status, "ok");
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "cast_commit")
                .count(),
            1,
            "must commit exactly once even when commit returns pending: true"
        );

        // A charge that is broken off ends the cast, whatever the game then tells of a plot.
        for plot in [Value::Null, json!({"aligned": true})] {
            let told = |charging: bool, phase: &str, plot: &Value| {
                let phase = json!({"name": phase, "left_s": 0.0});
                json!({"arrival": {"outcome": "arrived"}, "charging": charging, "phase": phase, "plot": plot})
            };
            client.push_reply("get_cast_status", told(false, "landing", &json!({"aligned": true})));
            client.push_reply("get_cast_status", told(true, "charge", &Value::Null));
            client.set_default("get_cast_status", told(false, "stopped", &plot));
            let failed = run_steps(&mut client, &steps, &options).await.unwrap_err();
            assert!(format!("{failed:#}").contains("stopped before landing"), "{plot}: {failed:#}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_and_an_escape_go_after_a_cast_whose_charge_was_broken_off() {
        let (from, to) = ([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 5.0e10]);
        for escapes in [false, true] {
            let mut game = LeapGame::new(from, to, 40.0);
            (game.outcome, game.phase) = (Some("arrived"), Some("stopped"));
            let options = RunOptions::default();
            if escapes {
                let ws = WorldState { pos: from, ..Default::default() };
                Box::pin(crate::guard::cast_away(&mut game, &ws, &options)).await.unwrap();
            } else {
                Box::pin(execute_cast(&mut game, None, Some(to), None, false, 0.0, &options)).await.unwrap();
            }
            assert_eq!((game.casts.len(), game.phase), (1, Some("landing")), "escapes: {escapes}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_committed_cast_that_never_charges_is_given_up_whatever_phase_is_shown() {
        let to = [500_000.0, 0.0, 5.0e10];
        for phase in ["landing", "formation", "stopped"] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], to, 0.0);
            (game.phase, game.dud) = (Some(phase), true);
            let options = RunOptions::default();
            let cast = execute_cast(&mut game, None, Some(to), None, false, 0.0, &options);
            let err = Box::pin(cast).await.unwrap_err().to_string();
            assert!(err.contains("did not start charging within 30s"), "{phase}: {err}");
            assert!(game.time_s < 45.0 && game.aborts == 1, "{phase}: after {:.0} s", game.time_s);
        }
    }

    #[tokio::test]
    async fn a_cast_to_a_site_the_ship_has_reached_is_done() {
        let steps = parse_mission_str(r#"[{"do": "cast", "target_id": 600001, "refuel": false}]"#).unwrap();
        for (left_m, plots) in [(797.0, 0), (1_003.0, 1)] {
            let mut client = MockClient::new();
            seed_safe_space(&mut client);
            client.set_default("list_cargo", json!({"items": []}));
            let quote = json!({"castable": true, "arrival": 1.0, "distance": left_m, "external_k": 2.7});
            client.set_default("get_cast_quote", quote);
            let refusal = GameError::new(-32000, "refused", "no cast in this test");
            client.push_error("cast_plot", refusal);
            let ended = run_steps(&mut client, &steps, &RunOptions::default()).await;
            let plotted = client.history().iter().filter(|c| c.command == "cast_plot").count();
            assert_eq!((plotted, ended.is_ok()), (plots, plots == 0), "{left_m} m: {ended:?}");
        }
    }

    #[tokio::test]
    async fn execute_cast_aborts_and_fails_instead_of_hanging_when_unaligned_or_not_charging() {
        // Case 1: never aligns -> aborts plot and fails without calling cast_commit.
        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": false}]"#,
        )
        .unwrap();
        let turning = json!({"charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 0.9}});
        let casting = json!({"charging": true, "phase": {"name": "formation", "left_s": 4.0}, "plot": null});
        for (status, waited_for) in [
            (turning, "waited for the ship to turn (0.900 rad off)"),
            (casting, "waited for another cast to end (formation, 4.0 s left)"),
        ] {
            let mut client = MockClient::new();
            seed_safe_space(&mut client);
            client.set_default("list_cargo", json!({"items": []}));
            client.set_default(
                "get_cast_quote",
                json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
            );
            client.set_default("cast_plot", json!({"aligning": true}));
            client.set_default("cast_abort", json!({"ok": true}));
            client.set_default("get_cast_status", status);
            let err = run_mission(
                &mut client,
                &steps,
                &RunOptions {
                    poll_interval: Duration::ZERO,
                    max_flight_polls: 3,
                    ..RunOptions::default()
                },
            )
            .await
            .expect_err("unaligned cast must fail instead of hanging or committing");
            assert!(err.to_string().ends_with(waited_for), "{err:#}");
            assert!(client.history().iter().any(|c| c.command == "cast_abort"));
            assert!(!client.history().iter().any(|c| c.command == "cast_commit"));
        }

        // Case 2: aligns and commits, but never enters charging/transit -> aborts and fails.
        let mut client2 = MockClient::new();
        seed_safe_space(&mut client2);
        client2.set_default("list_cargo", json!({"items": []}));
        client2.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client2.set_default("cast_plot", json!({"aligning": true}));
        client2.set_default("cast_commit", json!({"pending": true}));
        client2.set_default("cast_abort", json!({"ok": true}));
        client2.set_default(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        let err2 = run_mission(
            &mut client2,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                max_flight_polls: 3,
                ..RunOptions::default()
            },
        )
        .await
        .expect_err("cast that never enters charge phase must abort and fail");
        assert!(
            err2.to_string().contains("never entered charge/transit"),
            "{err2:#}"
        );
        assert!(client2.history().iter().any(|c| c.command == "cast_abort"));
    }

    #[tokio::test]
    async fn execute_cast_aborts_uncommitted_plot_on_daemon_swap_or_stop_control_file() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_abort", json!({"ok": true}));
        client.set_default(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 0.9}}),
        );

        let dir = std::env::temp_dir().join(format!(
            "gmind-cast-swap-ctrl-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ctrl = dir.join("control.json");
        crate::daemon::write_swap_request(&ctrl, "upgrade binary").unwrap();

        let err = execute_cast(
            &mut client,
            None,
            Some([1_000_000_000.0, 0.0, 0.0]),
            None,
            false,
            0.0,
            &RunOptions {
                poll_interval: Duration::ZERO,
                control_file: Some(ctrl),
                ..RunOptions::default()
            },
        )
        .await
        .expect_err("swap control file must abort uncommitted cast cleanly");
        assert!(err.to_string().contains("daemon swap requested"), "{err:#}");
        assert!(client.history().iter().any(|c| c.command == "cast_plot"));
        assert!(client.history().iter().any(|c| c.command == "cast_abort"));
        assert!(!client.history().iter().any(|c| c.command == "cast_commit"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn execute_cast_waits_out_post_cast_cooldown_and_waits_for_arrival_after_charge() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default("list_cargo", json!({"items": []}));
        // First quote reports post-cast cooldown; second quote succeeds.
        client.push_reply(
            "get_cast_quote",
            json!({"castable": false, "arrival": 1.0, "cooldown_s": 12.0, "landing_spread": 20.0, "external_k": 2.7}),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "cooldown_s": 0.0, "landing_spread": 20.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_commit", json!({"pending": false}));
        // Align -> Charge -> early plotted=false/charging=false with arrival=null -> real arrival!
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": true, "phase": {"name": "charge", "left_s": 5.0}, "plot": {"aligned": true}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": false}]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .expect("cast must wait out cooldown and wait for arrival before returning");
        assert_eq!(report.steps[0].status, "ok");
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "get_cast_quote")
                .count(),
            3,
            "must re-quote after cooldown_s > 0 and before the commit"
        );
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "get_cast_status")
                .count(),
            4,
            "must not exit early on plotted=false/charging=false before arrival populates"
        );
    }
}
