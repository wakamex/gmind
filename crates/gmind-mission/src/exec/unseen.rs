//! Keeps the ship from leading strangers home. Whoever sees a ship cast can cast after it. So when a player who is no
//! friend was in view lately, a cast home goes by an empty place far away, and on from there only once whoever cast after
//! the ship would have come there too.

use crate::exec::ExecContext;
use crate::exec::cast::hop;
use crate::exec::dock::{FuelWanted, execute_refuel};
use crate::exec::nav::{NoWay, cast_out_cold_space};
use crate::exec::pace::due_in;
use crate::fuel::compute_fuel_headroom;
use crate::runner::{RunOptions, on_heap};
use anyhow::{Context, Result};
use ghost_world::cast::parse_cast_quote;
use ghost_world::shapes::Vec3;
use gmind_client::GhostClient;
use serde_json::json;
use std::time::Duration;
use tokio::time::Instant;

/// So long after a stranger was last in view a cast home goes by an empty place.
const REMEMBERS: Duration = Duration::from_secs(600);

/// Error of a cast home that was given up because of a stranger who came into view.
pub(crate) const SEEN: &str = "a stranger came into view before the cast home";

/// When a stranger was last in view, if that was lately.
pub(crate) fn seen_lately(client: &mut impl GhostClient) -> Option<Instant> {
    client.kept()?.stranger.filter(|seen| seen.elapsed() < REMEMBERS)
}

/// By when somebody who cast after the ship would be at the empty place to which it cast. `None` when it has cast to
/// none, or a stranger has been in view since it came there.
fn alone_until(client: &mut impl GhostClient) -> Option<Instant> {
    let kept = client.kept()?;
    let (landed, followed_by) = kept.empty_place?;
    kept.stranger.is_none_or(|seen| seen < landed).then_some(followed_by)
}

/// Whether a cast to this place goes home, where nobody should see it go. A ship in danger casts all the same.
pub(crate) fn goes_home(to: Option<Vec3>, options: &RunOptions) -> bool {
    // (no other system has the same place)
    options.overlay.fuel.is_at_home_point(0, to) && !options.goes_straight && !options.is_fleeing
}

/// Whether a cast to this place would lead a stranger home.
pub(crate) fn leads_home(client: &mut impl GhostClient, to: Option<Vec3>, options: &RunOptions) -> bool {
    goes_home(to, options) && seen_lately(client).is_some() && alone_until(client).is_none()
}

/// Casts to an empty place when a stranger was in view lately, looks round there for as long as somebody would need to
/// come after it, and goes on to another one when somebody does. Returns false when the ship had better cast `home` from
/// where it is, whoever comes into view: when it is there already, or, as the log then tells, when it has too little fuel
/// for a cast more, finds no such place, or takes others along, of whom it could lose one.
pub(crate) async fn lose_others(
    client: &mut impl GhostClient,
    home: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<bool> {
    const DOING: &str = "looking round before the cast home";
    let options = ctx.options;
    let fuel = &options.overlay.fuel;
    let goes_straight = |why: String| {
        options.log_decision("straight_home", json!({"why": why}));
        Ok(false)
    };
    while seen_lately(client).is_some() {
        let snap = ctx.look(client, DOING).await?;
        if fuel.is_at_home_point(snap.solar_system_id, snap.position) {
            return Ok(false);
        }
        let Some(followed_by) = alone_until(client) else {
            if !options.along.is_empty() {
                return goes_straight(format!("{} could be lost on the way", options.along.join(" or ")));
            }
            let cargo = client.call("list_cargo", json!({})).await.ok();
            let (cast_kg, reserve_kg) = (fuel.effective_per_cast_kg(), fuel.effective_escape_reserve_kg());
            let has = compute_fuel_headroom(snap.fuel.unwrap_or(0.0), cargo.as_ref(), cast_kg, 1, reserve_kg);
            let (ready_kg, needs_kg) = (has.ready_fuel_kg, cast_kg + has.bingo_floor_kg);
            if ready_kg < needs_kg {
                let why = format!("a cast more takes {needs_kg:.0} kg of fuel, and {ready_kg:.0} kg are aboard");
                return goes_straight(why);
            }
            let place = match on_heap(|| cast_out_cold_space(client, ctx)).await {
                Err(none) if none.is::<NoWay>() => return goes_straight(none.to_string()),
                place => place?,
            };
            options.log_decision("empty_stop", json!({"place": place}));
            let wanted = FuelWanted { floor_kg: Some(has.bingo_floor_kg), ..FuelWanted::default() };
            on_heap(|| execute_refuel(client, wanted, options, Some(ctx))).await?;
            continue;
        };
        // Until the end of its charge the cast home can be broken off.
        let here = snap.position.context("ship position unavailable")?;
        let quote = client.call("get_cast_quote", hop(here, home)).await.unwrap_or_default();
        let charge_s = parse_cast_quote(&quote).and_then(|quote| quote.charge_s).unwrap_or(0.0);
        let left_s = followed_by.saturating_duration_since(Instant::now()).as_secs_f64() - charge_s;
        if left_s <= 0.0 {
            break;
        }
        client.wait_event(&["object_added"], due_in(left_s, ctx.look_due())).await?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::cast::{FORMS_S, execute_cast};
    use crate::exec::leap_game::{LeapGame, TRANSIT_S};
    use crate::guard::cast_away;
    use crate::overlay::{PilotProfile, PilotThreatTier};
    use crate::safety::read_safety_snapshot;
    use crate::telemetry::LogSink;
    use ghost_world::safety_filter::WorldState;
    use ghost_world::shapes::{add, norm, sub};
    use serde_json::Value;
    use std::sync::Arc;

    const HERE: Vec3 = [500_000.0, 0.0, 0.0];
    const HOME: Vec3 = [500_000.0, 0.0, 5.0e10];

    fn put_beside(game: &mut LeapGame, name: &'static str, km: f64) {
        game.players.push((name, add(HERE, [0.0, 1_000.0 * km, 0.0]), [0.0; 3]));
    }

    /// A stranger in view of a ship with so much fuel, and how long after each of its landings somebody comes after it.
    fn be_seen(game: &mut LeapGame, fuel_kg: f64, followed_after_s: &[f64]) {
        put_beside(game, "Stranger", 40.0);
        (game.fuel_kg, game.followed_after_s) = (fuel_kg, followed_after_s.iter().copied().collect());
    }

    fn options_with_home(home: Vec3) -> RunOptions {
        let mut options = RunOptions::default();
        Arc::make_mut(&mut options.overlay).fuel.home_point = Some(home);
        options
    }

    /// Looks round, casts to this place, after so many seconds without anybody in view if that is given, and returns what
    /// the log tells, with the time of each record.
    async fn cast_to(
        to: Vec3,
        gone_for_s: Option<u64>,
        change: impl FnOnce(&mut LeapGame, &mut RunOptions),
    ) -> (LeapGame, Vec<(f64, Value)>) {
        let mut game = LeapGame::new(HERE, HOME, 0.0);
        let mut options = options_with_home(HOME);
        change(&mut game, &mut options);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        options.log = Some(sink.clone());
        read_safety_snapshot(&mut game, &options.limits).await.unwrap();
        if let Some(gone_for_s) = gone_for_s {
            game.players.clear();
            tokio::time::sleep(Duration::from_secs(gone_for_s)).await;
        }
        Box::pin(execute_cast(&mut game, None, Some(to), None, false, 0.0, &options)).await.unwrap();
        let left_m = norm(sub(game.position, to));
        assert!(left_m < 1_000.0, "{left_m:.0} m from its goal");
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        let records = records.filter(|record| record["kind"] == "decision");
        (game, records.map(|record| (record["ts_ms"].as_f64().unwrap() / 1_000.0, record)).collect())
    }

    fn times_s(log: &[(f64, Value)], name: &str) -> Vec<f64> {
        log.iter().filter(|(_, record)| record["name"] == name).map(|(at_s, _)| *at_s).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_home_goes_by_an_empty_place_when_a_stranger_was_in_view_lately() {
        type Change = fn(&mut LeapGame, &mut RunOptions);
        let nobody: Change = |_, _| ();
        let stranger: Change = |game, _| put_beside(game, "Stranger", 40.0);
        let too_near: Change = |game, _| put_beside(game, "Stranger", 1.0);
        let raider: Change = |game, _| game.raiders = vec![("Caird", add(HERE, [0.0, 90_000.0, 0.0]), [0.0; 3])];
        let friend: Change = |game, options| {
            put_beside(game, "Friend", 40.0);
            let (name, tier) = ("Friend".into(), PilotThreatTier::Friend);
            let (cast_ability, parked_radius_m, notes) = Default::default();
            options.limits.pilot_profiles = vec![PilotProfile { name, tier, cast_ability, parked_radius_m, notes }];
        };
        let with_a_friend: Change = |game, options| {
            put_beside(game, "Stranger", 40.0);
            put_beside(game, "Friend", 0.02);
            options.along = vec!["Friend".into()];
        };
        // A cast more, the one home and what an escape takes come to 540 kg, and a cast takes 165 kg.
        let too_little_fuel: Change = |game, _| be_seen(game, 530.0, &[]);
        let just_enough: Change = |game, _| be_seen(game, 550.0, &[]);
        let from_the_hold: Change = |game, _| {
            be_seen(game, 300.0, &[]);
            game.hold_kg = 300.0;
        };
        // They come while the ship looks round, while its cast home charges, and when nothing stops that any more.
        let followed: Change = |game, _| be_seen(game, 900.0, &[10.0]);
        let during_the_charge: Change = |game, _| be_seen(game, 900.0, &[36.0]);
        let too_late: Change = |game, _| be_seen(game, 900.0, &[52.0]);
        let followed_on_little_fuel: Change = |game, _| be_seen(game, 700.0, &[10.0]);
        for (what, change, gone_for_s, stops, is_straight) in [
            ("nobody", nobody, None, 0, false),
            ("a stranger", stranger, None, 1, false),
            ("a stranger too near for a cast", too_near, None, 1, false),
            ("a stranger 595 s ago", stranger, Some(595), 1, false),
            ("a stranger 605 s ago", stranger, Some(605), 0, false),
            ("a raider", raider, None, 0, false),
            ("a friend", friend, None, 0, false),
            ("a friend who comes along", with_a_friend, None, 0, true),
            ("too little fuel", too_little_fuel, None, 0, true),
            ("just enough fuel", just_enough, None, 1, false),
            ("more fuel in the hold", from_the_hold, None, 1, false),
            ("a follower", followed, None, 2, false),
            ("a follower during the charge", during_the_charge, None, 2, false),
            ("a follower too late to stop it", too_late, None, 1, false),
            ("a follower, and too little fuel", followed_on_little_fuel, None, 1, true),
        ] {
            let (_, log) = cast_to(HOME, gone_for_s, change).await;
            let landed_s = times_s(&log, "cast_completed");
            let found = (times_s(&log, "empty_stop").len(), !times_s(&log, "straight_home").is_empty());
            assert_eq!(found, (stops, is_straight), "{what}: {landed_s:?}");
            assert_eq!(landed_s.len(), stops + 1, "{what}");
            if what == "a stranger" {
                // The cast there took 40 s from its plot on, and so long after it the one home can still be broken off.
                let charged_s = landed_s[1] - FORMS_S - TRANSIT_S - landed_s[0];
                assert!((38.0..50.0).contains(&charged_s), "charged {charged_s:.1} s after the landing");
            }
        }
        // What does not go home, or is home already, loses nobody. With no empty place in reach it goes straight.
        let (away, near, no_space) = (add(HOME, [0.0, 0.0, 1.0e9]), add(HERE, [0.0, 0.0, 30_000.0]), 5.0e9);
        for (to, home, reach_m, is_straight) in [
            (away, HOME, 1.7e16, false),
            (near, near, 1.7e16, false),
            ([HERE[0], 0.0, no_space], [HERE[0], 0.0, no_space], 1.0e10, true),
        ] {
            let (_, log) = cast_to(to, None, |game, options| {
                put_beside(game, "Stranger", 40.0);
                game.reach_m = reach_m;
                Arc::make_mut(&mut options.overlay).fuel.home_point = Some(home);
            })
            .await;
            let found = ["cast_completed", "empty_stop", "straight_home"].map(|name| times_s(&log, name).len());
            assert_eq!(found, [1, 0, usize::from(is_straight)], "to {to:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_far_away_does_for_such_a_stop() {
        // From raiders in weak sunlight the ship casts only 2,500 km away.
        for (raiders, casts) in [(false, 2), (true, 3)] {
            let mut game = LeapGame::new(HERE, HOME, 0.0);
            put_beside(&mut game, "Stranger", 40.0);
            let options = options_with_home(HOME);
            read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            game.players.clear();
            let mut ws = WorldState { pos: HERE, sunlit_external_k: 100.0, ..Default::default() };
            ws.threats.npc_fire_only = raiders;
            cast_away(&mut game, &ws, &options).await.unwrap();
            Box::pin(execute_cast(&mut game, None, Some(HOME), None, false, 0.0, &options)).await.unwrap();
            let is_home = norm(sub(game.position, HOME)) < 1_000.0;
            assert_eq!((game.casts.len(), is_home), (casts, true), "{:?}", game.casts);
        }
    }

    /// Where open space is out of reach, an escape goes to shade that the ship knows.
    #[tokio::test(start_paused = true)]
    async fn an_escape_goes_home_only_when_it_knows_no_other_shade() {
        let (home, other) = ([5.0e9, 0.0, 0.0], [0.0, 4.0e9, 0.0]);
        for (shades, goes_to) in [(vec![home, other], other), (vec![home], home), (vec![other, home], other)] {
            let mut game = LeapGame::new(HERE, home, 0.0);
            game.reach_m = 1.0e10;
            put_beside(&mut game, "Stranger", 40.0);
            let options = options_with_home(home);
            read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            let ws = WorldState { pos: HERE, atlas_shades: shades, ..Default::default() };
            cast_away(&mut game, &ws, &options).await.unwrap();
            assert!(norm(sub(game.position, goes_to)) < 1_000.0, "{:?}", game.position);
        }
    }
}
