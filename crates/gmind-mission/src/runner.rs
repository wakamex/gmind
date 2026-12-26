//! Flies missions, and has the options that all steps are run with. The loop they fly in is in `session`, and what a step
//! does is in `exec`.

use crate::arbiter::{ActiveGoal, Outcome, StackWatch, mission_to_active_goal};
use crate::daemon::{EventSignals, LeaseHeartbeat};
use crate::dry_run::preview;
use crate::exec::beam::Faces;
use crate::exec::cast::execute_cast;
use crate::exec::combat::FightTrack;
use crate::exec::craft::is_no_active_job_error;
use crate::exec::dock::{FuelWanted, docked, execute_refuel, is_full_hold_error, see_emptied, undock};
use crate::exec::fit::{
    execute_install, execute_install_exterior, execute_rename_ship, execute_set_module_online,
};
use crate::exec::flight::{Destination, fly_into_drill_reach, fly_object_guarded};
use crate::exec::gun_power::GunPower;
use crate::exec::harvest::RocksSeen;
use crate::exec::home::execute_go_home;
use crate::exec::jump::execute_jump;
use crate::exec::laid_cast::execute_laid_cast;
use crate::exec::nav::{WaypointDetourHook, check_place, ensure_arrived, fly_into_shade, fly_point};
use crate::exec::pickup::{come_into_reach, lootable_within, matching_loot_targets, reel_in};
use crate::exec::route::{fly_route, place_of};
use crate::exec::shade::seek_shade;
use crate::exec::shell::use_item;
use crate::exec::wreck_clock::WreckClock;
use crate::exec::{ExecContext, Progress};
use crate::guard::NoShade;
use crate::lint::is_forbidden_raw_command;
#[cfg(test)]
use crate::mission::Mission;
#[cfg(test)]
use crate::overlay::AvoidZone;
use crate::overlay::{LocalOverlay, avoided};
use crate::plan::check_all_requirements;
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, count_cargo_qty, resolve_module, resolve_target,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, SafetyVerdict, evaluate_preflight, read_safety_snapshot,
};
use crate::session::fly;
use crate::stack::{HotReloadEvent, MergedStep, StackedMission, StackedMissionSummary, merge_mission_stack, vet};
use crate::step::{MissionStep, ModuleTarget, Step, refuse_repeating};
use crate::telemetry::LogSink;
use anyhow::{Result, bail};
use ghost_world::safety_filter::{WorldState, is_weak_raider};
use gmind_client::GhostClient;
use serde::Serialize;
use serde_json::{Value, json};
use std::fmt;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;
use std::time::Duration;

/// Default gap (m) when flying to a coordinate or shade point.
pub(crate) const POINT_GAP_M: f64 = 50.0;
/// Default gap (m) when flying to a target object.
pub(crate) const OBJECT_GAP_M: f64 = 200.0;

/// Options controlling mission execution.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// When true, resolves targets and runs preflight checks without claiming a lease or moving.
    pub dry_run: bool,
    /// When true, allows `{"do": "call", ...}` steps to run.
    pub allow_raw_call: bool,
    /// When true (default), the loop gets the ship away from whoever attacks it and from the heat, by the best plan of
    /// `ghost_world::safety_filter`. When false, it only stops the ship, and the mission is over.
    pub auto_escape: bool,
    /// When true (default), a mission goes on after an escape from heat, Strain or players who did nothing. After an
    /// attack one that flies is over in any case.
    pub auto_resume: bool,
    /// The pilot's own settings: places to keep away from, the fuel policy, the ways through the creches, and what is
    /// known of other pilots.
    pub overlay: Arc<LocalOverlay>,
    /// Safety thresholds checked before and during execution, as `overlay` has [tightened](LocalOverlay::tighten_limits)
    /// them.
    pub limits: SafetyLimits,
    /// Poll interval while waiting for guided flight or wait steps.
    pub poll_interval: Duration,
    /// Maximum poll iterations for one guided flight leg before timing out.
    pub max_flight_polls: usize,
    /// Optional `watch.ndjson` telemetry sink for recording `psf_snapshot` certifier decisions.
    pub log: Option<LogSink>,
    /// Takes a line for a person who watches, about what happens now.
    pub tell: Option<fn(&str)>,
    /// Optional local persistent spatial atlas (remembered verified shades, stars, kill/hazard zones).
    pub atlas: Option<ghost_world::Atlas>,
    /// Where to look for a file with the wreck fields that [others know
    /// of](crate::exec::wreck_fields::wreck_table_beside).
    pub wreck_table: Option<PathBuf>,
    /// When the wrecks of the system are exchanged, as far as the daemon has seen it.
    pub wreck_clock: Option<WreckClock>,
    /// Optional daemon control file checked between steps and inside poll loops so `--stop` halts
    /// active missions and crafts immediately.
    pub control_file: Option<PathBuf>,
    /// Optional Pipe 1 `EventSignals` feed for immediate combat-event preemption and wakeup.
    pub signals: Option<Arc<EventSignals>>,
    /// Messages with the peers on the roster of gmind comms, for a step that agrees on something with another ship.
    pub messenger: Option<Arc<dyn crate::spar::Messenger>>,
    /// What the task that keeps the writer lease tells of it: that it was claimed anew, or is lost.
    pub heartbeat: Arc<LeaseHeartbeat>,
    /// Optional external timed collision/octree detour hook (`--detour-hook CMD`).
    pub detour_hook: Option<WaypointDetourHook>,
    /// Optional `stack.toml` manifest path monitored while a mission step is running so removing
    /// `active_goal_id` from the manifest interrupts the running step immediately.
    pub stack_file: Option<PathBuf>,
    /// Mission ID in `stack_file` currently executing this delegated step. Leave unset for goals
    /// that are never listed there, such as the daemon's own `bingo-home` return.
    pub active_goal_id: Option<String>,
    /// Lets casts commit below the bingo-fuel floor because they are part of the trip home.
    pub exempt_from_bingo: bool,
    /// Lets casts go although they take somebody along, because the ship is in danger where it is.
    pub is_fleeing: bool,
    /// Keeps the ship from breaking its cast off for a Leap, because it casts for want of the charge for one.
    pub casts_anyway: bool,
    /// Lets a cast home go straight there although a stranger could follow it, because the ship cannot go by an [empty
    /// place](crate::exec::unseen) first.
    pub goes_straight: bool,
    /// The ships that the cast of this step has to take along, by their names or those of their pilots.
    pub along: Vec<String>,
    /// Where the beam last hit each rock. Runs with clones of the same options share it.
    pub faces: Arc<Faces>,
    /// Where the ship last saw each rock from, shared in the same way.
    pub rocks_seen: Arc<RocksSeen>,
    /// Where the ship was to find shade and stood in the sun, shared in the same way.
    pub no_shade: Arc<NoShade>,
    /// The wrecks that a round leaves out, because one before it has been to them.
    pub known_wrecks: Vec<String>,
    /// How far the targets of the `kite_drill` that comes after the step under way may be. A travel to a ship that the
    /// game lists is over once that ship is within this reach and no Leap drives ours.
    pub drill_reach_m: Option<f64>,
    /// How far the step under way has come, shared by its tries.
    pub progress: Arc<Progress>,
    /// Where fight-back has seen the ship it shoots at, shared in the same way.
    pub fight_track: Arc<FightTrack>,
    /// When the ship switched its gun on for a fight that may come, shared in the same way.
    pub gun_power: Arc<GunPower>,
    /// Which running game client this is, by the id in its registry entry. One that starts again gets another.
    pub instance_id: Option<String>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            allow_raw_call: false,
            auto_escape: true,
            auto_resume: true,
            overlay: Arc::default(),
            limits: SafetyLimits::default(),
            poll_interval: Duration::from_secs(2),
            max_flight_polls: 180,
            log: None,
            tell: None,
            atlas: None,
            wreck_table: None,
            wreck_clock: None,
            control_file: None,
            signals: None,
            messenger: None,
            heartbeat: Arc::default(),
            detour_hook: None,
            stack_file: None,
            active_goal_id: None,
            exempt_from_bingo: false,
            is_fleeing: false,
            casts_anyway: false,
            goes_straight: false,
            along: Vec::new(),
            faces: Arc::default(),
            rocks_seen: Arc::default(),
            no_shade: Arc::default(),
            known_wrecks: Vec::new(),
            drill_reach_m: None,
            progress: Arc::default(),
            fight_track: Arc::default(),
            gun_power: Arc::default(),
            instance_id: None,
        }
    }
}

impl RunOptions {
    /// The options of a run that goes by the pilot's settings.
    pub fn by(overlay: LocalOverlay) -> Self {
        let limits = overlay.tighten_limits(SafetyLimits::default());
        Self { limits, overlay: Arc::new(overlay), ..Self::default() }
    }

    #[cfg(test)]
    pub(crate) fn out_of(avoid_zones: Vec<AvoidZone>) -> Self {
        Self::by(LocalOverlay { avoid_zones, ..LocalOverlay::default() })
    }

    /// Writes a decision into the log, if there is one.
    pub(crate) fn log_decision(&self, what: &str, payload: Value) {
        if let Some(sink) = &self.log {
            sink.write("decision", what, payload);
        }
    }

    /// Says to a person who watches what happens now.
    pub(crate) fn say(&self, line: &str) {
        if let Some(tell) = self.tell {
            tell(line);
        }
    }

    /// Adds the shade that the atlas knows of in this system, and leaves out where the ship found none.
    pub(crate) fn add_known_shade(&self, solar_system_id: u64, ws: &mut WorldState) {
        if let Some(ref atlas) = self.atlas {
            atlas.populate_world_state(solar_system_id, ws);
        }
        self.no_shade.leave_out(solar_system_id, ws);
    }

    /// Refuses a destination inside one of the overlay's avoid zones. The way home stays open, and escapes do not ask.
    pub(crate) fn check_destination(&self, solar_system_id: u64, point: [f64; 3]) -> Result<()> {
        match avoided(&self.overlay.avoid_zones, solar_system_id, point) {
            Some(why) if !self.exempt_from_bingo => bail!(why),
            _ => Ok(()),
        }
    }
}

/// What a step of a flight has come to, or would do in a dry run.
#[derive(Debug, Clone, Serialize)]
pub struct StepOutcome {
    /// The mission that the step belongs to.
    pub mission: String,
    pub index: usize,
    pub step: String,
    pub status: String,
    pub detail: Value,
}

/// A mission that was given up, at which step and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FailedMission {
    pub mission: String,
    pub error: String,
}

impl fmt::Display for FailedMission {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}: {}", self.mission, self.error)
    }
}

/// What has come of a flight.
#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    /// Whether nothing was flown, and the steps only say what they would do.
    pub dry_run: bool,
    pub preflight: SafetySnapshot,
    pub missions: Vec<StackedMissionSummary>,
    /// The steps that are done, in the order in which they ended.
    pub steps: Vec<StepOutcome>,
    pub failed: Vec<FailedMission>,
    /// How often the ship had to get away from a danger.
    pub escapes: u64,
    /// How the stack file has changed the missions meanwhile.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hot_reloads: Vec<HotReloadEvent>,
}

/// Flies missions in the loop that the daemon runs too, until none is left. A `stack_file` changes them when it changes.
/// With `dry_run` in the options it only tells what their steps would do.
///
/// For a flight the caller claims the writer lease, and keeps it until the last mission is over.
pub async fn run_missions(
    client: &mut impl GhostClient,
    missions: &[StackedMission],
    stack_file: Option<&Path>,
    options: &RunOptions,
) -> Result<RunReport> {
    vet(missions, false, options)?;
    let (missions, steps, _) = merge_mission_stack(missions)?;
    let preflight = look_before(client, &steps, options).await?;
    let mut stack = stack_file.map_or_else(StackWatch::default, |path| StackWatch::new(path.to_owned()));
    stack.vet = Some(|joins, options| vet(slice::from_ref(joins), false, options));
    fly_or_preview(client, preflight, missions, &steps, stack, options).await
}

/// Flies the steps of one mission as [`run_missions`] does, and fails when it is given up.
#[cfg(test)]
pub(crate) async fn run_mission(
    client: &mut impl GhostClient,
    steps: &[MissionStep],
    options: &RunOptions,
) -> Result<RunReport> {
    let mission = Mission::declaring(steps.to_vec());
    let mission = StackedMission { id: "run".into(), priority: 1, source: None, mission };
    let report = run_missions(client, &[mission], None, options).await?;
    match report.failed.first() {
        Some(failed) => bail!("{}", failed.error),
        None => Ok(report),
    }
}

/// Refuses steps that would loosen the safety limits, raw calls that the options do not allow, and rounds that nothing but
/// the daemon ends.
pub(crate) fn check_steps(steps: &[MissionStep], options: &RunOptions) -> Result<()> {
    if !options.dry_run {
        refuse_repeating(steps)?;
    }
    for (idx, ms) in steps.iter().enumerate() {
        if ms.risk.has_any() {
            bail!(
                "step {idx} ({}) carries risk-override fields; gmind refuses to widen safety limits",
                ms.step.kind()
            );
        }
        if let Step::Call { command, .. } = &ms.step {
            if is_forbidden_raw_command(command) {
                bail!("step {idx} uses forbidden command `{command}`; unconditionally refused");
            }
            if !options.allow_raw_call {
                bail!("step {idx} uses raw `call`; pass --allow-raw-call to run untyped catalog calls");
            }
        }
    }
    Ok(())
}

/// Looks at the ship before it flies these `steps`, and refuses a flight that would begin in danger.
pub(crate) async fn look_before(
    client: &mut impl GhostClient,
    steps: &[MergedStep],
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let indoors = steps.first().is_some_and(|first| first.step.is_indoors());
    let limits = SafetyLimits { indoors, ..options.limits.clone() };
    let preflight = read_safety_snapshot(client, &limits).await?;
    match evaluate_preflight(&preflight, &limits) {
        SafetyVerdict::Safe => {
            preflight.warnings().iter().for_each(|line| options.say(&format!("Warning: {line}.")));
            Ok(preflight)
        }
        SafetyVerdict::Refuse(reasons) => bail!("flight refused by safety preflight: {}", reasons.join("; ")),
    }
}

/// Flies the `steps` of `missions`, or tells in a dry run what they would do.
pub(crate) async fn fly_or_preview(
    client: &mut impl GhostClient,
    preflight: SafetySnapshot,
    missions: Vec<StackedMissionSummary>,
    steps: &[MergedStep],
    stack: StackWatch,
    options: &RunOptions,
) -> Result<RunReport> {
    let mut flown = Outcome::default();
    if options.dry_run {
        check_all_requirements(client, &missions).await?;
        flown.steps = preview(client, steps, options).await?;
    } else {
        let goals = missions.iter().filter_map(|mission| goal_of(mission, steps)).collect();
        flown = fly(client, goals, stack, options).await?;
    }
    let Outcome { steps, failed, escapes, reloads: hot_reloads, .. } = flown;
    Ok(RunReport { dry_run: options.dry_run, preflight, missions, steps, failed, escapes, hot_reloads })
}

/// The goal of a mission, whose steps are among `steps`.
fn goal_of(mission: &StackedMissionSummary, steps: &[MergedStep]) -> Option<ActiveGoal> {
    let own = steps.iter().filter(|merged| merged.mission_id == mission.id);
    let own: Vec<_> = own.map(|merged| MissionStep::new(merged.step.clone())).collect();
    let goal = mission_to_active_goal(&mission.id, mission.priority, &mission.mission_sha256, &own)?;
    Some(ActiveGoal { requires: mission.requires.clone(), ..goal })
}

/// Runs `steps` once and in turn, without the loop of [`run_mission`]. For tests that script the answers of the game or
/// count what one attempt does.
#[cfg(test)]
pub(crate) async fn run_steps(
    client: &mut impl GhostClient,
    steps: &[MissionStep],
    options: &RunOptions,
) -> Result<RunReport> {
    let preflight = read_safety_snapshot(client, &options.limits).await?;
    let mut done = Vec::new();
    for (idx, MissionStep { step, .. }) in steps.iter().enumerate() {
        let mut options = RunOptions { progress: Arc::default(), ..options.clone() };
        options.limits.indoors = step.is_indoors();
        options.drill_reach_m = steps.get(idx + 1).and_then(|next| next.step.drill_reach_m());
        let detail = Box::pin(execute_step(client, step, preflight.hull_damage, &options)).await?;
        let (mission, step, status) = (String::new(), step.kind().into(), "ok".into());
        done.push(StepOutcome { mission, index: idx, step, status, detail });
    }
    let (missions, failed, hot_reloads) = (Vec::new(), Vec::new(), Vec::new());
    Ok(RunReport { dry_run: false, preflight, missions, steps: done, failed, escapes: 0, hot_reloads })
}

/// Makes the future of a step on the heap. Made in `execute_step` itself, those of all kinds of steps would take their
/// room on the stack while any step runs.
pub(crate) fn on_heap<F: Future>(step: impl FnOnce() -> F) -> std::pin::Pin<Box<F>> {
    Box::pin(step())
}

/// Does a step once, and returns what it has found.
pub(crate) async fn execute_step(
    client: &mut impl GhostClient,
    step: &Step,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let named: Vec<[f64; 3]> = match step {
        Step::Travel { point: Some(point), .. } | Step::Route { point, .. } => vec![*point],
        Step::WreckRound { lookouts: Some(lookouts), .. } => lookouts.iter().map(|lookout| lookout.point).collect(),
        _ => Vec::new(),
    };
    if !named.is_empty() && !options.overlay.avoid_zones.is_empty() {
        let ship = client.call("get_ship_state", json!({})).await?;
        let system = ship["solar_system_id"].as_u64().unwrap_or(0);
        named.iter().try_for_each(|point| options.check_destination(system, *point))?;
    }
    let detail = match step {
        // The loop sees to these itself, see `arbiter::lift`.
        Step::Wait { .. } | Step::Recharge { .. } | Step::Craft { .. } | Step::FinishOrders { .. } => {
            bail!("{} takes no flight", step.kind())
        }
        Step::Travel {
            target: Some(target),
            point: _,
            gap,
            shade,
        } => {
            let resolved = resolve_target(client, target).await?;
            if *shade == Some(true) {
                let clearance_m = gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M);
                let place = compute_anti_sun_shade_point(client, &resolved.ball_id, clearance_m).await?;
                let mut ctx = ExecContext::new(baseline_hull_damage, options);
                let flight = on_heap(|| fly_into_shade(client, place, clearance_m, POINT_GAP_M, &mut ctx));
                let mut flown = flight.await?;
                flown["target_ball_id"] = json!(resolved.ball_id);
                flown["target_type"] = json!(resolved.type_name);
                flown
            } else {
                let mut ctx = ExecContext::new(baseline_hull_damage, options);
                on_heap(|| check_place(client, Destination::Object(&resolved.ball_id), &mut ctx)).await?;
                let (ball_id, gap_m) = (&resolved.ball_id, gap.unwrap_or(OBJECT_GAP_M));
                let arrival = match options.drill_reach_m {
                    Some(reach_m) => {
                        on_heap(|| fly_into_drill_reach(client, ball_id, gap_m, reach_m, baseline_hull_damage, options)).await?
                    }
                    None => {
                        let arrival = on_heap(|| fly_object_guarded(client, ball_id, gap_m, baseline_hull_damage, options));
                        let arrival = arrival.await?;
                        ensure_arrived(client).await?;
                        arrival
                    }
                };
                json!({
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "external_k": arrival.external_k,
                })
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            ..
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| fly_point(client, *point, gap.unwrap_or(POINT_GAP_M), &mut ctx)).await?
        }
        Step::Route { point, gap } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| fly_route(client, *point, gap.unwrap_or(POINT_GAP_M), &mut ctx)).await?
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let limit = count.unwrap_or(1);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let targets: Vec<String> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|o| {
                    o["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                })
                .filter_map(|o| {
                    o["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                })
                .collect();
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            ctx.limits.flee_raiders = true;
            let mut left = None;
            let mut ahead = targets.iter();
            let (mut taken, mut units, mut aboard): (usize, f64, Option<f64>) = options.progress.get();
            loop {
                // A piece that was on its way at an interruption can come aboard all the same.
                let now = count_cargo_qty(client, object_type).await?;
                let came = now - aboard.replace(now).unwrap_or(now);
                if came > 0.0 {
                    (taken, units) = (taken + 1, units + came);
                }
                options.progress.set(&(taken, units, aboard));
                if taken >= limit || left.as_deref().is_some_and(is_full_hold_error) {
                    break;
                }
                let Some(ball_id) = ahead.next() else { break };
                let dist = client
                    .call("get_direction", json!({"ball_id": ball_id}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64())
                    .unwrap_or(0.0);
                if let Some(why) = on_heap(|| come_into_reach(client, ball_id, dist, &mut ctx)).await? {
                    left = Some(why);
                    continue;
                }
                left = on_heap(|| reel_in(client, ball_id, object_type, &mut ctx)).await?.left;
            }
            if targets.is_empty() && taken == 0 {
                bail!("no \"{object_type}\" found within {:.0} km", r / 1000.0);
            }
            if let Some(why) = left.as_ref().filter(|_| taken == 0) {
                bail!("took no \"{object_type}\": {why}");
            }
            json!({"type": object_type, "taken": taken, "units": units, "left": left})
        }
        Step::LootNearby {
            object_type,
            radius,
            room,
            keep,
        } => {
            let min_room_m3 = room.unwrap_or(0.0);
            let lootable = lootable_within(client, radius.unwrap_or(30_000.0)).await?;
            let targets = matching_loot_targets(&lootable, object_type.as_deref());
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            ctx.limits.flee_raiders = true;
            ctx.keep.add(keep);
            let (mut looted, mut left) = (0usize, None);
            for (ball_id, object) in targets {
                let dist = client
                    .call("get_direction", json!({"ball_id": ball_id}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64())
                    .unwrap_or(0.0);
                if let Some(why) = on_heap(|| come_into_reach(client, &ball_id, dist, &mut ctx)).await? {
                    left = Some(why);
                    continue;
                }
                if on_heap(|| crate::exec::dock::loot_with_room(client, &ball_id, min_room_m3, &mut ctx)).await?.is_ok() {
                    looted += 1;
                    // Where it lay tells what left it, such as a raider that a drill destroyed there.
                    let at = place_of(client, &ball_id).await.ok().flatten();
                    let (kind, group) = (&object["type_name"], &object["group_name"]);
                    options.log_decision("looted", json!({"ball_id": ball_id, "type": kind, "group": group, "at": at}));
                }
            }
            on_heap(|| see_emptied(client, None, &mut ctx)).await?;
            json!({"type": object_type, "looted": looted, "left": left})
        }
        Step::Travel {
            target: None,
            point: None,
            ..
        } => bail!("travel has neither target nor point"),
        Step::Shade { radius, clearance } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| seek_shade(client, *radius, *clearance, &mut ctx)).await?
        }
        Step::Use { item_type } => {
            let result = use_item(client, item_type).await?;
            if item_type.eq_ignore_ascii_case("Thermal Salve") {
                options.log_decision("salve", json!({"goal_id": options.active_goal_id, "type": item_type}));
            }
            json!({"type": item_type, "result": result})
        }
        Step::Refuel {
            amount,
            fuel_type,
            floor_kg,
            to_kg,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            let wanted = FuelWanted {
                amount: *amount,
                fuel_type: fuel_type.as_deref(),
                floor_kg: *floor_kg,
                to_kg: *to_kg,
            };
            on_heap(|| execute_refuel(client, wanted, options, Some(&mut ctx))).await?
        }
        Step::SetModuleOnline { module, online } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_set_module_online(client, module, *online, &mut ctx)).await?
        }
        Step::RenameShip { name } => execute_rename_ship(client, name).await?,
        Step::Dock { target, take, stay } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_dock(client, target, *take, *stay, &mut ctx)).await?
        }
        Step::Undock {} if !docked(client).await => json!({"docked": false}),
        Step::Undock {} => json!({"result": undock(client, options).await?}),
        Step::BoardShip { target } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_board_ship(client, target, &mut ctx)).await?
        }
        Step::SetAssemblyPower { target, on } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_set_assembly_power(client, target, *on, &mut ctx)).await?
        }
        Step::SetAssemblyModuleOnline {
            target,
            module,
            online,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_set_assembly_module_online(
                client, target, module, *online, &mut ctx,
            ))
            .await?
        }
        Step::Install { module_type } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_install(client, module_type, &mut ctx)).await?
        }
        Step::InstallExterior {
            module_type,
            facing,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_install_exterior(client, module_type, facing.as_deref(), &mut ctx)).await?
        }
        Step::Uninstall { module_type } => {
            let resolved = resolve_module(
                client,
                &crate::step::ModuleTarget::ByName(module_type.clone()),
            )
            .await?;
            let result = client
                .call("uninstall_module", json!({"module_id": resolved.module_id}))
                .await?;
            json!({"type": module_type, "result": result})
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            along,
        } => {
            let options = &RunOptions { along: along.clone(), ..options.clone() };
            on_heap(|| execute_cast(
                client,
                gate_to.as_deref(),
                *point,
                *target_id,
                *refuel == Some(true),
                baseline_hull_damage,
                options,
            ))
            .await?
        }
        Step::LaidCast { system, point, size_ls, along } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_laid_cast(client, system.as_deref(), *point, *size_ls, along, &mut ctx)).await?
        }
        Step::Jump { gate_to, target } => {
            on_heap(|| execute_jump(
                client,
                gate_to.as_deref(),
                target.as_ref(),
                baseline_hull_damage,
                options,
            ))
            .await?
        }
        Step::Harvest {
            kind,
            target,
            stock,
            yields,
            max_cuts,
            cut_s,
            max_rock_s,
            search_range_m,
            require_clear_exit,
            ..
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let params = crate::exec::harvest::HarvestParams {
                kind,
                target: target.as_ref(),
                stock: *stock,
                yields,
                max_cuts: *max_cuts,
                cut_s: *cut_s,
                max_rock_s: *max_rock_s,
                search_range_m: *search_range_m,
                require_clear_exit: require_clear_exit.as_deref(),
            };
            on_heap(|| crate::exec::harvest::execute_harvest(client, &params, &mut ctx)).await?
        }
        Step::StaticCast { target } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::nav::execute_static_cast(client, target, &mut ctx)).await?
        }
        Step::ScoutSystem {
            expect_system,
            refuel,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::nav::execute_scout_system(
                client,
                expect_system.as_deref(),
                *refuel == Some(true),
                &mut ctx,
            ))
            .await?
        }
        Step::Backtrack { distance, log_path } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::nav::execute_backtrack(
                client,
                *distance,
                log_path.as_deref(),
                &mut ctx,
            ))
            .await?
        }
        Step::GoHome {
            system_id,
            system_name,
            point,
            refuel,
            shade,
        } => {
            on_heap(|| execute_go_home(
                client,
                *system_id,
                system_name.as_deref(),
                *point,
                *refuel,
                *shade,
                baseline_hull_damage,
                options,
            ))
            .await?
        }
        Step::CrecheExit {} => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::creche::execute_creche_exit(client, &mut ctx)).await?
        }
        Step::Extract {
            want,
            seconds,
            return_to,
            cast_to,
            cast_target_id,
            cast_away,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::harvest::execute_extract(
                client,
                *want,
                *seconds,
                *return_to,
                *cast_to,
                *cast_target_id,
                *cast_away,
                &mut ctx,
            ))
            .await?
        }
        Step::WreckRound {
            lookouts,
            return_to,
            room,
            keep,
            standoff_m,
            refuel,
            fuel_floor_kg,
            min_fd_per_min,
            cast_over_m,
            nearby_m,
            scanner_id,
            // The daemon flies the round again.
            repeat: _,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            ctx.keep.add(keep);
            let params = crate::exec::wreck::WreckRoundParams {
                lookouts: lookouts.as_deref(),
                return_to: *return_to,
                room: *room,
                standoff_m: *standoff_m,
                refuel: *refuel,
                fuel_floor_kg: *fuel_floor_kg,
                min_fd_per_min: *min_fd_per_min,
                cast_over_m: *cast_over_m,
                nearby_m: *nearby_m,
                scanner_id: *scanner_id,
            };
            on_heap(|| crate::exec::wreck::execute_wreck_round(client, &params, &mut ctx)).await?
        }
        Step::KiteDrill {
            weapon,
            types,
            frail_only,
            target_ball_id,
            max_shots,
            max_kills,
            kills_wanted,
            loot_kills,
            room,
            slug_speed_mps,
            leap_backoff,
            offline_after,
            abort_other_m,
            break_on_lock,
            follow_lead,
            alternate_follow_lead,
            launch_s,
            alternate_launch_s,
            unarmed,
            max_ship_mps,
            cross_mps,
            moves,
            hop_trigger_m,
            min_range_m,
            max_range_m,
            move_up_m,
            watch_s,
            spar,
        } => {
            use crate::exec::combat;
            let max_range_m = max_range_m.unwrap_or(combat::DRILL_MAX_RANGE_M);
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let frail_only = *frail_only == Some(true);
            // A drill that counts the kills wanted of each kind shoots at those kinds when no others are named.
            let types = if types.is_empty() { kills_wanted.keys().cloned().collect() } else { types.clone() };
            let types = types.iter().filter(|kind| !frail_only || is_weak_raider(kind));
            let params = combat::KiteDrillParams {
                weapon: weapon.clone().unwrap_or_else(|| ModuleTarget::ByName("Railgun".into())),
                allowed_types: &types.cloned().collect::<Vec<_>>(),
                target_ball_id: target_ball_id.as_deref(),
                max_shots: max_shots.unwrap_or(5) as usize,
                max_kills: *max_kills,
                kills_wanted,
                loot_kills: *loot_kills == Some(true),
                room_m3: room.unwrap_or(0.0),
                min_range_m: hop_trigger_m.or(*min_range_m).filter(|_| *leap_backoff != Some(false)),
                max_range_m,
                move_up_m: move_up_m.unwrap_or(2.0 * max_range_m),
                watch: watch_s.and_then(|s| Duration::try_from_secs_f64(s).ok()).unwrap_or(match spar {
                    Some(_) => Duration::from_secs(60),
                    None => Duration::ZERO,
                }),
                slug_speed_mps: slug_speed_mps.unwrap_or(combat::DEFAULT_SLUG_SPEED_MPS),
                abort_other_m: *abort_other_m,
                break_on_lock: *break_on_lock == Some(true),
                follow_lead: *follow_lead == Some(true),
                alternate_follow_lead: *alternate_follow_lead == Some(true),
                launch_s: launch_s.unwrap_or(combat::LAUNCH_S),
                alternate_launch_s: *alternate_launch_s,
                unarmed: *unarmed == Some(true),
                max_ship_mps: max_ship_mps.unwrap_or(if moves.is_some() { f64::INFINITY } else { combat::CRUISE_MPS }),
                cross_mps: *cross_mps,
                moves: moves.as_deref().map(combat::helm::strategy).transpose()?,
                offline_after: *offline_after,
                spar: spar.as_ref().map(|spar| combat::SparParams {
                    with: &spar.with,
                    pilot: &spar.pilot,
                    max_hits: spar.max_hits.unwrap_or(3) as usize,
                    min_target_hull: spar.min_hull,
                    max_slug_damage: spar.max_slug_damage,
                }),
            };
            ctx.limits.flees_locks |= params.break_on_lock;
            on_heap(|| combat::execute_kite_drill(client, &params, &mut ctx)).await?
        }
        Step::Weave { spar, consent_s, watch_s, weave_deg, slug_speed_mps } => {
            use crate::exec::weave;
            let seconds = |s: Option<f64>, default: f64| Duration::try_from_secs_f64(s.unwrap_or(default)).unwrap_or_default();
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let params = weave::WeaveParams {
                with: &spar.with,
                pilot: &spar.pilot,
                min_hull: spar.min_hull,
                max_hits: spar.max_hits.unwrap_or(3) as usize,
                max_slug_damage: spar.max_slug_damage,
                consent: seconds(*consent_s, 60.0),
                watch: seconds(*watch_s, 600.0),
                weave_deg: weave_deg.unwrap_or(30.0),
                slug_speed_mps: slug_speed_mps.unwrap_or(crate::exec::combat::DEFAULT_SLUG_SPEED_MPS),
            };
            on_heap(|| weave::execute_weave(client, &params, &mut ctx)).await?
        }
        Step::LeapBursts { bursts_s, repeats, throttles, clear_m } => {
            use crate::exec::bursts;
            let bursts_s = bursts_s.clone().unwrap_or_else(|| vec![0.25, 0.5, 1.0]);
            let throttles = throttles.clone().unwrap_or_else(|| vec![1.0, 0.0]);
            if bursts_s.iter().any(|burst_s| !(burst_s.is_finite() && *burst_s > 0.0)) {
                bail!("leap_bursts needs bursts_s above 0 s");
            }
            if throttles.iter().any(|throttle| !(-0.25..=1.0).contains(throttle)) {
                bail!("leap_bursts needs throttles from -0.25 to 1");
            }
            let (repeats, clear_m) = (repeats.unwrap_or(3), clear_m.unwrap_or(30_000.0));
            let params = bursts::BurstParams { bursts_s, repeats, throttles, clear_m };
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| bursts::execute_leap_bursts(client, &params, &mut ctx)).await?
        }
        Step::Call {
            command, arguments, ..
        } => {
            if crate::lint::is_forbidden_raw_command(command) {
                bail!("raw command `{command}` is unconditionally refused by gmind");
            }
            match client.call(command, arguments.clone()).await {
                Ok(result) => json!({"command": command, "result": result}),
                Err(err)
                    if command == "collect_output"
                        && is_no_active_job_error(&err.to_string()) =>
                {
                    json!({
                        "command": command,
                        "skipped": true,
                        "reason": err.to_string(),
                    })
                }
                Err(err) => return Err(err),
            }
        }
    };

    Ok(detail)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::exec::gun_game::Npc;
    use crate::exec::leap_game::{LeapGame, THEIRS};
    use crate::resolve::{add, norm, sub};
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;

    #[tokio::test]
    async fn only_the_daemon_flies_a_round_that_repeats() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        let steps = r#"[{"do": "undock"}, {"do": "wreck_round", "lookouts": [{"point": [9e9, 0, 0]}], "repeat": true}]"#;
        let steps = parse_mission_str(steps).unwrap();
        let refused = run_mission(&mut client, &steps, &RunOptions::default()).await.unwrap_err();
        let refused = format!("{refused:#}");
        assert!(refused.contains("step 1 (wreck_round) repeats, which only the daemon does"), "{refused}");
        assert!(client.history().is_empty(), "{:?}", client.history());
        let plan = run_mission(&mut client, &steps, &RunOptions { dry_run: true, ..RunOptions::default() }).await;
        assert_eq!(plan.unwrap().steps[1].detail["repeat"], true);
    }

    pub(crate) fn seed_safe_space(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Starter",
                "type_name": "Reflex",
                "solar_system_id": 1,
                "position": [10_000.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 520.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    }

    #[tokio::test]
    async fn live_run_flies_into_shade_and_waits() {
        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        // Preflight reads sunlit (520 K); once the flight polls, external drops to 80 K (shaded).
        client.push_reply(
            "get_temperature",
            json!({"external": 520.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 140.0, "overheat_at": 500.0}),
        );

        let steps = parse_mission_str(
            r#"[
                {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 1}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: false,
                poll_interval: Duration::from_millis(500),
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[0].detail["shaded"], true);
        let fly = client
            .history()
            .iter()
            .find(|c| c.command == "fly_to")
            .expect("should call fly_to");
        // Asteroid centre at [11700, 0, 0], radius 200, clearance 300 -> x = 12200.
        assert_eq!(fly.arguments["x"], json!(12_200.0));
        assert_eq!(fly.arguments["go_around"], json!(true));
    }

    const ROCK: [f64; 3] = [500_000.0, 0.0, 0.0];

    /// A ship this far from a rock 1 km in radius, on the side of it that `way` points to. The sun is on the
    /// side of `[-1, 0, 0]`.
    fn beside_a_rock(way: [f64; 3], distance_m: f64) -> LeapGame {
        let here = std::array::from_fn(|i| ROCK[i] + distance_m * way[i]);
        let mut game = LeapGame::new(here, ROCK, 60.0);
        (game.rock, game.sunny_k) = (Some((ROCK, 1_000.0)), 200.0);
        game
    }

    #[tokio::test(start_paused = true)]
    async fn a_travel_to_a_ship_before_a_drill_ends_within_the_drills_reach_once_no_leap_drives_the_ship() {
        let travel = r#"{"do": "travel", "target": "4242", "gap": 10000.0}"#;
        let drill = r#"{"do": "kite_drill", "types": ["Caird"], "max_range_m": 20000.0}"#;
        let mut flown = Vec::new();
        for (from_m, then) in [(60_000.0, None), (60_000.0, Some(drill)), (21_000.0, None), (21_000.0, Some(drill))] {
            let mut game = LeapGame::new([ROCK[0] - from_m, 0.0, 0.0], ROCK, 0.0);
            // A Frail Mycena that the game has listed since before the travel.
            let feral = Npc { seen_s: Some(-10.0), ..Npc::new("4242", "Frail Mycena", ROCK) };
            (game.npcs, game.sunny_k) = (vec![feral], 200.0);
            let steps = then.map_or(format!("[{travel}]"), |then| format!("[{travel}, {then}]"));
            let _ = run_steps(&mut game, &parse_mission_str(&steps).unwrap(), &RunOptions::default()).await;
            flown.push((norm(sub(ROCK, game.position)), game.flown_from.len()));
        }
        // From 60 km the Leap ends near 10 km, and before a drill no flight on the engines follows it. From 21 km the ship
        // goes on its engines all the way: to 10 km alone, and to 500 m inside the reach before a drill.
        let [(alone_m, alone), (drilled_m, drilled), (near_m, _), (near_drilled_m, _)] = flown[..] else { panic!() };
        assert!((9_900.0..10_200.0).contains(&alone_m) && (9_900.0..10_200.0).contains(&drilled_m), "{flown:?}");
        assert_eq!(drilled + 1, alone, "{flown:?}");
        assert!((9_900.0..10_100.0).contains(&near_m) && (19_400.0..19_600.0).contains(&near_drilled_m), "{flown:?}");
        // A rock is no ship, and a travel to it goes all the way also before a drill.
        let mut game = beside_a_rock([0.6, 0.0, 0.8], 60_000.0);
        let fly = format!(r#"[{{"do": "travel", "target": {{"category": "Asteroid"}}, "gap": 300.0}}, {drill}]"#);
        let _ = run_steps(&mut game, &parse_mission_str(&fly).unwrap(), &RunOptions::default()).await;
        let left_m = norm(sub(ROCK, game.position)) - 1_000.0;
        assert!((left_m - 300.0).abs() < 60.0, "{left_m:.0} m left");
    }

    #[tokio::test(start_paused = true)]
    async fn most_of_the_way_to_a_far_object_goes_by_leap() {
        let mut game = beside_a_rock([0.6, 0.0, 0.8], 60_000.0);
        let fly = r#"[{"do": "travel", "target": {"category": "Asteroid"}, "gap": 300.0}]"#;
        let fly = parse_mission_str(fly).unwrap();
        run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
        let left_m = norm(sub(ROCK, game.position)) - 1_000.0;
        assert!((left_m - 300.0).abs() < 60.0, "{left_m:.0} m left");
        assert_eq!(game.engaged.len(), 1);
        assert!(game.time_s < 75.0, "there after {:.0} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn the_shaded_side_of_a_rock_is_reached_from_every_side() {
        let fly = r#"[{"do": "travel", "target": {"category": "Asteroid"}, "shade": true}]"#;
        let fly = parse_mission_str(fly).unwrap();
        for way in [[-1.0, 0.0, 0.0], [-0.8, 0.0, 0.6], [0.0, 0.0, 1.0], [0.8, 0.0, 0.6], [1.0, 0.0, 0.0]] {
            for (distance_m, leaps, longest_s) in [(200_000.0, 1, 110.0), (60_000.0, 1, 90.0), (8_000.0, 0, 150.0)] {
                let mut game = beside_a_rock(way, distance_m);
                let report = run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
                let case = format!("{distance_m} m to the side of {way:?}");
                let left_m = norm(sub([501_300.0, 0.0, 0.0], game.position));
                assert!(left_m < 110.0, "{case}: {left_m:.0} m left");
                assert_eq!(report.steps[0].detail["shaded"], true, "{case}");
                assert_eq!(game.engaged.len(), leaps, "{case}");
                assert!(game.time_s < longest_s, "{case}: there after {:.0} s", game.time_s);
            }
            // A rock so large that a Leap at the place itself would end in it, and one with a shadow that only
            // its real shape gives away.
            for (radius_m, hull) in [(4_000.0, None), (1_000.0, Some(([0.0, 1_000.0, 0.0], 700.0)))] {
                let mut game = beside_a_rock(way, 60_000.0);
                (game.rock, game.rock_hull) = (Some((ROCK, radius_m)), hull);
                let report = run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
                let detail = &report.steps[0].detail;
                assert_eq!((&detail["shaded"], game.engaged.len()), (&json!(true), 1), "{way:?}: {detail}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_that_finds_no_way_is_no_arrival() {
        let to_the_rock = r#""do": "travel", "target": {"category": "Asteroid"}"#;
        // The start of a Leap orders its flight again while the ship does not turn.
        for (distance_m, step, orders) in [
            (5_000.0, format!(r#"{to_the_rock}, "gap": 300.0"#), 1),
            (60_000.0, format!(r#"{to_the_rock}, "gap": 300.0"#), 2),
            (5_000.0, format!(r#"{to_the_rock}, "shade": true"#), 1),
            (5_000.0, r#""do": "travel", "point": [500000.0, 3000.0, 0.0]"#.into(), 1),
            (5_000.0, r#""do": "route", "point": [500000.0, 3000.0, 0.0]"#.into(), 1),
            (5_000.0, r#""do": "shade""#.into(), 1),
        ] {
            let mut game = beside_a_rock([0.0, 0.0, 1.0], distance_m);
            (game.blocked, game.sunny_k) = (usize::MAX, 300.0);
            let fly = parse_mission_str(&format!("[{{{step}}}]")).unwrap();
            let failed = run_steps(&mut game, &fly, &RunOptions::default()).await.unwrap_err();
            assert!(format!("{failed:#}").contains("blocked: something is in the way"), "{step}: {failed:#}");
            assert_eq!(game.flown_from.len(), orders, "{step}, {distance_m} m");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_travel_leads_to_a_raider_who_brings_corruption() {
        let to_the_rock = r#""do": "travel", "target": {"category": "Asteroid"}, "gap": 300.0"#;
        let to_a_point = r#""do": "travel", "point": [500000.0, 0.0, 2000.0]"#;
        for (kind, is_refused) in [("Armilla", true), ("Caird", false)] {
            for (step, distance_m) in
                [(to_the_rock, 60_000.0), (to_the_rock, 8_000.0), (to_a_point, 60_000.0), (to_a_point, 8_000.0)]
            {
                let mut game = beside_a_rock([0.0, 0.0, 1.0], distance_m);
                game.raiders = vec![(kind, add(ROCK, [0.0, 9_000.0, 0.0]), [0.0; 3])];
                let fly = parse_mission_str(&format!("[{{{step}}}]")).unwrap();
                let flown = run_mission(&mut game, &fly, &RunOptions::default()).await;
                let why = flown.as_ref().err().map(|err| format!("{err:#}")).unwrap_or_default();
                assert_eq!(why.contains("raiders are too close to it: if every"), is_refused, "{kind}, {step}: {why}");
                let found = (flown.is_err(), !game.flown_from.is_empty());
                assert_eq!(found, (is_refused, !is_refused), "{kind}, {step}, {distance_m} m: {why}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_travel_leads_to_an_object_in_an_avoid_zone() {
        let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position: ROCK, radius_m: 30_000.0 };
        let opts = RunOptions::out_of(vec![zone]);
        for more in [r#""gap": 300.0"#, r#""shade": true"#] {
            let mut game = beside_a_rock([0.6, 0.0, 0.8], 60_000.0);
            let fly = format!(r#"[{{"do": "travel", "target": {{"category": "Asteroid"}}, {more}}}]"#);
            let refused = run_mission(&mut game, &parse_mission_str(&fly).unwrap(), &opts).await.unwrap_err();
            assert!(format!("{refused:#}").contains("Ambush"), "{refused:#}");
            assert_eq!((game.flown_from.len(), game.engaged.len()), (0, 0));
        }
    }

    #[tokio::test]
    async fn a_route_flies_to_its_point() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 90.0, "internal": 120.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 210.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );

        let steps = parse_mission_str(
            r#"[
                {"do": "route", "point": [10500.0, 200.0, 0.0], "gap": 40}
            ]"#,
        )
        .unwrap();

        let report = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn take_nearby_goes_on_until_as_many_pieces_are_aboard_as_asked_for() {
        const FULL: &str = "message:NotEnoughCargoSpace: 21.00 cargo units would be required to complete this operation.";
        const GONE: &str = "it was gone, and the hold had gained nothing";
        let here = [2.0e12, 0.0, 0.0];
        for (ids, count, room, tries, taken, left) in [
            (vec![THEIRS, "one", "two", "three"], 2, f64::INFINITY, 3, 2, None),
            (vec!["one", "two", "three"], 3, 3.0, 2, 1, Some(FULL)),
            (vec![THEIRS], 1, f64::INFINITY, 1, 0, Some(GONE)),
        ] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            let beside = add(here, [0.0, 0.0, 800.0]);
            game.loose = ids.iter().map(|id| ((*id).to_owned(), 3.0, beside)).collect();
            game.ore_room = room;
            let step = json!([{"do": "take_nearby", "type": "Silicate Ore", "count": count}]).to_string();
            let done = run_steps(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default()).await;
            assert_eq!((game.taken.len(), game.aboard), (tries, 3.0 * f64::from(taken)), "{ids:?}");
            if taken == 0 {
                let err = format!("{:#}", done.unwrap_err());
                assert!(err.contains(&format!("took no \"Silicate Ore\": {GONE}")), "{err}");
            } else {
                let all = json!({"type": "Silicate Ore", "taken": taken, "units": game.aboard, "left": left});
                assert_eq!(done.unwrap().steps[0].detail, all);
            }
        }
    }

    #[tokio::test]
    async fn take_and_loot_nearby_resolve_objects_and_call_commands() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 85.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "loose-1", "type_name": "Salvage Crate", "distance": 900.0},
                    {"ball_id": "box-1", "group_name": "Spawn Container", "type_name": "C-Container", "distance": 1200.0}
                ]
            }),
        );
        // The crate is gone when it is aboard.
        client.push_reply("get_direction", json!({"distance": 900.0}));
        let gone = gmind_client::GameError::new(-32000, "game_error", "No object loose-1 near your ship");
        client.push_error("get_direction", gone);
        client.set_default("get_direction", json!({"distance": 900.0}));
        for _ in 0..2 {
            client.push_reply("list_cargo", json!({"items": []}));
        }
        client.set_default("list_cargo", json!({"items": [{"type_name": "Salvage Crate", "quantity": 1.0}]}));
        client.set_default("take", json!({"ok": true}));
        client.set_default("loot", json!({"ok": true}));

        let steps = parse_mission_str(
            r#"[
                {"do": "take_nearby", "type": "Salvage Crate", "count": 1},
                {"do": "loot_nearby", "type": "C-Container"}
            ]"#,
        )
        .unwrap();

        let report = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        let took = &report.steps[0].detail;
        assert_eq!((&took["taken"], &took["units"], &took["left"]), (&json!(1), &json!(1.0), &Value::Null));
        assert_eq!(report.steps[1].detail["looted"], json!(1));
        assert!(client.history().iter().any(|c| c.command == "take"));
        assert!(client.history().iter().any(|c| c.command == "loot"));
    }

    #[tokio::test]
    async fn harvest_finds_its_laser_by_type_and_completes() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 85.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 3, "type_name": "Cutting Laser", "group_name": "Mining Laser", "online": true},
                    {"module_id": 7, "type_name": "Emergency Printer", "group_name": "Printer", "online": true}
                ]
            }),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "rock-9", "category_name": "Asteroid", "type_name": "Bone", "distance": 800.0}]}),
        );
        client.set_default("get_direction", json!({"distance": 800.0}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default("list_cargo", json!({"items": [{"type_name": "Lampblack", "quantity": 2.0}]}));

        let steps = parse_mission_str(
            r#"[
                {"do": "harvest", "kind": "Bone", "stock": 1000, "yields": {"Lampblack": 800}, "max_cuts": 2, "cut_s": 1}
            ]"#,
        )
        .unwrap();
        let report = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps[0].detail["cuts"], json!(1));
        assert_eq!(report.steps[0].detail["gained_stock"], json!(1600.0));
        assert!(client.history().iter().any(|c| c.command == "start_mining"));
        assert!(client.history().iter().any(|c| c.command == "stop_mining"));
    }

    #[tokio::test]
    async fn shade_uses_exact_collision_hull_geometry_via_ghost_world_shadow() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Provide a real collision box via `get_collision_shapes` (1000 m ahead along +X, half-size 200 m).
        client.set_default(
            "get_collision_shapes",
            json!({
                "objects": [{
                    "ball_id": "ast-1",
                    "type_name": "Silicate Asteroid",
                    "spheres": [],
                    "boxes": [[[1000.0, 0.0, 0.0], [200.0, 0.0, 0.0], [0.0, 200.0, 0.0], [0.0, 0.0, 200.0]]],
                    "faces": []
                }]
            }),
        );
        let geom = compute_anti_sun_shade_point(&mut client, "ast-1", 60.0)
            .await
            .unwrap();
        assert!(geom.exact_hull, "expected exact mesh-hull shade point via ghost_world::shadow");
        // Sun is at [0,0,0], ship at [10000,0,0], box spans X=[10800..11200] -> umbra sits past X=11200.
        assert!(geom.shade_point[0] > 11_200.0, "got {:?}", geom.shade_point);
    }

    #[tokio::test]
    async fn install_exterior_prefers_spot_adjacent_to_online_module() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": "item-boost", "type_name": "Leap Booster", "quantity": 1}]}),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": "m-online", "type_name": "Leap", "online": true, "placement": {"section_id": 2, "level": 1, "x": 5, "y": 5}}
                ]
            }),
        );
        client.set_default(
            "list_exterior_spots",
            json!({
                "spots": [
                    {"section_id": 1, "facing": "aft", "level": 0, "quarter_turns": 0, "x": 0, "y": 0},
                    {"section_id": 2, "facing": "aft", "level": 1, "quarter_turns": 0, "x": 6, "y": 5}
                ]
            }),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));

        let steps =
            parse_mission_str(r#"[{"do": "install_exterior", "type": "Leap Booster", "facing": "aft"}]"#)
                .unwrap();
        let report = run_mission(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap();
        assert_eq!(report.steps[0].detail["spot"]["section_id"], json!(2));
        assert_eq!(report.steps[0].detail["spot"]["x"], json!(6));
    }

    #[tokio::test]
    async fn call_collect_output_with_no_active_job_is_clean_noop() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "NoJob",
                "The facility has no job: start_job first",
            ),
        );
        let steps = parse_mission_str(
            r#"[{"do": "call", "command": "collect_output", "arguments": {"module_id": 7}}]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                allow_raw_call: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps[0].detail["skipped"], json!(true));
    }

}
