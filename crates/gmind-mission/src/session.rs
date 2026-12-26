//! The daemon's loop: what a session keeps from tick to tick, and the phases that each tick goes through.
//!
//! [`Session::run`] has the phases in their order. After a look at the game the escape decides before everything else,
//! then come a request to park, the fuel, the hull, and the goals. A phase only adds orders to the [`Tick`]. When all of
//! them are in, [`Session::act`] carries out the one that wins each slot, so a print goes on beside a flight, and the
//! more urgent of two flights is the one that is flown.
//!
//! A tick lasts at most `tick_interval`, and an event ends it at once. The daemon holds the writer lease only while
//! something is under way, and keeps what cannot be seen in the game in `daemon_state.json` for the next session.
//!
//! An order that the game takes long to answer goes on beside the loop ([`UnderWay`]), which looks at the game all the
//! while and can get the ship away.
//!
//! `gmind run` flies in the same loop ([`fly`]), so that an escape, a second try and each step are the same in both. It has
//! none of the daemon's files and duties, and ends with its missions.

use crate::arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CommandProposal, EscapeMode, EscapeTick, FUEL_PRINTER, GoalFailure, GoalKind,
    GoalTick, IndustryJobState, IndustrySlot, Outcome, ResourceSlot, ShipCommand, StackWatch,
    active_step_parked_ok, arbitrate, assess_live_duel, book_craft, book_jobs_gone, book_round, current_step,
    execute_arbiter_command, fight_moves, flees_locks, flees_raiders, flies_drill, flies_on, goal_contains_craft,
    is_indoors, is_safe_but_hurt, leave_lookout, log_order, mark_one_shot_goal_completed, mission_to_active_goal,
    parse_industry_slots, partner, progress_of, retire, should_use_leap, spars_with, stands_raiders, want_ship,
};
use crate::daemon::{
    CHARACTER_SHEET_POLL_INTERVAL, CharacterSheetTracker, ContactTracker, DAEMON_CONTROLLER_ID, DAEMON_LEASE_TTL_S,
    DaemonConfig, DaemonReport, DaemonStatus, EventSignals, LeaseHeartbeat, clear_control_file, dispatch_hooks,
    extract_system_security, now_ms, park_requested, passive_cast, stop_requested, summarize_scan_signatures,
    swap_requested, write_daemon_status,
};
use crate::duel::{DuelAssessment, DuelPolicy, InFightLensTracker, WhenAttacked};
use crate::exec::Progress;
use crate::exec::cast::CAUGHT_BY_OTHERS;
use crate::exec::combat::helm::{self, Helm};
use crate::exec::combat::{FightMoves, FightTrack, NO_TARGET, SHOT_MIN_CAP_MJ, helm_of};
use crate::exec::fit::execute_rename_ship;
use crate::exec::gun_power::{Duty, gun_switch};
use crate::exec::harvest::summarize_harvest_site_snapshot;
use crate::exec::laid_cast::LEFT_BEHIND;
use crate::exec::leap::{LEAPING_MPS, LeapLeg, LegState};
use crate::exec::nav::{DetourQuery, DetourReply, flight_end};
use crate::exec::pace::SOON;
use crate::exec::repair::{has_repair_unit, idle_repair_unit, is_damaged, running_repair_unit, wants_repair};
use crate::exec::shell::{INOCULATION, wants_inoculation};
use crate::exec::wreck::visits_by_then;
use crate::exec::wreck_clock::chance_of_exchange;
use crate::exec::wreck_fields::wreck_table_beside;
use crate::friends::Partner;
use crate::fuel::{
    BINGO_FUEL, FUEL_HEADROOM_LOG_INTERVAL, FuelHeadroom, RECIPE_FIELD_FUEL_ID, RECIPE_OXIDISER_ID,
    compute_fuel_headroom,
};
use crate::guard::{
    close_armed_attacker_needs_leap_first, recent_escape_points, seed_recent_escape_points, should_cast_out_of_heat,
};
use crate::machines::{MachineWork, needs_only_a_machine};
use crate::mission::{Requirements, mission_sha256};
use crate::overlay::{load_overlay_from, overlay_written};
use crate::plan::{UNMET, check_requirements, what_is_lacking};
use crate::refine::{REFINING, Refusals, is_refining, refining};
use crate::resolve::SHADE_GAP_M;
use crate::runner::RunOptions;
use crate::safety::{
    CRAFT_PARKED_SPEED_MPS, CRAFT_VERIFIED_SHADE_K, Fight, LiveTickExtras, SafetyLimits, SafetySnapshot,
    StaggeredPollCache, build_live_world_state_from_tick, craft_player_hold, evaluate_backup_decision, hull_base,
    is_cast_plotted, is_system_loading, mark_raid, place_ships, read_live_tick_batch,
};
use crate::step::{MissionStep, RiskOverrides, Step};
use crate::under_way::{Order, UnderWay, danger_meanwhile, drive, is_for_machine, refuels, takes_long, usual_s};
use anyhow::Result;
use ghost_world::atlas::{Atlas, AtlasShade, WreckVisit};
use ghost_world::safety_filter::{
    BackupPrimitive, ChainState, RECENT_ESCAPE_MEMORY_S, RiskEnvelope, SafetyCalibration, WorldState, chain,
};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime};
use tokio::time::Instant;

/// Fuel in the bays (kg) below which the daemon refuels from the hold.
const FUEL_GUARD_LOW_KG: f64 = 150.0;
/// Fuel in the bays and the hold (kg), with what can be made of the hold, below which `decision/fuel_low` goes out.
const FUEL_CAST_RESERVE_KG: f64 = 500.0;
/// Failures in a row after which a goal is given up. It is given up sooner when another try cannot go better.
const MAX_GOAL_CONSECUTIVE_FAILURES: u32 = 5;
/// How often a flight without the daemon looks at the game at least.
const RUN_TICK: Duration = Duration::from_secs(1);
/// So long before a tick at which a gun may fire, the helm of a fight lets go of its Leap: a look and the time that the game
/// takes for the order.
const HOLDS_BEFORE_TICK: Duration = Duration::from_millis(300);
/// Why a mission has ended that neither failed nor was stopped.
const CALLED_OFF: &str = "called off";
/// How far the place of a flight may move until it is another flight. Where a body stands is read better the
/// slower the ship gets, and each new order starts the flight anew.
const SAME_FLIGHT_M: f64 = 5.0;
/// How often the loop looks for a repair unit that was left on. One that is told to stop still ends its run of up to 13 s.
const STOP_REPAIR_TICKS: u64 = 16;
/// How long after it was switched on the loop looks for the gun at every tick until it is online. The game takes one to
/// two seconds.
const GUN_SHOWS: Duration = Duration::from_secs(10);

/// Runs the daemon on `client` until it is asked to stop or to hand over, or loses the connection or the lease.
///
/// Orders that change the hold go out on connections beside `client`. Where the game takes no more of them they go out on
/// `client`, and the daemon sees nothing until they are answered, or, while a step has `client`, wait for the end of that.
pub async fn run_arbiter_daemon_session(
    client: &mut impl GhostClient,
    config: &DaemonConfig,
    options: &RunOptions,
    reconnects: u64,
    signals: Arc<EventSignals>,
    heartbeat: Arc<LeaseHeartbeat>,
) -> Result<DaemonReport> {
    let beats = Arc::clone(&heartbeat);
    let owner = async {
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(client, Some(config), stack, options, reconnects, signals, heartbeat).await;
        session.run().await
    };
    beats.beat_while(owner).await
}

/// Flies missions without the daemon until none is left, and tells what has come of them. `stack` changes them as its
/// file changes. The caller has claimed the writer lease, and keeps it until this is over.
pub(crate) async fn fly(
    client: &mut impl GhostClient,
    goals: Vec<ActiveGoal>,
    stack: StackWatch,
    options: &RunOptions,
) -> Result<Outcome> {
    anyhow::ensure!(client.holds_lease(), "the writer lease is not held");
    let (signals, heartbeat) = (options.signals.clone().unwrap_or_default(), Arc::clone(&options.heartbeat));
    let mut session = Session::begin(client, None, stack, options, 0, signals, heartbeat).await;
    session.state.goals = goals;
    let ended = Box::pin(session.run()).await;
    if session.state.goals.is_empty() && session.outcome.as_ref().is_some_and(|outcome| outcome.failed.is_empty()) {
        // The missions are done, but the ship may not be out of danger.
        ended.as_ref().map_err(|error| anyhow::anyhow!("{error:#}"))?;
    }
    let why = match ended {
        Ok(ended) => ended.stop_reason.unwrap_or_else(|| CALLED_OFF.into()),
        Err(error) => format!("{error:#}"),
    };
    session.give_up_all(&why);
    let mut outcome = session.outcome.unwrap_or_default();
    outcome.escapes = session.status.guard_escapes;
    Ok(outcome)
}

/// The loop on one set of connections, and all that it keeps from tick to tick.
struct Session<'a, G: GhostClient> {
    client: &'a mut G,
    /// The daemon's files, hooks and duties. Other flights have none.
    daemon: Option<&'a DaemonConfig>,
    tick_interval: Duration,
    /// What the goals, the escape and all steps are run with: what the caller gives, and what the overlay says now. The
    /// log is in here.
    options: RunOptions,
    /// What the caller allows, before the overlay tightens it.
    limits: SafetyLimits,
    signals: Arc<EventSignals>,
    heartbeat: Arc<LeaseHeartbeat>,
    started: Instant,
    ticks: u64,
    status: DaemonStatus,
    logged: Logged,

    duel_policy_path: Option<PathBuf>,
    duel_policy_written: Option<SystemTime>,

    state: ArbiterState,
    stack: StackWatch,
    failures: HashMap<String, GoalFailure>,
    /// What has come of the missions. The daemon tells its log only.
    outcome: Option<Outcome>,
    /// The goals that got nothing done beside the last step, because the game refused their order or a connection for it.
    refused_beside: HashSet<String>,
    /// The order that goes on beside the loop.
    under_way: Rc<RefCell<Option<UnderWay>>>,
    /// Whether a step has waited for the answer to it since the last orders went out.
    step_waits: bool,
    /// Why the ship is to find shade.
    seek_shade: Option<String>,

    atlas: Atlas,
    polls: StaggeredPollCache,
    contacts: ContactTracker,
    lens_tracker: InFightLensTracker,
    sheet_tracker: CharacterSheetTracker,
    sheet_seen: Option<Instant>,
    overview_tick: u64,
    /// Whether the client is still to be told not to draw the game world.
    stops_drawing: bool,

    ship: Aboard,
    /// A connection of its own for fight-back's looks at the ship it shoots at between the ticks, while it fights.
    fight_link: Option<G::Beside>,
    /// The attacker of the fight, the number from 0 to 1 by which it drew the strategy of the pilot's moves, and whether
    /// the helm could not fly that strategy, so that the fight goes on by the rules without moves.
    fight_draw: Option<(String, f64, bool)>,
    /// The helm by which the ship moves while it fights by a pilot's strategy, with the moves that it flies and a connection
    /// of its own for its orders, so that no order waits behind the questions of a tick during a Leap.
    fight_helm: Option<(FightMoves, Helm, G::Beside)>,
    /// The ship, by ball id, that the last step spars with, or has until the last look.
    spars_with: Option<String>,
    was_powered: bool,
    /// Where the last guided flight goes, and whether it goes around things.
    ordered_flight: Option<(Vec3, bool)>,
    /// Whether the ship was flown under the lease held now. The game ends such a flight with the lease.
    flown: bool,

    escape: EscapeMode,
    cast_plotted: bool,
    /// The body in whose shade the escape under way is to end.
    escape_occluder: Option<String>,
    /// The bodies that the last escapes ended at, and where others were met, for the next one to go elsewhere.
    recent_escape_occluders: Vec<(String, Instant)>,
    recent_contacts: Vec<(Vec3, Instant)>,
}

/// What the log has already, because it is told of changes only.
struct Logged {
    mode: &'static str,
    chain: Option<String>,
    duel_gate: Option<String>,
    heat_guard: bool,
    park: bool,
}

/// What holds for the ship that the pilot is aboard. Nothing of it holds for another one.
#[derive(Default)]
struct Aboard {
    system: Option<u64>,
    place: Option<Vec3>,
    hull_damage: Option<(f64, Instant)>,
    /// What [`hull_base`] keeps.
    base_hull: Option<(f64, f64)>,
    /// Whether a pilot has opened the throttle in the game's window, or a mission with a raw call. The ship then flies on,
    /// whatever window is in front.
    flown_by_hand: bool,
    /// Whether the ship has come to rest in shade, and nobody has flown it since.
    rested_in_shade: bool,
    fight: Fight,
    leap: Option<LeapUnderWay>,
    fitted: Fitted,
    machines: HashMap<String, IndustrySlot>,
    /// Why the last look at the machines was refused.
    machines_refused: Option<String>,
    /// The tick of the last look at the machines.
    machines_tick: u64,
    /// What the game has refused to [refine](crate::refine).
    refusals: Refusals,
    fuel: FuelWatch,
    /// When a gun was last switched for a fight that may come or for the ship's rest, and whether on, as of the last look
    /// for it.
    gun_switched: Option<(Instant, bool)>,
}

/// The modules that the daemon itself works with.
#[derive(Default)]
struct Fitted {
    leap_id: Option<Value>,
    miner_id: Option<Value>,
    weapon_id: Option<Value>,
    weapon_range_m: f64,
    weapon_aimed: bool,
}

/// What the daemon has done about the fuel.
#[derive(Default)]
struct FuelWatch {
    refuel_tick: u64,
    print_tick: u64,
    /// The machine and the recipe of the print under way.
    print: Option<(String, u64)>,
    logged: Option<Instant>,
    was_below_bingo: Option<bool>,
    /// Whether it was below the reserve, and too low for the way home or a cast.
    was_low: [bool; 2],
}

/// What a tick has seen, and the orders that come of it.
struct Tick {
    world: ArbiterWorld,
    /// The hull damage that is no new hit.
    base_hull: f64,
    /// Whether something has hit the ship or locked on to it since the last tick.
    is_attacked: bool,
    envelope: RiskEnvelope,
    headroom: Option<FuelHeadroom>,
    /// Whether the daemon wants the Emergency Printer for fuel.
    wants_fuel: bool,
    orders: Vec<CommandProposal>,
    /// The goals that have to wait until they may go on, each with the reason.
    held: Vec<String>,
    blocked_slots: HashSet<ResourceSlot>,
    /// Whether an order that takes long, or a step, has been seen through since the loop looked at the ship.
    is_out_of_date: bool,
}

/// Whether an order is the daemon's own, and not a goal's.
fn is_own(goal_id: &str) -> bool {
    goal_id.starts_with("P0:") || goal_id.starts_with("P1:")
}

/// An order of the daemon itself that comes after an escape and before every goal.
fn own_order(goal_id: &str, resource: ResourceSlot, command: ShipCommand, reason: String) -> CommandProposal {
    CommandProposal { priority: 1, goal_id: goal_id.into(), resource, command, reason }
}

impl<'a, G: GhostClient> Session<'a, G> {
    async fn begin(
        client: &'a mut G,
        daemon: Option<&'a DaemonConfig>,
        stack: StackWatch,
        options: &RunOptions,
        reconnects: u64,
        signals: Arc<EventSignals>,
        heartbeat: Arc<LeaseHeartbeat>,
    ) -> Self {
        let mut options = options.clone();
        options.signals.get_or_insert_with(|| Arc::clone(&signals));
        options.stack_file = stack.path.clone();
        let mut state = ArbiterState::default();
        let mut atlas = options.atlas.take();
        if let Some(daemon) = daemon {
            let file = daemon.status_file.with_file_name("daemon_state.json");
            state = ArbiterState { file: Some(file.clone()), ..ArbiterState::load(&file).unwrap_or_default() };
            seed_recent_escape_points(&state.recent_escape_points);
            options.control_file.get_or_insert_with(|| daemon.control_file.clone());
            atlas = daemon.atlas_path.as_deref().and_then(|path| Atlas::load(path).ok());
            options.wreck_table = daemon.atlas_path.as_deref().map(wreck_table_beside);
        }
        let tick_interval = daemon.map_or(options.poll_interval.min(RUN_TICK), |daemon| daemon.tick_interval);
        // Until it starts again, a picture that somebody turns on is theirs.
        let has_stopped_drawing = options.instance_id.is_some() && state.stopped_drawing == options.instance_id;
        let mut session = Self {
            client,
            daemon,
            tick_interval,
            // Those of the daemon's options are tight already, by an overlay that may change.
            limits: match daemon {
                Some(_) => SafetyLimits { self_character_id: options.limits.self_character_id, ..SafetyLimits::default() },
                None => options.limits.clone(),
            },
            options,
            signals,
            heartbeat,
            started: Instant::now(),
            ticks: 0,
            status: DaemonStatus::for_current_process("arbiter", reconnects, Some("started".into())),
            logged: Logged { mode: "Rest", chain: None, duel_gate: None, heat_guard: false, park: false },
            duel_policy_path: None,
            duel_policy_written: None,
            state,
            stack,
            failures: HashMap::new(),
            outcome: daemon.is_none().then(Outcome::default),
            refused_beside: HashSet::new(),
            under_way: Rc::default(),
            step_waits: false,
            seek_shade: None,
            atlas: atlas.unwrap_or_default(),
            polls: StaggeredPollCache::new(),
            contacts: ContactTracker::default(),
            lens_tracker: InFightLensTracker::default(),
            sheet_tracker: CharacterSheetTracker::default(),
            sheet_seen: None,
            overview_tick: 0,
            stops_drawing: daemon.is_some_and(|daemon| daemon.render_off) && !has_stopped_drawing,
            ship: Aboard::default(),
            fight_link: None,
            fight_draw: None,
            fight_helm: None,
            spars_with: None,
            was_powered: true,
            ordered_flight: None,
            flown: false,
            escape: EscapeMode::default(),
            cast_plotted: false,
            escape_occluder: None,
            recent_escape_occluders: Vec::new(),
            recent_contacts: Vec::new(),
        };
        if session.limits.self_character_id.is_none()
            && let Some(sheet) = session.read_character_sheet().await
        {
            let id = &sheet["character_id"];
            session.limits.self_character_id = id.as_u64().or_else(|| id.as_str()?.parse().ok());
            session.sheet_seen = Some(Instant::now());
        }
        session.apply_overlay();
        if let Some(path) = &session.duel_policy_path
            && let Ok(policy) = DuelPolicy::load(path)
        {
            session.duel_policy_written = std::fs::metadata(path).and_then(|file| file.modified()).ok();
            session.limits.duel_policy = Some(Arc::new(policy));
            session.apply_overlay();
        }
        if let Some(sink) = &session.options.log {
            let start = json!({
                "mode": "arbiter",
                "version": crate::BUILD_VERSION,
                "git_sha": crate::GIT_SHA,
                "pid": std::process::id(),
                "read_only": false,
                "character_id": session.options.limits.self_character_id,
            });
            sink.write("meta", "start", start);
        }
        if let Some(policy) = session.limits.duel_policy.clone() {
            session.log_left_out(&policy);
        }
        session.options.log_decision("mode", json!({"from": "Init", "to": session.logged.mode}));
        if daemon.is_some() {
            session.rename_ship().await;
        }
        session.write_status();
        session
    }

    /// Goes on tick after tick until it is asked to stop or to hand over, or its mission is over. A lost connection or
    /// lease is an error.
    async fn run(&mut self) -> Result<DaemonReport> {
        let (under_way, signals, tick) = (Rc::clone(&self.under_way), Arc::clone(&self.signals), self.tick_interval);
        // Boxed, because the futures of a debug build overflow a small stack.
        let ended = drive(Box::pin(self.go_on()), &under_way, &signals, tick).await;
        // Only the answer tells what a machine does now. After an error the next session looks after the ship first, and then
        // at the machine.
        let last = under_way.take().filter(|last| ended.is_ok() && is_for_machine(&last.order.win));
        if let Some(mut last) = last {
            let answer = last.answer().await;
            self.book(&last.order, &last.world, answer).await;
        }
        ended
    }

    async fn go_on(&mut self) -> Result<DaemonReport> {
        loop {
            let answered = self.under_way.borrow_mut().take_if(|out| out.is_answered());
            if let Some(mut out) = answered {
                let answer = out.answer().await;
                self.book(&out.order, &out.world, answer).await;
            }
            let tick_ends = Instant::now() + self.tick_interval;
            if let Some(report) = self.stop_if_asked().await {
                return Ok(report);
            }
            self.ticks += 1;
            self.reload_files();
            let Some(mut tick) = self.observe().await? else { continue };
            self.shield(&mut tick).await;
            self.free_ship_for_escape(&tick).await;
            if let Some(report) = self.hand_over_if_asked(&tick.world).await {
                return Ok(report);
            }
            let is_parking = self.park(&mut tick);
            self.watch_fuel(&mut tick);
            self.watch_debris(&mut tick);
            self.watch_shell(&mut tick);
            self.watch_hull(&mut tick);
            self.watch_gun(&mut tick).await;
            self.hold_if_stuck(&mut tick);
            if !is_parking {
                self.check_requirements(&tick.world).await;
                self.ask_goals(&mut tick);
            }
            self.hold_place(&mut tick).await;
            self.log_mode(&tick.world);
            let (speed_mps, stood_raiders) = (tick.world.snap.speed, tick.world.snap.stands_raiders);
            self.act(tick).await?;
            // Raiders whom the ship has put up with for its mission may be a reason to leave once that is over.
            if !is_parking && !stood_raiders && self.is_mission_over(speed_mps) {
                return Ok(self.end("done", None));
            }
            self.wait_until(self.next_look(tick_ends)).await;
        }
    }

    /// Whether a flight without the daemon has nothing more to do. A ship that has fled comes to rest first, since what
    /// it does ends with the lease.
    fn is_mission_over(&self, speed_mps: f64) -> bool {
        let Some(outcome) = &self.outcome else { return false };
        let is_at_rest = outcome.failed.is_empty() || speed_mps < CRAFT_PARKED_SPEED_MPS;
        let is_safe = !self.options.auto_escape || !self.escape.active && is_at_rest;
        // What a round has put into a processor last is still to come aboard.
        let refines = self.ship.refusals.are_none() && is_refining(&self.state, &self.ship.machines);
        self.state.goals.is_empty() && is_safe && !refines
    }

    /// Ends the missions that are left.
    fn give_up_all(&mut self, why: &str) {
        for goal in self.state.goals.drain(..) {
            if let Some(outcome) = &mut self.outcome {
                outcome.give_up(&goal, why);
            }
        }
    }

    /// When the next tick is due: when this one ends, or when a mission has waited for as long as it wants to.
    fn next_look(&self, tick_ends: Instant) -> Instant {
        let now = now_ms();
        let until = self.state.goals.iter().filter_map(|goal| match current_step(&goal.goal)? {
            GoalKind::WaitUntil { until_ms, .. } => until_ms.filter(|until| *until > now),
            _ => None,
        });
        let is_over = until.min().map(|until| Instant::now() + Duration::from_millis(until - now));
        is_over.map_or(tick_ends, |is_over| is_over.min(tick_ends))
    }

    fn is_order_out(&self) -> bool {
        self.under_way.borrow().is_some()
    }

    fn save(&mut self) {
        let _ = self.state.save();
    }

    fn save_atlas(&self) {
        if let Some(path) = self.daemon.and_then(|daemon| daemon.atlas_path.as_deref()) {
            let _ = self.atlas.save(path);
        }
    }

    fn write_status(&self) {
        if let Some(daemon) = self.daemon {
            write_daemon_status(&daemon.status_file, &self.status);
        }
    }

    fn tell_hooks(&self, event: &str, payload: &Value) {
        if let Some(daemon) = self.daemon {
            dispatch_hooks(&daemon.hooks, event, payload);
        }
    }

    /// The reason in the control file, if there is one and it asks for this: `stop_requested`, `swap_requested` or
    /// `park_requested`.
    fn is_asked(&self, to: fn(&Path) -> Option<String>) -> Option<String> {
        to(self.options.control_file.as_deref()?)
    }

    fn has_done_as_asked(&self) {
        if let Some(control) = &self.options.control_file {
            clear_control_file(control);
        }
    }

    // ---- The beginning and the end of a session ----

    /// Gives the ship the name that the overlay wants for it.
    async fn rename_ship(&mut self) {
        if let Some(name) = self.options.overlay.preferred_ship_name.as_deref().filter(|name| !name.trim().is_empty()) {
            let _ = execute_rename_ship(self.client, name).await;
        }
    }

    /// Ends the session when it is asked to stop, before any other order, or when it has had all its ticks.
    async fn stop_if_asked(&mut self) -> Option<DaemonReport> {
        if let Some(reason) = self.is_asked(stop_requested) {
            self.stop_own_flight().await;
            self.has_done_as_asked();
            self.status.last_event = Some(format!("stop: {reason}"));
            let report = self.end("stopped", Some(reason.clone()));
            self.tell_hooks("stop", &json!({"reason": reason}));
            return Some(report);
        }
        let had_all = self.daemon.is_some_and(|daemon| daemon.max_ticks > 0 && self.ticks >= daemon.max_ticks);
        if had_all {
            self.release_helm(false).await;
        }
        had_all.then(|| self.end("idle_done", None))
    }

    /// Ends the session for a swap of the binary, which Windows only lets go of when the process ends. It waits until
    /// the ship is safe and no order is out that must not go out twice.
    async fn hand_over_if_asked(&mut self, world: &ArbiterWorld) -> Option<DaemonReport> {
        let reason = self.is_asked(swap_requested)?;
        if self.escape.active || !world.chain_state.is_closed() || self.is_order_out() {
            self.status.last_event = Some("swap_waiting_for_safe_boundary".into());
            return None;
        }
        self.stop_own_flight().await;
        self.has_done_as_asked();
        self.save_atlas();
        let event = format!("swap: {reason}");
        self.status.last_event = Some(event.clone());
        let report = self.end("ready_for_swap", Some(event));
        self.tell_hooks("swap", &json!({"reason": reason}));
        Some(report)
    }

    /// Leaves the goals to the next session, and `state` in the status file.
    fn end(&mut self, state: &str, stop_reason: Option<String>) -> DaemonReport {
        self.save();
        self.status.state = state.into();
        self.status.updated_ms = now_ms();
        self.write_status();
        DaemonReport {
            ticks: self.ticks,
            guard_escapes: self.status.guard_escapes,
            stack_runs: self.status.stack_runs,
            stopped_cleanly: true,
            stop_reason,
        }
    }

    /// Stops the ship, unless the flight is another program's: the daemon keeps the lease for as long as its own lasts.
    async fn stop_own_flight(&mut self) {
        self.release_helm(false).await;
        if self.client.holds_lease() {
            let _ = self.client.call("stop", json!({})).await;
        }
    }

    // ---- The files beside the stack ----

    /// Takes up the overlay and the duel policy again when their files have changed.
    fn reload_files(&mut self) {
        if let Some(path) = self.daemon.and_then(|daemon| daemon.overlay_path.as_deref())
            && let written @ Some(_) = overlay_written(path)
            && self.options.overlay.written != written
        {
            let read = load_overlay_from(path).and_then(|overlay| overlay.fuel.load_home_mission().map(|_| overlay));
            match read {
                Ok(overlay) => {
                    let what = json!({
                        "avoid_zones": overlay.avoid_zones.len(),
                        "avoid_pilots": overlay.avoid_pilots.len(),
                        "pilot_profiles": overlay.pilot_profiles.len(),
                        "known_weapons": overlay.arms.known_pilots(),
                        "creches": overlay.creches.keys().collect::<Vec<_>>(),
                        "when_attacked": overlay.when_attacked,
                    });
                    self.options.log_decision("overlay_reloaded", what);
                    self.options.overlay = Arc::new(overlay);
                    self.apply_overlay();
                }
                Err(error) => {
                    Arc::make_mut(&mut self.options.overlay).written = written;
                    self.options.log_decision("overlay_refused", json!({"error": format!("{error:#}")}));
                }
            }
        }
        if let Some(path) = &self.duel_policy_path
            && let Ok(written) = std::fs::metadata(path).and_then(|file| file.modified())
            && self.duel_policy_written != Some(written)
        {
            self.duel_policy_written = Some(written);
            // One that cannot be read leaves the last one in place.
            match DuelPolicy::load(path) {
                Ok(policy) => {
                    let what = json!({
                        "schema": policy.schema,
                        "valid_until_utc": policy.valid_until_utc,
                        "pilots": policy.pilots.len(),
                        "ships": policy.ships.len(),
                    });
                    self.options.log_decision("duel_policy_reloaded", what);
                    self.log_left_out(&policy);
                    self.limits.duel_policy = Some(Arc::new(policy));
                    self.apply_overlay();
                }
                Err(error) => self.options.log_decision("duel_policy_refused", json!({"error": format!("{error:#}")})),
            }
        }
    }

    /// Goes by what the overlay says now.
    fn apply_overlay(&mut self) {
        let options = &mut self.options;
        let given = self.daemon.and_then(|daemon| daemon.duel_policy_path.clone());
        self.duel_policy_path = given.or_else(|| options.overlay.duel_policy_path.as_deref().map(PathBuf::from));
        options.limits = options.overlay.tighten_limits(SafetyLimits { parked_ok: true, ..self.limits.clone() });
    }

    // ---- The look at the game ----

    /// Looks at the game. Nothing comes of it while the ship is between two systems, or when the lease has been claimed
    /// anew, because the next orders have to go by a look from after that.
    async fn observe(&mut self) -> Result<Option<Tick>> {
        if self.signals.take_object_changed() {
            self.polls.notify_object_event();
        }
        if self.signals.take_dock_changed() {
            self.forget_modules();
        }
        if self.signals.take_industry_job_ready() {
            self.ship.machines_tick = 0;
        }

        // Engage or release the Leap under way first, because at 7 km/s a late release overshoots.
        if let Some(leap) = self.ship.leap.take() {
            self.ship.leap = leap.look(self.client, &self.options).await;
        }

        let mut limits = self.options.limits.clone();
        let system = self.ship.system.unwrap_or(0);
        limits.indoors = is_indoors(&self.state.goals, system);
        limits.has_repair_unit = self.polls.cached_modules().is_some_and(has_repair_unit);
        // An escape goes on until the raiders in view could not kill the ship any more, and leads away from them.
        limits.flee_raiders |= self.escape.active || flees_raiders(&self.state.goals, system);
        // Once the ship gets away from raiders, each who attacks it counts. So does each when a flight without the daemon
        // is over, after which nobody looks after the ship.
        let first = want_ship(&self.state.goals, system).next();
        limits.stands_raiders = !self.escape.active && first.is_some_and(|goal| stands_raiders(&goal.goal));
        let ends = self.outcome.is_some() && self.state.goals.is_empty();
        limits.flees_locks = self.escape.active || ends || first.is_some_and(|goal| flees_locks(&goal.goal));
        // The first look after a spar still goes by it. What the partner has done until then counts no more.
        let partner = partner(&self.state.goals, system);
        limits.spars_with = partner.clone().or_else(|| self.spars_with.clone());
        let (mut snap, extras) = match read_live_tick_batch(self.client, &limits, &mut self.polls).await {
            Err(err) if is_system_loading(&err) => {
                self.wait_for_system().await;
                return Ok(None);
            }
            look => look?,
        };
        self.spars_with = partner;
        if extras.new_ship {
            self.ship = Aboard::default();
            self.options.gun_power.forget();
        }
        let is_first_look = self.status.ticks == 0;
        self.status.ticks = self.ticks;
        self.status.updated_ms = now_ms();
        self.status.solar_system_id = Some(snap.solar_system_id);
        self.status.external_k = Some(snap.external_k);
        // A swap waits for it, and a step that begins now may keep the loop for minutes.
        if is_first_look {
            self.write_status();
        }
        self.note_events(&snap).await;

        // Right after a jump the game has the ship in space without a ball or a place for 1 to 3 s, while it loads the
        // new system. An order would go by a ship at [0, 0, 0].
        if snap.in_space && snap.ship_ball_id.is_none() && snap.position.is_none() {
            self.wait_for_system().await;
            return Ok(None);
        }
        // The client takes no such order before the ship has loaded.
        if std::mem::take(&mut self.stops_drawing) && Box::pin(stop_drawing(self.client)).await {
            self.state.stopped_drawing.clone_from(&self.options.instance_id);
            self.save();
        }
        self.look_for_the_log(&snap).await;

        let mut ws = self.world_state(&snap, &extras).await;
        let (is_attacked, base_hull) = self.note_attacks(&snap, &mut ws, &limits);

        // Before the ContactTracker runs, so that `parked_ok` of a new mission's step counts from its first tick on.
        let changes = self.stack.follow(&mut self.state, &mut self.failures, &mut self.status, None, &self.options);
        if let Some(outcome) = &mut self.outcome {
            outcome.reloads.extend(changes);
        }
        // The stack can have named a step inside a structure only now.
        if is_indoors(&self.state.goals, snap.solar_system_id) {
            snap.strand();
        }
        let parked_ok = active_step_parked_ok(&self.state.goals, snap.solar_system_id);
        limits.parked_ok_limit = parked_ok;
        let log = self.options.log.as_ref();
        let _ = self.contacts.evaluate_tick(&snap, &limits, &self.options.overlay, &mut ws, log);
        self.see_raiders(&mut snap, &limits, is_attacked || ws.threats.hull_damage_rose).await;
        mark_raid(self.client, &mut ws, &snap);
        self.remember_places(&mut ws);
        self.find_modules(&extras);
        self.record_shade(&snap, &ws);

        let headroom = self.fuel_headroom(&snap);
        let prints_fuel = self.daemon.is_some() && self.options.overlay.fuel.effective_auto_print();
        let wants_fuel = prints_fuel
            && (headroom.as_ref().is_some_and(|fuel| fuel.recommended_print.is_some()) || self.ship.fuel.print.is_some());
        self.look_at_machines(wants_fuel, snap.solar_system_id).await;

        let envelope = RiskEnvelope {
            parked_ok: parked_ok.filter(|_| snap.danger.is_none() && !snap.stranded),
            ..RiskEnvelope::default()
        };
        let chain_state = chain(&ws, &envelope, &SafetyCalibration::default());
        self.log_chain(&ws, &envelope, &chain_state);

        if self.heartbeat.take_reclaimed() {
            self.status.last_event = Some("lease_reclaimed_reobserving".into());
            self.write_status();
            return Ok(None);
        }

        let craft_held_reason =
            craft_player_hold(&snap, ws.docked, &self.options.overlay.avoid_pilots).map(|(_, reason)| reason.to_owned());
        let active_duel_assessment = self.assess_duel(&snap, &ws);
        let fitted = &self.ship.fitted;
        let world = ArbiterWorld {
            tick: self.ticks,
            now_ms: now_ms(),
            snap,
            ws,
            chain_state,
            industry: self.ship.machines.clone(),
            fitted_leap_id: fitted.leap_id.clone(),
            fitted_miner_id: fitted.miner_id.clone(),
            fitted_weapon_id: fitted.weapon_id.clone(),
            fitted_weapon_range_m: fitted.weapon_range_m,
            fitted_weapon_aimed: fitted.weapon_aimed,
            has_cast_gear: self.polls.has_casting_gear(),
            craft_held_reason,
            ship_is_busy: false,
            active_duel_assessment,
        };
        // No leg of this session holds a Leap that was already running, so nothing would let it go,
        // and the game refuses every fly_to until something does.
        if self.ticks == 1 && world.ws.leaping {
            let _ = self.client.call("stop", json!({})).await;
        }
        Ok(Some(Tick {
            world,
            base_hull,
            is_attacked,
            envelope,
            headroom,
            wants_fuel,
            orders: Vec::new(),
            held: Vec::new(),
            blocked_slots: HashSet::new(),
            is_out_of_date: false,
        }))
    }

    /// Waits, for a tick at most, until the ship is in the system it has come to. Until then it can do nothing, and a
    /// whole look every moment is more than the game answers.
    async fn wait_for_system(&mut self) {
        self.status.last_event = Some("system_loading_wait".into());
        self.write_status();
        let tick_ends = Instant::now() + self.tick_interval;
        while Instant::now() < tick_ends {
            self.signals.wait_or_timeout(SOON.min(self.tick_interval)).await;
            let ship = self.client.call("get_ship_state", json!({})).await.unwrap_or_default();
            if !ship["ball_id"].is_null() {
                return;
            }
        }
    }

    /// Has the modules looked up again, because they may have changed.
    fn forget_modules(&mut self) {
        self.polls.invalidate_modules();
        self.ship.fitted = Fitted::default();
    }

    /// Takes up what has happened since the last look, and logs it: jumps, a landing, a repair, a scan.
    async fn note_events(&mut self, snap: &SafetySnapshot) {
        let options = &self.options;
        let jumps = self.signals.take_gate_jumps();
        let was_in = self.ship.system;
        if snap.solar_system_id != 0 {
            self.ship.system = Some(snap.solar_system_id);
        }
        for jump in &jumps {
            self.atlas.record_gate_link(jump.from, None, jump.to, jump.to_name.as_deref(), now_ms());
        }
        if !jumps.is_empty() {
            self.save_atlas();
            self.ship.rested_in_shade = false;
        }
        if !self.escape.active
            && let Some(jump) = jumps.last()
            && options.log.is_some()
        {
            let map = self.client.call("get_map_info", json!({"system": ""})).await.ok();
            let (name, security, status) = map.as_ref().map(extract_system_security).unwrap_or_default();
            let what = json!({
                "source": "passive",
                "origin_system_id": jump.from,
                "dest_system_id": jump.to,
                "dest_system_name": name,
                "dest_security": security,
                "dest_status": status,
            });
            options.log_decision("gate_jump", what);
        }
        if let Some(landed_in) = self.signals.take_cast_arrived() {
            let (from, now) = ((was_in, self.ship.place), (snap.solar_system_id, snap.position));
            options.log_decision("cast_completed", passive_cast(from, landed_in, now));
            self.ship.rested_in_shade = false;
        }
        self.ship.place = snap.position.or(self.ship.place);
        if let Some((damage_before, at)) = self.ship.hull_damage.replace((snap.hull_damage, Instant::now()))
            && snap.hull_damage + 0.05 < damage_before
        {
            let what = json!({
                "hull_damage_before": damage_before,
                "hull_damage_after": snap.hull_damage,
                "hp_repaired": damage_before - snap.hull_damage,
                "hull_hp": snap.hull_hp,
                "dt_s": at.elapsed().as_secs_f64(),
            });
            options.log_decision("repair", what);
            // The unit may have ended its last run with that.
            self.polls.forget_abilities();
        }
        if !self.escape.active
            && self.signals.take_scan_finished()
            && options.log.is_some()
            && let Ok(found) = self.client.call("list_signatures", json!({})).await
        {
            options.log_decision("scan_event", summarize_scan_signatures(&found));
        }
        self.state.note_exchange(snap.solar_system_id, options);
    }

    /// Looks at what only the log and those who follow it want to know: the overview, more often while the ship moves,
    /// and once a minute the character's skills, but not during an escape.
    async fn look_for_the_log(&mut self, snap: &SafetySnapshot) {
        if self.options.log.is_none() {
            return;
        }
        let period = if snap.speed >= CRAFT_PARKED_SPEED_MPS { 6 } else { 20 };
        if self.ticks == 1 || self.ticks.saturating_sub(self.overview_tick) >= period {
            self.overview_tick = self.ticks;
            let _ = self.client.call("list_overview", json!({})).await;
        }
        let is_due = self.sheet_seen.is_none_or(|at| at.elapsed() >= CHARACTER_SHEET_POLL_INTERVAL);
        if !self.escape.active && is_due {
            self.sheet_seen = Some(Instant::now());
            self.read_character_sheet().await;
            if let Some(modules) = self.polls.cached_modules() {
                for event in self.sheet_tracker.observe_modules(modules) {
                    self.options.log_decision("skills_event", event);
                }
            }
        }
    }

    /// Reads the character sheet, and logs what has changed on it.
    async fn read_character_sheet(&mut self) -> Option<Value> {
        let sheet = self.client.call("get_character_sheet", json!({})).await.ok()?;
        for event in self.sheet_tracker.observe(&sheet) {
            self.options.log_decision("skills_event", event);
        }
        Some(sheet)
    }

    /// What the safety chain goes by: the look at the ship, and what the atlas knows of the system.
    async fn world_state(&mut self, snap: &SafetySnapshot, extras: &LiveTickExtras) -> WorldState {
        let mut ws =
            build_live_world_state_from_tick(self.client, snap, extras, &self.options.overlay, &mut self.polls).await;
        let system = snap.solar_system_id;
        self.options.no_shade.leave_out(system, &mut ws);
        if !ws.no_shade.is_empty() && self.atlas.system_mut(system).forget_shades(&ws) {
            self.save_atlas();
        }
        if system != 0 {
            self.atlas.system_mut(system).record_sunlight(&ws);
        }
        self.atlas.populate_world_state(system, &mut ws);
        ws.leaves_contacts = self.escape.active && self.escape.from_someone;
        // Modules that came back with the ship's power would count as offline for up to a minute.
        if !self.was_powered && ws.ship_powered {
            self.forget_modules();
        }
        self.was_powered = ws.ship_powered;
        ws
    }

    /// Takes up what the events tell of hits and locks. Returns whether there were any since the last tick that count, and
    /// the hull damage that is no new hit.
    fn note_attacks(&mut self, snap: &SafetySnapshot, ws: &mut WorldState, limits: &SafetyLimits) -> (bool, f64) {
        let nearest = snap
            .all_players
            .iter()
            .filter(|player| player.distance_m <= 25_000.0)
            .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
            .map(|player| player.name.clone());
        // The ship neither leaves its partner in a spar nor fires back, also not after it.
        let partner = Partner::of(self.client, snap, limits);
        let is_partners = |hit: &Value| {
            partner.as_ref().zip(hit["text"].as_str()).is_some_and(|(partner, text)| partner.has_hit(text))
        };
        self.signals.feed.forget("game_message", |event| is_partners(&event["payload"]));
        for (at_ms, payload) in self.signals.drain_combat_messages() {
            if !is_partners(&payload) {
                let _ = self.lens_tracker.record_combat_message(at_ms, &payload, nearest.as_deref());
            }
        }
        self.lens_tracker.prune_stale(now_ms());

        self.signals.forget_harmless_attackers();
        let (hit, locked) = (self.signals.take_under_fire(), self.signals.take_locked());
        let (hit, locked) = (hit && !snap.stands_raiders || snap.hit_by_another, locked && !snap.stands_raiders);
        ws.threats.under_active_fire |= hit;
        ws.threats.attacking_me |= hit;
        ws.threats.targeting_me |= locked;
        let may_rest = snap.is_shaded(self.options.limits.sunlit_k) || snap.cannot_move() || self.escape.rests_here;
        let is_over = self.ship.fight.is_over(self.started.elapsed(), hit || locked, snap, may_rest);
        let got_away = self.signals.take_got_away() || is_over || snap.stands_raiders;
        let base_hull = hull_base(&mut self.ship.base_hull, snap.hull_damage, got_away);
        ws.threats.hull_damage_rose |= snap.hull_damage > base_hull + 0.5;
        (hit || locked, base_hull)
    }

    /// Works out what the raiders around could do to a ship that is attacked, because their first shots come before the
    /// list of ships tells who attacks it, and asks where they are when it is about to Leap away from them. After such a
    /// Leap it casts, however far that has taken it yet.
    async fn see_raiders(&mut self, snap: &mut SafetySnapshot, limits: &SafetyLimits, is_attacked: bool) {
        if is_attacked && snap.raid.is_none() {
            snap.judge_raiders(&SafetyLimits { flee_raiders: true, stands_raiders: false, ..limits.clone() });
        }
        let is_attacked = is_attacked || !snap.aggressors.is_empty();
        let Some(raid) = &mut snap.raid else { return };
        raid.leap_first &= !self.ship.leap.as_ref().is_some_and(LeapUnderWay::flees);
        if let Some(here) = snap.position
            && raid.leap_first
            && (self.escape.active || is_attacked || raid.must_leave())
        {
            place_ships(self.client, here, &mut raid.raiders).await;
        }
    }

    /// Keeps for a while where the ship has met others and in whose shade its escapes have ended, so that the next escape
    /// goes elsewhere.
    fn remember_places(&mut self, ws: &mut WorldState) {
        let now = Instant::now();
        self.recent_escape_occluders.retain(|(_, at)| at.elapsed().as_secs_f64() <= RECENT_ESCAPE_MEMORY_S);
        self.recent_contacts.retain(|(_, at)| at.elapsed().as_secs_f64() <= RECENT_ESCAPE_MEMORY_S);
        let players = ws.nearby_players.iter().map(|player| player.pos);
        for place in players.chain(ws.threats.attacker_pos).chain(ws.threats.known_hostile_pos) {
            record_recent_contact_pos(&mut self.recent_contacts, place, now);
        }
        ws.recent_escape_occluders =
            self.recent_escape_occluders.iter().map(|(id, at)| (id.clone(), at.elapsed().as_secs_f64())).collect();
        ws.recent_contacts =
            self.recent_contacts.iter().map(|(place, at)| (*place, at.elapsed().as_secs_f64())).collect();
    }

    /// Finds the modules that the daemon works with in the list of modules, or else among the abilities.
    fn find_modules(&mut self, extras: &LiveTickExtras) {
        let fitted = &mut self.ship.fitted;
        if self.ticks > 1 && fitted.leap_id.is_some() && fitted.weapon_id.is_some() {
            return;
        }
        if fitted.leap_id.is_none() {
            let abilities = || ghost_world::wire::parse_abilities(extras.abilities.as_ref()?).leap_module_id;
            fitted.leap_id = self.polls.leap_module_id().or_else(abilities);
        }
        if fitted.miner_id.is_none() {
            fitted.miner_id = self.polls.beam_module_id().cloned();
        }
        if fitted.weapon_id.is_none() {
            let weapon = self.polls.weapon_module();
            fitted.weapon_id = weapon.as_ref().map(|weapon| weapon.module_id.clone());
            fitted.weapon_range_m = weapon.as_ref().map_or(0.0, |weapon| weapon.range_m);
            fitted.weapon_aimed = weapon.is_some_and(|weapon| weapon.aimed);
        }
    }

    /// Records the shade that the ship rests in in the atlas. One that flies on is past the place, or past the shade, by
    /// the time its temperature is read.
    fn record_shade(&mut self, snap: &SafetySnapshot, ws: &WorldState) {
        if snap.solar_system_id != 0
            && snap.external_k < CRAFT_VERIFIED_SHADE_K
            && snap.speed < CRAFT_PARKED_SPEED_MPS
            && let Some(point) = snap.position
        {
            let system = self.atlas.system_mut(snap.solar_system_id);
            if !ws.suns.is_empty() {
                system.record_stars(&ws.suns, now_ms());
            }
            system.record_verified_shade(AtlasShade {
                point,
                occluder_ball_id: String::new(),
                occluder_type_name: "verified_shade".into(),
                external_k: snap.external_k,
                verified_ms: now_ms(),
                notes: "arbiter".into(),
            });
            self.save_atlas();
        }
    }

    /// Records in the atlas what a round has seen of the wreck fields.
    fn record_wrecks(&mut self, visits: &[WreckVisit], solar_system_id: u64) {
        if visits.is_empty() {
            return;
        }
        self.state.note_exchange(solar_system_id, &self.options);
        let clock = self.state.wreck_clock.as_ref().filter(|clock| clock.solar_system_id == solar_system_id);
        let system = self.atlas.system_mut(solar_system_id);
        for visit in visits {
            system.record_wrecks(visit, |emptied_ms| chance_of_exchange(clock, emptied_ms, visit.at_ms));
        }
        self.save_atlas();
    }

    /// The fuel aboard and what can be made of the hold, against what the way home takes.
    fn fuel_headroom(&self, snap: &SafetySnapshot) -> Option<FuelHeadroom> {
        let policy = &self.options.overlay.fuel;
        let (fuel_kg, cargo) = snap.fuel.zip(self.polls.cached_cargo())?;
        let casts = policy.estimate_return_casts(snap.solar_system_id, snap.position, false);
        let (per_cast_kg, reserve_kg) = (policy.effective_per_cast_kg(), policy.effective_escape_reserve_kg());
        Some(compute_fuel_headroom(fuel_kg, Some(cargo), per_cast_kg, casts, reserve_kg))
    }

    /// Looks at the machines while someone wants them: when a job is done, and every 30 ticks. What one of them does that
    /// has an order tells the answer to that.
    async fn look_at_machines(&mut self, wants_fuel: bool, solar_system_id: u64) {
        let rests = self.rests(solar_system_id);
        let wants_them = |goal: &ActiveGoal| goal_contains_craft(&goal.goal) || rests && goal.throws_out();
        let refines = is_refining(&self.state, &self.ship.machines);
        let is_wanted = wants_fuel || refines || self.state.goals.iter().any(wants_them);
        let last = self.ship.machines_tick;
        let is_due = last == 0 || self.ticks.saturating_sub(last) >= 30;
        if is_wanted && is_due && !self.is_order_out() {
            let machines = self.client.call("list_industry", json!({})).await;
            self.ship.machines_refused = machines.as_ref().err().map(|error| format!("{error:#}"));
            if let Ok(machines) = machines {
                self.ship.machines_tick = self.ticks;
                self.ship.machines = parse_industry_slots(&machines);
                book_jobs_gone(&mut self.state, &self.ship.machines, &self.options);
            }
        }
    }

    fn log_chain(&mut self, ws: &WorldState, envelope: &RiskEnvelope, state: &ChainState) {
        let Some(sink) = &self.options.log else { return };
        let key = match state {
            ChainState::Closed { best_backup, .. } => format!("Closed:{:?}", best_backup.primitive),
            ChainState::Open { contact, plan, .. } => {
                format!("Open:{contact:?}:{:?}", plan.as_ref().map(|plan| &plan.primitive))
            }
        };
        if self.logged.chain.as_ref() != Some(&key) {
            self.logged.chain = Some(key);
            sink.write_chain_snapshot("arbiter_chain", None, ws, envelope, state);
        }
    }

    fn assess_duel(&mut self, snap: &SafetySnapshot, ws: &WorldState) -> Option<DuelAssessment> {
        let rule = self.options.overlay.when_attacked;
        if rule == WhenAttacked::Leave || !snap.stronger.is_empty() {
            return None;
        }
        let policy = self.options.limits.duel_policy.as_deref();
        let Some(mut duel) = assess_live_duel(policy, rule, now_ms(), snap, ws, &self.lens_tracker) else {
            self.fight_draw = None;
            return None;
        };
        // Each fight draws the strategy of the pilot's moves once, and keeps it until it ends, also while the attacker is
        // out of view.
        let (roll, refused) = match &self.fight_draw {
            Some((attacker, roll, refused)) if *attacker == duel.attacker_name => (*roll, *refused),
            _ => (roll(), false),
        };
        self.fight_draw = Some((duel.attacker_name.clone(), roll, refused));
        if let Some(policy) = policy
            && let Some((name, lines)) = policy.draw(policy.policy_for(duel.matched_policy_pilot.as_deref()).0, roll)
        {
            duel.strategy_name = Some(name.to_owned());
            if !refused {
                duel.strategy = lines.to_vec();
            }
        }
        let key = format!(
            "{}:{}:{}:{}:{}",
            duel.attacker_name,
            duel.gate_pass,
            duel.action.as_str(),
            duel.lens_update.best_lens.key(),
            duel.lens_update.hits_used
        );
        if self.logged.duel_gate.as_ref() != Some(&key) {
            self.logged.duel_gate = Some(key);
            self.options.log_decision("duel_gate", json!(duel));
        }
        Some(duel)
    }

    // ---- P0: the escape ----

    /// Lets the escape decide, which goes before everything else and never waits.
    async fn shield(&mut self, tick: &mut Tick) {
        let world = &mut tick.world;
        let was_escaping = self.escape.active;
        // Tells once when nothing helps against the heat.
        let was_told = std::mem::take(&mut self.logged.heat_guard);
        if !world.snap.is_shaded(self.options.limits.sunlit_k)
            && let ChainState::Open { plan: None, reason, .. } = &world.chain_state
        {
            self.logged.heat_guard = true;
            if !was_told {
                let action = if world.ws.thermal_salves == 0 { "no_salve" } else { "stuck" };
                self.options.log_decision("heat_guard", json!({"action": action, "reason": reason}));
            }
        }
        let options = self.options.clone();

        // An escape begins by calling off a plotted cast.
        if self.escape.is_needed(world, tick.base_hull, &options.limits) {
            if !was_escaping || self.cast_plotted {
                self.cast_plotted = is_cast_plotted(self.client).await;
            }
            world.ws.cast_plotted = self.cast_plotted;
        }

        self.escape.goal_flies_on =
            want_ship(&self.state.goals, world.snap.solar_system_id).any(|goal| flies_on(&goal.goal));
        if tick.is_attacked || !world.snap.aggressors.is_empty() {
            self.escape.has_fled = false;
        }
        self.escape.rests_here = self.escape.has_fled
            && is_safe_but_hurt(&world.ws, &tick.envelope, &SafetyCalibration::default());
        if self.signals.leap_refused.swap(false, Ordering::AcqRel) {
            self.escape.note_leap_refused(world.now_ms);
        }
        let leap = self.ship.leap.as_ref().filter(|leap| leap.flees());
        (self.escape.is_leaping, self.escape.is_driven) = (leap.is_some(), leap.is_some_and(|leap| !leap.coasts));
        match self.escape.tick(world, tick.base_hull, &options) {
            EscapeTick::Nominal => {}
            EscapeTick::Active { proposals, blocked_slots, contact_label, reason } => {
                if !was_escaping {
                    self.begin_escape(&contact_label, &reason).await;
                }
                self.follow_escape(&tick.world);
                self.drop_step_in_the_way(&blocked_slots);
                tick.orders.extend(proposals);
                tick.blocked_slots.extend(blocked_slots);
                // The ship only stops, so its missions are over.
                if self.daemon.is_none() && !options.auto_escape {
                    self.give_up_all(&format!("stopped in danger: {reason}"));
                }
            }
            EscapeTick::Resolved { drop_foreground, contact_label } => {
                self.end_escape(&tick.world, drop_foreground, &contact_label);
            }
        }
    }

    /// Drops the step beside the loop when it takes what the escape needs. Its goal gives the order again afterwards. An order
    /// to a machine goes on, because only its answer tells what the machine does now.
    fn drop_step_in_the_way(&mut self, blocked: &HashSet<ResourceSlot>) {
        let in_the_way = |win: &CommandProposal| blocked.contains(&win.resource) && !is_for_machine(win);
        self.under_way.borrow_mut().take_if(|out| in_the_way(&out.order.win));
    }

    async fn begin_escape(&mut self, contact: &str, reason: &str) {
        self.status.guard_escapes += u64::from(self.options.auto_escape);
        self.status.last_event = Some(format!("escape: {contact}"));
        self.options.say(&format!("The ship is in danger, so getting away goes first: {reason}."));
        self.tell_hooks("contact_open", &json!({"contact": contact, "reason": reason}));
        // A harvest that has not begun leaves no entry of its own about the site, so a look at it goes into the log now.
        if self.options.log.is_some()
            && let Some((kind, range_m)) = pending_foreground_harvest_info(&self.state.goals)
            && let Ok(mut replies) = self
                .client
                .call_batch(&[
                    ("list_nearby", json!({"distance": range_m, "skip_category_ids": [2]})),
                    ("list_overview", json!({"limit": 200})),
                    ("list_signatures", json!({})),
                ])
                .await
        {
            let mut last = || replies.pop().and_then(Result::ok);
            let (signatures, overview, nearby) = (last(), last(), last());
            let nearby = nearby.unwrap_or_else(|| json!({"objects": []}));
            let site = summarize_harvest_site_snapshot(
                &kind,
                range_m,
                &nearby,
                overview.as_ref(),
                signatures.as_ref(),
                Some(contact),
            );
            self.options.log_decision("harvest_search", site);
        }
    }

    /// Keeps where the escape under way goes.
    fn follow_escape(&mut self, world: &ArbiterWorld) {
        let ChainState::Open { plan: Some(plan), .. } = &world.chain_state else { return };
        let occluder = match &plan.primitive {
            BackupPrimitive::Shade { occluder_ball_id, .. } => Some(occluder_ball_id),
            BackupPrimitive::AwayThenShade { shade_occluder_id, .. } => shade_occluder_id.as_ref(),
            BackupPrimitive::Hold => None,
        };
        if let Some(id) = occluder.filter(|id| !id.is_empty()) {
            self.escape_occluder = Some(id.clone());
        }
    }

    /// Goes back to the goals once the ship is safe. After an attack those that fly are dropped, but a wreck round goes on
    /// with its next lookout.
    fn end_escape(&mut self, world: &ArbiterWorld, drop_foreground: bool, contact: &str) {
        if let Some(id) = self.escape_occluder.take() {
            record_recent_escape_occluder(&mut self.recent_escape_occluders, id, Instant::now());
        }
        sync_recent_escape_points(&mut self.state);
        self.status.last_event = Some(format!(
            "escape_resolved_{}",
            if drop_foreground { "dropped_foreground" } else { "resuming" }
        ));
        self.options.say("The ship is out of danger.");
        if drop_foreground {
            let why = format!("displaced by escape {contact}");
            // The attackers are where a wreck round was, and its next lookout is far from there.
            let ids: Vec<_> = self.state.goals.iter().map(|goal| goal.id.clone()).collect();
            let mut goes_on = |id: &String| leave_lookout(&mut self.state.goals, id, &why, &self.options);
            let go_on: Vec<_> = ids.into_iter().filter(|id| goes_on(id)).collect();
            self.failures.retain(|id, _| !go_on.contains(id));
            let is_dropped = |goal: &ActiveGoal| !(goal.background || goal.repeats() || go_on.contains(&goal.id));
            let (dropped, kept): (Vec<_>, Vec<_>) = self.state.goals.drain(..).partition(is_dropped);
            self.state.goals = kept;
            for goal in dropped {
                self.failures.remove(&goal.id);
                self.status.last_event = Some(format!("goal_failed: {}", goal.id));
                let payload = json!({
                    "goal_id": goal.id,
                    "attempts": 1,
                    "displaced_by_escape": true,
                    "contact": contact,
                    "error": why,
                });
                if let Some(outcome) = &mut self.outcome {
                    outcome.give_up(&goal, &why);
                }
                self.state.remember(goal);
                self.options.log_decision("goal_failed", payload.clone());
                self.tell_hooks("goal_failed", &payload);
            }
            // A round that comes back is not given up, but one that this has interrupted does not go on.
            let flies_out = |goal: &&ActiveGoal| goal.repeats() && goal.way_home().is_none();
            let rounds: Vec<_> = self.state.goals.iter().filter(flies_out).map(|goal| goal.id.clone()).collect();
            for id in rounds {
                let Some(failure) = self.failures.remove(&id) else { continue };
                let system = world.snap.solar_system_id;
                book_round(&mut self.state, &id, Err(&why), failure.started_ms, system, &self.options);
            }
        }
        self.save();
        self.write_status();
        let what = json!({"resolved": true, "dropped_foreground": drop_foreground, "contact": contact});
        self.tell_hooks("guard_escape", &what);
    }

    // ---- P1: the daemon's own orders ----

    /// Parks the ship in shade when it is asked to, and also after a goal has failed in the sun or the ship has lost its
    /// shade, until it is in shade, cannot move or finds none. Returns whether it does, because then no goal has a say.
    fn park(&mut self, tick: &mut Tick) -> bool {
        let world = &tick.world;
        let is_shaded = world.snap.is_shaded(self.options.limits.sunlit_k);
        let asked = self.is_asked(park_requested);
        if asked.is_none() && (is_shaded || world.is_held_still()) {
            self.seek_shade = None;
        }
        let Some(reason) = asked.clone().or_else(|| self.seek_shade.clone()) else {
            self.logged.park = false;
            if matches!(self.status.state.as_str(), "parked_in_shade" | "parking_to_shade") {
                self.status.state = "arbiter".into();
            }
            return false;
        };
        if asked.is_some() {
            if !self.state.goals.is_empty() {
                self.give_up_all(CALLED_OFF);
                self.save();
            }
            if !std::mem::replace(&mut self.logged.park, true) {
                let what = json!({"reason": reason});
                self.options.log_decision("park", what.clone());
                self.tell_hooks("park", &what);
            }
        }
        let order = |resource, command, reason| own_order("P1:park", resource, command, reason);
        tick.blocked_slots.extend([ResourceSlot::MinerOrWeapon, ResourceSlot::CargoTransfer]);
        if world.fitted_miner_id.is_some() {
            let why = format!("stop mining for emergency park: {reason}");
            tick.orders.push(order(ResourceSlot::MinerOrWeapon, ShipCommand::StopMining, why));
        }
        if self.escape.active {
            return true;
        }
        let stop = |why| (world.snap.speed > 2.0).then(|| order(ResourceSlot::HullMotion, ShipCommand::Stop, why));
        if is_shaded {
            self.status.state = "parked_in_shade".into();
            self.status.last_event = Some(format!("park: {reason}"));
            tick.orders.extend(stop(format!("hold stationary in shade ({reason})")));
            return true;
        }
        self.status.state = "parking_to_shade".into();
        self.status.last_event = Some(format!("park: seeking shade ({reason})"));
        let backup = evaluate_backup_decision(&world.ws).1;
        if backup.as_ref().is_some_and(|plan| plan.use_thermal_salve) && world.ws.thermal_salves > 0 {
            let salve = ShipCommand::UseConsumable { type_name: "Thermal Salve".into() };
            tick.orders.push(order(ResourceSlot::ShipSystem, salve, "wrap Thermal Salve while parking to shade".into()));
        }
        if backup.as_ref().is_some_and(|plan| should_cast_out_of_heat(&world.ws, plan)) {
            let why = format!("park cast to cold space ({reason})");
            tick.orders.push(order(ResourceSlot::CastSlot, ShipCommand::EscapeCast, why));
            return true;
        }
        let Some(shade) = world.place_to_rest(&self.options.limits) else {
            tick.orders.extend(stop(format!("park stop (no shade found: {reason})")));
            // The goals go on where there is none, unless someone has asked for this.
            self.seek_shade = None;
            return asked.is_some();
        };
        let here = world.snap.position.unwrap_or(world.ws.pos);
        let dist = norm(sub(shade, here));
        let query = DetourQuery {
            solar_system_id: world.snap.solar_system_id,
            from: here,
            to: shade,
            ship_radius_m: world.ws.ship_radius_m.max(28.0),
            surroundings: None,
        };
        let detour = self.options.detour_hook.as_ref().and_then(|hook| hook.query(&query).ok());
        let (point, go_around) = match detour {
            Some(DetourReply::LeapVia { point }) => (point, false),
            Some(DetourReply::RockPath { waypoints }) if !waypoints.is_empty() => (waypoints[0], false),
            _ => (shade, true),
        };
        let activate_leap = should_use_leap(world, dist);
        let fly = ShipCommand::FlyToPoint {
            point,
            distance: SHADE_GAP_M,
            go_around: go_around && !activate_leap,
            activate_leap,
            into_shade: point == shade,
        };
        let why = format!("park fly to shade ({dist:.0} m, {reason})");
        tick.orders.push(order(ResourceSlot::HullMotion, fly, why));
        true
    }

    /// Stops a ship whose throttle opens though nobody flies it. A ship that has lost its shade goes back in.
    async fn hold_place(&mut self, tick: &mut Tick) {
        let (snap, ship) = (&tick.world.snap, &mut self.ship);
        let is_flown = self.escape.active || ship.leap.is_some() || tick.orders.iter().any(|win| win.resource.moves_ship());
        let Some(throttle) = snap.throttle.filter(|_| !is_flown && !tick.world.is_held_still()) else { return };
        if throttle == 0.0 {
            ship.flown_by_hand = false;
            if snap.speed < 1.0 && snap.external_k < CRAFT_VERIFIED_SHADE_K {
                ship.rested_in_shade = true;
            } else if !snap.is_shaded(self.options.limits.sunlit_k) && std::mem::take(&mut ship.rested_in_shade) {
                self.seek_shade = Some("the ship has lost its shade".into());
            }
            return;
        }
        // Windows names none for a moment while another comes to the front, and the next look tells more.
        let is_in_front = self.client.is_in_front();
        ship.flown_by_hand |= is_in_front == Some(true);
        let is_leaping = snap.max_speed.is_some_and(|mps| mps > LEAPING_MPS);
        if ship.flown_by_hand || is_leaping || is_in_front.is_none() {
            ship.rested_in_shade = false;
            return;
        }
        let input = self.client.call("get_flight_input", json!({})).await.unwrap_or_default();
        if input["guided"]["flight"].is_string() {
            ship.rested_in_shade = false;
        } else if input["throttle"].as_f64().is_some_and(|throttle| throttle != 0.0) {
            let why = format!("stop: another window is in front, and the throttle is open ({throttle:.4}) without an order");
            tick.orders.push(own_order("P1:hold", ResourceSlot::HullMotion, ShipCommand::Stop, why));
        }
    }

    /// Watches the fuel outside of an escape: brings back the ship's power, refuels from the hold, tells when it gets
    /// short, and prints more in the background before it does. `gmind run` leaves that to its mission.
    fn watch_fuel(&mut self, tick: &mut Tick) {
        let is_watched = self.daemon.is_some() && !self.escape.active;
        let Some(fuel_kg) = tick.world.snap.fuel.filter(|_| is_watched) else { return };
        self.refuel(fuel_kg, tick);
        if let Some(headroom) = tick.headroom.take() {
            self.log_headroom(&headroom);
            if self.options.overlay.fuel.effective_auto_print() {
                self.print_fuel(&headroom, tick);
            }
        }
    }

    fn refuel(&mut self, fuel_kg: f64, tick: &mut Tick) {
        let order = |command, reason| own_order("P1:fuel_guard", ResourceSlot::ShipSystem, command, reason);
        let cargo_kg = self.polls.cached_cargo_fuel_kg().filter(|kg| *kg > 0.0);
        let last = self.ship.fuel.refuel_tick;
        if !tick.world.ws.ship_powered && fuel_kg > 10.0 {
            let why = format!("restore ship power (fuel={fuel_kg:.0} kg, ship_powered=false)");
            tick.orders.push(order(ShipCommand::SetShipPower { powered: true }, why));
            self.options.log_decision("fuel_guard", json!({"action": "power_on", "fuel_kg": fuel_kg}));
        } else if let Some(cargo_kg) = cargo_kg
            && fuel_kg < FUEL_GUARD_LOW_KG
            && (last == 0 || self.ticks.saturating_sub(last) >= 10)
        {
            self.ship.fuel.refuel_tick = self.ticks;
            let why = format!(
                "auto-refuel bays ({fuel_kg:.0} kg < {FUEL_GUARD_LOW_KG:.0} kg; {cargo_kg:.0} kg fuel in cargo)"
            );
            let step = Box::new(Step::Refuel { amount: None, fuel_type: None, floor_kg: None, to_kg: None });
            tick.orders.push(order(ShipCommand::ExecuteStep { step, known_wrecks: Vec::new(), drill_reach_m: None }, why));
            let what = json!({"action": "refuel", "fuel_kg": fuel_kg, "cargo_fuel_kg": cargo_kg});
            self.options.log_decision("fuel_guard", what);
        }
    }

    /// Whether no mission has anything to do with the ship but to wait.
    fn rests(&self, solar_system_id: u64) -> bool {
        let waits = |goal: &ActiveGoal| {
            matches!(current_step(&goal.goal), Some(GoalKind::WaitUntil { .. } | GoalKind::RechargeCap { .. }))
        };
        want_ship(&self.state.goals, solar_system_id).next().is_none_or(waits)
    }

    /// Has [Debris refined](crate::refine) at rest. During a step the work beside it sees to that.
    fn watch_debris(&mut self, tick: &mut Tick) {
        let rests = self.rests(tick.world.snap.solar_system_id) && !self.escape.active;
        if rests && self.ship.refusals.allow_a_try() && let Some(hold) = self.polls.cached_cargo() {
            tick.orders.extend(refining(&self.state, &tick.world.industry, hold));
        }
    }

    /// Has the pilot take an inoculation once Corruption injures the shell. During a step its own looks see to that.
    fn watch_shell(&mut self, tick: &mut Tick) {
        let world = &tick.world;
        if world.ws.psyche_inoculations == 0 || !wants_inoculation(&world.snap) {
            return;
        }
        let why = format!("Corruption injures the pilot's shell, which has {:.0} points by now", world.snap.shell_points);
        let command = ShipCommand::UseConsumable { type_name: INOCULATION.into() };
        let order = own_order("P0:shell", ResourceSlot::ShipSystem, command, why);
        // An escape goes on beside it.
        tick.orders.push(CommandProposal { priority: 0, ..order });
    }

    /// Has the hull repaired at rest, between two steps and during an escape. During a step its own looks see to that.
    /// Stops a unit that was left on, since every run takes fuel, also with a whole hull.
    fn watch_hull(&mut self, tick: &mut Tick) {
        // A Leap has to be let go of on time.
        if self.signals.needs_answers() || tick.world.ws.docked {
            return;
        }
        let Some(abilities) = self.polls.cached_abilities() else { return };
        let snap = &tick.world.snap;
        let (command, why) = if wants_repair(snap) && idle_repair_unit(abilities).is_some() {
            (ShipCommand::RepairHull, format!("repair {:.0} points of hull damage", snap.hull_damage))
        } else if !is_damaged(snap)
            && self.ticks.is_multiple_of(STOP_REPAIR_TICKS)
            && let Some(unit) = running_repair_unit(abilities)
        {
            (ShipCommand::StopRepair { module_id: unit.clone() }, "the repair unit runs with a whole hull".to_string())
        } else {
            return;
        };
        tick.orders.push(own_order("P1:repair", ResourceSlot::RepairUnit, command, why));
        // The next look has to tell whether the unit runs now.
        self.polls.forget_abilities();
    }

    /// Switches the gun on while a player could attack the ship, so that it can fight back, and off again afterwards, and
    /// every gun off while the ship rests.
    async fn watch_gun(&mut self, tick: &mut Tick) {
        // The weapon to fight with shows only in a look at the modules from after the switch, which takes the game a
        // moment. The switch may also have come during a step.
        let switched = self.options.gun_power.switched();
        if switched != self.ship.gun_switched {
            self.ship.gun_switched = switched;
            self.forget_modules();
        } else if switched.is_some_and(|(at, on)| on && at.elapsed() < GUN_SHOWS) && self.ship.fitted.weapon_id.is_none() {
            self.polls.invalidate_modules();
        }
        // A Leap has to be let go of on time, and a docked ship fights nobody.
        if self.signals.needs_answers() || tick.world.ws.docked {
            return;
        }
        let snap = &tick.world.snap;
        let drills = self.state.goals.iter().any(|goal| flies_drill(&goal.goal));
        let rests = snap.speed < CRAFT_PARKED_SPEED_MPS && !self.escape.active && snap.aggressors.is_empty();
        let Some(switch) = gun_switch(self.client, snap, &self.options, Some(Duty { rests, drills })).await else { return };
        let command = ShipCommand::SwitchGun { module_ids: switch.module_ids, online: switch.online };
        // Of the safety, since an escape keeps every other order off the gun, and the ship has to be able to fight
        // back where it would leave otherwise.
        let goal_id = "P0:gun".into();
        tick.orders.push(CommandProposal { priority: 0, goal_id, resource: ResourceSlot::MinerOrWeapon, command, reason: switch.why });
    }

    /// Logs the fuel every few minutes and when it falls below what the way home takes. Of that, or of less than the next
    /// cast takes, it tells the hooks once, and so it does of less than the reserve.
    fn log_headroom(&mut self, headroom: &FuelHeadroom) {
        let watch = &mut self.ship.fuel;
        let is_due = watch.was_below_bingo != Some(headroom.below_bingo)
            || watch.logged.is_none_or(|at| at.elapsed() >= FUEL_HEADROOM_LOG_INTERVAL);
        if is_due {
            (watch.logged, watch.was_below_bingo) = (Some(Instant::now()), Some(headroom.below_bingo));
            self.options.log_decision("fuel_headroom", json!(headroom));
        }
        let reserve_kg = self.options.overlay.fuel.effective_reserve_kg();
        let has_kg = headroom.total_fuel_kg;
        let is_low = [has_kg < reserve_kg, headroom.below_bingo || has_kg < FUEL_CAST_RESERVE_KG];
        let was_low = std::mem::replace(&mut watch.was_low, is_low);
        let told = [
            ("reserve_low", "ready and producible fuel together are below the reserve"),
            ("fuel_low", "total ready + producible fuel headroom below trip-home bingo floor"),
        ];
        for (_, (event, reason)) in told.into_iter().enumerate().filter(|(i, _)| is_low[*i] && !was_low[*i]) {
            let payload = json!({
                "fuel_kg": headroom.bay_fuel_kg,
                "cargo_fuel_kg": headroom.cargo_dfuel_kg,
                "ready_fuel_kg": headroom.ready_fuel_kg,
                "producible_dfuel_kg": headroom.producible_dfuel_kg,
                "total_fuel_kg": headroom.total_fuel_kg,
                "trip_home_kg": headroom.trip_home_kg,
                "escape_reserve_kg": headroom.escape_reserve_kg,
                "reserve_kg": reserve_kg,
                "bingo_floor_kg": headroom.bingo_floor_kg,
                "total_casts": headroom.total_casts,
                "casts_above_bingo": headroom.casts_above_bingo,
                "reason": reason,
            });
            self.options.log_decision(event, payload.clone());
            self.tell_hooks(event, &payload);
        }
    }

    /// Collects the fuel that the Emergency Printer has made, or starts the next print of it.
    fn print_fuel(&mut self, headroom: &FuelHeadroom, tick: &mut Tick) {
        let Some(slot) = tick.world.find_printer(FUEL_PRINTER) else { return };
        let machine_key = format!("type:{}", slot.type_name.to_ascii_lowercase());
        let order = |command, reason| own_order("P1:fuel_print", slot.resource(), command, reason);
        let watch = &mut self.ship.fuel;
        let own_print = watch.print.as_ref().filter(|(machine, _)| *machine == machine_key).map(|(_, recipe)| *recipe);
        let is_fuel = |recipe: &u64| [RECIPE_FIELD_FUEL_ID, RECIPE_OXIDISER_ID].contains(recipe);
        let recipe = own_print.or_else(|| self.state.active_jobs.get(&machine_key).copied().filter(is_fuel));
        match (&slot.state, recipe, headroom.recommended_print) {
            (IndustryJobState::Ready, Some(recipe_id), _) => {
                let why = format!("collect pre-emptive fuel print (recipe {recipe_id})");
                tick.orders.push(order(ShipCommand::CollectCraft { machine_key, recipe_id, fit: false }, why));
            }
            (IndustryJobState::Idle, _, Some(print))
                if watch.print_tick == 0 || self.ticks.saturating_sub(watch.print_tick) >= 10 =>
            {
                watch.print_tick = self.ticks;
                let (recipe_id, runs) = (print.recipe_id(), print.runs());
                let what = json!({
                    "machine": machine_key,
                    "recipe_id": recipe_id,
                    "runs": runs,
                    "ready_fuel_kg": headroom.ready_fuel_kg,
                    "preemptive_trigger_kg": headroom.preemptive_trigger_kg,
                    "oxidiser_units": headroom.oxidiser_units,
                    "combustible_kg": headroom.combustible_kg,
                    "electrolysis_kg": headroom.electrolysis_kg,
                });
                self.options.log_decision("fuel_print", what);
                let why = format!(
                    "pre-emptive fuel print r{recipe_id} x{runs} (ready {:.0} kg < trigger {:.0} kg)",
                    headroom.ready_fuel_kg, headroom.preemptive_trigger_kg
                );
                let start = ShipCommand::StartCraft { machine_key, recipe_id, runs, keep: Vec::new() };
                tick.orders.push(order(start, why));
            }
            _ => {}
        }
    }

    /// Drops every flight of a ship that cannot move. The game would refuse it, so in danger the ship stays, as behind its
    /// shield.
    fn hold_if_stuck(&mut self, tick: &mut Tick) {
        let mut stays = "";
        if tick.world.is_held_still() {
            let orders = tick.orders.len();
            tick.orders.retain(|order| order.resource != ResourceSlot::HullMotion);
            if tick.orders.len() < orders {
                (stays, self.escape.last_escape_fly) = ("the ship cannot move and stays where it is", None);
            }
        }
        self.client.log_change("held_still", stays, json!({"reason": stays}));
    }

    // ---- P2 and on: the goals ----

    /// Checks what the missions require whose turn it is. One that lacks something waits for the missions before it, which
    /// may make or fit it, and is given up after them.
    async fn check_requirements(&mut self, world: &ArbiterWorld) {
        let system = world.snap.solar_system_id;
        let first = want_ship(&self.state.goals, system).next().map(|goal| goal.id.clone());
        let (mut is_first, mut failed) = (true, None);
        for goal in &mut self.state.goals {
            // While it waits, the readings at hand tell when it is worth asking.
            let seems_met = || {
                let (modules, cargo) = self.polls.cached_modules().zip(self.polls.cached_cargo())?;
                Some(what_is_lacking(&goal.requires, modules, cargo, world.snap.fuel?).is_none())
            };
            let is_its_turn = !goal.needs_ship() || first.as_ref() == Some(&goal.id);
            if !goal.requires.is_empty() && is_its_turn && (is_first || seems_met() == Some(true)) {
                match check_requirements(self.client, &goal.requires).await {
                    Ok(()) => goal.requires = Requirements::default(),
                    Err(error) if is_first => failed = Some((goal.id.clone(), format!("{error:#}"))),
                    Err(_) => {}
                }
            }
            is_first &= goal.rests_until(Some(system)).is_some();
        }
        if let Some((goal_id, why)) = failed {
            self.fail_goal(&goal_id, &why, world.now_ms, world);
        }
    }

    /// Asks every goal for its orders, takes those that are done off the list, and books what one cannot do.
    fn ask_goals(&mut self, tick: &mut Tick) {
        let system = tick.world.snap.solar_system_id;
        let first = want_ship(&self.state.goals, system).next().map(|goal| goal.id.clone());
        let (mut done, mut failed) = (Vec::new(), None);
        let mut is_first = true;
        for (idx, goal) in self.state.goals.iter_mut().enumerate() {
            // The first mission has the ship also while it waits in the middle of its way, for a print or for charge,
            // because another one would leave the ship in another place.
            tick.world.ship_is_busy = goal.needs_ship() && first.as_ref() != Some(&goal.id);
            let told = match &mut self.outcome {
                Some(outcome) => {
                    let before = outcome.steps.len();
                    let told = outcome.tick(goal, &tick.world);
                    outcome.steps[before..].iter().for_each(|done| {
                        self.options.say(&format!("{}: {} is done.", done.mission, done.step));
                    });
                    told
                }
                None => goal.tick(&tick.world),
            };
            match told {
                GoalTick::Propose(_) if goal.takes_up(&self.state.next_rounds, system) => {}
                GoalTick::Propose(mut orders) => tick.orders.append(&mut orders),
                GoalTick::Done => done.push(idx),
                GoalTick::Blocked(_) => {}
                // The daemon has the time until it is allowed.
                GoalTick::Held(why) if self.daemon.is_some() => tick.held.push(format!("{}: {why}", goal.id)),
                GoalTick::Held(why) | GoalTick::Failed(why) if is_first => {
                    let refused = self.ship.machines_refused.clone().filter(|_| needs_only_a_machine(goal));
                    failed = Some((goal.id.clone(), refused.unwrap_or(why)));
                }
                // The missions before it may still fit what it lacks.
                GoalTick::Held(_) | GoalTick::Failed(_) => {}
            }
            is_first &= goal.rests_until(Some(system)).is_some();
        }
        if !done.is_empty() {
            for idx in done.into_iter().rev() {
                let told = retire(&mut self.state, idx, &mut self.status, &self.options);
                self.tell_hooks("stack_complete", &told);
            }
            self.save();
        }
        if let Some((goal_id, why)) = failed {
            self.fail_goal(&goal_id, &why, tick.world.now_ms, &tick.world);
            self.ship.machines_tick = 0;
        }
    }

    fn log_mode(&mut self, world: &ArbiterWorld) {
        let system = Some(world.snap.solar_system_id);
        let mode = if self.escape.active {
            "Escape"
        } else if self.state.goals.iter().any(|goal| goal.rests_until(system).is_none()) {
            "Mission"
        } else {
            "Rest"
        };
        if mode != self.logged.mode {
            self.options.log_decision("mode", json!({"from": self.logged.mode, "to": mode}));
            self.logged.mode = mode;
        }
    }

    // ---- The orders ----

    /// Carries out the order that wins each slot, one after the other.
    async fn act(&mut self, mut tick: Tick) -> Result<()> {
        // Orders need the lease, and the lease task to keep it. Without one the daemon starts a new session.
        let is_lost = self.heartbeat.is_lost() || (self.daemon.is_none() && !self.client.holds_lease());
        anyhow::ensure!(!is_lost, "the writer lease is no longer held");
        let mut winners = arbitrate(std::mem::take(&mut tick.orders), &tick.blocked_slots);
        let mut held = std::mem::take(&mut tick.held);
        winners.retain(|win| {
            let why = self.why_to_wait(win, &tick.world);
            held.extend(why.iter().map(|why| format!("{}: {why}", win.goal_id)));
            why.is_none()
        });
        // The distances and temperatures in a reason differ from tick to tick.
        let what: String = held.join("; ").chars().filter(|c| !c.is_ascii_digit()).collect();
        self.client.log_change("held", &what, json!({"goals": held}));
        // One mission alone keeps it to its end.
        let mut under_way = self.daemon.is_none() || !winners.is_empty();
        if under_way && !self.claim_lease().await {
            winners.clear();
        }
        self.flown |= winners.iter().any(|win| matches!(win.resource, ResourceSlot::HullMotion | ResourceSlot::CastSlot));

        // What cannot be done beside a step goes before the next one: a refuelling, what is to be fitted, and what the game
        // refused there, because only here does a refusal count, so that an order it never takes ends its goal. But a step
        // that has waited for the answer to one goes before another.
        let step_waits = std::mem::take(&mut self.step_waits);
        winners.sort_by_key(|win| {
            let is_to_fit = matches!(win.command, ShipCommand::CollectCraft { fit: true, .. });
            let not_beside = refuels(win) || is_to_fit || self.refused_beside.contains(&win.goal_id);
            (step_waits && takes_long(win), win.priority > 1 && !not_beside)
        });
        for win in winners {
            self.execute(win, &mut tick).await;
        }

        // While nothing is under way, other programs may act on the ship.
        let world = &tick.world;
        under_way |= self.escape.active && !world.is_held_still();
        under_way |= self.ship.leap.is_some() || self.is_order_out();
        under_way |= want_ship(&self.state.goals, world.snap.solar_system_id).next().is_some();
        if !under_way && self.client.holds_lease() {
            self.flown = self.flown && (world.ws.leaping || flight_end(self.client).await.is_none());
            if !self.flown {
                let _ = self.client.release().await;
            }
        }
        self.write_status();
        Ok(())
    }

    /// Why an order that takes long has to wait: the ship would not get away in time from the players around it, if it could
    /// give its next order only after the answer.
    fn why_to_wait(&self, win: &CommandProposal, world: &ArbiterWorld) -> Option<String> {
        if !takes_long(win) || world.is_held_still() {
            return None;
        }
        danger_meanwhile(&world.snap, &self.options.limits.arms, usual_s(win, self.polls.stacks()))
    }

    /// Claims the lease unless it is held. While another program has it, that one acts on the ship, and the next look
    /// decides anew.
    async fn claim_lease(&mut self) -> bool {
        if self.client.holds_lease() {
            return true;
        }
        let refused = self.client.try_claim(DAEMON_CONTROLLER_ID, DAEMON_LEASE_TTL_S).await.err();
        let why = refused.map(|error| format!("{error:#}")).unwrap_or_default();
        self.client.log_change("lease", &why, json!({"claimed": why.is_empty(), "error": why}));
        if !why.is_empty() {
            self.status.last_event = Some(format!("waiting to act: {why}"));
            self.escape.forget_orders();
        }
        why.is_empty()
    }

    /// Gives one order. If the game takes long to answer it, it goes on beside the loop. Any other is seen through, and what
    /// comes of it is booked.
    async fn execute(&mut self, win: CommandProposal, tick: &mut Tick) {
        let (takes_long, is_step) = (takes_long(&win), matches!(win.command, ShipCommand::ExecuteStep { .. }));
        // One such order at a time, and none beside a step from here: the loop books the answer, and a step keeps it from that.
        // The game's client would hold one to repair the hull back until then, and the loop with it.
        let is_repair = win.resource == ResourceSlot::RepairUnit;
        if self.is_order_out() && (takes_long || is_step || is_repair) {
            self.step_waits |= is_step && !takes_long;
            return;
        }
        // The game's client holds an order to fly back until such an order is answered, and a Leap has to be let go of on time.
        if takes_long && (self.ship.leap.is_some() || tick.is_out_of_date) {
            return;
        }
        if self.has_to_wait(&win, &tick.world).await {
            return;
        }
        let moves_ship = !takes_long && (is_step || matches!(win.resource, ResourceSlot::HullMotion | ResourceSlot::CastSlot));
        if moves_ship {
            self.ship.rested_in_shade &= matches!(win.command, ShipCommand::Stop);
            self.ship.flown_by_hand |= matches!(&win.command, ShipCommand::ExecuteStep { step, .. }
                if matches!(step.as_ref(), Step::Call { command, .. } if command == "set_throttle"));
            self.ordered_flight = None;
            if let Some(mut leap) = self.ship.leap.take() {
                leap.leg.release(self.client).await;
            }
        }
        log_order(&self.state.goals, &win, &self.options);
        // A daemon that is killed before the answer goes on from here.
        self.save();

        let mut options = self.options.clone();
        options.atlas = Some(self.atlas.clone());
        options.wreck_clock = self.state.wreck_clock.clone();
        options.limits.has_repair_unit = self.polls.cached_modules().is_some_and(has_repair_unit);
        // The stack file does not list the daemon's own orders and its way home, so not being in there must not
        // interrupt them.
        options.exempt_from_bingo |= win.goal_id == "bingo-home";
        if !options.exempt_from_bingo && !is_own(&win.goal_id) {
            options.active_goal_id = Some(win.goal_id.clone());
        }
        let goal = self.state.goals.iter().find(|goal| goal.id == win.goal_id);
        options.limits.stands_raiders = goal.is_some_and(|goal| stands_raiders(&goal.goal));
        options.limits.flees_locks = goal.is_some_and(|goal| flees_locks(&goal.goal));
        options.limits.spars_with = self.spars_with.clone();
        let parked_ok = active_step_parked_ok(&self.state.goals, tick.world.snap.solar_system_id);
        options.limits.parked_ok |= parked_ok.is_some();
        options.limits.parked_ok_limit = parked_ok;
        let kept = progress_of(&mut self.state.goals, &win.goal_id).map(|kept| kept.clone()).unwrap_or_default();
        options.progress = Arc::new(Progress::from(kept));
        let order = Order::new(win, options);
        if takes_long && let Ok(client) = self.client.beside().await {
            self.under_way.replace(Some(UnderWay::new(order, &tick.world, tick.base_hull, client)));
            return;
        }
        let ended = self.carry_out(&order, tick).await;
        tick.is_out_of_date |= takes_long || is_step;
        self.book(&order, &tick.world, ended).await;
    }

    /// Books what has come of an order that was given when the loop saw `world`.
    async fn book(&mut self, order: &Order, world: &ArbiterWorld, ended: Result<Value>) {
        let Order { win, options, before, started_ms } = order;
        // These can have taken the ship anywhere.
        if matches!(win.command, ShipCommand::ExecuteStep { .. } | ShipCommand::EscapeCast) {
            self.polls.forget_surroundings();
        }
        let so_far = options.progress.value();
        // A step that has come farther may fail as often as one that begins.
        if so_far != *before {
            self.failures.remove(&win.goal_id);
        }
        self.record_wrecks(&visits_by_then(&so_far), world.snap.solar_system_id);
        self.spars_with = spars_with(&so_far).or(self.spars_with.take());
        if let Some(kept) = progress_of(&mut self.state.goals, &win.goal_id) {
            *kept = so_far;
        }
        match ended {
            Ok(found) => self.book_success(win, &found, *started_ms, world).await,
            Err(error) => self.book_failure(win, &format!("{error:#}"), *started_ms, world),
        }
        self.save();
    }

    /// Whether an order to fly does not go out. An escape repeats it at every tick until the ship is there, and each one
    /// that goes out starts the flight anew. So it waits while the flight is under way, and when the next look has to
    /// find another place.
    async fn has_to_wait(&mut self, win: &CommandProposal, world: &ArbiterWorld) -> bool {
        let ShipCommand::FlyToPoint { point, distance, go_around, into_shade, .. } = win.command else {
            return false;
        };
        // An escape that Leaps on does so while the last Leap still coasts.
        let goes_on = |leap: &LeapUnderWay| leap.coasts && self.escape.leaps_on;
        if self.ship.leap.as_ref().is_some_and(|leap| leap.goal_id == win.goal_id && !goes_on(leap)) {
            return true;
        }
        let gap_m = distance.max(SAME_FLIGHT_M);
        // A ship that drifts along a shade on its way there keeps to where it was sent.
        let apart_m = |to: Vec3| if into_shade { world.ws.beside_shade_m(point, to) } else { norm(sub(point, to)) };
        let is_same = |(to, around): (Vec3, bool)| around == go_around && apart_m(to) <= gap_m;
        if !self.ordered_flight.is_some_and(is_same) {
            return false;
        }
        let Some(end) = flight_end(self.client).await else { return true };
        // The ship stands where it was to find shade, or gets no nearer, and is in the sun all the
        // same. So the next look has to find it another place.
        let is_over = end.starts_with("blocked") || end.starts_with("arrived");
        let finds_none = into_shade && is_over && !world.snap.is_shaded(self.options.limits.sunlit_k);
        // (the game calls a flight over while the ship still does up to 27 m/s)
        if finds_none && world.snap.speed < 1.0 {
            self.options.no_shade.add(self.client, Some(&win.goal_id), &world.snap, point, &end);
            self.escape.last_escape_fly = None;
        }
        finds_none
    }

    /// Sees an order through. A step of a goal can keep this loop for minutes, and the machines go on meanwhile.
    async fn carry_out(&mut self, Order { win, options, .. }: &Order, tick: &mut Tick) -> Result<Value> {
        let is_of_goal = matches!(win.command, ShipCommand::ExecuteStep { .. }) && options.active_goal_id.is_some();
        // The step has this connection to itself until it ends.
        let other = if is_of_goal { self.client.beside().await.ok() } else { None };
        let step = execute_arbiter_command(self.client, &tick.world, &win.command, tick.base_hull, options);
        let step = Box::pin(step);
        if !is_of_goal {
            return step.await;
        }
        let work = MachineWork {
            state: &mut self.state,
            failures: &mut self.failures,
            slots: &mut self.ship.machines,
            stack: &mut self.stack,
            status: &mut self.status,
            outcome: self.outcome.as_mut(),
            flying: &win.goal_id,
            world: &tick.world,
            wants_fuel: tick.wants_fuel,
            refusals: &mut self.ship.refusals,
            options: &self.options,
            signals: &self.signals,
            stacks: self.polls.stacks(),
        };
        let flown = Box::pin(work.beside(step, other.as_ref())).await;
        self.refused_beside = flown.refused;
        self.under_way.replace(flown.under_way);
        for done in &flown.done {
            self.tell_hooks("stack_complete", done);
        }
        flown.step
    }

    async fn book_success(&mut self, win: &CommandProposal, found: &Value, started_ms: u64, world: &ArbiterWorld) {
        let options = &self.options;
        self.failures.remove(&win.goal_id);
        if is_for_machine(win) {
            self.polls.forget_hold();
        }
        if win.goal_id == REFINING {
            self.ship.refusals.note(false);
        }
        if let Some(outcome) = &mut self.outcome {
            outcome.found(&win.goal_id, found);
        }
        match &win.command {
            ShipCommand::CollectCraft { machine_key, .. } => {
                self.ship.fuel.print.take_if(|(machine, _)| machine == machine_key);
                book_craft(&mut self.state, &mut self.ship.machines, win, found, options);
            }
            ShipCommand::StartCraft { machine_key, recipe_id, .. } => {
                if win.goal_id == "P1:fuel_print" {
                    self.ship.fuel.print = Some((machine_key.clone(), *recipe_id));
                }
                book_craft(&mut self.state, &mut self.ship.machines, win, found, options);
            }
            ShipCommand::FlyToPoint { point, distance, activate_leap: true, into_shade, .. } => {
                if let Some(id) = world.fitted_leap_id.clone() {
                    let is_attacked = !world.snap.aggressors.is_empty();
                    let leg = if self.escape.leaps_on || close_armed_attacker_needs_leap_first(&world.ws, is_attacked) {
                        LeapLeg::away(self.client, id, *point, &self.options).await
                    } else if *into_shade {
                        let leap_mps = world.ws.ship_params.leap_speed_mps;
                        LeapLeg::into(self.client, id, *point, leap_mps, &self.options).await
                    } else {
                        LeapLeg::toward(self.client, id, *point, *distance, &self.options).await
                    };
                    let leap = LeapUnderWay { goal_id: win.goal_id.clone(), leg, coasts: false, due: Instant::now() };
                    self.ship.leap = leap.look(self.client, options).await;
                }
            }
            ShipCommand::FlyToPoint { point, go_around, .. } => self.ordered_flight = Some((*point, *go_around)),
            ShipCommand::SetShipPower { powered: true } => {
                self.polls.invalidate_modules();
                (self.ship.fitted.leap_id, self.ship.fitted.miner_id) = (None, None);
            }
            ShipCommand::SwitchGun { module_ids, online } => {
                self.options.gun_power.note(module_ids, *online);
                options.log_decision("gun_power", json!({"online": online, "reason": win.reason, "guns": module_ids.len()}));
            }
            ShipCommand::UseConsumable { type_name } if type_name.eq_ignore_ascii_case("Thermal Salve") => {
                let what = json!({"goal_id": win.goal_id, "type": type_name, "reason": win.reason});
                options.log_decision("salve", what);
            }
            ShipCommand::EscapeCast => {
                self.escape.from_a_player = false;
                sync_recent_escape_points(&mut self.state);
                self.save();
            }
            ShipCommand::ExecuteStep { step, .. } if step.repeats() => {
                let system = world.snap.solar_system_id;
                book_round(&mut self.state, &win.goal_id, Ok(found), started_ms, system, options);
                self.status.last_event = Some(format!("round_done: {}", win.goal_id));
                self.save();
            }
            ShipCommand::ExecuteStep { .. } => mark_one_shot_goal_completed(&mut self.state.goals, &win.goal_id),
            _ => {}
        }
    }

    /// Books an order that failed.
    fn book_failure(&mut self, win: &CommandProposal, error: &str, started_ms: u64, world: &ArbiterWorld) {
        if matches!(win.command, ShipCommand::EscapeCast) {
            self.escape.note_cast_failed(world.now_ms);
        }
        // The machine can have a job that somebody else has started.
        if is_for_machine(win) {
            self.ship.machines_tick = 0;
        }
        if win.goal_id == REFINING {
            self.ship.refusals.note(true);
            self.options.log_decision("craft_refused", json!({"goal_id": win.goal_id, "error": error}));
        }
        // An aimed gun that cannot fire now will not before the escape ends.
        if matches!(win.command, ShipCommand::EngageTarget { .. }) && world.fitted_weapon_aimed {
            self.escape.gun_out = true;
        }
        if !is_own(&win.goal_id) {
            self.fail_goal(&win.goal_id, error, started_ms, world);
        }
    }

    /// Books that a goal has failed. It gets another try, unless that cannot go better.
    fn fail_goal(&mut self, goal_id: &str, error: &str, started_ms: u64, world: &ArbiterWorld) {
        // The next look at the stack file takes one off that is no longer in it, or has done so while its order was out.
        let is_removed = error.contains("removed from stack manifest");
        let is_gone = is_removed || !self.state.goals.iter().any(|goal| goal.id == goal_id);
        if is_gone || [stop_requested, swap_requested, park_requested].iter().any(|to| self.is_asked(*to).is_some()) {
            return;
        }

        let before = self.failures.remove(goal_id);
        let attempts = before.as_ref().map_or(1, |last| last.attempts + 1);
        let failure = GoalFailure {
            attempts,
            started_ms,
            error: error.to_owned(),
            changes: self.signals.changes.load(Ordering::Acquire),
            position: world.snap.position,
        };
        let repeats = before.is_some_and(|last| failure.repeats(&last));
        self.failures.insert(goal_id.to_owned(), failure);
        self.options.log_decision("goal_error", json!({"goal_id": goal_id, "attempt": attempts, "error": error}));

        let tells_of = |texts: &[&str]| texts.iter().any(|text| error.contains(text));
        let is_short_of_fuel = tells_of(&[BINGO_FUEL]);
        let is_fatal = is_short_of_fuel
            || tells_of(&[
                "invalid_params",
                "-32602",
                "refuel loaded 0 kg across",
                "cast destination unreachable",
                "cast split refused",
                "cast quote refused",
                "no harvestable",
                UNMET,
                NO_TARGET,
                CAUGHT_BY_OTHERS,
                LEFT_BEHIND,
            ]);
        if !is_fatal && !repeats && attempts < MAX_GOAL_CONSECUTIVE_FAILURES {
            return self.options.say(&format!("{goal_id}: this did not work and is tried again: {error}"));
        }
        if leave_lookout(&mut self.state.goals, goal_id, error, &self.options) {
            self.failures.remove(goal_id);
            return self.save();
        }

        let way_home = |goals: &[ActiveGoal]| goals.iter().find(|goal| goal.id == goal_id)?.way_home();
        let home = way_home(&self.state.goals);
        let system = world.snap.solar_system_id;
        let comes_back = book_round(&mut self.state, goal_id, Err(error), started_ms, system, &self.options);
        let what = match home {
            Some(_) => "not_home",
            None if comes_back => "round_ended_early",
            None => "goal_failed",
        };
        self.status.last_event = Some(format!("{what}: {goal_id}: {error}"));
        self.failures.remove(goal_id);
        if !comes_back && let Some(at) = self.state.goals.iter().position(|goal| goal.id == goal_id) {
            let dropped = self.state.goals.remove(at);
            if let Some(outcome) = &mut self.outcome {
                outcome.give_up(&dropped, error);
            }
            self.state.remember(dropped);
        }
        self.save();
        if way_home(&self.state.goals).is_some() {
            return;
        }
        let mut payload = json!({
            "goal_id": goal_id,
            "attempts": attempts,
            "fatal_invalid_params": is_fatal,
            "same_failure_again": repeats,
            "error": error,
        });
        if let Some(home) = home {
            payload["distance_m"] = json!(world.snap.position.map(|here| norm(sub(home, here)).round()));
            self.options.say(&format!("{goal_id}: the ship did not get home: {error}"));
        }
        if home.is_some() || !comes_back {
            self.options.log_decision(what, payload.clone());
            self.tell_hooks(what, &payload);
        }
        if self.daemon.is_none() {
            return;
        }
        if is_short_of_fuel {
            self.tell_hooks("bingo_fuel", &payload);
            self.queue_way_home(goal_id, error);
        }
        if !world.snap.is_shaded(self.options.limits.sunlit_k) {
            self.seek_shade = Some(format!("post-failure shade seek ({goal_id})"));
        }
    }

    /// Sends the ship home, in the way that the overlay's fuel policy names, because `goal_id` lacks the fuel to go on.
    fn queue_way_home(&mut self, goal_id: &str, error: &str) {
        let policy = &self.options.overlay.fuel;
        if self.state.goals.iter().any(|goal| goal.id == "bingo-home") {
            return;
        }
        let (way, sha, steps, what) = if policy.uses_route_home() {
            let step = Step::GoHome { system_id: None, system_name: None, point: None, refuel: true, shade: true };
            let note = Some("route-aware bingo-fuel return home".into());
            let what = json!({
                "triggered_by_goal": goal_id,
                "mode": "route",
                "home_system_id": policy.home_system_id,
                "home_system_name": policy.home_system_name,
                "home_point": policy.home_point,
                "error": error,
            });
            let steps = vec![MissionStep { step, note, risk: RiskOverrides::default() }];
            ("route".to_owned(), "route".to_owned(), steps, what)
        } else {
            let path = policy.home_mission.clone().unwrap_or_default();
            let mission = match policy.load_home_mission() {
                Ok(Some(mission)) => mission,
                Ok(None) => return,
                Err(refused) => {
                    let what = json!({"home_mission": path, "error": format!("{refused:#}")});
                    return self.options.log_decision("bingo_home_error", what);
                }
            };
            let sha = mission_sha256(&mission).unwrap_or_default();
            let what = json!({"triggered_by_goal": goal_id, "home_mission": path, "error": error});
            (path, sha, mission.steps, what)
        };
        let Some(goal) = mission_to_active_goal("bingo-home", 1, &sha, &steps) else { return };
        self.state.goals.push(goal);
        self.state.goals.sort_by_key(|goal| goal.priority);
        self.save();
        self.status.last_event = Some(format!("bingo_home_queued: {way}"));
        self.options.log_decision("bingo_home_queued", what);
    }

    /// Waits for the next tick, or for an event that calls for one at once.
    /// Waits for the next tick, and while fight-back shoots at a ship, looks at it meanwhile on a connection of its own.
    async fn wait_until(&mut self, tick_ends: Instant) {
        let leap = self.ship.leap.take();
        let flees = leap.as_ref().is_some_and(LeapUnderWay::flees);
        let fights = self.options.fight_track.watched().is_some();
        if !fights {
            self.fight_link = None;
        } else if self.fight_link.is_none() {
            self.fight_link = self.client.beside().await.ok();
        }
        self.take_helm(leap.is_some()).await;
        let fight = self.fight_link.as_mut().map(|link| (&*self.options.fight_track, link));
        let helm = self.fight_helm.as_mut().map(|(_, helm, link)| (helm, link));
        self.ship.leap = wait_for_tick(tick_ends, leap, fight, helm, &self.signals, self.client, &self.options).await;
        self.escape.has_fled |= flees && self.ship.leap.is_none();
    }

    /// Takes the helm for the moves that fire-back asked for at this tick, where no Leap of the daemon's flies, and lets go
    /// of it once fire-back no longer asks. Moves that the helm cannot fly leave the rest of the fight to the rules without
    /// moves.
    async fn take_helm(&mut self, leaps: bool) {
        let Some((_, moves)) = self.options.fight_track.take_moves().filter(|_| !leaps) else {
            return self.release_helm(leaps).await;
        };
        if self.fight_helm.as_ref().is_some_and(|(flown, ..)| *flown == moves) {
            return;
        }
        self.release_helm(false).await;
        let helm = match helm::strategy(&moves.lines) {
            Ok(_) if self.fight_link.is_none() => Err(anyhow::anyhow!("the helm sees by fire-back's looks, which have no connection")),
            Ok(strategy) => helm_of(self.client, strategy, moves.reach_m).await,
            Err(err) => Err(err),
        };
        let helm = match helm {
            Ok(helm) => self.client.beside().await.map(|link| (helm, link)).map_err(|err| err.context("the helm needs a connection of its own")),
            Err(err) => Err(err),
        };
        match helm {
            Ok((helm, link)) => self.fight_helm = Some((moves, helm, link)),
            Err(err) => {
                // The fight goes on by the rules without moves.
                if let Some((_, _, refused)) = &mut self.fight_draw {
                    *refused = true;
                }
                let refused = json!({"strategy": moves.name, "moves": moves.lines, "error": format!("{err:#}")});
                self.options.log_decision("fight_moves_refused", refused);
            }
        }
    }

    /// Logs what of `policy`'s strategies and moves its load left out, as the ship cannot fly it.
    fn log_left_out(&self, policy: &DuelPolicy) {
        if !policy.refused_strategies.is_empty() || !policy.refused_moves.is_empty() {
            let left_out = json!({"strategies": policy.refused_strategies, "pilots": policy.refused_moves});
            self.options.log_decision("duel_moves_refused", left_out);
        }
    }

    /// Lets go of the helm of a fight by a pilot's strategy before anything else flies the ship, once the escape no longer
    /// fights by it, so that what flies it next finds the keys at rest. Its Leap stays on where the escape flies by one.
    async fn free_ship_for_escape(&mut self, tick: &Tick) {
        if self.fight_helm.is_none() {
            return;
        }
        let ordered = |is: fn(&ShipCommand) -> bool| tick.orders.iter().any(|order| order.goal_id == "P0:safety" && is(&order.command));
        if ordered(|command| matches!(command, ShipCommand::EngageTarget { .. })) && fight_moves(&tick.world).is_some() {
            return;
        }
        let keeps_leap = ordered(|command| matches!(command, ShipCommand::FlyToPoint { activate_leap: true, .. }));
        self.release_helm(keeps_leap).await;
    }

    /// Lets go of the helm of a fight, and logs how the ship moved by it round each attacker.
    async fn release_helm(&mut self, keeps_leap: bool) {
        let Some((moves, mut helm, mut link)) = self.fight_helm.take() else {
            return;
        };
        helm.release(&mut link, keeps_leap).await;
        for mut record in std::mem::take(&mut helm.records) {
            record["strategy"] = json!(moves.name);
            self.options.log_decision("fight_moved", record);
        }
    }
}

/// A number from 0 to 1 that nobody can foretell.
fn roll() -> f64 {
    let mut bytes = [0u8; 8];
    getrandom::getrandom(&mut bytes).expect("the system gives random bytes");
    (u64::from_le_bytes(bytes) >> 11) as f64 / (1_u64 << 53) as f64
}

/// Waits for the next event, at most until `tick_ends`. A Leap under way gets its looks on time
/// meanwhile, and the wait ends when it is over. While fight-back watches a ship, it looks at it as well, on a
/// connection of its own, and the `helm` of a fight by a strategy steers by each look and gives its orders on another. It
/// lets go of its Leap in time for a gun that may fire at the next tick.
async fn wait_for_tick(
    tick_ends: Instant,
    mut leap_leg: Option<LeapUnderWay>,
    mut fight: Option<(&FightTrack, &mut impl GhostClient)>,
    mut helm: Option<(&mut Helm, &mut impl GhostClient)>,
    signals: &EventSignals,
    client: &mut impl GhostClient,
    options: &RunOptions,
) -> Option<LeapUnderWay> {
    // Whether the target was within the guns' reach at the last look, which holds back the Leaps for them.
    let mut in_reach = true;
    loop {
        let steers = helm.is_some();
        let fight_due = fight.as_ref().and_then(|(track, _)| track.next_look(steers));
        let leap_due = leap_leg.as_ref().map(|leap| leap.due);
        let holds_from = tick_ends - HOLDS_BEFORE_TICK;
        let holds_due = helm.as_ref().filter(|(helm, _)| helm.leaps() && holds_from > Instant::now()).map(|_| holds_from);
        let due = [fight_due, leap_due, holds_due].into_iter().flatten().fold(tick_ends, Instant::min);
        let woken = signals.wait_or_timeout(due - Instant::now()).await;
        if woken || Instant::now() >= tick_ends {
            return leap_leg;
        }
        let is_due = |due: Option<Instant>| due.is_some_and(|due| due <= Instant::now());
        if let Some((track, link)) = fight.as_mut() {
            let seen = if is_due(fight_due) { track.look(&mut **link, steers).await } else { None };
            for slug in track.arrived() {
                options.log_decision("fight_slug", slug);
            }
            if let Some((helm, orders_link)) = helm.as_mut() {
                in_reach = seen.as_ref().map_or(in_reach, |(_, look, _)| norm(look.to_target) <= helm.reach_m());
                helm.fires = in_reach && track.holds_leaps(tick_ends, HOLDS_BEFORE_TICK);
                match seen {
                    Some((ball_id, look, velocity)) => {
                        helm.target_velocity = velocity;
                        let orders = helm.steer(&ball_id, &look, SHOT_MIN_CAP_MJ);
                        helm.give(&mut **orders_link, orders).await;
                    }
                    None if helm.leaps() && (helm.fires || helm.is_blind()) => helm.drop_leap(&mut **orders_link).await,
                    None => {}
                }
            }
        }
        if is_due(leap_due) {
            leap_leg = Some(leap_leg?.look(client, options).await?);
        }
    }
}

/// A Leap the daemon is flying.
struct LeapUnderWay {
    /// The goal it belongs to.
    goal_id: String,
    leg: LeapLeg,
    /// Whether the Leap has been let go of, and the ship only coasts.
    coasts: bool,
    /// When the leg wants its next look.
    due: Instant,
}

impl LeapUnderWay {
    /// Whether it takes the ship out of danger.
    fn flees(&self) -> bool {
        self.goal_id == "P0:safety"
    }

    /// Engages or releases the Leap when a look is due. `None` once the leg is over.
    async fn look(mut self, client: &mut impl GhostClient, options: &RunOptions) -> Option<Self> {
        if Instant::now() < self.due {
            return Some(self);
        }
        let state = self.leg.look(client).await;
        self.coasts = matches!(state, Ok(LegState::Coasting(_)));
        match state {
            Ok(LegState::Flying(wait) | LegState::Coasting(wait)) => {
                self.due = Instant::now() + wait;
                Some(self)
            }
            ended => {
                if let Ok(LegState::Refused(err)) = &ended {
                    options.log_decision("leap_activate_error", json!({"error": format!("{err:#}")}));
                }
                let never_left = ended.is_ok() && self.flees() && !self.leg.engaged();
                if let Some(signals) = options.signals.as_ref().filter(|_| never_left) {
                    signals.leap_refused.store(true, Ordering::Release);
                }
                self.leg.release(client).await;
                None
            }
        }
    }
}

/// Stops the client from drawing the game world, which it does again each time it starts, and returns whether it has. The
/// log has a refusal, and the ship can be flown either way.
async fn stop_drawing(client: &mut impl GhostClient) -> bool {
    match client.call("get_render_off", json!({})).await {
        Ok(reply) if reply["render_off"] == false => client.call("set_render_off", json!({"on": true})).await.is_ok(),
        told => told.is_ok(),
    }
}

fn record_recent_contact_pos(entries: &mut Vec<(Vec3, Instant)>, pos: Vec3, now: Instant) {
    if !pos.iter().all(|c| c.is_finite()) {
        return;
    }
    if let Some((_, ts)) = entries.iter_mut().find(|(p, _)| norm(sub(*p, pos)) < 5_000.0) {
        *ts = now;
        return;
    }
    entries.push((pos, now));
    if entries.len() > 32 {
        entries.remove(0);
    }
}

fn record_recent_escape_occluder(
    entries: &mut Vec<(String, Instant)>,
    occluder_id: String,
    now: Instant,
) {
    if occluder_id.is_empty() {
        return;
    }
    if let Some((_, ts)) = entries.iter_mut().find(|(id, _)| *id == occluder_id) {
        *ts = now;
        return;
    }
    entries.push((occluder_id, now));
    if entries.len() > 16 {
        entries.remove(0);
    }
}

fn sync_recent_escape_points(state: &mut ArbiterState) {
    let mut pts = recent_escape_points();
    if pts.len() > 8 {
        let drop_n = pts.len() - 8;
        pts.drain(0..drop_n);
    }
    state.recent_escape_points = pts;
}

fn goal_pending_harvest_info(goal: &GoalKind) -> Option<(String, f64)> {
    match goal {
        GoalKind::DelegatedStep { step, .. } => match step.as_ref() {
            Step::Harvest {
                kind,
                search_range_m,
                ..
            } => Some((
                kind.clone(),
                search_range_m.unwrap_or(crate::exec::harvest::DEFAULT_HARVEST_SEARCH_RANGE_M),
            )),
            _ => None,
        },
        GoalKind::Sequence { steps, cursor } => {
            steps.get(*cursor).and_then(goal_pending_harvest_info)
        }
        _ => None,
    }
}

fn pending_foreground_harvest_info(goals: &[ActiveGoal]) -> Option<(String, f64)> {
    goals
        .iter()
        .filter(|g| !g.background)
        .find_map(|g| goal_pending_harvest_info(&g.goal))
}

#[cfg(test)]
pub(crate) mod tests;
