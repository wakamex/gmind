//! What the daemon's loop (`session.rs`) works with: the goals, the escape, and the orders that they give.
//!
//! - A goal says at each tick what it wants from the world as it is then: `tick(&ArbiterWorld) -> GoalTick`. The same
//!   goes for the escape ([`EscapeMode`]), whose orders come before all others.
//! - [`arbitrate`] accepts at most one order for each [`ResourceSlot`], so that a flight and a print go on side by side
//!   and the more urgent of two flights wins.
//! - [`ArbiterState`] keeps in `daemon_state.json` only what cannot be seen in the game: the goals, the missions that are
//!   done, batch counts, and the jobs in the machines.

use crate::daemon::{DaemonStatus, now_ms};
use crate::duel::{DuelAction, DuelAssessment, DuelPolicy, InFightLensTracker, WhenAttacked, evaluate_duel_gate};
use crate::exec::combat::{FightMoves, SHOT_MIN_CAP_MJ, shoot_back};
use crate::exec::craft::{is_no_active_job_error, start_job};
use crate::exec::fit::fit_collected;
use crate::exec::leap::AT_REST_MPS;
use crate::exec::nav::{ensure_within_travel, order_flight};
use crate::exec::repair::repair_hull;
use crate::exec::shade::ways_into_shade;
use crate::exec::shell::use_item;
use crate::exec::wreck::{self, NextRound, found_by_then};
use crate::exec::wreck_clock::WreckClock;
use crate::guard::{
    LASER_KILL_RANGE_M, can_cast_away, cast_away, close_armed_attacker_needs_leap_first, far_escape_point,
    leaps_from_a_player, next_escape_seed, open_range_escape_point, place_aside, recent_escape_points,
    record_recent_escape_point, should_cast_for_escape, vary_away_escape_point,
};
use crate::mission::{Requirements, mission_sha256};
use crate::raid::cast_away_s;
use crate::resolve::SHADE_GAP_M;
use crate::runner::{FailedMission, RunOptions, StepOutcome, execute_step};
use crate::safety::{
    NearbyShipSummary, SafetyLimits, SafetySnapshot, company_in, ensure_certified, evaluate_backup_decision,
    players_in, stays_in_shade,
};
use crate::stack::{HotReloadEvent, StackedMission, load_stacked_missions_from_file};
use crate::step::{MissionStep, ModuleTarget, Right, Step};
use anyhow::{Context, Result};
use ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use ghost_world::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, BackupPlan, BackupPrimitive, ChainState, ProposedAction, RiskEnvelope,
    SafetyCalibration, SafetyContact, WorldState, chain, evaluate_safety_filter,
};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// A ship whose charge has not changed for so long gets no power. Over 168,000 looks at one that did, the reading stood
/// still for 25 s at most.
const CHARGE_STANDS_MS: u64 = 60_000;

/// The printer that the daemon makes fuel in.
pub(crate) const FUEL_PRINTER: &str = "type:emergency printer";

/// The last failure of a goal, to tell whether another try can go better.
pub(crate) struct GoalFailure {
    pub attempts: u32,
    /// When the last attempt began (Unix ms).
    pub started_ms: u64,
    pub error: String,
    /// `EventSignals::changes` at the time.
    pub changes: u64,
    pub position: Option<Vec3>,
}

impl GoalFailure {
    /// Whether this is the failure `before` over again, with the ship where it was and nothing new
    /// around it.
    pub(crate) fn repeats(&self, before: &Self) -> bool {
        let still = match (self.position, before.position) {
            (Some(now), Some(then)) => norm(sub(now, then)) < 100.0,
            _ => false,
        };
        // Reasons that pass with time, without anything the game tells us about.
        let passing = [
            "cooldown", "busy", "toohot", "notenoughenergy", "capacitor", "cannot cast now",
            "flightkeysheld", "control_", "loading", "in space", "timeout", "aborted", "preempted",
        ];
        let error = self.error.to_ascii_lowercase();
        still
            && self.changes == before.changes
            && self.error == before.error
            && !passing.iter().any(|reason| error.contains(reason))
    }
}

/// Exclusive ship-local resource slot arbitrated on each tick.
/// At most one command may claim each slot per tick.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "slot", rename_all = "snake_case")]
pub enum ResourceSlot {
    /// Guided movement, Leap engagement, stopping, docking, undocking.
    HullMotion,
    /// Mining beams and cutting lasers.
    MinerOrWeapon,
    /// Cast drive plotting, committing, and aborting.
    CastSlot,
    /// One onboard printer or refinery, keyed by module ID.
    Printer { key: String },
    /// Cargo loot, take, deposit, or transfer operations.
    CargoTransfer,
    /// Ship power, thermal/psyche consumables, hull rename.
    ShipSystem,
    /// The unit that repairs the hull. An order to it is answered at once, so not even an escape keeps it back.
    RepairUnit,
}

impl ResourceSlot {
    /// Whether an order in this slot can take the ship somewhere. The steps that loot fly to what they take.
    pub(crate) fn moves_ship(&self) -> bool {
        matches!(self, Self::HullMotion | Self::CastSlot | Self::CargoTransfer)
    }
}

/// Non-blocking single-tick command proposed by P0 safety or a prioritized goal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ShipCommand {
    Stop,
    SetShipPower {
        powered: bool,
    },
    CastAbort,
    CancelDocking,
    UseConsumable {
        type_name: String,
    },
    FlyToPoint {
        point: Vec3,
        distance: f64,
        go_around: bool,
        activate_leap: bool,
        /// Whether the ship is to find shade there.
        into_shade: bool,
    },
    DeactivateLeap,
    /// Emergency escape cast via `guard::cast_away` (300/200 Gm cold open space with auto-refuel,
    /// then safe atlas shades > 1 Gm, then `list_cast_targets`).
    EscapeCast,
    StartCraft {
        machine_key: String,
        recipe_id: u64,
        runs: u32,
        keep: Vec<String>,
    },
    CollectCraft {
        machine_key: String,
        recipe_id: u64,
        fit: bool,
    },
    StopMining,
    /// One run of the unit that repairs the hull.
    RepairHull,
    /// Has that unit stop at the end of its run.
    StopRepair {
        module_id: Value,
    },
    /// Defensive engagement (`lock_target` + `select_target` + `activate_module`), or with a weapon that the pilot
    /// aims, one shot along a lead when the weapon can fire (`fire_weapon`). Only emitted against an attacker that
    /// [`assess_live_duel`] chooses, when `when_attacked` in the overlay says to fight back and the
    /// [`DuelAssessment`] lets it.
    EngageTarget {
        target_ball_id: String,
        weapon_module_id: Value,
    },
    /// Switches guns on for a fight that may come, or off again afterwards.
    SwitchGun {
        module_ids: Vec<Value>,
        online: bool,
    },
    /// A step of a mission that takes the ship, see `runner::execute_step`.
    ExecuteStep {
        step: Box<Step>,
        /// The wrecks that a round leaves out.
        known_wrecks: Vec<String>,
        /// How far the targets of the `kite_drill` that comes after the step may be.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drill_reach_m: Option<f64>,
    },
}

/// One candidate command submitted to the arbiter for this tick.
#[derive(Debug, Clone, PartialEq)]
pub struct CommandProposal {
    /// Strict precedence: `0` = P0 Safety Shield, `1` = P1 Manual Stop, `2+` = mission priority + 1.
    pub priority: u8,
    pub goal_id: String,
    pub resource: ResourceSlot,
    pub command: ShipCommand,
    pub reason: String,
}

/// Result of evaluating one non-blocking goal against live `ArbiterWorld`.
#[derive(Debug, Clone, PartialEq)]
pub enum GoalTick {
    /// Zero or more non-blocking commands to submit to the arbiter on this tick.
    Propose(Vec<CommandProposal>),
    /// Goal is satisfied according to live world state (level-triggered completion).
    Done,
    /// Goal is waiting on a precondition (cooldown, busy printer, recharge) and yields free slots.
    Blocked(String),
    /// It has to wait for as long as what is around the ship, or the state of the ship, does not allow it.
    Held(String),
    /// The ship cannot do what the goal wants next.
    Failed(String),
}

/// Observed state of one onboard industry printer/refinery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndustryJobState {
    Idle,
    Running,
    Ready,
}

/// Live observed slot for one fitted printer/refinery.
#[derive(Debug, Clone, PartialEq)]
pub struct IndustrySlot {
    pub module_id: Value,
    pub type_name: String,
    pub state: IndustryJobState,
    /// Recipe of the job in the slot, if it holds one.
    pub recipe_id: Option<u64>,
    /// Whether it is a processor, which makes materials of ore and salvage, and online.
    pub is_refiner: bool,
}

impl IndustrySlot {
    /// What an order to this machine takes up, by whichever name it calls the machine.
    pub(crate) fn resource(&self) -> ResourceSlot {
        ResourceSlot::Printer { key: self.module_id.to_string() }
    }
}

/// Immutable canonical world snapshot built once at the start of every arbiter tick.
#[derive(Debug, Clone)]
pub struct ArbiterWorld {
    pub tick: u64,
    pub now_ms: u64,
    pub snap: SafetySnapshot,
    pub ws: WorldState,
    pub chain_state: ChainState,
    pub industry: HashMap<String, IndustrySlot>,
    pub fitted_leap_id: Option<Value>,
    pub fitted_miner_id: Option<Value>,
    pub fitted_weapon_id: Option<Value>,
    pub fitted_weapon_range_m: f64,
    /// Whether the pilot aims that weapon, which then fires with `fire_weapon`.
    pub fitted_weapon_aimed: bool,
    pub has_cast_gear: bool,
    pub craft_held_reason: Option<String>,
    /// Whether a step has the ship, so that a goal can only work the machines. What this says of the ship is from
    /// before that step.
    pub ship_is_busy: bool,
    pub active_duel_assessment: Option<DuelAssessment>,
}

/// Evaluates by `rule` whether the ship fights back against the active combat attacker (if any),
/// sharing one deterministic attacker-selection and Bayesian posterior update path between the
/// live arbiter loop and offline `wire_replay`. The attacker is a player whom the game has named in a hit on the
/// ship, and with [`WhenAttacked::Fight`] also a stranger who locks or attacks it. A lock is no attack yet: pilots
/// lock to look, to loot or by mistake.
pub fn assess_live_duel(
    policy: Option<&DuelPolicy>,
    rule: WhenAttacked,
    now_ms: u64,
    snap: &SafetySnapshot,
    ws: &WorldState,
    tracker: &InFightLensTracker,
) -> Option<DuelAssessment> {
    let under_combat = !snap.aggressors.is_empty()
        || ws.threats.under_active_fire
        || ws.threats.attacking_me
        || ws.threats.hull_damage_rose
        || tracker.last_attacker_display().is_some();
    if !under_combat {
        return None;
    }

    let has_attacked = |ship: &&NearbyShipSummary| {
        let is_locked_by_stranger = rule == WhenAttacked::Fight && !ship.friend && (ship.targeting_me || ship.attacking_me);
        !ship.npc && (tracker.was_hit_by(&ship.name) || is_locked_by_stranger)
    };
    let attackers: Vec<&NearbyShipSummary> = snap.all_players.iter().filter(has_attacked).collect();
    let ship_choice = attackers.iter().copied().min_by(|a, b| a.distance_m.total_cmp(&b.distance_m));

    let (attacker_name, attacker_ball_id, range_m) = if let Some(s) = ship_choice {
        let name = if !s.name.trim().is_empty() {
            Some(s.name.clone())
        } else {
            tracker.last_attacker_display().map(str::to_owned)
        };
        (name, Some(s.ball_id.clone()), s.distance_m)
    } else {
        let last = tracker.last_attacker_display()?;
        let fallback_range = ws.threats.nearest_player_m.unwrap_or(5_000.0);
        (Some(last.to_owned()), None, fallback_range)
    };

    let hull_frac =
        ((snap.hull_hp - snap.hull_damage).max(0.0) / snap.hull_hp.max(1.0)).clamp(0.0, 1.0);
    let hits = tracker.hits_for(attacker_name.as_deref());
    let mut duel = evaluate_duel_gate(policy, rule, now_ms, attacker_name.as_deref(), attacker_ball_id, hits, range_m, hull_frac);
    // The odds of a duel policy are for one against one, so a defence leaves two who have hit the ship, as it leaves where the
    // policy has no odds.
    let pilots = attackers.len();
    if rule == WhenAttacked::Defend && pilots > 1 && duel.gate_pass {
        (duel.gate_pass, duel.verdict, duel.action) = (false, "escape".into(), DuelAction::Escape);
        duel.reason = format!("{pilots} pilots have hit the ship, and the duel policy's odds are for one against one");
    }
    Some(duel)
}

/// The slot of a printer or refinery by its key, as [`ArbiterWorld::find_printer`] takes it.
pub(crate) fn find_slot<'a>(slots: &'a HashMap<String, IndustrySlot>, machine_key: &str) -> Option<&'a IndustrySlot> {
    if let Some(slot) = slots.get(machine_key) {
        return Some(slot);
    }
    let lower = machine_key.to_ascii_lowercase();
    if let Some(wanted_type) = lower.strip_prefix("type:") {
        return slots.values().find(|s| s.type_name.to_ascii_lowercase().contains(wanted_type));
    }
    if let Some(wanted_id) = lower.strip_prefix("id:") {
        return slots.values().find(|s| {
            s.module_id
                .as_u64()
                .map(|n| n.to_string())
                .or_else(|| s.module_id.as_str().map(str::to_owned))
                .is_some_and(|id| id == wanted_id)
        });
    }
    slots.values().find(|s| s.type_name.to_ascii_lowercase().contains(&lower))
}

impl ArbiterWorld {
    /// Whether the ship has power and cannot move, as while its Displacement Shield is up. It can still cast when only
    /// its engine is offline.
    pub(crate) fn is_held_still(&self) -> bool {
        self.ws.ship_powered && self.snap.cannot_move()
    }

    /// Whether a cast could take the ship away.
    fn can_cast_away(&self) -> bool {
        can_cast_away(&self.ws, self.has_cast_gear) && !self.is_held_still()
    }

    /// Whether a player has the ship in reach, or could have it before a cast that is ordered now has taken it away.
    fn is_reached_before_a_cast(&self, limits: &SafetyLimits) -> bool {
        let players = players_in(&self.ws, &self.snap);
        let comes_in_s = |place| limits.arms.first_comes_in_s(&players, self.ws.pos, place);
        comes_in_s(self.ws.pos) == 0.0 || comes_in_s(self.ws.rests()) < cast_away_s(self.snap.since_landing_s)
    }

    /// Looks up a fitted printer/refinery by normalized machine key (`type:<name>` or `id:<id>`).
    pub fn find_printer(&self, machine_key: &str) -> Option<&IndustrySlot> {
        find_slot(&self.industry, machine_key)
    }

    /// The nearest shade that the ship knows of.
    pub fn nearest_shade_point(&self) -> Option<Vec3> {
        ways_into_shade(&self.ws).first().copied()
    }

    /// The nearest shade that the players around the ship leave safe enough to stay in.
    pub(crate) fn place_to_rest(&self, limits: &SafetyLimits) -> Option<Vec3> {
        let company = company_in(&self.ws, &self.snap, limits);
        let is_safe = |place: &Vec3| company.as_ref().is_none_or(|c| !c.danger_at(*place).must_leave());
        ways_into_shade(&self.ws).into_iter().find(is_safe)
    }
}

/// Level-triggered non-blocking goal kinds lifted from `.gmind` / `.json` missions or direct specs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GoalKind {
    /// Wait until ship capacitor reaches `target_mj` (yields free printer slots while waiting).
    RechargeCap {
        target_mj: f64,
        /// The charge (MJ) that has not changed since then (Unix ms).
        #[serde(skip)]
        stays: Option<(f64, u64)>,
    },
    /// Hold until `until_ms` (Unix ms), yielding free printer slots while waiting.
    WaitUntil {
        #[serde(default)]
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until_ms: Option<u64>,
    },
    /// Background craft + collect loop on one onboard printer (`target_batches` runs).
    CraftOrder {
        machine_key: String,
        recipe_id: u64,
        runs: u32,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        keep: Vec<String>,
        target_batches: u32,
        #[serde(default)]
        completed_batches: u32,
        /// Set while a batch this goal started is in the printer. Any other job found there is
        /// collected without counting.
        #[serde(default)]
        batch_started: bool,
        /// How many runs are left for the job after that one, because the game takes only so many at once.
        #[serde(default)]
        rest: u32,
        #[serde(default)]
        fit: bool,
    },
    /// Level-triggered wait/collect until all fitted onboard printers are idle.
    FinishOrders,
    /// Everything that takes the ship, which `runner::execute_step` sees through.
    DelegatedStep {
        step: Box<Step>,
        #[serde(default)]
        completed: bool,
        /// When a wreck round that repeats flies again, once the first one is over.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        next: Option<NextRound>,
        /// How far it had come when it was last interrupted (`exec::Progress`), and for a jump the system that it leaves.
        #[serde(default, skip_serializing_if = "Value::is_null")]
        progress: Value,
    },
    /// Ordered sequence of level-triggered sub-goals lifted from a mission file.
    Sequence {
        steps: Vec<GoalKind>,
        #[serde(default)]
        cursor: usize,
    },
}

/// One prioritized active goal tracked by the arbiter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveGoal {
    pub id: String,
    pub priority: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mission_sha256: Option<String>,
    /// True for background craft goals that survive non-attack foreground drops.
    #[serde(default)]
    pub background: bool,
    /// What the ship has to have before the mission begins, until it is known to have that.
    #[serde(default, skip_serializing_if = "Requirements::is_empty")]
    pub requires: Requirements,
    /// How many players may be near the ship as long as they stay where they are, by the steps that say so (`parked_ok`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parked_ok: BTreeMap<usize, usize>,
    pub goal: GoalKind,
}

impl ActiveGoal {
    /// Non-blocking per-tick evaluation of this goal against live `ArbiterWorld`.
    pub fn tick(&mut self, world: &ArbiterWorld) -> GoalTick {
        if !self.requires.is_empty() {
            return GoalTick::Blocked("what it requires of the ship is not checked yet".into());
        }
        let arbiter_prio = self.priority.saturating_add(1).max(2);
        tick_goal_kind(&self.id, arbiter_prio, &mut self.goal, world)
    }

    /// Whether it has more to do than to work the machines, or has to do that where the ship is. Until then no mission
    /// after it may take the ship elsewhere.
    pub(crate) fn needs_ship(&self) -> bool {
        let is_for_machines = |step: &GoalKind| matches!(step, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders);
        let mut left = self.steps().iter().enumerate().skip(self.steps_done());
        !self.background && left.any(|(at, step)| !is_for_machines(step) || self.parked_ok.contains_key(&at))
    }

    /// Whether one of its steps may throw goods out of the hold.
    pub(crate) fn throws_out(&self) -> bool {
        let throws = |step: &GoalKind| {
            matches!(step, GoalKind::DelegatedStep { step, .. } if step.rights().contains(&Right::Jettison))
        };
        self.steps().iter().any(throws)
    }

    /// Whether it is at a step that comes back for as long as it is on the stack.
    pub(crate) fn repeats(&self) -> bool {
        matches!(current_step(&self.goal), Some(GoalKind::DelegatedStep { step, .. }) if step.repeats())
    }

    /// Its next round, once it has flown one.
    pub(crate) fn next_round(&self) -> Option<&NextRound> {
        match current_step(&self.goal) {
            Some(GoalKind::DelegatedStep { next, .. }) => next.as_ref(),
            _ => None,
        }
    }

    /// Before its first round, takes up the next one of the same mission, which was on the stack before. Returns whether there
    /// is one in this system that is not due yet.
    pub(crate) fn takes_up(&mut self, rounds: &BTreeMap<String, NextRound>, solar_system_id: u64) -> bool {
        let same = self.mission_sha256.as_ref().and_then(|sha| rounds.get(sha));
        let booked = same.filter(|next| next.solar_system_id == solar_system_id && now_ms() < next.due_ms);
        match current_step_mut(&mut self.goal) {
            Some(GoalKind::DelegatedStep { step, next: next @ None, .. }) if step.repeats() => *next = booked.cloned(),
            _ => return false,
        }
        booked.is_some()
    }

    /// Where it brings the ship when its last round had to end early and the ship has not come home from it yet.
    pub(crate) fn way_home(&self) -> Option<Vec3> {
        let Some(GoalKind::DelegatedStep { step, next: Some(next), .. }) = current_step(&self.goal) else { return None };
        let Step::WreckRound { return_to, .. } = &**step else { return None };
        return_to.filter(|_| next.ended_early.is_some())
    }

    /// When its next round is due (Unix ms), if it waits for that and leaves the ship to the other goals until then.
    pub(crate) fn rests_until(&self, solar_system_id: Option<u64>) -> Option<u64> {
        let next = self.next_round()?;
        (!next.is_due(now_ms(), solar_system_id.unwrap_or(next.solar_system_id))).then_some(next.due_ms)
    }

    /// How many steps of its mission are done.
    pub(crate) fn steps_done(&self) -> usize {
        match self.goal {
            GoalKind::Sequence { cursor, .. } => cursor,
            _ => 0,
        }
    }

    /// The steps of its mission.
    fn steps(&self) -> &[GoalKind] {
        match &self.goal {
            GoalKind::Sequence { steps, .. } => steps,
            step => std::slice::from_ref(step),
        }
    }
}

impl GoalKind {
    /// What a mission calls this step.
    fn name(&self) -> &'static str {
        match self {
            GoalKind::RechargeCap { .. } => "recharge",
            GoalKind::WaitUntil { .. } => "wait",
            GoalKind::CraftOrder { .. } => "craft",
            GoalKind::FinishOrders => "finish_orders",
            GoalKind::DelegatedStep { step, .. } => step.kind(),
            GoalKind::Sequence { .. } => "steps",
        }
    }
}

/// What has come of missions that are flown without the daemon, which tells its log of it instead.
#[derive(Default)]
pub(crate) struct Outcome {
    /// The steps that are done, in the order in which they ended.
    pub steps: Vec<StepOutcome>,
    /// What the step that each goal is at has found so far.
    found: HashMap<String, Value>,
    pub failed: Vec<FailedMission>,
    /// What the stack file has changed.
    pub reloads: Vec<HotReloadEvent>,
    /// How often the ship had to get away from a danger.
    pub escapes: u64,
}

impl Outcome {
    /// Asks a goal for its orders, and keeps what those of its steps that are done have found.
    pub fn tick(&mut self, goal: &mut ActiveGoal, world: &ArbiterWorld) -> GoalTick {
        let before = goal.steps_done();
        let told = goal.tick(world);
        let now = if told == GoalTick::Done { goal.steps().len() } else { goal.steps_done() };
        for step in &goal.steps()[before..now] {
            let detail = self.found.remove(&goal.id).unwrap_or_default();
            let (mission, step, status) = (goal.id.clone(), step.name().into(), "ok".into());
            self.steps.push(StepOutcome { mission, index: self.steps.len(), step, status, detail });
        }
        told
    }

    /// Keeps what an order of a goal has found.
    pub fn found(&mut self, goal_id: &str, found: &Value) {
        self.found.insert(goal_id.to_owned(), found.clone());
    }

    /// Books that a mission ends before it is done.
    pub fn give_up(&mut self, goal: &ActiveGoal, why: &str) {
        let (at, steps) = (goal.steps_done(), goal.steps());
        let step = steps.get(at).map_or("", GoalKind::name);
        let error = format!("step {} of {} ({step}): {why}", at + 1, steps.len());
        self.failed.push(FailedMission { mission: goal.id.clone(), error });
    }
}

fn tick_goal_kind(goal_id: &str, priority: u8, kind: &mut GoalKind, world: &ArbiterWorld) -> GoalTick {
    let needs_ship = !matches!(kind, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders | GoalKind::Sequence { .. });
    if world.ship_is_busy && needs_ship {
        return GoalTick::Blocked("another goal's step has the ship".into());
    }
    match kind {
        GoalKind::RechargeCap { target_mj, stays } => {
            let (charge, most) = (world.snap.capacitor, world.snap.capacitor_capacity);
            if charge >= *target_mj {
                return GoalTick::Done;
            }
            if most > 0.0 && *target_mj > most {
                return GoalTick::Failed(format!("the ship cannot hold {target_mj:.1} MJ, but {most:.1} MJ at most"));
            }
            let (_, since_ms) = stays.take_if(|(before, _)| *before == charge).unwrap_or((charge, world.now_ms));
            if world.now_ms.saturating_sub(since_ms) >= CHARGE_STANDS_MS {
                return GoalTick::Failed(format!("the ship does not charge, and stays at {charge:.1} MJ"));
            }
            *stays = Some((charge, since_ms));
            GoalTick::Blocked(format!("recharging capacitor {charge:.1}/{target_mj:.1} MJ"))
        }
        GoalKind::WaitUntil {
            duration_ms,
            until_ms,
        } => {
            let deadline = *until_ms.get_or_insert_with(|| world.now_ms.saturating_add(*duration_ms));
            if world.now_ms >= deadline {
                GoalTick::Done
            } else {
                GoalTick::Blocked(format!(
                    "waiting {:.1} s",
                    deadline.saturating_sub(world.now_ms) as f64 / 1000.0
                ))
            }
        }
        GoalKind::CraftOrder {
            machine_key,
            recipe_id,
            runs,
            keep,
            target_batches,
            completed_batches,
            batch_started,
            fit,
            ..
        } => {
            if *completed_batches >= *target_batches {
                return GoalTick::Done;
            }
            let Some(slot) = world.find_printer(machine_key) else {
                return GoalTick::Failed(format!("the ship has no machine \"{machine_key}\""));
            };
            // Only what this goal has made is fitted, and not under a step that flies the ship.
            let fit = *fit && *batch_started;
            match slot.state {
                IndustryJobState::Ready if fit && world.ship_is_busy => {
                    GoalTick::Blocked("another goal's step has the ship".into())
                }
                IndustryJobState::Ready => {
                    let recipe_id = slot.recipe_id.unwrap_or(*recipe_id);
                    GoalTick::Propose(vec![CommandProposal {
                        priority,
                        goal_id: goal_id.to_owned(),
                        resource: slot.resource(),
                        command: ShipCommand::CollectCraft {
                            machine_key: machine_key.clone(),
                            recipe_id,
                            fit,
                        },
                        reason: format!("collect ready recipe {recipe_id} on {machine_key}"),
                    }])
                }
                IndustryJobState::Running => {
                    GoalTick::Blocked(format!("printer {machine_key} busy"))
                }
                IndustryJobState::Idle => {
                    if let Some(ref hold) = world.craft_held_reason {
                        return GoalTick::Held(format!("craft held: {hold}"));
                    }
                    GoalTick::Propose(vec![CommandProposal {
                        priority,
                        goal_id: goal_id.to_owned(),
                        resource: slot.resource(),
                        command: ShipCommand::StartCraft {
                            machine_key: machine_key.clone(),
                            recipe_id: *recipe_id,
                            runs: *runs,
                            keep: keep.clone(),
                        },
                        reason: format!(
                            "start craft recipe {recipe_id} x{runs} on {machine_key} ({}/{target_batches})",
                            *completed_batches + 1
                        ),
                    }])
                }
            }
        }
        GoalKind::FinishOrders => {
            if let Some((key, slot)) = world
                .industry
                .iter()
                .find(|(_, s)| s.state == IndustryJobState::Ready)
            {
                return GoalTick::Propose(vec![CommandProposal {
                    priority,
                    goal_id: goal_id.to_owned(),
                    resource: slot.resource(),
                    command: ShipCommand::CollectCraft {
                        machine_key: key.clone(),
                        recipe_id: slot.recipe_id.unwrap_or(0),
                        fit: false,
                    },
                    reason: format!("finish_orders collect ready output on {}", slot.type_name),
                }]);
            }
            if world
                .industry
                .values()
                .any(|s| s.state == IndustryJobState::Running)
            {
                return GoalTick::Blocked("waiting for running industry jobs".into());
            }
            GoalTick::Done
        }
        GoalKind::DelegatedStep {
            step,
            completed,
            next,
            progress,
        } => {
            if *completed {
                return GoalTick::Done;
            }
            if matches!(**step, Step::Jump { .. }) {
                // The ship is through once it is in another system, however the last try has ended.
                let here = world.snap.solar_system_id;
                if here != 0 && progress.is_null() {
                    *progress = json!(here);
                } else if here != 0 && *progress != here {
                    return GoalTick::Done;
                }
                let verdict = evaluate_safety_filter(&world.ws, &ProposedAction::Jump, &SafetyCalibration::default());
                if let Err(refused) = ensure_certified("jump", verdict) {
                    return GoalTick::Held(refused.to_string());
                }
            }
            let resource = match step.as_ref() {
                Step::LootNearby { .. } | Step::TakeNearby { .. } => ResourceSlot::CargoTransfer,
                Step::Refuel { .. }
                | Step::Use { .. }
                | Step::Install { .. }
                | Step::InstallExterior { .. }
                | Step::Uninstall { .. }
                | Step::SetModuleOnline { .. }
                | Step::RenameShip { .. }
                | Step::SetAssemblyPower { .. }
                | Step::SetAssemblyModuleOnline { .. } => ResourceSlot::ShipSystem,
                Step::Cast { .. } | Step::LaidCast { .. } | Step::StaticCast { .. } => ResourceSlot::CastSlot,
                _ => ResourceSlot::HullMotion,
            };
            let ended_early = next.as_ref().is_some_and(|next| next.ended_early.is_some());
            let (step, reason) = match step.way_home().filter(|_| ended_early) {
                Some(home) => (Box::new(home), "bring the ship home from a round that ended early".into()),
                None => (step.clone(), format!("execute delegated step {}", step.kind())),
            };
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource,
                command: ShipCommand::ExecuteStep {
                    step,
                    known_wrecks: next.as_ref().map(|next| next.known.clone()).unwrap_or_default(),
                    drill_reach_m: None,
                },
                reason,
            }])
        }
        GoalKind::Sequence { steps, cursor } => {
            while *cursor < steps.len() {
                match tick_goal_kind(goal_id, priority, &mut steps[*cursor], world) {
                    GoalTick::Done => {
                        *cursor += 1;
                    }
                    mut other => {
                        // A travel before a drill is over once its target is within the drill's reach.
                        let then = steps.get(*cursor + 1);
                        let is_step = matches!(steps[*cursor], GoalKind::DelegatedStep { .. });
                        if let (true, GoalTick::Propose(proposals)) = (is_step, &mut other) {
                            let reach_m = match then {
                                Some(GoalKind::DelegatedStep { step, .. }) => step.drill_reach_m(),
                                _ => None,
                            };
                            for proposal in proposals {
                                if let ShipCommand::ExecuteStep { drill_reach_m, .. } = &mut proposal.command {
                                    *drill_reach_m = reach_m;
                                }
                            }
                        }
                        return other;
                    }
                }
            }
            GoalTick::Done
        }
    }
}

pub(crate) fn should_use_leap(world: &ArbiterWorld, dist_m: f64) -> bool {
    if dist_m < BACKUP_LEAP_MIN_DISTANCE_M
        || !world.ws.ship_params.has_online_leap
        || world.fitted_leap_id.is_none()
    {
        return false;
    }
    let sunlit = !world.snap.is_shaded(ghost_world::SHADOW_TEMP_K);
    let resume_mj = crate::exec::nav::leap_resume_cap_mj(
        dist_m,
        world.ws.ship_params.leap_speed_mps,
        world.ws.cap_max_mj,
        sunlit,
    );
    world.ws.cap_mj + 0.5 >= resume_mj
}

/// Non-blocking P0 Safety Shield mode machine (re-evaluated every tick against live `WorldState`).
#[derive(Debug, Default, Clone)]
pub struct EscapeMode {
    pub active: bool,
    pub recoverable: bool,
    pub last_contact: Option<String>,
    pub salve_used_ms: u64,
    /// Backoff timestamp after an `EscapeCast` failure (e.g. cast cooldown or >800 K heat) so the
    /// next tick falls back immediately to a Leap escape instead of stalling.
    pub cast_backoff_until_ms: u64,
    /// Until when its cast does not wait for a Leap to make room, because the last one did not start.
    pub leap_backoff_until_ms: u64,
    /// Whether the ship Leaps on, because a player could have it in reach before a cast has taken it away.
    pub leaps_on: bool,
    /// Whether a player has attacked the ship. They can come after it when they have let go of it, so this escape goes on
    /// until its cast.
    pub from_a_player: bool,
    /// Whether fight-back has stopped counting on its aimed gun until the escape ends: the gun was unpowered or
    /// out of slugs, or the capacitor short of a shot and a Leap away.
    pub gun_out: bool,
    /// Debounces redundant `fly_to` calls to the same escape point while the ship is already
    /// accelerating away so EVE Frontier guidance does not reset thrust to 4-11 m/s.
    pub last_escape_fly: Option<(Vec3, u64)>,
    /// Whether this escape is, or was at any time, from players who did nothing.
    pub stepped_aside: bool,
    /// Whether it is, or was, from anyone, and not from heat or Strain alone.
    pub from_someone: bool,
    /// Whether the last Leap of the escape is not over yet. The ship may still coast.
    pub is_leaping: bool,
    /// Whether it still turns the ship onto its line or drives it.
    pub is_driven: bool,
    /// Whether a Leap has taken the ship away since it was last attacked.
    pub has_fled: bool,
    /// Whether it did, and to where the ship is safe but for the damage it has taken, with no shade to go to.
    pub rests_here: bool,
    /// Whether a goal waits for the end of the escape to fly on from wherever the ship is then.
    pub goal_flies_on: bool,
}

impl EscapeMode {
    /// Records an `EscapeCast` failure so subsequent ticks fall back to Leap escape for 15 s.
    pub fn note_cast_failed(&mut self, now_ms: u64) {
        self.cast_backoff_until_ms = now_ms.saturating_add(15_000);
        self.from_a_player = false;
    }

    /// Records that its Leap did not start, so that for 15 s the ship casts from where it is.
    pub(crate) fn note_leap_refused(&mut self, now_ms: u64) {
        self.leap_backoff_until_ms = now_ms.saturating_add(15_000);
    }

    /// Whether the ship has to get away, or has not yet got away from a player who attacked it.
    pub(crate) fn is_needed(&self, world: &ArbiterWorld, base_hull: f64, limits: &SafetyLimits) -> bool {
        self.is_hunted(world) || escape_needed(world, base_hull, limits)
    }

    /// Whether a player who attacked the ship could still come after it, and a cast would end that.
    fn is_hunted(&self, world: &ArbiterWorld) -> bool {
        self.from_a_player && world.can_cast_away() && !world.snap.all_players.is_empty()
    }

    /// Lets the next look give its orders again, because the last ones were not carried out.
    pub(crate) fn forget_orders(&mut self) {
        (self.last_escape_fly, self.salve_used_ms) = (None, 0);
    }
}

/// Whether the safety chain, an attack or the heat calls for an escape. In a sun that the ship knows no shade from, its
/// missions keep it until it gets hot, and also then when an escape could do nothing about it: one of them may lead to a
/// dock, or to shade farther away.
pub(crate) fn escape_needed(world: &ArbiterWorld, base_hull: f64, limits: &SafetyLimits) -> bool {
    if !world.snap.aggressors.is_empty() || world.snap.hull_damage > base_hull + 0.5 {
        return true;
    }
    let is_hot = is_hot(&world.snap, limits);
    match &world.chain_state {
        ChainState::Open { contact: SafetyContact::Cover, plan: None, .. } => {
            let can_cast = should_cast_for_escape(&world.ws, None, world.has_cast_gear, false);
            is_hot && (can_cast || world.ws.thermal_salves > 0 || world.nearest_shade_point().is_some())
        }
        ChainState::Open { .. } => true,
        ChainState::Closed { .. } => is_hot,
    }
}

/// Whether the ship stands in the sun and is about to overheat.
fn is_hot(snap: &SafetySnapshot, limits: &SafetyLimits) -> bool {
    !snap.is_shaded(limits.sunlit_k) && snap.internal_k >= snap.overheat_at_k - limits.overheat_margin_k
}

/// Whether the best the ship can do from here is to fly into shade where nobody was met lately.
fn leads_to_shade(chain: &ChainState) -> bool {
    let ChainState::Closed { best_backup, .. } = chain else {
        return false;
    };
    matches!(best_backup.primitive, BackupPrimitive::Shade { in_kill_zone: false, .. })
}

/// Whether a ship that has fled may rest here: nothing tells of a danger but the damage that it has taken
/// elsewhere, and it knows of no shade to go to.
pub(crate) fn is_safe_but_hurt(ws: &WorldState, envelope: &RiskEnvelope, cal: &SafetyCalibration) -> bool {
    let mut unhurt = ws.clone();
    unhurt.threats.hull_damage_rose = false;
    let here = chain(&unhurt, envelope, cal);
    here.is_closed() && !leads_to_shade(&here)
}

/// Result of one tick of `EscapeMode`.
#[derive(Debug, Clone)]
pub enum EscapeTick {
    /// Safety chain is closed and no escape is active; goals may run normally.
    Nominal,
    /// Safety shield is active: emit these P0 proposals and block listed resource slots.
    Active {
        proposals: Vec<CommandProposal>,
        blocked_slots: HashSet<ResourceSlot>,
        contact_label: String,
        reason: String,
    },
    /// Escape just finished (chain closed + cooled in shade); resume or drop foreground goals.
    Resolved {
        drop_foreground: bool,
        contact_label: String,
    },
}

impl EscapeMode {
    /// Evaluates `world.chain_state` on every tick. Because this is non-blocking, a new threat
    /// arriving while cooling from heat immediately re-plans and downgrades `recoverable = false`.
    ///
    /// Player threat/evade decisions are owned by `ghost_world::safety_filter::chain` plus
    /// `ContactTracker` (which sets `ws.threats.known_hostile_evade` on hunters, closing
    /// opportunists, or aggressive pilots), so passive parked neutral/harmless players within
    /// 25 km do not cause unintended escape leaps when the safety chain is `Closed`.
    pub fn tick(
        &mut self,
        world: &ArbiterWorld,
        base_hull: f64,
        options: &RunOptions,
    ) -> EscapeTick {
        let leapt_on = std::mem::take(&mut self.leaps_on);
        let is_hunted = self.is_hunted(world);
        let is_needed = self.is_needed(world, base_hull, &options.limits);
        // Getting away from players who did nothing needs no shade when a goal flies on.
        let ends_anywhere = self.stepped_aside && self.recoverable && self.goal_flies_on;
        let goes_on = self.active && !ends_anywhere && !world.is_held_still();
        if is_needed || (goes_on && leads_to_shade(&world.chain_state)) {
            let has_aggressors = is_hunted || !world.snap.aggressors.is_empty();
            let is_attacked = has_aggressors
                || world.ws.threats.under_active_fire
                || world.ws.threats.targeting_me
                || world.snap.hull_damage > base_hull + 0.5;
            let (contact_label, reason, plan, drops_mission) = match &world.chain_state {
                ChainState::Open {
                    contact,
                    plan,
                    reason,
                } => (
                    format!("{contact:?}"),
                    reason.clone(),
                    plan.clone(),
                    contact.drops_mission(),
                ),
                ChainState::Closed { best_backup, .. } if is_needed => (
                    "Inflight".into(),
                    match is_attacked {
                        true => "it has been attacked".into(),
                        false => format!("it is {:.0} K hot inside, in the sun", world.snap.internal_k),
                    },
                    Some(best_backup.clone()),
                    is_attacked,
                ),
                ChainState::Closed { best_backup, .. } => (
                    self.last_contact.clone().unwrap_or_default(),
                    "safe but for the sun".into(),
                    Some(best_backup.clone()),
                    false,
                ),
            };
            // Players who do nothing only interrupt a goal, unless one of them would win a fight.
            let raiders_only = world.ws.threats.npc_fire_only;
            let is_weaker = !world.snap.stronger.is_empty();
            let steps_aside = world.ws.threats.leap_first && !raiders_only && !is_attacked && !is_weaker;
            self.stepped_aside |= steps_aside;
            self.from_someone |= steps_aside || is_attacked || is_weaker;
            self.from_someone |= raiders_only && world.ws.threats.known_hostile_evade;
            let is_recov = options.auto_resume && (!drops_mission || steps_aside);
            if !self.active {
                self.active = true;
                self.recoverable = is_recov;
            } else if !is_recov {
                // Escalation during an ongoing recoverable cooldown immediately drops foreground.
                self.recoverable = false;
            }
            self.last_contact = Some(contact_label.clone());

            let mut blocked = HashSet::new();
            blocked.insert(ResourceSlot::HullMotion);
            blocked.insert(ResourceSlot::MinerOrWeapon);
            blocked.insert(ResourceSlot::CastSlot);
            blocked.insert(ResourceSlot::CargoTransfer);
            // A flight order waits until the game has answered one to refuel the ship or to serve a machine, which can take
            // seconds. A ship that cannot move has nothing better to do.
            if !world.is_held_still() {
                blocked.insert(ResourceSlot::ShipSystem);
                blocked.extend(world.industry.values().map(IndustrySlot::resource));
            }

            if !options.auto_escape {
                return EscapeTick::Active {
                    proposals: vec![CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!("stop-only safety abort: {reason}"),
                    }],
                    blocked_slots: blocked,
                    contact_label,
                    reason,
                };
            }

            let mut proposals = Vec::new();
            // 1. Restore ship power if disabled.
            if !world.ws.ship_powered {
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::ShipSystem,
                    command: ShipCommand::SetShipPower { powered: true },
                    reason: "restore ship power before escape".into(),
                });
            }

            let backup: Option<BackupPlan> = plan.or_else(|| evaluate_backup_decision(&world.ws).1);
            let strain_contact = matches!(
                world.chain_state,
                ChainState::Open {
                    contact: SafetyContact::StrainAndCorruption,
                    ..
                }
            );
            let thermal_safe_for_duel =
                world.ws.internal_k < world.snap.overheat_at_k - 60.0 && !strain_contact;
            let fights_back = options.overlay.when_attacked != WhenAttacked::Leave;
            let certified_duel = if fights_back && thermal_safe_for_duel {
                world.active_duel_assessment.as_ref().and_then(|duel| {
                    let weapon_id = world.fitted_weapon_id.as_ref()?;
                    let target_ball_id = duel.attacker_ball_id.as_ref()?;
                    if duel.gate_pass && world.fitted_weapon_range_m > 0.0 {
                        Some((duel, target_ball_id.clone(), weapon_id.clone()))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            // A shot of an aimed gun takes 30 MJ, which has to leave enough for the Leap that gets the ship away. Once
            // the gun cannot fire, the ship gets away for good.
            let aimed = world.fitted_weapon_aimed;
            if aimed && certified_duel.is_some() && world.ws.cap_mj < SHOT_MIN_CAP_MJ {
                self.gun_out = true;
            }
            let certified_duel = certified_duel.filter(|_| !(aimed && self.gun_out));
            // The ship that stands and fights may go on where it is once the other has let go of it.
            self.from_a_player |= is_attacked && !raiders_only && certified_duel.is_none();
            let stays_in_shade = !is_hunted && stays_in_shade(&world.chain_state, &world.snap, &options.limits);
            // From its order until it takes the ship away, a cast holds it nearly still. So the ship Leaps on for as long
            // as a player could have it in reach by then, unless the sun would hurt it meanwhile.
            self.leaps_on = certified_duel.is_none()
                && !(steps_aside || stays_in_shade || is_hot(&world.snap, &options.limits))
                && world.now_ms >= self.leap_backoff_until_ms
                && world.can_cast_away()
                && leaps_from_a_player(&world.ws, has_aggressors)
                && world.is_reached_before_a_cast(&options.limits);
            if self.leaps_on && !leapt_on {
                self.last_escape_fly = None;
            }
            // The estimate for raiders counts on the whole Leap. The cast can charge as soon as the ship only coasts.
            let want_cast = certified_duel.is_none()
                && !self.leaps_on
                && !(raiders_only && self.is_driven)
                && world.now_ms >= self.cast_backoff_until_ms
                && should_cast_for_escape(&world.ws, backup.as_ref(), world.has_cast_gear, has_aggressors);

            // 2. Cancel active docking or conflicting cast plot.
            if world.ws.docking_mode {
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::CancelDocking,
                    reason: "cancel docking during safety escape".into(),
                });
            }
            if world.ws.cast_plotted && !want_cast {
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::CastSlot,
                    command: ShipCommand::CastAbort,
                    reason: "abort conflicting cast plot".into(),
                });
            }

            // 3. Wrap a thermal salve when requested (20 s cooldown).
            if backup.as_ref().is_some_and(|b| b.use_thermal_salve)
                && !world.ws.heat_immune
                && world.ws.thermal_salves > 0
                && world.now_ms.saturating_sub(self.salve_used_ms) >= 20_000
            {
                self.salve_used_ms = world.now_ms;
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::ShipSystem,
                    command: ShipCommand::UseConsumable {
                        type_name: "Thermal Salve".into(),
                    },
                    reason: "wrap Thermal Salve for safety escape".into(),
                });
            }

            // 4. Emit the fight-back (as the overlay's `when_attacked` says, against an attacker) or escape actuator
            // command.
            let opens_range = self.leaps_on || close_armed_attacker_needs_leap_first(&world.ws, has_aggressors);
            if let Some((duel, target_ball_id, weapon_id)) = certified_duel {
                let fight_min_m = duel.recommended_fight_min_m.max(LASER_KILL_RANGE_M);
                let in_weapon_range = duel.range_m <= world.fitted_weapon_range_m
                    && duel
                        .recommended_fight_max_m
                        .is_none_or(|mx| duel.range_m <= mx);
                if fight_moves(world).is_some() {
                    // The pilot's strategy moves the ship between the ticks, and each tick fires the guns that can.
                    self.last_escape_fly = None;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::MinerOrWeapon,
                        command: ShipCommand::EngageTarget {
                            target_ball_id,
                            weapon_module_id: weapon_id,
                        },
                        reason: format!(
                            "duel by strategy {} against {} (range={:.0} m): {}",
                            duel.strategy_name.as_deref().unwrap_or("of the policy"), duel.attacker_name, duel.range_m, duel.reason
                        ),
                    });
                } else if duel.action == DuelAction::OpenRange || duel.range_m < fight_min_m {
                    // Never sit inside 12 km Cutting Laser kill range: Leap-open range first.
                    let here = world.snap.position.unwrap_or(world.ws.pos);
                    let away = open_range_escape_point(&world.ws, here);
                    let dist = norm(sub(away, here));
                    let use_leap =
                        world.fitted_leap_id.is_some() && world.ws.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::FlyToPoint {
                            point: away,
                            distance: 50.0,
                            go_around: !use_leap,
                            activate_leap: use_leap,
                            into_shade: false,
                        },
                        reason: format!(
                            "duel open_range past {:.0} m against {} (range={:.0} m, dist={:.0} m): {}",
                            fight_min_m, duel.attacker_name, duel.range_m, dist, duel.reason
                        ),
                    });
                } else if in_weapon_range && (world.ws.leaping || self.is_leaping) {
                    // The gun fires once the Leap is over, which can have begun before the gun was online. A ship
                    // that the Leap has just taken up is not fast yet, and one that coasts may be.
                    self.last_escape_fly = None;
                    if world.ws.leaping && world.fitted_leap_id.is_some() {
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::DeactivateLeap,
                            reason: format!(
                                "deactivate Leap at {:.0} m to hold fire on {}",
                                duel.range_m, duel.attacker_name
                            ),
                        });
                    }
                } else if in_weapon_range {
                    self.last_escape_fly = None;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::MinerOrWeapon,
                        command: ShipCommand::EngageTarget {
                            target_ball_id,
                            weapon_module_id: weapon_id,
                        },
                        reason: format!(
                            "duel fight_back against {} (range={:.0} m): {}",
                            duel.attacker_name, duel.range_m, duel.reason
                        ),
                    });
                } else {
                    self.last_escape_fly = None;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!(
                            "duel hold outside weapon range ({:.0} m > {:.0} m)",
                            duel.range_m, world.fitted_weapon_range_m
                        ),
                    });
                }
            } else if want_cast {
                self.last_escape_fly = None;
                if world.ws.leaping && world.fitted_leap_id.is_some() {
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::DeactivateLeap,
                        reason: "deactivate Leap after clearing weapon range before escape cast"
                            .into(),
                    });
                }
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::CastSlot,
                    command: ShipCommand::EscapeCast,
                    reason: format!("escape cast away ({contact_label})"),
                });
            } else if self.is_leaping && (self.is_driven || !self.leaps_on) {
                // Where the ship goes next shows from where the Leap has brought it.
                self.last_escape_fly = None;
            } else if self.rests_here && !self.leaps_on || stays_in_shade {
                // Nothing to do until the fight counts as over, or the ship has cooled down.
            } else if backup.is_some() || opens_range {
                let here = world.snap.position.unwrap_or(world.ws.pos);
                let to_open_space = matches!(
                    backup.as_ref().map(|b| &b.primitive),
                    Some(BackupPrimitive::Shade { occluder_ball_id, .. }) if occluder_ball_id.starts_with("cold-space:")
                );
                let (dest, is_away_leg) = if self.leaps_on {
                    (Some(far_escape_point(&world.ws, here)), true)
                } else if opens_range {
                    // 0.8.3.1 high-tier Cutting Laser defense: open range past 12 km by Leap
                    // immediately instead of hiding behind a close rock or sitting stationary.
                    let away = match backup.as_ref().map(|b| &b.primitive) {
                        Some(BackupPrimitive::AwayThenShade { escape_point, .. })
                            if norm(sub(*escape_point, here)) >= 25_000.0 =>
                        {
                            *escape_point
                        }
                        _ => open_range_escape_point(&world.ws, here),
                    };
                    (Some(away), true)
                } else {
                    match backup.as_ref().map(|b| &b.primitive) {
                        Some(BackupPrimitive::Shade { point, .. }) => (Some(*point), false),
                        Some(BackupPrimitive::AwayThenShade {
                            escape_point,
                            shade_point,
                            ..
                        }) => {
                            // Fly away from attackers first while threats are close, then shade.
                            if norm(sub(*escape_point, here)) > 2_000.0
                                && (world.ws.threats.under_active_fire
                                    || world.ws.threats.attacking_me
                                    || !world.snap.aggressors.is_empty())
                            {
                                (Some(*escape_point), true)
                            } else {
                                (Some(*shade_point), false)
                            }
                        }
                        Some(BackupPrimitive::Hold) | None => (world.nearest_shade_point(), false),
                    }
                };
                let fallback_latched = self.last_escape_fly.and_then(|(pt, ts)| {
                    (world.now_ms.saturating_sub(ts) < 15_000 && norm(sub(pt, here)) > 150.0)
                        .then_some(pt)
                });
                if let Some(candidate_point) = dest.or(fallback_latched) {
                    // Latch the active escape destination for up to 15 s (until within 150 m) so
                    // oscillating backup candidates cannot flip the ship or spam fly_to during the
                    // final 1.5 km approach into shade. When latching a fresh `AwayThenShade` leg,
                    // vary its bearing/distance within the certified safe band so repeated escapes
                    // do not fly to a predictable point.
                    let (point, freshly_latched, since_issue_ms) = match self.last_escape_fly {
                        Some((latched_pt, ts))
                            if world.now_ms.saturating_sub(ts) < 15_000
                                && norm(sub(latched_pt, here)) > 150.0 =>
                        {
                            (latched_pt, false, world.now_ms.saturating_sub(ts))
                        }
                        Some((_, ts)) if world.now_ms.saturating_sub(ts) < 3_000 => {
                            // Even after arriving within 150 m, debounce re-issuing for 3 s so
                            // the ship can settle into shade instead of spamming fly_to at 1 Hz.
                            (candidate_point, false, world.now_ms.saturating_sub(ts))
                        }
                        _ => {
                            let chosen = if is_away_leg && !self.leaps_on {
                                let varied = vary_away_escape_point(
                                    candidate_point,
                                    here,
                                    &world.ws,
                                    &recent_escape_points(),
                                    next_escape_seed(),
                                );
                                let company = company_in(&world.ws, &world.snap, &options.limits);
                                let aside = company
                                    .filter(|_| steps_aside)
                                    .and_then(|company| place_aside(&company, &world.ws, here, varied));
                                let away = aside.unwrap_or(varied);
                                record_recent_escape_point(away);
                                away
                            } else {
                                candidate_point
                            };
                            self.last_escape_fly = Some((chosen, world.now_ms));
                            (chosen, true, 0)
                        }
                    };
                    let dist = norm(sub(point, world.ws.rests()));
                    // Under P0 emergency escape, engage Leap whenever fitted and cap >= 40 MJ
                    // (or normal should_use_leap), never sublight crawling 50-250 km under fire.
                    let emergency_leap = dist >= BACKUP_LEAP_MIN_DISTANCE_M
                        && world.fitted_leap_id.is_some()
                        && (should_use_leap(world, dist)
                            || world.ws.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ);
                    // Wait 5 s for Leap spool-up (0 -> >500 m/s) before re-issuing fly_to +
                    // activate_module so we never spam fly_to every tick while accelerating.
                    let need_reissue = freshly_latched
                        || (emergency_leap && !world.ws.leaping && since_issue_ms >= 5_000)
                        || (!world.ws.leaping && world.snap.speed < 15.0 && since_issue_ms >= 3_000);
                    if need_reissue {
                        self.last_escape_fly = Some((point, world.now_ms));
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::FlyToPoint {
                                point,
                                distance: if is_away_leg { 50.0 } else { SHADE_GAP_M },
                                go_around: !emergency_leap,
                                activate_leap: emergency_leap,
                                into_shade: !is_away_leg && !to_open_space,
                            },
                            reason: if self.leaps_on {
                                format!("leap on, as a player could reach the ship before a cast ends ({contact_label})")
                            } else {
                                format!("escape toward shade ({dist:.0} m, leap={emergency_leap}, {contact_label})")
                            },
                        });
                    }
                } else {
                    self.last_escape_fly = None;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!("hold safe stop ({contact_label})"),
                    });
                }
            }

            return EscapeTick::Active {
                proposals,
                blocked_slots: blocked,
                contact_label,
                reason,
            };
        }

        // The danger is over, or nothing helps against it. After an escape the ship cools down first, where it can.
        if self.active {
            let mut blocked = HashSet::new();
            blocked.insert(ResourceSlot::HullMotion);
            blocked.insert(ResourceSlot::MinerOrWeapon);
            blocked.insert(ResourceSlot::CastSlot);
            blocked.insert(ResourceSlot::CargoTransfer);
            // Whether a way into shade leads past those it left shows only from where its Leap has brought it.
            if (world.ws.leaping || self.is_leaping) && !ends_anywhere {
                // One that was to go on until the cast leads to no place.
                self.leaps_on = leapt_on && self.is_driven;
                let let_go = CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::DeactivateLeap,
                    reason: "deactivate Leap, as nobody could come after the ship any more".into(),
                };
                return EscapeTick::Active {
                    proposals: Vec::from_iter(self.leaps_on.then_some(let_go)),
                    blocked_slots: blocked,
                    contact_label: "Cooldown".into(),
                    reason: "waiting for the end of the Leap".into(),
                };
            }
            let cool = world.snap.internal_k <= world.snap.overheat_at_k - 50.0;
            // A ship that still coasts may only be passing through a shade.
            let stays = world.snap.speed < AT_REST_MPS || ends_anywhere;
            if (cool && stays) || !world.chain_state.is_closed() {
                self.active = false;
                self.last_escape_fly = None;
                self.has_fled = false;
                (self.from_someone, self.from_a_player) = (false, false);
                (self.gun_out, self.stepped_aside) = (false, false);
                let drop_fg = !self.recoverable;
                self.recoverable = false;
                let contact_label = self
                    .last_contact
                    .take()
                    .unwrap_or_else(|| "Safety".into());
                return EscapeTick::Resolved { drop_foreground: drop_fg, contact_label };
            }
            let stop = CommandProposal {
                priority: 0,
                goal_id: "P0:safety".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::Stop,
                reason: format!(
                    "cooling in shade ({:.0} K / {:.0} K)",
                    world.snap.internal_k, world.snap.overheat_at_k
                ),
            };
            return EscapeTick::Active {
                // Its flight into the shade brakes the ship there. After a stop it might coast on out of the shade.
                proposals: Vec::from_iter(self.last_escape_fly.is_none().then_some(stop)),
                blocked_slots: blocked,
                contact_label: "Cooldown".into(),
                reason: "waiting for thermal cooldown in shade".into(),
            };
        }

        EscapeTick::Nominal
    }
}

/// Accepts at most one order for each [`ResourceSlot`], the most urgent one, and none in a slot that P0 blocks. Only one
/// goal moves the ship, so the cast of a mission waits for the flight of a more urgent one.
pub fn arbitrate(
    mut proposals: Vec<CommandProposal>,
    blocked_slots: &HashSet<ResourceSlot>,
) -> Vec<CommandProposal> {
    proposals.sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.goal_id.cmp(&b.goal_id)));
    let mut winners: Vec<CommandProposal> = Vec::new();
    for order in proposals {
        // P0 Safety proposals may claim slots that are blocked for lower priorities.
        let is_blocked = order.priority > 0 && blocked_slots.contains(&order.resource);
        let is_taken = winners.iter().any(|win| {
            let both_move = win.resource.moves_ship() && order.resource.moves_ship();
            win.resource == order.resource || both_move && win.goal_id != order.goal_id
        });
        if !is_blocked && !is_taken {
            winners.push(order);
        }
    }
    winners
}

/// Level-triggered durable daemon state (`daemon_state.json`).
/// Persists ONLY what cannot be observed from live space: active goals, completed mission keys, and active printer
/// bindings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArbiterState {
    pub version: u32,
    pub goals: Vec<ActiveGoal>,
    #[serde(default)]
    pub completed_missions: BTreeSet<String>,
    #[serde(default)]
    pub active_jobs: BTreeMap<String, u64>,
    /// Most recently used escape coordinates (persisted across restarts/swaps so cold-space and
    /// `AwayThenShade` escapes do not repeat predictable destinations).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_escape_points: Vec<Vec3>,
    /// The next rounds of missions that have left the stack, by the checksum of the mission, until they are due. The same
    /// mission may come back under another id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub next_rounds: BTreeMap<String, NextRound>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wreck_clock: Option<WreckClock>,
    /// The [game client](RunOptions::instance_id) that was last stopped from drawing the game world.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_drawing: Option<String>,
    pub updated_ms: u64,
    /// The file that [`ArbiterState::save`] writes to, if there is one.
    #[serde(skip)]
    pub file: Option<PathBuf>,
}

impl Default for ArbiterState {
    fn default() -> Self {
        Self {
            version: 1,
            goals: Vec::new(),
            completed_missions: BTreeSet::new(),
            active_jobs: BTreeMap::new(),
            recent_escape_points: Vec::new(),
            next_rounds: BTreeMap::new(),
            wreck_clock: None,
            stopped_drawing: None,
            updated_ms: now_ms(),
            file: None,
        }
    }
}

impl ArbiterState {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading arbiter state {}", path.display()))?;
        let parsing = || format!("parsing arbiter state {}", path.display());
        let mut state: Value = serde_json::from_str(&raw).with_context(parsing)?;
        // A goal that this version cannot read goes alone, so that the missions that are done stay known.
        if let Some(goals) = state.get_mut("goals").and_then(Value::as_array_mut) {
            goals.iter_mut().filter_map(|goal| goal.get_mut("goal")).for_each(delegate_old_kinds);
            goals.retain(|goal| ActiveGoal::deserialize(goal).is_ok());
        }
        serde_json::from_value(state).with_context(parsing)
    }

    pub fn save(&mut self) -> Result<()> {
        let Some(path) = &self.file else { return Ok(()) };
        self.updated_ms = now_ms();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Sets the clock by the exchange of the wrecks around the ship, if there has been one since the last call, and has
    /// the rounds go that wait for new ones.
    pub(crate) fn note_exchange(&mut self, solar_system_id: u64, options: &RunOptions) {
        let Some(exchange) = options.signals.as_ref().and_then(|signals| signals.take_exchange()) else { return };
        let clock = WreckClock::set(self.wreck_clock.take(), solar_system_id, exchange);
        let every_s = clock.every_ms.map(|ms| ms / 1_000);
        let what = json!({"solar_system_id": solar_system_id, "at_ms": clock.last_ms, "every_s": every_s});
        options.log_decision("wreck_exchange", what);
        self.wreck_clock = Some(clock);
        for goal in &mut self.goals {
            if let Some(GoalKind::DelegatedStep { next: Some(next), .. }) = current_step_mut(&mut goal.goal)
                && next.solar_system_id == solar_system_id
            {
                next.due_ms = next.due_ms.min(exchange.at_ms);
            }
        }
    }

    /// Remembers the mission of a goal that is over, so that the stack file does not bring it back.
    pub(crate) fn remember(&mut self, goal: ActiveGoal) {
        if let Some(sha) = goal.mission_sha256 {
            self.completed_missions.insert(format!("{}:{sha}", goal.id));
        }
    }
}

/// Makes a step of what older versions have saved as a goal of its own, so that a mission goes on where it was.
fn delegate_old_kinds(goal: &mut Value) {
    if let Some(steps) = goal.get_mut("steps").and_then(Value::as_array_mut) {
        return steps.iter_mut().for_each(delegate_old_kinds);
    }
    let step = match goal["kind"].as_str() {
        Some("fly_to_point") => json!({"do": "travel", "point": goal["point"], "gap": goal["gap_m"]}),
        Some("seek_shade") => json!({"do": "shade"}),
        Some("undock") => json!({"do": "undock"}),
        Some("refuel") => json!({
            "do": "refuel",
            "amount": goal["amount"],
            "fuel_type": goal["fuel_type"],
            "floor_kg": goal["target_kg"],
            "to_kg": goal["explicit_to_kg"],
        }),
        Some("use_item") => json!({"do": "use", "type": goal["item_type"]}),
        Some("jump_gate") => json!({"do": "jump", "gate_to": goal["gate_to"], "target": goal["target_ball_id"]}),
        _ => return,
    };
    *goal = json!({
        "kind": "delegated_step",
        "step": step,
        "completed": goal["completed"] == true,
        "progress": goal["origin_system_id"],
    });
}

fn goal_priority(in_stack: u32) -> u8 {
    in_stack.try_into().unwrap_or(u8::MAX)
}

/// Lifts a mission's typed `Step` list into a level-triggered `ActiveGoal` for the arbiter.
pub fn mission_to_active_goal(
    mission_id: &str,
    priority: u32,
    mission_sha: &str,
    steps: &[MissionStep],
) -> Option<ActiveGoal> {
    let mut lifted: Vec<GoalKind> = steps.iter().map(|ms| lift(&ms.step)).collect();
    let goal = match lifted.len() {
        0 => return None,
        1 => lifted.remove(0),
        _ => GoalKind::Sequence { steps: lifted, cursor: 0 },
    };
    let parked_ok = steps.iter().enumerate().filter_map(|(at, ms)| Some((at, ms.risk.parked_ok? as usize)));
    let parked_ok: BTreeMap<_, _> = parked_ok.collect();
    Some(ActiveGoal {
        id: mission_id.to_owned(),
        priority: goal_priority(priority),
        mission_sha256: Some(mission_sha.to_owned()),
        background: steps.iter().all(|ms| ms.step.is_background()) && parked_ok.is_empty(),
        requires: Requirements::default(),
        parked_ok,
        goal,
    })
}

/// The goal of a mission that a stack lists.
pub(crate) fn stacked_goal(sm: &StackedMission, sha: &str) -> Option<ActiveGoal> {
    let goal = mission_to_active_goal(&sm.id, sm.priority, sha, &sm.mission.steps)?;
    Some(ActiveGoal { requires: sm.mission.requires.clone(), ..goal })
}

/// The loop itself waits and works the machines, and `runner::execute_step` does everything else.
fn lift(step: &Step) -> GoalKind {
    match step {
        Step::Wait { seconds } => {
            GoalKind::WaitUntil { duration_ms: (*seconds * 1000.0).max(0.0) as u64, until_ms: None }
        }
        Step::Recharge { to } => GoalKind::RechargeCap { target_mj: *to, stays: None },
        Step::Craft { module, module_id, recipe_id, runs, keep, fit } => {
            let machine_key = match (module, module_id) {
                (Some(ModuleTarget::ByName(name)), _) => format!("type:{}", name.to_ascii_lowercase()),
                (Some(ModuleTarget::ByType(by)), _) => format!("type:{}", by.type_name.to_ascii_lowercase()),
                (Some(ModuleTarget::ById(id)), _) | (None, Some(id)) => format!("id:{id}"),
                (None, None) => "type:printer".into(),
            };
            GoalKind::CraftOrder {
                machine_key,
                recipe_id: *recipe_id,
                runs: runs.unwrap_or(1).clamp(1, u32::MAX as u64) as u32,
                keep: keep.clone(),
                target_batches: 1,
                completed_batches: 0,
                batch_started: false,
                rest: 0,
                fit: *fit,
            }
        }
        Step::FinishOrders { .. } => GoalKind::FinishOrders,
        step => GoalKind::DelegatedStep {
            step: Box::new(step.clone()),
            completed: false,
            next: None,
            progress: Value::Null,
        },
    }
}

/// Logs an order before it goes out, with the step of the goal it belongs to.
pub(crate) fn log_order(goals: &[ActiveGoal], order: &CommandProposal, options: &RunOptions) {
    let Some(sink) = &options.log else { return };
    let goal = goals.iter().find(|goal| goal.id == order.goal_id);
    let (step, steps) = goal
        .and_then(|goal| match &goal.goal {
            GoalKind::Sequence { steps, cursor } => Some((cursor + 1, steps.len())),
            _ => None,
        })
        .unzip();
    sink.write(
        "decision",
        "arbiter",
        json!({
            "priority": order.priority,
            "goal_id": order.goal_id,
            "resource": order.resource,
            "reason": order.reason,
            "step": step,
            "steps": steps,
        }),
    );
}

/// Carries out an order. The answer is the game's, or what a step has found.
pub(crate) async fn execute_arbiter_command(
    client: &mut impl GhostClient,
    world: &ArbiterWorld,
    cmd: &ShipCommand,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    match cmd {
        ShipCommand::Stop => client.call("stop", json!({})).await,
        ShipCommand::SetShipPower { powered } => client.call("set_ship_power", json!({"on": powered})).await,
        ShipCommand::SwitchGun { module_ids, online } => {
            let orders: Vec<_> = module_ids.iter().map(|id| ("set_module_online", json!({"module_id": id, "online": online}))).collect();
            let answers = client.call_batch(&orders).await?.into_iter().collect::<Result<Vec<Value>>>()?;
            Ok(Value::Array(answers))
        }
        ShipCommand::CastAbort => client.call("cast_abort", json!({})).await,
        ShipCommand::CancelDocking => client.call("cancel_docking", json!({})).await,
        ShipCommand::UseConsumable { type_name } => use_item(client, type_name).await,
        // The daemon loop flies the Leap itself (`LeapLeg`) once this has the ship turning.
        ShipCommand::FlyToPoint {
            point,
            distance,
            go_around,
            ..
        } => {
            if let Some(here) = world.snap.position {
                ensure_within_travel(norm(sub(*point, here)))?;
            }
            let flight = json!({
                "ball_id": 0,
                "x": point[0],
                "y": point[1],
                "z": point[2],
                "distance": distance,
                "go_around": go_around,
            });
            order_flight(client, flight).await
        }
        ShipCommand::DeactivateLeap => match &world.fitted_leap_id {
            Some(id) => client.call("deactivate_module", json!({"module_id": id})).await,
            None => Ok(Value::Null),
        },
        ShipCommand::EscapeCast => {
            let label = Box::pin(cast_away(client, &world.ws, options)).await?;
            let _ = client.call("stop", json!({})).await;
            if let Some(ref sink) = options.log {
                sink.write("decision", "escape_cast", json!({"action": label}));
            }
            Ok(label.into())
        }
        ShipCommand::StartCraft {
            machine_key,
            recipe_id,
            runs,
            keep,
        } => {
            let slot = world
                .find_printer(machine_key)
                .with_context(|| format!("printer slot \"{machine_key}\" not found"))?;
            start_job(client, &slot.module_id, *recipe_id, Some(u64::from(*runs)), keep).await
        }
        ShipCommand::CollectCraft { machine_key, fit, .. } => {
            let slot = world
                .find_printer(machine_key)
                .with_context(|| format!("printer slot \"{machine_key}\" not found"))?;
            let collected = match client.call("collect_output", json!({"module_id": slot.module_id})).await {
                Err(err) if is_no_active_job_error(&err.to_string()) => return Ok(Value::Null),
                collected => collected?,
            };
            if *fit {
                fit_collected(client, &collected).await;
            }
            Ok(collected)
        }
        ShipCommand::StopMining => match &world.fitted_miner_id {
            Some(id) => client.call("stop_mining", json!({"module_id": id})).await,
            None => Ok(Value::Null),
        },
        ShipCommand::RepairHull => {
            repair_hull(client, &world.snap, options).await;
            Ok(Value::Null)
        }
        ShipCommand::StopRepair { module_id } => {
            client.call("deactivate_module", json!({"module_id": module_id})).await
        }
        ShipCommand::EngageTarget {
            target_ball_id,
            weapon_module_id,
        } if world.fitted_weapon_aimed => {
            shoot_back(client, weapon_module_id, target_ball_id, fight_moves(world), world.snap.capacitor, options).await
        }
        ShipCommand::EngageTarget {
            target_ball_id,
            weapon_module_id,
        } => {
            let _ = client
                .call("lock_target", json!({"ball_id": target_ball_id}))
                .await;
            let _ = client
                .call("select_target", json!({"ball_id": target_ball_id}))
                .await;
            client.call("activate_module", json!({"module_id": weapon_module_id})).await
        }
        ShipCommand::ExecuteStep { step, known_wrecks, drill_reach_m } => {
            let (known_wrecks, drill_reach_m) = (known_wrecks.clone(), *drill_reach_m);
            let options = RunOptions { known_wrecks, drill_reach_m, ..options.clone() };
            fly_step(client, step, baseline_hull_damage, options).await
        }
    }
}

/// How the ship moves while it fights the attacker of the duel by the strategy that the policy gives for them, which takes
/// a gun that the ship aims and a Leap. `None` where the policy gives none.
pub(crate) fn fight_moves(world: &ArbiterWorld) -> Option<FightMoves> {
    let duel = world.active_duel_assessment.as_ref().filter(|duel| !duel.strategy.is_empty())?;
    let can = world.fitted_weapon_aimed && world.fitted_leap_id.is_some();
    can.then(|| FightMoves { name: duel.strategy_name.clone(), lines: duel.strategy.clone(), reach_m: world.fitted_weapon_range_m })
}

/// Flies a step for the loop. In danger the step only stops the ship, and the loop gets it away and starts the step again.
async fn fly_step(
    client: &mut impl GhostClient,
    step: &Step,
    baseline_hull_damage: f64,
    mut options: RunOptions,
) -> Result<Value> {
    options.limits.indoors = step.is_indoors();
    Box::pin(execute_step(client, step, baseline_hull_damage, &options)).await
}

/// The goals that want the ship now, the most urgent one first.
pub(crate) fn want_ship(goals: &[ActiveGoal], solar_system_id: u64) -> impl Iterator<Item = &ActiveGoal> {
    goals.iter().filter(move |goal| goal.needs_ship() && goal.rests_until(Some(solar_system_id)).is_none())
}

/// How many players may be near the ship, by the step of the first goal that wants it.
pub(crate) fn active_step_parked_ok(goals: &[ActiveGoal], solar_system_id: u64) -> Option<usize> {
    let goal = want_ship(goals, solar_system_id).next()?;
    goal.parked_ok.get(&goal.steps_done()).copied()
}

/// The step that a goal is at.
pub(crate) fn current_step(goal: &GoalKind) -> Option<&GoalKind> {
    match goal {
        GoalKind::Sequence { steps, cursor } => steps.get(*cursor).and_then(current_step),
        step => Some(step),
    }
}

fn current_step_mut(goal: &mut GoalKind) -> Option<&mut GoalKind> {
    match goal {
        GoalKind::Sequence { steps, cursor } => steps.get_mut(*cursor).and_then(current_step_mut),
        step => Some(step),
    }
}

/// The ship that a step spars with, by ball id. The step keeps it under this name in its `progress`, so that the loop
/// goes by it as well, between two tries of the step and in its first look after it.
pub(crate) fn spars_with(progress: &Value) -> Option<String> {
    progress["spars_with"].as_str().map(str::to_owned)
}

/// The ship that the first goal that wants ours spars with, by ball id.
pub(crate) fn partner(goals: &[ActiveGoal], solar_system_id: u64) -> Option<String> {
    match current_step(&want_ship(goals, solar_system_id).next()?.goal)? {
        GoalKind::DelegatedStep { progress, .. } => spars_with(progress),
        _ => None,
    }
}

/// The step of the first goal that wants the ship, unless the loop flies it itself.
fn first_step(goals: &[ActiveGoal], solar_system_id: u64) -> Option<&Step> {
    match current_step(&want_ship(goals, solar_system_id).next()?.goal)? {
        GoalKind::DelegatedStep { step, .. } => Some(step),
        _ => None,
    }
}

/// Whether the step of the first goal that wants the ship keeps it inside a structure.
pub(crate) fn is_indoors(goals: &[ActiveGoal], solar_system_id: u64) -> bool {
    first_step(goals, solar_system_id).is_some_and(Step::is_indoors)
}

/// Whether that step does not begin beside raiders who could kill the ship.
pub(crate) fn flees_raiders(goals: &[ActiveGoal], solar_system_id: u64) -> bool {
    matches!(
        first_step(goals, solar_system_id),
        Some(Step::Harvest { .. } | Step::Extract { .. } | Step::TakeNearby { .. } | Step::LootNearby { .. })
    )
}

/// Whether not even the hits of raiders are a reason to leave by themselves: for a goal that is at a wreck round, or at
/// its drill or past it. They are for a drill that breaks off when its targets lock the ship, and for what comes after.
pub(crate) fn stands_raiders(goal: &GoalKind) -> bool {
    is_at_a_round(goal) || drill_breaks_off_at_a_lock(goal) == Some(false)
}

/// Whether already a lock by raiders is a reason to leave: for a goal that is at a drill that breaks off when its targets
/// lock the ship, or past it.
pub(crate) fn flees_locks(goal: &GoalKind) -> bool {
    !is_at_a_round(goal) && drill_breaks_off_at_a_lock(goal) == Some(true)
}

fn is_at_a_round(goal: &GoalKind) -> bool {
    matches!(current_step(goal), Some(GoalKind::DelegatedStep { step, .. }) if matches!(**step, Step::WreckRound { .. }))
}

/// Whether the last drill up to where a goal is breaks off when its targets lock the ship. `None` before its first.
fn drill_breaks_off_at_a_lock(goal: &GoalKind) -> Option<bool> {
    let flown = match goal {
        GoalKind::Sequence { steps, cursor } => &steps[..steps.len().min(cursor + 1)],
        step => std::slice::from_ref(step),
    };
    flown.iter().rev().find_map(|step| match step {
        GoalKind::DelegatedStep { step, .. } => match **step {
            Step::KiteDrill { break_on_lock, .. } => Some(break_on_lock == Some(true)),
            _ => None,
        },
        _ => None,
    })
}

/// Whether a goal has a drill still to fly, for which the ship needs its guns.
pub(crate) fn flies_drill(goal: &GoalKind) -> bool {
    match goal {
        GoalKind::Sequence { steps, cursor } => steps.iter().skip(*cursor).any(flies_drill),
        GoalKind::DelegatedStep { step, completed, .. } => !completed && matches!(**step, Step::KiteDrill { .. }),
        _ => false,
    }
}

/// Whether the step that a goal is at takes the ship on from wherever an escape has left it.
pub(crate) fn flies_on(goal: &GoalKind) -> bool {
    let stays = |step: &GoalKind| {
        matches!(step, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders | GoalKind::WaitUntil { .. })
    };
    current_step(goal).is_some_and(|step| !stays(step))
}

pub(crate) fn goal_contains_craft(kind: &GoalKind) -> bool {
    match kind {
        GoalKind::CraftOrder { .. } | GoalKind::FinishOrders => true,
        GoalKind::Sequence { steps, .. } => steps.iter().any(goal_contains_craft),
        _ => false,
    }
}

/// The craft order that a goal is working on now, if any.
fn craft_order(goal: &mut ActiveGoal) -> Option<&mut GoalKind> {
    current_step_mut(&mut goal.goal).filter(|step| matches!(step, GoalKind::CraftOrder { .. }))
}

/// Books a round that is over and comes back. It ended with what it found, or early because of an error. From one that
/// ended early the ship comes home first, and that is booked in the same way. Returns whether the goal is such a round.
pub(crate) fn book_round(
    state: &mut ArbiterState,
    goal_id: &str,
    end: Result<&Value, &str>,
    started_ms: u64,
    solar_system_id: u64,
    options: &RunOptions,
) -> bool {
    state.note_exchange(solar_system_id, options);
    let clock = state.wreck_clock.as_ref().filter(|clock| clock.solar_system_id == solar_system_id);
    let by_clock = clock.and_then(|clock| clock.next_for(started_ms, now_ms()));
    let goal = state.goals.iter_mut().find(|goal| goal.id == goal_id && goal.repeats());
    let step = goal.and_then(|goal| current_step_mut(&mut goal.goal));
    let Some(GoalKind::DelegatedStep { step, next, progress, .. }) = step else { return false };
    let so_far = found_by_then(progress.take());
    let mut last = next.take();
    let ended_early = last.as_mut().and_then(|last| last.ended_early.take());
    let was_way_home = ended_early.is_some();
    let mut found = ended_early.or(end.ok().cloned()).unwrap_or(so_far);
    let mut after = match last {
        Some(booked) if was_way_home => booked,
        last => NextRound::after(&found, started_ms, solar_system_id, last, by_clock),
    };
    if let Err(why) = end {
        let mut errors = found["errors"].as_array().cloned().unwrap_or_default();
        errors.push(json!(why));
        found["errors"] = json!(errors);
    }
    if was_way_home || end.is_err() {
        found["returned"] = json!(was_way_home && end.is_ok());
    }
    if end.is_err() && !was_way_home && step.way_home().is_some() {
        after.ended_early = Some(found);
    } else if let Some(sink) = &options.log {
        let next_in_s = after.due_ms.saturating_sub(now_ms()) / 1_000;
        sink.write("decision", "round_done", json!({"goal_id": goal_id, "next_in_s": next_in_s, "found": found}));
    }
    *next = Some(after);
    true
}

/// Lets a wreck round that cannot go on where it is do so at its next lookout. Returns whether there is one.
pub(crate) fn leave_lookout(goals: &mut [ActiveGoal], goal_id: &str, why: &str, options: &RunOptions) -> bool {
    let goal = goals.iter_mut().find(|goal| goal.id == goal_id);
    let step = goal.and_then(|goal| current_step_mut(&mut goal.goal));
    let Some(GoalKind::DelegatedStep { step, progress, .. }) = step else { return false };
    let Step::WreckRound { lookouts, .. } = &**step else { return false };
    let Some(name) = wreck::leave_lookout(progress, lookouts.as_deref(), why) else { return false };
    options.log_decision("lookout_left", json!({"goal_id": goal_id, "lookout": name, "reason": why}));
    true
}

/// The stack file, and what it said when the goals were last set by it.
#[derive(Default)]
pub(crate) struct StackWatch {
    pub path: Option<PathBuf>,
    /// What a mission has to pass to be flown. Without it, it only has to declare what its steps need.
    pub vet: Option<fn(&StackedMission, &RunOptions) -> Result<()>>,
    taken_up: Option<String>,
    /// Whether a goal was left as it was then, because a step of it was under way.
    is_partial: bool,
}

impl StackWatch {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path: Some(path), ..Self::default() }
    }

    /// Sets the goals by the stack file when it has changed: those that are gone from it or whose mission is another
    /// one now go, the new ones come, and all have the file's priorities. A finished mission stays finished for as long
    /// as the file lists it, and one that may not be flown is given up at once. The goal `flying` has a step under way,
    /// which ends before the mission changes. Returns what has changed.
    pub(crate) fn follow(
        &mut self,
        state: &mut ArbiterState,
        failures: &mut HashMap<String, GoalFailure>,
        status: &mut DaemonStatus,
        flying: Option<&str>,
        options: &RunOptions,
    ) -> Vec<HotReloadEvent> {
        let mut changes = Vec::new();
        let Some(path) = &self.path else { return changes };
        let Ok(raw) = std::fs::read_to_string(path) else { return changes };
        let is_known = self.taken_up.as_ref() == Some(&raw);
        if is_known && (flying.is_some() || !self.is_partial) {
            return changes;
        }
        (self.taken_up, self.is_partial) = (Some(raw), flying.is_some());
        let mut note = |kind: &str, id: &str, priority: Option<u32>, detail: String| {
            // The second look at the same file is for the goal that had a step under way.
            if kind != "rejected" || !is_known {
                changes.push(HotReloadEvent { kind: kind.into(), mission_id: id.to_owned(), priority, detail });
            }
        };
        let tell = |what: &str, payload: Value| {
            if let Some(sink) = &options.log {
                sink.write("decision", what, payload);
            }
        };
        let loaded = match load_stacked_missions_from_file(path) {
            Ok(loaded) => loaded,
            Err(err) => {
                status.last_event = Some(format!("stack_reload_error: {err:#}"));
                tell("stack_error", json!({"path": path, "error": format!("{err:#}")}));
                note("rejected", "<stack.toml>", None, format!("{err:#}"));
                return changes;
            }
        };
        let listed: HashMap<String, String> =
            loaded.iter().filter_map(|sm| Some((sm.id.clone(), mission_sha256(&sm.mission).ok()?))).collect();
        let vet = self.vet.unwrap_or(|sm, _| sm.mission.check_allow());
        let refused = |sm: &StackedMission| Some((sm.id.clone(), format!("{:#}", vet(sm, options).err()?)));
        let refused: HashMap<String, String> =
            loaded.iter().filter(|sm| flying != Some(&sm.id)).filter_map(refused).collect();
        let before = state.clone();
        state.goals.retain(|goal| {
            let sha = listed.get(&goal.id);
            let stays = goal.id == "bingo-home" || flying == Some(&goal.id);
            if stays || (sha.is_some() && sha == goal.mission_sha256.as_ref()) {
                return !refused.contains_key(&goal.id);
            }
            let reason = if sha.is_some() { "mission changed in stack manifest" } else { "removed from stack manifest" };
            status.last_event = Some(format!("goal_removed: {}", goal.id));
            tell("goal_removed", json!({"goal_id": goal.id, "reason": reason}));
            note("removed", &goal.id, None, reason.into());
            if let (Some(sha), Some(next)) = (&goal.mission_sha256, goal.next_round()) {
                state.next_rounds.insert(sha.clone(), next.clone());
            }
            false
        });
        state.next_rounds.retain(|_, next| next.due_ms > now_ms());
        failures.retain(|id, _| state.goals.iter().any(|goal| goal.id == *id));
        // A mission that leaves the file and comes back runs again.
        state.completed_missions.retain(|key| listed.iter().any(|(id, sha)| *key == format!("{id}:{sha}")));
        for sm in loaded {
            let Some(sha) = listed.get(&sm.id) else { continue };
            let key = format!("{}:{sha}", sm.id);
            if state.completed_missions.contains(&key) {
                status.last_event = Some(format!("stack_skipped_completed: {}", sm.id));
                tell("stack_skipped", json!({"goal_id": sm.id, "reason": "already_completed", "key": key}));
            } else if let Some(why) = refused.get(&sm.id) {
                status.last_event = Some(format!("goal_failed: {}: {why}", sm.id));
                tell("goal_failed", json!({"goal_id": sm.id, "error": why}));
                note("rejected", &sm.id, Some(sm.priority), why.clone());
                state.completed_missions.insert(key);
            } else if let Some(goal) = state.goals.iter_mut().find(|goal| goal.id == sm.id) {
                goal.priority = goal_priority(sm.priority);
            } else {
                state.goals.extend(stacked_goal(&sm, sha));
                note("added", &sm.id, Some(sm.priority), format!("{} step(s)", sm.mission.steps.len()));
            }
        }
        if *state != before {
            state.goals.sort_by_key(|goal| goal.priority);
            let _ = state.save();
        }
        changes
    }
}

/// Takes a finished goal off the list and remembers its mission, so that the stack file does not bring it back.
/// Returns what the hooks are told.
pub(crate) fn retire(state: &mut ArbiterState, idx: usize, status: &mut DaemonStatus, options: &RunOptions) -> Value {
    let done = state.goals.remove(idx);
    status.stack_runs += 1;
    status.last_event = Some(format!("goal_done: {}", done.id));
    options.log_decision("mission_done", json!({"goal_id": done.id}));
    let told = json!({"goal_id": done.id, "priority": done.priority});
    state.remember(done);
    told
}

/// Books a job that was started, or whose output was collected, by what the game has answered. The batch counts for the
/// goal that started it, whoever collects it.
pub(crate) fn book_craft(
    state: &mut ArbiterState,
    slots: &mut HashMap<String, IndustrySlot>,
    order: &CommandProposal,
    found: &Value,
    options: &RunOptions,
) {
    let goal_id = &order.goal_id;
    let module_of = |key: &str| find_slot(slots, key).map(|slot| slot.module_id.clone());
    let (module, now_is, what, told) = match &order.command {
        ShipCommand::StartCraft { machine_key, recipe_id, runs, .. } => {
            state.active_jobs.insert(machine_key.clone(), *recipe_id);
            let started = found["runs"].as_f64().map_or(*runs, |started| started as u32);
            let goal = state.goals.iter_mut().find(|goal| goal.id == *goal_id);
            if let Some(GoalKind::CraftOrder { batch_started, rest, .. }) = goal.and_then(craft_order) {
                (*batch_started, *rest) = (true, runs.saturating_sub(started));
            }
            let told = json!({"goal_id": goal_id, "machine": machine_key, "recipe_id": recipe_id, "runs": started});
            (module_of(machine_key), IndustryJobState::Running, "craft_started", told)
        }
        ShipCommand::CollectCraft { machine_key, recipe_id, .. } => {
            state.active_jobs.remove(machine_key);
            let module = module_of(machine_key);
            for wanted in state.goals.iter_mut().filter_map(craft_order) {
                if let GoalKind::CraftOrder { machine_key, recipe_id: made, batch_started: true, .. } = &*wanted
                    && made == recipe_id
                    && module_of(machine_key) == module
                {
                    count_batch(wanted);
                    break;
                }
            }
            let told = json!({"goal_id": goal_id, "machine": machine_key, "recipe_id": recipe_id});
            (module, IndustryJobState::Idle, "crafted", told)
        }
        _ => return,
    };
    for slot in slots.values_mut().filter(|slot| Some(&slot.module_id) == module.as_ref()) {
        slot.state = now_is.clone();
    }
    if let Some(sink) = &options.log {
        sink.write("decision", what, told);
    }
}

/// Counts the batch of a craft that is out of its machine, or goes on with the runs that its job could not take.
fn count_batch(craft: &mut GoalKind) {
    if let GoalKind::CraftOrder { runs, completed_batches, batch_started, rest, .. } = craft {
        *batch_started = false;
        match *rest {
            0 => *completed_batches = completed_batches.saturating_add(1),
            left => *runs = left,
        }
    }
}

/// Books the jobs that a new look at the machines no longer finds: what they made is aboard, because someone else took
/// it out, or because the answer to the order for it was lost. None of them is started again.
pub(crate) fn book_jobs_gone(
    state: &mut ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    options: &RunOptions,
) {
    for goal in &mut state.goals {
        let goal_id = goal.id.clone();
        if let Some(craft) = craft_order(goal)
            && let GoalKind::CraftOrder { machine_key, recipe_id, batch_started: true, .. } = &*craft
            && find_slot(slots, machine_key).is_some_and(|slot| slot.state == IndustryJobState::Idle)
        {
            state.active_jobs.remove(machine_key);
            let told = json!({"goal_id": goal_id, "machine": machine_key, "recipe_id": recipe_id, "was_gone": true});
            options.log_decision("crafted", told);
            count_batch(craft);
        }
    }
}

/// How far the step that a goal is at had come when it was last interrupted.
pub(crate) fn progress_of<'a>(goals: &'a mut [ActiveGoal], goal_id: &str) -> Option<&'a mut Value> {
    let goal = goals.iter_mut().find(|goal| goal.id == goal_id)?;
    match current_step_mut(&mut goal.goal)? {
        GoalKind::DelegatedStep { progress, .. } => Some(progress),
        _ => None,
    }
}

pub(crate) fn mark_one_shot_goal_completed(goals: &mut [ActiveGoal], goal_id: &str) {
    for goal in goals.iter_mut().filter(|goal| goal.id == goal_id) {
        if let Some(GoalKind::DelegatedStep { completed, .. }) = current_step_mut(&mut goal.goal) {
            *completed = true;
        }
    }
}

pub(crate) fn parse_industry_slots(ind: &Value) -> HashMap<String, IndustrySlot> {
    let mut map = HashMap::new();
    for m in ind["modules"].as_array().into_iter().flatten() {
        let Some(mid) = m.get("module_id").filter(|v| !v.is_null()).cloned() else {
            continue;
        };
        let type_name = m["name"].as_str().unwrap_or("Printer").to_owned();
        let state = match m["job"]["state"].as_str().unwrap_or("idle") {
            "ready" | "complete" | "done" => IndustryJobState::Ready,
            "running" | "active" | "in_progress" => IndustryJobState::Running,
            _ => IndustryJobState::Idle,
        };
        let slot = IndustrySlot {
            module_id: mid.clone(),
            type_name: type_name.clone(),
            state,
            recipe_id: m["job"]["recipe_id"].as_u64(),
            is_refiner: m["kind"] == "processor" && m["online"] == true,
        };
        let type_key = format!("type:{}", type_name.to_ascii_lowercase());
        map.insert(type_key, slot.clone());
        if let Some(id_str) = mid
            .as_u64()
            .map(|n| n.to_string())
            .or_else(|| mid.as_str().map(str::to_owned))
        {
            map.insert(format!("id:{id_str}"), slot);
        }
    }
    map
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::exec::leap_game::PRINTER_ID;
    use crate::mission::parse_mission_doc_str;
    use gmind_client::MockClient;

    pub(crate) fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gmind_arbiter_{tag}_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn only_the_most_urgent_goal_moves_the_ship_while_the_others_work_beside_it() {
        use ResourceSlot::{CargoTransfer, CastSlot, HullMotion, Printer, ShipSystem};
        let order = |(priority, goal, resource): (u8, &str, ResourceSlot)| CommandProposal {
            priority,
            goal_id: goal.into(),
            resource,
            command: ShipCommand::Stop,
            reason: String::new(),
        };
        let winners = |orders: Vec<(u8, &str, ResourceSlot)>| -> Vec<String> {
            let won = arbitrate(orders.into_iter().map(order).collect(), &HashSet::new());
            won.into_iter().map(|win| win.goal_id).collect()
        };
        let beside = [(4, "prints", Printer { key: "1".into() }), (4, "salve", ShipSystem)];
        for first in [HullMotion, CastSlot, CargoTransfer] {
            for second in [HullMotion, CastSlot, CargoTransfer] {
                let mut orders = vec![(3, "second", second.clone()), (2, "first", first.clone())];
                orders.extend(beside.clone());
                assert_eq!(winners(orders), ["first", "prints", "salve"], "{first:?} before {second:?}");
            }
        }
        // An escape can fly while it plots its cast.
        assert_eq!(winners(vec![(0, "escape", HullMotion), (0, "escape", CastSlot)]), ["escape", "escape"]);
    }

    #[test]
    fn arbitrate_allows_concurrent_foreground_flight_and_background_craft_and_resolves_conflicts() {
        let proposals = vec![
            // P2 background craft on Printer A
            CommandProposal {
                priority: 3,
                goal_id: "craft-p2".into(),
                resource: ResourceSlot::Printer {
                    key: "type:emergency printer".into(),
                },
                command: ShipCommand::StartCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 99,
                    runs: 1,
                    keep: Vec::new(),
                },
                reason: "lower priority craft".into(),
            },
            // P1 foreground travel on HullMotion
            CommandProposal {
                priority: 2,
                goal_id: "travel-p1".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: [50_000.0, 0.0, 0.0],
                    distance: 50.0,
                    go_around: true,
                    activate_leap: false,
                    into_shade: false,
                },
                reason: "foreground travel".into(),
            },
            // P1 higher-priority craft competing for the SAME Printer A
            CommandProposal {
                priority: 2,
                goal_id: "craft-p1".into(),
                resource: ResourceSlot::Printer {
                    key: "type:emergency printer".into(),
                },
                command: ShipCommand::StartCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 42,
                    runs: 2,
                    keep: Vec::new(),
                },
                reason: "higher priority craft".into(),
            },
        ];

        let winners = arbitrate(proposals, &HashSet::new());
        assert_eq!(winners.len(), 2, "HullMotion + Printer run concurrently in one tick");
        assert!(winners.iter().any(|w| w.goal_id == "travel-p1"));
        assert!(winners.iter().any(|w| w.goal_id == "craft-p1"));
        assert!(
            !winners.iter().any(|w| w.goal_id == "craft-p2"),
            "lower-priority printer conflict must lose"
        );
    }

    #[test]
    fn arbitrate_p0_safety_preempts_all_lower_priority_hull_commands() {
        let mut blocked = HashSet::new();
        blocked.insert(ResourceSlot::HullMotion);
        let proposals = vec![
            CommandProposal {
                priority: 2,
                goal_id: "travel-p1".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: [99_000.0, 0.0, 0.0],
                    distance: 50.0,
                    go_around: true,
                    activate_leap: false,
                    into_shade: false,
                },
                reason: "mission travel".into(),
            },
            CommandProposal {
                priority: 0,
                goal_id: "P0:safety".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: [5_000.0, 0.0, 0.0],
                    distance: 50.0,
                    go_around: true,
                    activate_leap: false,
                    into_shade: true,
                },
                reason: "escape to shade".into(),
            },
        ];
        let winners = arbitrate(proposals, &blocked);
        assert_eq!(winners.len(), 1);
        assert_eq!(winners[0].goal_id, "P0:safety");
    }

    #[test]
    fn arbiter_state_round_trips_level_triggered_goals() {
        let dir = temp_dir("state");
        let path = dir.join("daemon_state.json");
        let mut st = ArbiterState::default();
        st.goals.push(ActiveGoal {
            id: "salves".into(),
            priority: 2,
            mission_sha256: Some("abc123".into()),
            background: true,
            requires: Requirements::default(),
            parked_ok: BTreeMap::from([(0, 12)]),
            goal: GoalKind::CraftOrder {
                machine_key: "type:emergency printer".into(),
                recipe_id: 77,
                runs: 2,
                keep: vec!["Platinoids".into()],
                target_batches: 3,
                completed_batches: 1,
                batch_started: true,
                rest: 0,
                fit: false,
            },
        });
        st.completed_missions.insert("done".into());
        st.file = Some(path.clone());
        st.save().unwrap();

        let loaded = ArbiterState::load(&path).unwrap();
        assert_eq!(loaded.goals.len(), 1);
        assert_eq!(loaded.completed_missions, st.completed_missions);
        let _ = std::fs::remove_dir_all(&dir);
    }

    pub(crate) fn goal_of(steps: &str) -> ActiveGoal {
        mission_to_active_goal("mission", 1, "sha123", &crate::step::parse_mission_str(steps).unwrap()).unwrap()
    }

    #[test]
    fn the_loop_waits_and_works_the_machines_and_leaves_every_other_step_to_the_runner() {
        let beside = r#"{"do": "recharge", "to": 200}, {"do": "wait", "seconds": 5}, {"do": "craft", "recipe_id": 1},
            {"do": "finish_orders"}, {"do": "use", "type": "Thermal Salve"}, {"do": "refuel", "to_kg": 400}"#;
        let is_own = |goal: &ActiveGoal| {
            let GoalKind::Sequence { steps, .. } = &goal.goal else { panic!("{goal:?}") };
            steps.iter().map(|step| !matches!(step, GoalKind::DelegatedStep { .. })).collect::<Vec<_>>()
        };
        let goal = goal_of(&format!("[{beside}]"));
        assert!(goal.background);
        assert_eq!(is_own(&goal), [true, true, true, true, false, false]);
        for more in [
            r#"{"do": "undock"}"#,
            r#"{"do": "travel", "point": [1000, 0, 0]}"#,
            r#"{"do": "jump", "gate_to": "SYS-B"}"#,
            r#"{"do": "harvest", "kind": "Grist", "stock": 100, "yields": {"Grist Ore": 10}}"#,
        ] {
            let goal = goal_of(&format!("[{beside}, {more}]"));
            assert_eq!((goal.background, is_own(&goal)[6]), (false, false), "{more}");
        }
        // One that waits where others are parked keeps the ship there.
        let among_players = goal_of(&format!(r#"[{beside}, {{"do": "wait", "seconds": 5, "parked_ok": 2}}]"#));
        assert_eq!((among_players.background, is_own(&among_players)[6]), (false, true));
    }

    #[test]
    fn a_mission_needs_the_ship_until_it_only_has_work_for_the_machines_left() {
        let mission = r#"[{"do": "undock"}, {"do": "craft", "recipe_id": 1}, {"do": "wait", "seconds": 5},
            {"do": "craft", "recipe_id": 1}, {"do": "finish_orders"}]"#;
        let needs_at = |done| {
            let mut goal = goal_of(mission);
            let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
            *cursor = done;
            goal.needs_ship()
        };
        assert_eq!([0, 1, 2, 3, 4].map(needs_at), [true, true, true, false, false]);
        // From then on the next mission has it.
        let next = ActiveGoal { id: "next".into(), ..goal_of(r#"[{"do": "undock"}]"#) };
        let has_ship = |done| {
            let mut goals = [goal_of(mission), next.clone()];
            let GoalKind::Sequence { cursor, .. } = &mut goals[0].goal else { panic!("{goals:?}") };
            *cursor = done;
            want_ship(&goals, 30_000_001).next().map(|goal| goal.id.clone())
        };
        assert_eq!([2, 3].map(has_ship), ["mission", "next"].map(|id| Some(id.to_owned())));
        assert!(!goal_of(r#"[{"do": "wait", "seconds": 5}, {"do": "craft", "recipe_id": 1}]"#).needs_ship());
        let mut goal = goal_of(r#"[{"do": "craft", "recipe_id": 1, "parked_ok": 2}, {"do": "craft", "recipe_id": 1}]"#);
        assert!(goal.needs_ship(), "among parked players");
        let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
        *cursor = 1;
        assert!(!goal.needs_ship(), "after that");
    }

    #[test]
    fn a_goal_flies_a_drill_until_it_is_past_it() {
        let flies_at = |done| {
            let mut goal = goal_of(r#"[{"do": "wait", "seconds": 5}, {"do": "kite_drill"}, {"do": "wreck_round"}]"#);
            let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
            *cursor = done;
            flies_drill(&goal.goal)
        };
        assert_eq!([0, 1, 2].map(flies_at), [true, true, false]);
        assert!(!flies_drill(&goal_of(r#"[{"do": "wreck_round"}]"#).goal));
    }

    #[test]
    fn a_goal_stands_raiders_in_a_round_and_from_a_drill_on_and_flees_them_from_one_that_breaks_off_at_a_lock() {
        let (wait, drill) = (r#"{"do": "wait", "seconds": 5}"#, r#"{"do": "kite_drill"}"#);
        let (breaks_off, round) = (r#"{"do": "kite_drill", "break_on_lock": true}"#, r#"{"do": "wreck_round"}"#);
        const LEAVES_AT_A_HIT: (bool, bool) = (false, false);
        const STANDS: (bool, bool) = (true, false);
        const FLEES_LOCKS: (bool, bool) = (false, true);
        let of = |goal: &GoalKind| (stands_raiders(goal), flees_locks(goal));
        for (steps, expected) in [
            ([wait, round, wait], [LEAVES_AT_A_HIT, STANDS, LEAVES_AT_A_HIT]),
            ([drill, round, wait], [STANDS, STANDS, STANDS]),
            ([breaks_off, round, wait], [FLEES_LOCKS, STANDS, FLEES_LOCKS]),
            ([wait, drill, wait], [LEAVES_AT_A_HIT, STANDS, STANDS]),
            ([drill, breaks_off, wait], [STANDS, FLEES_LOCKS, FLEES_LOCKS]),
            ([breaks_off, wait, drill], [FLEES_LOCKS, FLEES_LOCKS, STANDS]),
        ] {
            let at = |done| {
                let mut goal = goal_of(&format!("[{}]", steps.join(", ")));
                let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
                *cursor = done;
                of(&goal.goal)
            };
            assert_eq!([0, 1, 2].map(at), expected, "{steps:?}");
        }
        assert_eq!(of(&goal_of(&format!("[{drill}]")).goal), STANDS);
    }

    #[test]
    fn a_goal_flees_raiders_where_it_works_beside_something() {
        let mine = r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1}]"#;
        for (steps, flees) in [
            (mine, true),
            (r#"[{"do": "extract"}]"#, true),
            (r#"[{"do": "take_nearby", "type": "Silicate Ore"}]"#, true),
            (r#"[{"do": "loot_nearby"}]"#, true),
            (r#"[{"do": "wait", "seconds": 5}, {"do": "loot_nearby"}]"#, false),
            (r#"[{"do": "wreck_round", "lookouts": [{"point": [1, 2, 3], "beacons": [[4, 5, 6]]}]}]"#, false),
        ] {
            assert_eq!(flees_raiders(&[goal_of(steps)], 30_000_001), flees, "{steps}");
        }
    }

    /// A cool ship in shade.
    fn ship_at_rest() -> SafetySnapshot {
        let ship = json!({"in_space": true, "ball_id": "self-1", "position": [10_000.0, 0.0, 0.0], "speed": 0.0});
        let temperature = json!({"external": 3.0, "internal": 40.0, "overheat_at": 500.0});
        let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0});
        let vitals = json!({"hull_hp": 2_000.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 900.0});
        let limits = SafetyLimits::default();
        crate::safety::snapshot_from_values(&ship, &temperature, &shell, &vitals, &json!({}), &limits)
    }

    #[test]
    fn a_jump_is_over_once_the_ship_is_in_another_system() {
        let mut goal = goal_of(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#);
        let mut world = world_of(ship_at_rest());
        // While the game loads a system it names none.
        for (system, internal_k, wanted) in [
            (30_000_001, 40.0, "Propose"),
            (30_000_001, 40.0, "Propose"),
            (0, 40.0, "Propose"),
            // The ship waits until it is cool enough to go through.
            (30_000_001, 5_000.0, "Held"),
            (30_000_002, 5_000.0, "Done"),
        ] {
            (world.snap.solar_system_id, world.ws.internal_k) = (system, internal_k);
            let wants = format!("{:?}", goal.tick(&world));
            assert!(wants.starts_with(wanted), "in {system} at {internal_k} K: {wants}");
        }
    }

    #[test]
    fn a_step_that_comes_before_a_drill_is_told_how_far_the_drill_reaches() {
        let world = world_of(ship_at_rest());
        let reach_m = |steps: &str| match goal_of(steps).tick(&world) {
            GoalTick::Propose(proposals) => match &proposals[0].command {
                ShipCommand::ExecuteStep { drill_reach_m, .. } => *drill_reach_m,
                command => panic!("{command:?}"),
            },
            told => panic!("{told:?}"),
        };
        let travel = r#"{"do": "travel", "target": {"type": "Frail Mycena"}, "gap": 10000}"#;
        assert_eq!(reach_m(&format!(r#"[{travel}, {{"do": "kite_drill", "max_range_m": 20000}}]"#)), Some(20_000.0));
        assert_eq!(reach_m(&format!(r#"[{travel}, {{"do": "kite_drill"}}]"#)), Some(43_000.0));
        assert_eq!(reach_m(&format!(r#"[{travel}, {{"do": "wreck_round"}}]"#)), None);
        assert_eq!(reach_m(&format!("[{travel}]")), None);
    }

    #[test]
    fn a_recharge_fails_when_the_ship_cannot_hold_as_much_or_gets_no_power() {
        let mut world = world_of(ship_at_rest());
        let mut at = |goal: &mut ActiveGoal, seconds: u64, charge: f64| {
            (world.now_ms, world.snap.capacitor) = (1_000 * seconds, charge);
            match goal.tick(&world) {
                GoalTick::Failed(why) => why,
                told => format!("{told:?}"),
            }
        };
        let mut goal = goal_of(r#"[{"do": "recharge", "to": 200}]"#);
        for (seconds, charge, told) in [
            (10, 100.0, "Blocked"),
            (69, 100.0, "Blocked"),
            (70, 100.0, "the ship does not charge, and stays at 100.0 MJ"),
            // Each try waits as long.
            (71, 100.0, "Blocked"),
            (130, 100.0, "Blocked"),
            (131, 100.5, "Blocked"),
            (190, 100.5, "Blocked"),
            (191, 100.5, "the ship does not charge"),
            (192, 200.0, "Done"),
        ] {
            let tells = at(&mut goal, seconds, charge);
            assert!(tells.starts_with(told), "{charge} MJ at {seconds} s: {tells}");
        }
        let too_much = at(&mut goal_of(r#"[{"do": "recharge", "to": 300}]"#), 200, 100.0);
        assert_eq!(too_much, "the ship cannot hold 300.0 MJ, but 250.0 MJ at most");
    }

    #[test]
    fn in_a_sun_without_shade_only_a_hot_ship_needs_an_escape_and_only_one_that_helps() {
        let mut world = world_of(SafetySnapshot { external_k: 560.0, ..ship_at_rest() });
        let ChainState::Open { contact: SafetyContact::Cover, plan: None, .. } = world.chain_state else {
            panic!("{:?}", world.chain_state)
        };
        let limits = SafetyLimits::default();
        for (internal_k, has_cast_gear, thermal_salves, is_needed) in [
            (440.0, true, 1, false),
            (460.0, false, 0, false),
            (460.0, false, 1, true),
            (460.0, true, 0, true),
        ] {
            (world.snap.internal_k, world.ws.internal_k) = (internal_k, internal_k);
            (world.has_cast_gear, world.ws.thermal_salves) = (has_cast_gear, thermal_salves);
            let told = escape_needed(&world, 0.0, &limits);
            assert_eq!(told, is_needed, "{internal_k} K, cast gear {has_cast_gear}, {thermal_salves} salves");
            // One that has begun ends where it can do no more.
            let mut escape = EscapeMode { active: true, ..EscapeMode::default() };
            let ends = matches!(escape.tick(&world, 0.0, &RunOptions::default()), EscapeTick::Resolved { .. });
            assert_eq!(ends, !is_needed, "{internal_k} K, cast gear {has_cast_gear}, {thermal_salves} salves");
        }
        world.has_cast_gear = false;
        world.snap.hull_damage = 26.0;
        assert!(escape_needed(&world, 0.0, &limits), "from an attack in any case");
    }

    #[test]
    fn a_mission_goes_on_where_an_older_version_has_left_it() {
        let dir = temp_dir("older_state");
        let path = dir.join("daemon_state.json");
        let steps = json!([
            {"kind": "undock"},
            {"kind": "refuel", "target_kg": 500.0, "amount": 3, "completed": true},
            {"kind": "refuel", "target_kg": 400.0, "explicit_to_kg": 400.0, "fuel_type": "D-Fuel", "completed": false},
            {"kind": "use_item", "item_type": "Thermal Salve", "completed": false},
            {"kind": "fly_to_point", "point": [1.0, 2.0, 3.0], "gap_m": 100.0},
            {"kind": "wait_until", "duration_ms": 5000},
            {"kind": "jump_gate", "target_ball_id": "7001"},
            {"kind": "jump_gate", "gate_to": "SYS-B", "origin_system_id": 30_000_001},
            {"kind": "delegated_step", "step": {"do": "dock", "target": "7002"}, "completed": false},
            {"kind": "seek_shade", "max_external_k": 50.0},
        ]);
        let goal = json!({"kind": "sequence", "steps": steps, "cursor": 7});
        let goals = json!([
            {"id": "trip", "priority": 1, "mission_sha256": "a", "background": false, "goal": goal},
            {"id": "one", "priority": 2, "mission_sha256": "b", "background": false, "goal": steps[4]},
        ]);
        let state = json!({"version": 1, "goals": goals, "completed_missions": ["done:c"], "updated_ms": 1});
        std::fs::write(&path, state.to_string()).unwrap();
        let loaded = ArbiterState::load(&path).unwrap();
        let [trip, one] = &loaded.goals[..] else { panic!("{:?}", loaded.goals) };
        let same = goal_of(
            r#"[{"do": "undock"}, {"do": "refuel", "amount": 3, "floor_kg": 500},
                {"do": "refuel", "fuel_type": "D-Fuel", "floor_kg": 400, "to_kg": 400},
                {"do": "use", "type": "Thermal Salve"}, {"do": "travel", "point": [1, 2, 3], "gap": 100},
                {"do": "wait", "seconds": 5}, {"do": "jump", "target": "7001"}, {"do": "jump", "gate_to": "SYS-B"},
                {"do": "dock", "target": "7002"}, {"do": "shade"}]"#,
        );
        let GoalKind::Sequence { steps: mut wanted, .. } = same.goal else { panic!() };
        assert_eq!(one.goal, wanted[4]);
        for (at, was_done, had) in [(1, true, Value::Null), (7, false, json!(30_000_001))] {
            let GoalKind::DelegatedStep { completed, progress, .. } = &mut wanted[at] else { panic!() };
            (*completed, *progress) = (was_done, had);
        }
        assert_eq!(trip.goal, GoalKind::Sequence { steps: wanted, cursor: 7 });
        assert!(loaded.completed_missions.contains("done:c"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn execute_arbiter_command_sends_valid_ghost_protocol_wire_arguments() {
        let mut client = MockClient::new();
        for cmd in [
            "start_job",
            "collect_output",
            "start_mining",
            "stop_mining",
            "set_ship_power",
            "cast_plot",
            "cast_commit",
        ] {
            client.set_default(cmd, json!({"ok": true}));
        }
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.001}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let mut industry = HashMap::new();
        industry.insert(
            "type:emergency printer".into(),
            IndustrySlot {
                module_id: json!(11),
                type_name: "Emergency Printer".into(),
                state: IndustryJobState::Idle,
                recipe_id: None,
                is_refiner: false,
            },
        );
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let world = ArbiterWorld {
            tick: 1,
            now_ms: 1_000,
            snap,
            ws: WorldState::default(),
            chain_state: chain(
                &WorldState::default(),
                &RiskEnvelope::default(),
                &SafetyCalibration::default(),
            ),
            industry,
            fitted_leap_id: Some(json!(22)),
            fitted_miner_id: Some(json!(55)),
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        let opts = RunOptions::default();

        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::StartCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 121,
                    runs: 2,
                    keep: Vec::new(),
                },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );
        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::CollectCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 121,
                    fit: false,
                },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );
        assert!(
            execute_arbiter_command(&mut client, &world, &ShipCommand::StopMining, 0.0, &opts)
                .await
                .is_ok()
        );
        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::SetShipPower { powered: true },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );

        let args_of = |cmd: &str| {
            client
                .history()
                .iter()
                .find(|c| c.command == cmd)
                .unwrap_or_else(|| panic!("missing {cmd}"))
                .arguments
                .clone()
        };
        assert_eq!(args_of("start_job"), json!({"module_id": 11, "recipe_id": 121, "runs": 2}));
        assert_eq!(args_of("collect_output"), json!({"module_id": 11}));
        assert_eq!(args_of("stop_mining"), json!({"module_id": 55}));
        assert_eq!(args_of("set_ship_power"), json!({"on": true}));
    }

    /// What a daemon without modules sees when it looks at `snap`.
    fn world_of(snap: SafetySnapshot) -> ArbiterWorld {
        let ws = snap.to_world_state(&[]);
        let chain_state = chain(&ws, &RiskEnvelope::default(), &SafetyCalibration::default());
        ArbiterWorld {
            tick: 1,
            now_ms: 1000,
            snap,
            ws,
            chain_state,
            industry: HashMap::new(),
            fitted_leap_id: None,
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        }
    }

    #[test]
    fn an_escape_is_over_only_where_its_leap_has_brought_the_ship() {
        let speed_after = |speed_mps: f64| {
            world_of(crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": speed_mps}),
                &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
                &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
                &json!({"ships": []}),
                &SafetyLimits::default(),
            ))
        };
        let options = RunOptions::default();
        let escape = EscapeMode { active: true, recoverable: true, ..EscapeMode::default() };
        // What the escape orders, while no goal may take the ship elsewhere.
        let orders = |escape: &mut EscapeMode, speed_mps| match escape.tick(&speed_after(speed_mps), 0.0, &options) {
            EscapeTick::Active { proposals, blocked_slots, .. } => {
                let moving = [ResourceSlot::HullMotion, ResourceSlot::CastSlot, ResourceSlot::CargoTransfer];
                assert!(moving.iter().all(|slot| slot.moves_ship() && blocked_slots.contains(slot)), "{blocked_slots:?}");
                proposals.len()
            }
            over => panic!("the ship still flies: {over:?}"),
        };
        let mut waits = escape.clone();
        assert_eq!(orders(&mut waits, 5_900.0), 0);
        // It may only be passing through a shade, on its way to one in which it stays.
        for (flies_there, stops) in [(true, 0), (false, 1)] {
            let last_escape_fly = flies_there.then_some(([10_000.0, 0.0, 0.0], 0));
            assert_eq!(orders(&mut EscapeMode { last_escape_fly, ..escape.clone() }, 60.0), stops, "{flies_there}");
        }
        // It still turns for its Leap.
        assert_eq!(orders(&mut EscapeMode { is_leaping: true, ..escape.clone() }, 15.0), 0);
        let at_rest = waits.tick(&speed_after(15.0), 0.0, &options);
        assert!(matches!(at_rest, EscapeTick::Resolved { .. }), "{at_rest:?}");
        // A goal that flies on takes the ship over at any speed.
        let mut stepped_aside = EscapeMode { stepped_aside: true, goal_flies_on: true, ..escape };
        let flies_on = stepped_aside.tick(&speed_after(5_900.0), 0.0, &options);
        assert!(matches!(flies_on, EscapeTick::Resolved { .. }), "{flies_on:?}");
    }

    #[test]
    fn a_duel_holds_fire_until_the_leap_of_the_escape_is_over() {
        let mut world = world_of(crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": [{"ball_id": "raider-1", "pilot_name": "Raider", "pilot_id": 2_000_001, "npc": false,
                "distance": 22_000.0, "attacking_me": true, "targeting_me": true}]}),
            &SafetyLimits::default(),
        ));
        (world.fitted_leap_id, world.fitted_weapon_id) = (Some(json!(101)), Some(json!(104)));
        (world.fitted_weapon_range_m, world.fitted_weapon_aimed) = (45_000.0, true);
        let rule = WhenAttacked::Fight;
        let duel = evaluate_duel_gate(None, rule, 0, Some("Raider"), Some("raider-1".into()), &[], 22_000.0, 1.0);
        world.active_duel_assessment = Some(duel);
        let overlay = std::sync::Arc::new(crate::overlay::LocalOverlay { when_attacked: rule, ..Default::default() });
        let options = RunOptions { overlay, ..RunOptions::default() };
        // Whether the escape fires, and whether it lets go of the Leap.
        let orders = |escape: &mut EscapeMode, world: &ArbiterWorld| match escape.tick(world, 0.0, &options) {
            EscapeTick::Active { proposals, .. } => {
                let has = |wanted: fn(&ShipCommand) -> bool| proposals.iter().any(|order| wanted(&order.command));
                (has(|command| matches!(command, ShipCommand::EngageTarget { .. })), has(|command| *command == ShipCommand::DeactivateLeap))
            }
            other => panic!("{other:?}"),
        };
        assert_eq!(orders(&mut EscapeMode::default(), &world), (true, false));
        // A Leap of its own that has just engaged does not show in the speed yet.
        assert_eq!(orders(&mut EscapeMode { is_leaping: true, ..EscapeMode::default() }, &world), (false, false));
        world.ws.leaping = true;
        assert_eq!(orders(&mut EscapeMode::default(), &world), (false, true));
    }

    #[test]
    fn a_duel_by_the_pilots_strategy_leaves_the_ship_to_its_helm_and_only_fires() {
        let ships = |distance_m: f64| json!({"ships": [{"ball_id": "raider-1", "pilot_name": "Raider", "pilot_id": 2_000_001,
            "npc": false, "distance": distance_m, "attacking_me": true, "targeting_me": true}]});
        let rule = WhenAttacked::Fight;
        let overlay = std::sync::Arc::new(crate::overlay::LocalOverlay { when_attacked: rule, ..Default::default() });
        let options = RunOptions { overlay, ..RunOptions::default() };
        // Inside the 12 km open range, beyond the guns' reach, and during a Leap of the helm.
        for (distance_m, leaping) in [(3_000.0, false), (60_000.0, false), (22_000.0, true)] {
            let mut world = world_of(crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
                &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
                &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
                &ships(distance_m),
                &SafetyLimits::default(),
            ));
            (world.fitted_leap_id, world.fitted_weapon_id) = (Some(json!(101)), Some(json!(104)));
            (world.fitted_weapon_range_m, world.fitted_weapon_aimed, world.ws.leaping) = (45_000.0, true, leaping);
            let mut duel = evaluate_duel_gate(None, rule, 0, Some("Raider"), Some("raider-1".into()), &[], distance_m, 1.0);
            duel.strategy = vec!["otherwise: keep 2 km, circle".into()];
            world.active_duel_assessment = Some(duel);
            let moves = fight_moves(&world).expect("a strategy with an aimed gun and a Leap");
            assert_eq!((moves.lines.len(), moves.reach_m), (1, 45_000.0));
            let EscapeTick::Active { proposals, blocked_slots, .. } = EscapeMode::default().tick(&world, 0.0, &options) else {
                panic!("the fight is an escape")
            };
            let commands: Vec<&ShipCommand> = proposals.iter().map(|order| &order.command).collect();
            assert!(matches!(commands[..], [ShipCommand::EngageTarget { .. }]), "{distance_m}: {commands:?}");
            assert!(blocked_slots.contains(&ResourceSlot::HullMotion), "no goal flies the ship meanwhile");
            // Without a Leap the helm cannot fly it, and the duel moves as before.
            world.fitted_leap_id = None;
            assert!(fight_moves(&world).is_none());
        }
    }

    /// A ship at 470 K in the sun.
    fn hot_world() -> ArbiterWorld {
        world_of(crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 620.0, "internal": 470.0, "overheat_at": 500.0}),
            &json!({"shell_points": 5.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        ))
    }

    #[test]
    fn a_ship_that_coasts_into_its_shade_gets_no_leap_there() {
        let mut world = hot_world();
        let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
        let point = [40_000.0, 0.0, 0.0];
        plan.primitive = BackupPrimitive::Shade {
            occluder_ball_id: "rock-1".into(),
            point,
            use_leap: true,
            from_atlas_fallback: false,
            in_kill_zone: false,
            despawnable: false,
            undock_first: false,
        };
        world.chain_state = ChainState::Closed { best_backup: plan, reason: String::new() };
        world.fitted_leap_id = Some("9".into());
        for (coasts_m, leaps) in [(0.0, true), (30_000.0, false)] {
            world.ws.vel = [coasts_m / world.ws.ship_params.tau_s(), 0.0, 0.0];
            let tick = EscapeMode::default().tick(&world, 0.0, &RunOptions::default());
            let EscapeTick::Active { proposals, .. } = tick else { panic!("{tick:?}") };
            let flies = |order: &CommandProposal| match order.command {
                ShipCommand::FlyToPoint { point: to, activate_leap, .. } => Some((to, activate_leap)),
                _ => None,
            };
            assert_eq!(proposals.iter().find_map(flies), Some((point, leaps)), "coasts {coasts_m} m");
        }
    }

    #[test]
    fn an_escape_says_what_the_ship_gets_away_from() {
        let mut world = hot_world();
        let best_backup = evaluate_backup_decision(&world.ws).1.unwrap();
        world.chain_state = ChainState::Closed { best_backup, reason: String::new() };
        for (hull_damage, why) in [(0.0, "it is 470 K hot inside, in the sun"), (26.0, "it has been attacked")] {
            world.snap.hull_damage = hull_damage;
            let tick = EscapeMode::default().tick(&world, 0.0, &RunOptions::default());
            let EscapeTick::Active { reason, .. } = tick else { panic!("{tick:?}") };
            assert_eq!(reason, why);
        }
    }

    #[test]
    fn an_escape_keeps_away_from_raiders_whom_it_has_to_leave() {
        let mut world = hot_world();
        let best_backup = evaluate_backup_decision(&world.ws).1.unwrap();
        world.chain_state = ChainState::Closed { best_backup, reason: String::new() };
        // From the heat alone, beside raiders who could not kill the ship, and from some who could.
        for (raiders, could_kill) in [(false, false), (true, false), (true, true)] {
            let threats = &mut world.ws.threats;
            (threats.npc_fire_only, threats.known_hostile_evade, threats.leap_first) = (raiders, could_kill, could_kill);
            let mut escape = EscapeMode::default();
            escape.tick(&world, 0.0, &RunOptions::default());
            assert!(escape.active && escape.from_someone == could_kill, "{raiders} {could_kill}");
            // Only from players who do nothing does it step aside, which a goal outlives.
            assert!(!escape.stepped_aside, "{raiders} {could_kill}");
        }
    }

    #[test]
    fn an_escape_uses_no_salve_while_the_ship_is_still_immune_to_heat() {
        let mut world = hot_world();
        let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
        (plan.use_thermal_salve, world.ws.thermal_salves, world.now_ms) = (true, 4, now_ms());
        world.chain_state = ChainState::Open { contact: SafetyContact::Heat, plan: Some(plan), reason: String::new() };
        for heat_immune in [true, false] {
            world.ws.heat_immune = heat_immune;
            let tick = EscapeMode::default().tick(&world, 0.0, &RunOptions::default());
            let EscapeTick::Active { proposals, .. } = tick else { panic!("{tick:?}") };
            let salved = proposals.iter().any(|order| matches!(order.command, ShipCommand::UseConsumable { .. }));
            assert_eq!(salved, !heat_immune, "{proposals:?}");
        }
    }

    #[test]
    fn escape_mode_does_not_trigger_on_passive_parked_neutral_player_when_chain_is_closed() {
        let limits = SafetyLimits::default();
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": [
                {"ball_id": "neutral-1", "npc": false, "pilot_id": 9999, "pilot_name": "HarmlessMiner", "distance": 12_000.0, "speed": 0.0}
            ]}),
            &limits,
        );
        assert_eq!(snap.nearby_players.len(), 1);
        let world = world_of(snap);
        assert!(
            matches!(world.chain_state, ChainState::Closed { .. }),
            "parked neutral miner at 12 km must keep chain Closed"
        );
        let mut escape = EscapeMode::default();
        let tick = escape.tick(&world, 0.0, &RunOptions::default());
        assert!(
            matches!(tick, EscapeTick::Nominal),
            "EscapeMode must stay Nominal for parked neutral pilot when chain is Closed"
        );
    }

    #[test]
    fn frail_mycena_attack_replay_casts_away_with_cast_gear_and_leaps_without_cast_gear() {
        // Reproduces live 2:25 AM EST incident: 4 NPC Frail Mycena attacking at 0.8-2.0 km with
        // external_k 2.7 K (in shade), internal_k 371 K, cap 257 MJ, hull damage rising.
        let limits = SafetyLimits::default();
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30000001, "position": [0.0, 0.0, 0.0], "speed": 10.0}),
            &json!({"external": 2.7, "internal": 371.1, "overheat_at": 500.0}),
            &json!({"shell_points": 22.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1681.7, "hull_damage": 418.3, "capacitor": 257.15, "capacitor_capacity": 257.16, "fuel": 1473.6}),
            &json!({"ships": [
                {"ball_id": "m1", "npc": true, "name": "Frail Mycena", "distance": 795.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "m2", "npc": true, "name": "Frail Mycena", "distance": 819.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "m3", "npc": true, "name": "Frail Mycena", "distance": 1508.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "m4", "npc": true, "name": "Frail Mycena", "distance": 2075.0, "speed": 60.0, "attacking_me": true, "targeting_me": true}
            ]}),
            &limits,
        );
        let mut ws = snap.to_world_state(&[]);
        ws.suns = vec![[100_000_000.0, 0.0, 0.0]];
        ws.sun_pos = [100_000_000.0, 0.0, 0.0];
        ws.ship_params.has_online_leap = true;
        ws.ship_params.leap_speed_mps = 2_078.0;
        ws.threats.npc_fire_only = true;
        ws.threats.attacking_me = true;
        ws.threats.targeting_me = true;
        ws.threats.under_active_fire = true;
        ws.threats.hull_damage_rose = true;
        ws.atlas_shades = vec![[250_000.0, 0.0, 0.0]];
        let cal = SafetyCalibration::default();
        let env = RiskEnvelope::default();
        let chain_state = chain(&ws, &env, &cal);
        assert!(matches!(chain_state, ChainState::Open { .. }));

        // Case 1: Torchlighter + Cast Torch fitted -> MUST propose ShipCommand::EscapeCast, NEVER sublight FlyToPoint!
        let world_cast = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: chain_state.clone(),
            industry: HashMap::new(),
            fitted_leap_id: Some(json!(22)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: true,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        let mut escape = EscapeMode::default();
        match escape.tick(&world_cast, 298.0, &RunOptions::default()) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "with casting gear under Frail Mycena fire, must EscapeCast immediately: {proposals:?}"
                );
                assert!(
                    !proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { activate_leap: false, .. })),
                    "must never sublight crawl under fire: {proposals:?}"
                );
            }
            other => panic!("expected EscapeTick::Active, got {other:?}"),
        }

        // Case 2: cast on backoff (or no cast gear) -> MUST engage Leap (activate_leap: true), NEVER sublight crawl!
        escape.note_cast_failed(10_000);
        let world_leap = ArbiterWorld {
            tick: 2,
            now_ms: 11_000,
            has_cast_gear: false,
            ..world_cast
        };
        match escape.tick(&world_leap, 298.0, &RunOptions::default()) {
            EscapeTick::Active { proposals, .. } => {
                let fly = proposals.iter().find_map(|p| match &p.command {
                    ShipCommand::FlyToPoint {
                        point,
                        activate_leap,
                        ..
                    } => Some((*point, *activate_leap)),
                    _ => None,
                });
                let (latched_pt, used_leap) = fly.expect("expected FlyToPoint");
                assert!(
                    used_leap,
                    "without cast gear under fire, must engage Leap (activate_leap=true), never sublight crawl: {proposals:?}"
                );
                // Tick 3: even if an orthogonal shade candidate appears 1 s later while leaping,
                // EscapeMode must stay latched and not spam fly_to or flip targets.
                let mut ws3 = world_leap.ws.clone();
                ws3.leaping = true;
                ws3.atlas_shades = vec![[0.0, 250_000.0, 0.0]];
                let world_leap3 = ArbiterWorld {
                    tick: 3,
                    now_ms: 12_000,
                    ws: ws3,
                    ..world_leap
                };
                match escape.tick(&world_leap3, 298.0, &RunOptions::default()) {
                    EscapeTick::Active {
                        proposals: props3, ..
                    } => {
                        assert!(
                            !props3.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { .. })),
                            "must stay latched while leaping instead of flipping orthogonal targets: {props3:?}"
                        );
                        assert_eq!(escape.last_escape_fly.map(|(p, _)| p), Some(latched_pt));
                    }
                    other => panic!("expected EscapeTick::Active, got {other:?}"),
                }
            }
            other => panic!("expected EscapeTick::Active, got {other:?}"),
        }
    }

    #[test]
    fn should_use_leap_reuses_dropped_leap_resume_cap_for_multitank_legs() {
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 520.0, "internal": 150.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 175.0, "capacitor_capacity": 257.2}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let mut ws = snap.to_world_state(&[]);
        ws.ship_params.has_online_leap = true;
        ws.ship_params.leap_speed_mps = 2_073.0;
        ws.cap_mj = 175.0; // ~68% cap -> >= 65% sunlit multi-tank resume threshold
        ws.cap_max_mj = 257.2;
        let world = ArbiterWorld {
            tick: 1,
            now_ms: 1_000,
            snap,
            ws,
            chain_state: chain(
                &WorldState::default(),
                &RiskEnvelope::default(),
                &SafetyCalibration::default(),
            ),
            industry: HashMap::new(),
            fitted_leap_id: Some(json!(22)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        assert!(should_use_leap(&world, 98_000.0), "98 km dropped Leap in sunlight must resume at 175 MJ");
        assert!(should_use_leap(&world, 500_000.0), "500 km multi-tank leg in sunlight must resume at 68% cap");
    }

    #[test]
    fn arbiter_state_persists_recent_escape_points_and_defaults_on_legacy_json() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_arbiter_recent_pts_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("daemon_state.json");

        // Legacy JSON without `recent_escape_points` deserializes cleanly.
        let legacy = json!({
            "version": 1,
            "goals": [],
            "updated_ms": 1000
        });
        std::fs::write(&path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();
        let loaded_legacy = ArbiterState::load(&path).unwrap();
        assert!(loaded_legacy.recent_escape_points.is_empty());

        // Round-trip persistence of recent escape points.
        let mut st = ArbiterState {
            recent_escape_points: vec![
                [250_000_000_000.0, 10_000.0, -120_000_000_000.0],
                [-180_000_000_000.0, 40_000_000_000.0, 210_000_000_000.0],
            ],
            file: Some(path.clone()),
            ..ArbiterState::default()
        };
        st.save().unwrap();
        let loaded = ArbiterState::load(&path).unwrap();
        assert_eq!(loaded.recent_escape_points, st.recent_escape_points);

        // One of two goals has a step with a field that no version knows any more.
        let steps = crate::step::parse_mission_str(r#"[{"do": "creche_exit"}]"#).unwrap();
        st.goals = ["old", "new"].map(|id| mission_to_active_goal(id, 1, "sha", &steps).unwrap()).into();
        st.completed_missions.insert("done:sha".into());
        let mut saved = serde_json::to_value(&st).unwrap();
        assert_eq!(saved["goals"][0]["goal"]["step"]["do"], "creche_exit");
        saved["goals"][0]["goal"]["step"]["by_boat"] = json!(true);
        std::fs::write(&path, saved.to_string()).unwrap();
        st.goals.remove(0);
        st.file = None;
        assert_eq!(ArbiterState::load(&path).unwrap(), st);
        std::fs::write(&path, "[]").unwrap();
        assert!(ArbiterState::load(&path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn escape_mode_varies_away_then_shade_on_latch_and_holds_hysteresis() {
        let base_escape = [150_000.0, 0.0, 0.0];
        let shade_pt = [160_000.0, 10_000.0, 0.0];
        let mut ws = WorldState {
            pos: [0.0, 0.0, 0.0],
            ..WorldState::default()
        };
        ws.threats.under_active_fire = true;
        ws.threats.attacker_pos = Some([-5_000.0, 0.0, 0.0]);
        let plan = BackupPlan {
            primitive: BackupPrimitive::AwayThenShade {
                escape_point: base_escape,
                shade_occluder_id: Some("occ-1".into()),
                shade_point: shade_pt,
                in_kill_zone: false,
                undock_first: false,
            },
            use_thermal_salve: false,
            recharge_to_mj: None,
            outcome: ghost_world::safety_filter::RolloutOutcome {
                survived_to_safe: true,
                survival_time_s: 30.0,
                new_shell_injuries: 0.0,
                hull_lost_frac: 0.0,
                in_kill_zone: false,
                from_atlas_fallback: false,
                is_hold: false,
                salves_used: 0,
                time_to_safe_s: 30.0,
                peak_heat_grace: 0.1,
                peak_internal_k: 200.0,
                end_cap_mj: 200.0,
                certified: true,
            },
        };
        let snap = SafetySnapshot {
            friends: vec![],
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 30_000_001,
            position: Some([0.0, 0.0, 0.0]),
            velocity: [0.0; 3],
            speed: 0.0,
            max_speed: None,
            throttle: None,
            external_k: 650.0,
            internal_k: 200.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2100.0,
            hull_damage: 0.0,
            capacitor: 200.0,
            capacitor_capacity: 250.0,
            fuel: Some(400.0),
            danger: None,
            stronger: Vec::new(),
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            npcs: Vec::new(),
            raid: None,
            raiders_are_dangerous: false,
            stands_raiders: false,
            hit_by_another: false,
            leap_out_mps: None,
            since_landing_s: None,
            aggressors: Vec::new(),
        };
        let world1 = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: ChainState::Open {
                contact: SafetyContact::Hit,
                reason: "under fire".into(),
                plan: Some(plan.clone()),
            },
            industry: HashMap::new(),
            fitted_leap_id: Some(json!(101)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };

        let opts = RunOptions::default();
        let mut esc = EscapeMode::default();
        let t1 = esc.tick(&world1, 0.0, &opts);
        let first_pt = match t1 {
            EscapeTick::Active { proposals, .. } => proposals
                .iter()
                .find_map(|p| match p.command {
                    ShipCommand::FlyToPoint { point, .. } => Some(point),
                    _ => None,
                })
                .expect("expected FlyToPoint escape proposal"),
            other => panic!("expected Active escape tick, got {other:?}"),
        };
        // Varied away from the exact baseline coordinate while staying strictly away from threat.
        assert!(norm(sub(first_pt, base_escape)) > 5_000.0);
        assert!(norm(sub(first_pt, [-5_000.0, 0.0, 0.0])) >= 60_000.0);
        assert_eq!(esc.last_escape_fly.map(|(p, _)| p), Some(first_pt));

        // On the next tick 1 s later, hysteresis keeps the exact same latched coordinate.
        let mut world2 = world1.clone();
        world2.tick = 2;
        world2.now_ms = 11_000;
        let _ = esc.tick(&world2, 0.0, &opts);
        assert_eq!(esc.last_escape_fly.map(|(p, _)| p), Some(first_pt));

        // The order that restores the power goes out together with the flight.
        world2.snap.max_speed = Some(0.0);
        assert!(world2.is_held_still());
        world2.ws.ship_powered = false;
        assert!(!world2.is_held_still());
    }

    #[test]
    fn a_ship_that_was_hit_rests_only_where_nothing_else_tells_of_a_danger() {
        let rests = |change: fn(&mut WorldState)| {
            let mut ws = WorldState { external_k: 2.7, internal_k: 100.0, ..Default::default() };
            ws.threats.hull_damage_rose = true;
            change(&mut ws);
            is_safe_but_hurt(&ws, &RiskEnvelope::default(), &SafetyCalibration::default())
        };
        assert!(rests(|_| ()));
        assert!(!rests(|ws| ws.threats.under_active_fire = true));
        assert!(!rests(|ws| ws.threats.known_hostile_evade = true));
    }

    /// A ship with a Leap, casting gear and `cap_mj` left that moves away from Raider at `mps`, while Raider is `km` away
    /// and attacks it.
    fn chased(km: f64, mps: f64, cap_mj: f64) -> ArbiterWorld {
        let mut world = away_from_raider(km, mps, cap_mj, true);
        world.ws.threats.attacker_pos = Some([0.0, 0.0, km * 1e3]);
        world
    }

    fn away_from_raider(km: f64, mps: f64, cap_mj: f64, attacks: bool) -> ArbiterWorld {
        let mut world = world_of(crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0],
                "velocity": [0.0, 0.0, -mps], "speed": mps.abs()}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": cap_mj, "capacitor_capacity": 250.0,
                "fuel": 400.0}),
            &json!({"ships": [{"ball_id": "raider-1", "pilot_name": "Raider", "pilot_id": 2_000_001, "npc": false,
                "distance": km * 1e3, "attacking_me": attacks, "targeting_me": attacks}]}),
            &SafetyLimits::default(),
        ));
        let place = |ship: &NearbyShipSummary| ship.at([0.0, 0.0, km * 1e3]);
        world.ws.nearby_players = world.snap.all_players.iter().map(place).collect();
        (world.fitted_leap_id, world.ws.ship_params.has_online_leap) = (Some(json!(101)), true);
        world.has_cast_gear = true;
        world
    }

    /// The options of a ship that knows Raider for a laser ship with this top speed of its Leap.
    fn knows_raider(leap_mps: f64) -> RunOptions {
        let arms = json!({"pilots": {"Raider": {"Cutting Laser": 1}}, "leap_mps": {"Raider": leap_mps}});
        let arms = std::sync::Arc::new(serde_json::from_value(arms).unwrap());
        RunOptions { limits: SafetyLimits { arms, ..SafetyLimits::default() }, ..RunOptions::default() }
    }

    /// Whether this tick casts, and how far away the point is that it Leaps to.
    fn goes(escape: &mut EscapeMode, world: &ArbiterWorld, options: &RunOptions) -> (bool, Option<f64>) {
        let EscapeTick::Active { proposals, .. } = escape.tick(world, 0.0, options) else { return (false, None) };
        let leaps_to = |order: &CommandProposal| match order.command {
            ShipCommand::FlyToPoint { point, activate_leap: true, .. } => Some(norm(sub(point, world.ws.pos)).round()),
            _ => None,
        };
        let casts = proposals.iter().any(|order| order.command == ShipCommand::EscapeCast);
        (casts, proposals.iter().find_map(leaps_to))
    }

    #[test]
    fn an_escape_leaps_on_as_long_as_a_player_could_reach_the_ship_before_its_cast_ends() {
        // From its order until it takes the ship away a cast needs 39 s, in which this Raider comes 81 km nearer and then
        // reaches 12 km. This ship comes to rest 26 km farther on from 7 km/s.
        const FAR: (bool, Option<f64>) = (false, Some(1_900_000.0));
        const CAST: (bool, Option<f64>) = (true, None);
        let (laser, slow, unknown) = (knows_raider(2_078.0), knows_raider(500.0), RunOptions::default());
        // Raider has attacked the ship, which from beyond 100 km alone is no reason to leave.
        let attacked = || EscapeMode { from_a_player: true, ..EscapeMode::default() };
        for (what, options, world, wanted) in [
            ("could come in time", &laser, chased(92.0, 0.0, 250.0), FAR),
            ("could not", &laser, chased(94.0, 0.0, 250.0), CAST),
            ("could not come after it where it coasts to", &laser, chased(75.0, 7_000.0, 250.0), CAST),
            ("could where it coasts to", &laser, chased(110.0, -7_000.0, 250.0), FAR),
            ("reaches it still, though not where it coasts to", &slow, chased(11.0, 7_000.0, 250.0), FAR),
            ("may have the best that is common", &unknown, chased(322.0, 0.0, 250.0), FAR),
            ("could not even with that", &unknown, chased(324.0, 0.0, 250.0), CAST),
            ("no charge for a Leap", &laser, chased(60.0, 0.0, 39.0), CAST),
        ] {
            assert_eq!(goes(&mut attacked(), &world, options), wanted, "{what}");
        }
        // Right after a landing the game takes the next cast only 20.5 s later.
        let mut landed = chased(120.0, 0.0, 250.0);
        landed.snap.since_landing_s = Some(2.0);
        assert_eq!(goes(&mut attacked(), &landed, &laser), FAR);
        // Others who do nothing may do so once the ship lies still.
        let mut others = chased(94.0, 0.0, 250.0);
        let other = json!({"ball_id": "other-1", "pilot_name": "Other", "pilot_id": 2_000_002, "distance": 200_000.0});
        others.snap.all_players.push(NearbyShipSummary::read(&other));
        assert_eq!(goes(&mut EscapeMode::default(), &others, &laser), FAR);
        // A ship that is too hot in the sun leaves as fast as it can, and one without casting gear Leaps as it did.
        let mut hot = chased(60.0, 0.0, 250.0);
        (hot.snap.external_k, hot.snap.internal_k, hot.ws.external_k, hot.ws.internal_k) = (560.0, 460.0, 560.0, 460.0);
        assert_eq!(goes(&mut EscapeMode::default(), &hot, &laser), CAST);
        let without = ArbiterWorld { has_cast_gear: false, ..chased(60.0, 0.0, 250.0) };
        let (casts, leaps_m) = goes(&mut EscapeMode::default(), &without, &laser);
        assert!(!casts && leaps_m.is_some_and(|m| m < 100_000.0), "{leaps_m:?}");
        // Where the Leap has just not started, the ship casts from where it is, unless Raider is right beside it.
        for (km, casts) in [(60.0, true), (14.0, false)] {
            let world = chased(km, 0.0, 250.0);
            let mut escape = EscapeMode::default();
            escape.note_leap_refused(world.now_ms);
            assert_eq!(goes(&mut escape, &world, &laser).0, casts, "from {km} km");
        }
    }

    #[test]
    fn an_escape_from_a_player_goes_on_until_its_cast_even_when_they_let_go_of_the_ship() {
        let options = knows_raider(2_078.0);
        let mut escape = EscapeMode::default();
        assert_eq!(goes(&mut escape, &chased(60.0, 0.0, 250.0), &options), (false, Some(1_900_000.0)));
        let lets_go = |km, mps| away_from_raider(km, mps, 250.0, false);
        // Its Leap goes on without another order, and ends for the cast.
        (escape.is_leaping, escape.is_driven) = (true, true);
        let mut world = lets_go(50.0, 5_000.0);
        assert!(escape.is_needed(&world, 0.0, &options.limits) && !escape_needed(&world, 0.0, &options.limits));
        assert_eq!(goes(&mut escape, &world, &options), (false, None));
        world = lets_go(70.0, 7_000.0);
        assert_eq!(goes(&mut escape.clone(), &world, &options), (true, None));
        // Nor does it fly on to nowhere once nobody is in view any more.
        world.snap.all_players.clear();
        let EscapeTick::Active { proposals, .. } = escape.tick(&world, 0.0, &options) else {
            panic!("the ship still flies");
        };
        assert_eq!(proposals.iter().map(|order| &order.command).collect::<Vec<_>>(), [&ShipCommand::DeactivateLeap]);
    }

    #[test]
    fn escape_mode_leaps_past_12km_first_against_close_player_attacker_then_casts() {
        let attacker = [5_000.0, 0.0, 0.0];
        let mut ws = WorldState {
            pos: [0.0, 0.0, 0.0],
            cap_mj: 200.0,
            fuel_kg: 400.0,
            internal_k: 120.0,
            ..WorldState::default()
        };
        ws.threats.under_active_fire = true;
        ws.threats.attacking_me = true;
        ws.threats.npc_fire_only = false;
        ws.threats.attacker_pos = Some(attacker);
        ws.threats.nearest_player_m = Some(5_000.0);

        let snap = SafetySnapshot {
            friends: vec![],
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 30_000_001,
            position: Some([0.0, 0.0, 0.0]),
            velocity: [0.0; 3],
            speed: 0.0,
            max_speed: None,
            throttle: None,
            external_k: 650.0,
            internal_k: 120.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2100.0,
            hull_damage: 0.0,
            capacitor: 200.0,
            capacitor_capacity: 257.0,
            fuel: Some(400.0),
            danger: None,
            stronger: Vec::new(),
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            npcs: Vec::new(),
            raid: None,
            raiders_are_dangerous: false,
            stands_raiders: false,
            hit_by_another: false,
            leap_out_mps: None,
            since_landing_s: None,
            aggressors: Vec::new(),
        };

        // Tick 1: attacker at 5 km -> must Leap clear (NOT stationary EscapeCast) even with cast gear!
        let world1 = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: ChainState::Open {
                contact: SafetyContact::Hit,
                reason: "under player fire".into(),
                plan: None,
            },
            industry: HashMap::new(),
            fitted_leap_id: Some(json!(101)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: true,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        let opts = RunOptions::default();
        let mut esc = EscapeMode::default();
        match esc.tick(&world1, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    !proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "must NOT stationary-cast inside 12 km of armed player attacker: {proposals:?}"
                );
                assert!(
                    proposals.iter().any(|p| matches!(
                        p.command,
                        ShipCommand::FlyToPoint {
                            activate_leap: true,
                            ..
                        }
                    )),
                    "expected emergency Leap out past 12 km first: {proposals:?}"
                );
            }
            other => panic!("expected Active escape tick, got {other:?}"),
        }

        // Tick 2: ship has Leaped past 15 km FCU range (now 18 km from attacker, leaping=true) ->
        // must deactivate Leap and immediately EscapeCast!
        let mut world2 = world1.clone();
        world2.tick = 2;
        world2.now_ms = 12_500;
        world2.ws.pos = [-13_000.0, 0.0, 0.0];
        world2.ws.leaping = true;
        world2.ws.threats.nearest_player_m = Some(18_000.0);
        world2.snap.position = Some([-13_000.0, 0.0, 0.0]);
        match esc.tick(&world2, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::DeactivateLeap)),
                    "expected DeactivateLeap once past 15 km: {proposals:?}"
                );
                assert!(
                    proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "expected EscapeCast once past 15 km: {proposals:?}"
                );
            }
            other => panic!("expected Active escape tick, got {other:?}"),
        }

        // Pre-hit FCU quad-laser guard: a hostile/unknown sighted at 14 km BEFORE any combat hit
        // (known_hostile_evade=true, attacking_me=false, under_active_fire=false) MUST Leap clear
        // immediately on tick 1 instead of attempting a stationary 12 s Cast.
        let mut pre_hit = world1;
        pre_hit.tick = 1;
        pre_hit.ws.pos = [0.0, 0.0, 0.0];
        pre_hit.snap.position = Some([0.0, 0.0, 0.0]);
        pre_hit.snap.aggressors.clear();
        pre_hit.ws.threats.under_active_fire = false;
        pre_hit.ws.threats.attacking_me = false;
        pre_hit.ws.threats.targeting_me = false;
        pre_hit.ws.threats.attacker_pos = None;
        pre_hit.ws.threats.known_hostile_evade = true;
        pre_hit.ws.threats.known_hostile_pos = Some([14_000.0, 0.0, 0.0]);
        pre_hit.ws.threats.nearest_player_m = Some(14_000.0);
        let mut esc_pre = EscapeMode::default();
        match esc_pre.tick(&pre_hit, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    !proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "must NOT stationary-cast inside 15 km pre-hit against FCU threat: {proposals:?}"
                );
                assert!(
                    proposals.iter().any(|p| matches!(
                        p.command,
                        ShipCommand::FlyToPoint {
                            activate_leap: true,
                            ..
                        }
                    )),
                    "expected immediate pre-hit Leap clear past 15 km: {proposals:?}"
                );
            }
            other => panic!("expected Active escape tick for pre-hit 14 km threat, got {other:?}"),
        }
    }

    #[test]
    fn a_batch_counts_only_for_an_order_of_its_recipe_on_its_machine() {
        let goal = |id: &str, printer: &str| {
            let step = json!([{"do": "craft", "module": printer, "recipe_id": 300, "runs": 5}]).to_string();
            mission_to_active_goal(id, 2, "sha", &crate::step::parse_mission_str(&step).unwrap()).unwrap()
        };
        let goals = vec![goal("small", "Emergency Printer"), goal("big", "Printer")];
        let mut state = ArbiterState { goals, ..ArbiterState::default() };
        let printers = [(1, "Printer"), (2, "Emergency Printer")];
        let modules = printers.map(|(id, name)| json!({"module_id": id, "name": name}));
        let mut slots = parse_industry_slots(&json!({"modules": modules}));
        let mut book = |goal_id: &str, command| {
            let order = CommandProposal {
                priority: 3,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::HullMotion,
                command,
                reason: String::new(),
            };
            book_craft(&mut state, &mut slots, &order, &json!({}), &RunOptions::default());
            let batches = |goal: &mut ActiveGoal| match craft_order(goal) {
                Some(GoalKind::CraftOrder { completed_batches, .. }) => *completed_batches,
                other => panic!("{other:?}"),
            };
            state.goals.iter_mut().map(batches).collect::<Vec<_>>()
        };
        for (goal_id, key) in [("small", "type:emergency printer"), ("big", "type:printer")] {
            book(goal_id, ShipCommand::StartCraft { machine_key: key.into(), recipe_id: 300, runs: 5, keep: Vec::new() });
        }
        let mut collect = |recipe_id| {
            book("small", ShipCommand::CollectCraft { machine_key: "id:1".into(), recipe_id, fit: false })
        };
        assert_eq!(collect(315), [0, 0], "another recipe");
        assert_eq!(collect(300), [0, 1], "the order for the other printer");
    }

    /// Print steps for the ship's printer, each for a job of its own.
    pub(crate) fn prints(jobs: usize) -> String {
        json!(vec![json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5}); jobs]).to_string()
    }

    /// A stack file that missions are put on without a priority, and the daemon's list of goals that follows it.
    struct SharedStack {
        dir: std::path::PathBuf,
        watch: StackWatch,
        state: ArbiterState,
        status: DaemonStatus,
    }

    impl SharedStack {
        const FLIGHT: &str = r#"[{"do": "undock"}, {"do": "wait", "seconds": 9}, {"do": "shade"}]"#;
        const ROUND: &str = r#"[{"do": "undock"}, {"do": "wreck_round", "repeat": true}]"#;

        fn new(tag: &str) -> Self {
            let dir = temp_dir(tag);
            crate::stack::save_stack_file(&dir.join("stack.toml"), &crate::stack::StackFile::default()).unwrap();
            let watch = StackWatch::new(dir.join("stack.toml"));
            let status = DaemonStatus { solar_system_id: Some(5), ..DaemonStatus::for_current_process("", 0, None) };
            let state = ArbiterState { file: Some(dir.join("daemon_state.json")), ..ArbiterState::default() };
            Self { dir, watch, state, status }
        }

        fn path(&self) -> std::path::PathBuf {
            self.dir.join("stack.toml")
        }

        fn saved(&mut self) -> crate::stack::SavedWork {
            self.state.save().unwrap();
            crate::daemon::write_daemon_status(&self.dir.join("status.json"), &self.status);
            crate::stack::SavedWork::load(&self.dir.join("status.json")).unwrap()
        }

        /// Puts a mission on the stack, and lets the daemon take that up. Returns what is on it then.
        fn add(&mut self, id: &str, mission: &str) -> Vec<(String, u32)> {
            std::fs::write(self.dir.join(format!("{id}.json")), crate::mission::declared(mission)).unwrap();
            self.add_file(id, &format!("{id}.json"))
        }

        fn add_file(&mut self, id: &str, file: &str) -> Vec<(String, u32)> {
            let (path, saved) = (self.path(), self.saved());
            let mut stack = crate::stack::load_stack_file(&path).unwrap();
            let entry =
                crate::stack::StackFileEntry { id: id.into(), priority: 0, path: file.into(), params: BTreeMap::new() };
            stack.share(entry, |entry| saved.progress(&path, entry)).unwrap();
            crate::stack::save_stack_file(&path, &stack).unwrap();
            let options = RunOptions::default();
            self.watch.follow(&mut self.state, &mut HashMap::new(), &mut self.status, None, &options);
            stack.missions.into_iter().map(|entry| (entry.id, entry.priority)).collect()
        }

        fn end(&mut self, id: &str) {
            let idx = self.state.goals.iter().position(|goal| goal.id == id).unwrap();
            retire(&mut self.state, idx, &mut self.status, &RunOptions::default());
        }

        /// What each mission on the stack does now, how many steps it has left, and when it is due.
        fn list(&mut self) -> Vec<(String, crate::stack::StackedState, usize, Option<u64>)> {
            let (path, saved) = (self.path(), self.saved());
            let stack = crate::stack::load_stack_file(&path).unwrap();
            let progress = stack.missions.iter().map(|entry| saved.progress(&path, entry).unwrap());
            progress.map(|p| (p.id, p.state, p.steps_left.len(), p.due_ms)).collect()
        }
    }

    #[test]
    fn one_flight_at_a_time_shares_the_stack_with_the_missions_for_the_machines() {
        use crate::stack::StackedState::{Ended, Flies, Machines};
        let is = |list: &[(&str, u32)]| list.iter().map(|(id, p)| ((*id).to_owned(), *p)).collect::<Vec<_>>();
        let mut stack = SharedStack::new("share");
        let print = prints(4);
        assert_eq!(stack.add("print-1", &print), is(&[("print-1", 2)]));
        assert_eq!(stack.add("fly-1", SharedStack::FLIGHT), is(&[("fly-1", 1), ("print-1", 2)]));
        assert_eq!(stack.add("print-2", &print), is(&[("fly-1", 1), ("print-1", 2), ("print-2", 3)]));
        for (id, done) in [("fly-1", 1), ("print-1", 3)] {
            let goal = stack.state.goals.iter_mut().find(|goal| goal.id == id).unwrap();
            let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
            *cursor = done;
        }
        let flight = ("fly-1".to_owned(), Flies, 2, None);
        let machines = [("print-1".to_owned(), Machines, 1, None), ("print-2".to_owned(), Machines, 4, None)];
        assert_eq!(stack.list(), [&[flight], &machines[..]].concat());

        // The next flight takes the place of the first, and the prints go on where they were.
        assert_eq!(stack.add("fly-2", SharedStack::FLIGHT), is(&[("fly-2", 1), ("print-1", 2), ("print-2", 3)]));
        assert_eq!(stack.list(), [&[("fly-2".to_owned(), Flies, 3, None)], &machines[..]].concat());
        // What has ended goes, also when its file is gone.
        stack.end("print-1");
        stack.end("fly-2");
        std::fs::remove_file(stack.dir.join("print-1.json")).unwrap();
        assert_eq!(stack.list()[1], ("print-1".to_owned(), Ended, 0, None));
        assert_eq!(stack.add("print-3", &print), is(&[("print-2", 3), ("print-3", 4)]));
        // The same id again takes its own place.
        assert_eq!(stack.add("print-2", &prints(2)), is(&[("print-2", 3), ("print-3", 4)]));
        assert_eq!(stack.add_file("print-3", "fly-1.json"), is(&[("print-3", 1), ("print-2", 3)]));
        assert_eq!(stack.add("print-3", &print), is(&[("print-2", 3), ("print-3", 4)]));
        assert_eq!(stack.add("print-2", SharedStack::FLIGHT), is(&[("print-2", 1), ("print-3", 4)]));
        std::fs::remove_file(stack.dir.join("print-3.json")).unwrap();
        let (path, saved) = (stack.path(), stack.saved());
        let entries = crate::stack::load_stack_file(&path).unwrap().missions;
        let error = saved.progress(&path, &entries[1]).unwrap_err();
        assert!(format!("{error:#}").contains("print-3"), "one that has not ended needs its file: {error:#}");
        let _ = std::fs::remove_dir_all(&stack.dir);
    }

    #[test]
    fn a_mission_that_needs_more_than_it_declares_neither_joins_the_goals_nor_stays_among_them() {
        use crate::stack::StackedState::{Ended, Machines};
        let mut stack = SharedStack::new("undeclared");
        stack.add("prints", &prints(1));
        let bare = SharedStack::FLIGHT;
        let sneaky = r#"{"allow": {"scopes": ["observe"]}, "steps": [{"do": "call", "command": "set_throttle"}]}"#;
        for (id, mission, why) in [("bare", bare, "allow actions shade, undock, wait"), ("sneaky", sneaky, "\"nav\"")] {
            std::fs::write(stack.dir.join(format!("{id}.json")), mission).unwrap();
            // A version that did not ask has taken it up already, or it is new.
            for is_known in [false, true] {
                if is_known {
                    let mission = parse_mission_doc_str(mission).unwrap();
                    let sha = mission_sha256(&mission).unwrap();
                    stack.state.goals.extend(mission_to_active_goal(id, 1, &sha, &mission.steps));
                    stack.state.completed_missions.clear();
                    stack.watch = StackWatch::new(stack.path());
                }
                stack.add_file(id, &format!("{id}.json"));
                let goals: Vec<_> = stack.state.goals.iter().map(|goal| &goal.id[..]).collect();
                assert_eq!(goals, ["prints"], "{id}, known: {is_known}");
                let told = stack.status.last_event.clone().unwrap();
                assert!(told.starts_with(&format!("goal_failed: {id}: ")) && told.contains(why), "{told}");
                let listed: Vec<_> = stack.list().into_iter().map(|(id, state, ..)| (id, state)).collect();
                assert!(listed.contains(&(id.to_owned(), Ended)), "{listed:?}");
                assert!(listed.contains(&("prints".to_owned(), Machines)), "{listed:?}");
            }
        }
        // Once it declares what it needs, it flies.
        stack.add("bare", bare);
        assert_eq!(stack.state.goals[0].id, "bare");
        let _ = std::fs::remove_dir_all(&stack.dir);
    }

    #[test]
    fn a_round_that_repeats_joins_the_flights_and_wants_the_ship_only_when_it_is_due() {
        use crate::stack::StackedState::{Flies, Rests};
        let is = |list: &[(&str, u32)]| list.iter().map(|(id, p)| ((*id).to_owned(), *p)).collect::<Vec<_>>();
        let mut stack = SharedStack::new("share_round");
        stack.add("fly-1", SharedStack::FLIGHT);
        assert_eq!(stack.add("round-1", SharedStack::ROUND), is(&[("fly-1", 1), ("round-1", 2)]));
        assert_eq!(stack.list()[1], ("round-1".to_owned(), Flies, 2, None));
        stack.add("print", &prints(1));
        for (due_ms, solar_system_id, state) in
            [(now_ms() + 60_000, 5, Rests), (now_ms() - 60_000, 5, Flies), (now_ms() - 60_000, 6, Rests)]
        {
            let goal = stack.state.goals.iter_mut().find(|goal| goal.id == "round-1").unwrap();
            let GoalKind::Sequence { cursor, steps } = &mut goal.goal else { panic!("{goal:?}") };
            let GoalKind::DelegatedStep { next, .. } = &mut steps[1] else { panic!("{steps:?}") };
            (*cursor, *next) = (1, Some(NextRound { due_ms, solar_system_id, ..NextRound::default() }));
            let due_ms = (state == Rests).then_some(due_ms);
            assert_eq!(stack.list()[1], ("round-1".to_owned(), state, 1, due_ms));
        }
        // A flight leaves the round where it is, and another round takes its place.
        assert_eq!(stack.add("fly-2", SharedStack::FLIGHT), is(&[("fly-2", 1), ("round-1", 2), ("print", 3)]));
        // One that was put behind the others on purpose flies after the new one.
        let path = stack.path();
        let mut ordered = crate::stack::load_stack_file(&path).unwrap();
        ordered.missions.push(crate::stack::StackFileEntry { id: "last".into(), priority: 9, ..ordered.missions[0].clone() });
        crate::stack::save_stack_file(&path, &ordered).unwrap();
        let expected = [("fly-3", 1), ("round-1", 2), ("print", 3), ("last", 9)];
        assert_eq!(stack.add("fly-3", SharedStack::FLIGHT), is(&expected));
        ordered.missions.pop();
        crate::stack::save_stack_file(&path, &ordered).unwrap();
        assert_eq!(stack.add("round-2", SharedStack::ROUND), is(&[("fly-2", 1), ("round-2", 2), ("print", 3)]));
        let _ = std::fs::remove_dir_all(&stack.dir);
    }

    #[test]
    fn a_late_way_home_does_not_put_off_the_next_round() {
        let round = r#"[{"do": "wreck_round", "repeat": true, "return_to": [500000, 0, 0]}]"#;
        let steps = crate::step::parse_mission_str(round).unwrap();
        let goals = vec![mission_to_active_goal("rounds", 1, "sha", &steps).unwrap()];
        let mut state = ArbiterState { goals, ..ArbiterState::default() };
        let options = RunOptions::default();
        let start_ms = 1_800_000_000_000;
        assert!(book_round(&mut state, "rounds", Err("displaced by escape"), start_ms, 7, &options));
        let booked = state.goals[0].next_round().cloned().unwrap();
        assert_eq!((booked.due_ms, state.goals[0].way_home()), (start_ms + 40 * 60_000, Some([500_000.0, 0.0, 0.0])));
        // The ship hid for half an hour first.
        assert!(book_round(&mut state, "rounds", Ok(&json!({})), start_ms + 30 * 60_000, 7, &options));
        assert_eq!(state.goals[0].next_round(), Some(&NextRound { ended_early: None, ..booked }));
    }

    #[test]
    fn a_round_that_saw_the_wrecks_exchanged_comes_back_at_the_next_exchange() {
        const MIN: u64 = 60_000;
        let steps = crate::step::parse_mission_str(r#"[{"do": "wreck_round", "repeat": true}]"#).unwrap();
        let found = json!({"new_wrecks": 3, "visited": []});
        let now = now_ms() / 1_000 * 1_000;
        let at_ms = now - 30 * MIN;
        // The system, how many minutes ago the round began, and how long after the exchange the next one is due.
        for (system, began, due_after) in [(7, 35, 66), (7, 45, 0), (8, 45, 43)] {
            let rests = [("rounds", system, now - 50 * MIN), ("waits", system, now + MIN), ("elsewhere", 9, now + MIN)];
            let goals = rests.map(|(id, solar_system_id, due_ms)| {
                let mut goal = mission_to_active_goal(id, 1, "sha", &steps).unwrap();
                let GoalKind::DelegatedStep { next, .. } = &mut goal.goal else { panic!("{goal:?}") };
                *next = Some(NextRound { due_ms, solar_system_id, ..NextRound::default() });
                goal
            });
            let mut state = ArbiterState { goals: goals.into(), ..ArbiterState::default() };
            let before = crate::exec::wreck_clock::Exchange { at_ms: at_ms - 66 * MIN, server_run: 5 };
            state.wreck_clock = Some(WreckClock::set(None, 7, before));
            let options = RunOptions { signals: Some(crate::daemon::EventSignals::new()), ..RunOptions::default() };
            for (event, after_s, wreck) in [
                ("object_added", -60.0, 1),
                ("object_added", -50.0, 2),
                ("object_removed", 0.0, 1),
                ("object_removed", 0.5, 2),
                ("object_added", 5.0, 9),
            ] {
                let id = (5_000_000_000_u64 + wreck).to_string();
                let what = json!({"ball_id": id, "item_id": id, "group_name": "Spawn Container"});
                let time = at_ms as f64 / 1_000.0 + after_s;
                options.signals.as_ref().unwrap().ingest(&json!({"event": event, "time": time, "payload": what}), None);
            }
            assert!(book_round(&mut state, "rounds", Ok(&found), now - began * MIN, system, &options));
            // It is saved for the rounds of the next session.
            let mut state: ArbiterState = serde_json::from_value(json!(state)).unwrap();
            let due = |state: &ArbiterState| [0, 1, 2].map(|goal| state.goals[goal].next_round().unwrap().due_ms);
            assert_eq!(due(&state), [at_ms + due_after * MIN, at_ms, now + MIN], "{system} {began}");
            // The clock tells nothing of another system, where no round comes sooner than after 40 minutes.
            assert!(book_round(&mut state, "rounds", Ok(&found), now, 9, &options));
            assert!(due(&state)[0] >= now + 40 * MIN, "{system} {began}");
        }
    }

    #[test]
    fn a_round_that_is_not_due_has_no_say_in_what_the_ship_may_do() {
        let goal = |id: &str, steps: Value| {
            let steps = crate::step::parse_mission_str(&steps.to_string()).unwrap();
            mission_to_active_goal(id, 1, "sha", &steps).unwrap()
        };
        let round = goal("rounds", json!([{"do": "wreck_round", "repeat": true, "parked_ok": 3}]));
        let mut goals = [round, goal("trip", json!([{"do": "creche_exit"}]))];
        assert_eq!((active_step_parked_ok(&goals, 7), is_indoors(&goals, 7)), (Some(3), false));
        for (due_ms, system, rests) in [(now_ms() + 60_000, 7, true), (now_ms(), 8, true), (now_ms(), 7, false)] {
            let GoalKind::DelegatedStep { next, .. } = &mut goals[0].goal else { panic!("{goals:?}") };
            *next = Some(NextRound { due_ms, solar_system_id: 7, ..NextRound::default() });
            let expected = if rests { (None, true) } else { (Some(3), false) };
            assert_eq!((active_step_parked_ok(&goals, system), is_indoors(&goals, system)), expected, "{due_ms} {system}");
        }
        // Nor has one that is still to come.
        goals.swap(0, 1);
        assert_eq!(active_step_parked_ok(&goals, 7), None);
    }

    #[test]
    fn a_failure_repeats_only_with_the_ship_and_its_surroundings_unchanged() {
        let failure = |error: &str, changes, x_m| GoalFailure {
            attempts: 1,
            started_ms: 0,
            error: error.into(),
            changes,
            position: Some([x_m, 0.0, 0.0]),
        };
        let before = failure("dock target not found", 7, 0.0);
        assert!(failure("dock target not found", 7, 50.0).repeats(&before));
        assert!(!failure("dock target too far", 7, 0.0).repeats(&before), "another error");
        assert!(!failure("dock target not found", 8, 0.0).repeats(&before), "something changed");
        assert!(!failure("dock target not found", 7, 200.0).repeats(&before), "the ship moved");
        for passing in ["module on cooldown", "control_draining", "TooHot", "SystemCheck_JumpFailed_Loading"] {
            let before = failure(passing, 7, 0.0);
            assert!(!failure(passing, 7, 0.0).repeats(&before), "{passing}");
        }
    }
}
