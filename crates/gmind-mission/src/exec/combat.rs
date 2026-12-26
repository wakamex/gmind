//! The `kite_drill` step, which shoots at NPC ships of the allowed types with one weapon and logs what came of
//! each shot, and the shots of the daemon's fight-back with a gun that the pilot aims.
//!
//! The game says neither how other ships move nor when a weapon is ready again, so both work out the first
//! from two looks at the target and watch for the second. What a shot did stands in the game's message list,
//! among the shots of others.

use crate::daemon::{now_ms, parse_combat_game_message};
use crate::exec::{ExecContext, Lookout};
use crate::exec::dock::{loot_with_room, see_emptied};
use crate::exec::escape::{break_off, check_stop_or_combat_signal};
use crate::exec::leap::{LONGEST_LOOK_M, LeapLeg, coast_tau_s};
use crate::exec::nav::{fly_point, order_flight};
use crate::exec::pace::{Patience, SOON, wait_for, wait_out};
use crate::exec::pickup::{come_into_reach, lootable_within, matching_loot_targets};
use crate::exec::weave::perpendicular;
use crate::friends::Friends;
use crate::resolve::{ResolvedModule, parse_vec3, place_told, resolve_ability, resolve_modules};
use crate::runner::{RunOptions, on_heap};
use crate::stack::{SavedWork, StackFileEntry, StackedState, load_stack_file};
use crate::raid::Raid;
use crate::safety::{
    NearbyShipSummary, SafetySnapshot, SafetyVerdict, evaluate_inflight, list_ships, read_safety_snapshot_with, recall,
};
use crate::step::ModuleTarget;
use crate::telemetry::LogSink;
use anyhow::{Context, Result, bail};
use ghost_world::cast::{ESCAPE_LEAP_MIN_CAP_MJ, parse_cast_quote};
use ghost_world::lead::flown_s;
use ghost_world::safety_filter::{BEAM_STATIC_CLEARANCE_M, BEAM_STOP_REACTION_S, point_to_segment_distance};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use ghost_world::track::Course;
use ghost_world::wire::parse_fitted_modules;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::sync::Mutex;
use std::time::Duration;
use tokio::time::Instant;

pub(crate) mod helm;
mod spar;

use helm::{Helm, shows_leap};

const BALLISTICS_EPSILON: f64 = 1e-9;
/// How long after an order to fire a Railgun's slug leaves the gun, by default: 17 of our slugs left 76 ms after it on
/// average, from 9 ms before its time to 127 ms after it.
pub(crate) const LAUNCH_S: f64 = 0.075;
/// How often a drill that follows the lead turns its aim between an order to fire and the slug's leaving: the cadence of
/// the simulated duels in which that won more of them.
const AIM_EVERY: Duration = Duration::from_millis(100);
/// How long after an order to fire a drill turns its aim at most, should the gun not show its cooldown, which it has
/// shown about 0.6 s after the order.
const AIM_FOR_AT_MOST_S: f64 = 1.5;
/// Minimum radial coast distance (m) of a minimum-duration Leap pulse.
const MIN_PULSE_COAST_M: f64 = 3_000.0;
/// Approximate radial gain (m) per second of Leap pulse.
const LEAP_PULSE_GAIN_PER_S_M: f64 = 9_500.0;
/// Default Railgun slug speed (m/s).
pub const DEFAULT_SLUG_SPEED_MPS: f64 = 8_000.0;
/// How far a slug flies.
const SLUG_REACH_M: f64 = 45_000.0;
/// The farthest target of a drill by default, short of the reach of a slug.
pub(crate) const DRILL_MAX_RANGE_M: f64 = SLUG_REACH_M - 2_000.0;
/// How a drill tells that it found nothing to shoot at, which another try at once does not change.
pub(crate) const NO_TARGET: &str = "no ROE-allowed NPC";
/// What a shot takes from the capacitor.
const SLUG_MJ: f64 = 30.0;
/// A shot has to leave enough for the Leap that would get the ship away.
pub(crate) const SHOT_MIN_CAP_MJ: f64 = SLUG_MJ + ESCAPE_LEAP_MIN_CAP_MJ;
/// Looks, one every `SOON`, to give a weapon until it can fire: it comes online in 3 s, loads for some 11 s and
/// is locked for 14 s when it is too hot.
const READY_LOOKS: usize = 80;
/// Time between looks at the ship and its target.
const LOOK: Duration = Duration::from_secs(1);
/// How far round its target the drill moves each time that something blocks the line to every target, and how often it
/// does so before a slug hits. Five ferals took no hit from two places 20 degrees round them apart.
const ROUND_DEG: f64 = 30.0;
const ROUNDS: usize = 3;
/// A slug that passes this close to where the drill saw its target when it got there should have met it. Two in a row
/// of which the game tells no hit count as a line that something blocks which no look shows, and one where a cast quote
/// along the line saw something in the way.
const MET_M: f64 = 10.0;
const UNMET: usize = 2;
/// What keeps such slugs from a target keeps them from the targets that stand this near it as well, which may stand
/// behind the same thing: five ferals that stood within 1 km of each other took no hit from 66 slugs.
const BESIDE_M: f64 = 15_000.0;
/// A target slower than this stands still, which a drill checks the line to with a cast quote before its first slug.
const STILL_MPS: f64 = 5.0;
/// How far short of the target's hull that quote ends, so that the target itself is not what is in the way, and the
/// shortest hop that the game quotes.
const QUOTE_SHORT_M: f64 = 1_000.0;
const SHORTEST_HOP_M: f64 = 1_000.0;
/// Time between looks at a weapon from a pause before the time after a shot at which it could fire again after an
/// earlier one, since the game tells of no weapon that is ready. With a read taking some 25 ms, these looks and those
/// at the ship stay within the 20 requests a second that the game takes.
const QUICK: Duration = Duration::from_millis(50);
/// How long a drill keeps its looks at a target, to tell where it was when a slug got there: longer than a drill's turn
/// and Leap across the line to the target take, 5 to 9 s in the game, which see no look at it where the drill has no
/// [`Eyes`]. Its course counts the looks of the last [`ghost_world::track::WINDOW_S`] only.
const COURSE_KEPT: Duration = Duration::from_secs(12);
/// A course is known only while the newest look at the target is this young.
const COURSE_FRESH: Duration = Duration::from_secs(1);
/// How often the drill looks at its target while it has one, besides the look before each slug, where it has no [`Eyes`].
/// A look asks for the ship's state and the target's direction together, so that both are of one tick, and the game
/// counts that as three of the 20 requests a second that it takes on a connection. The drill's other questions take
/// some 10 a second on a link that answers at once, so that a look every 500 ms leaves room for the orders of a shot.
const LOOKS_EVERY: Duration = Duration::from_millis(500);
/// How often the drill's [`Eyes`] look at its target, on a connection of their own: 15 of the 20 requests a second that
/// the game takes on it, while the server moves the ships some 20 times a second. Every second look also asks where one of
/// the players' ships within a slug's reach is, each in turn, which leaves room for 2.5 requests a second.
const EYES_EVERY: Duration = Duration::from_millis(200);
/// The time between two of the moments at which a check of a slug's way takes where the slug and a player's ship are,
/// between which both count as flying straight: a ship that circles 2 km round at 2 km/s strays from that by some 2.5 m.
const PASS_STEP_S: f64 = 0.1;
/// How long after fight-back last shot at a ship the daemon looks at it between its ticks: longer than a tick or two.
const FIGHT_WATCHED: Duration = Duration::from_secs(3);
/// A gun that fired is ready again no sooner than this: two Railguns took 3.8 and 4.5 s from one order to the next.
const CYCLES_FROM: Duration = Duration::from_millis(3_500);
/// How far on the drill checks where the course of each look put the target, and how near to that time the looks
/// before and after have to be to tell where it was.
const AHEAD_S: f64 = 4.0;
const CHECKED_WITHIN: Duration = Duration::from_secs(1);
/// How far the speed of a coasting ship may stray from its coast between two looks that both show it as it moves. The
/// game's looks agreed within 0.4%, and one taken just after a Leap ended was 37 to 43% off.
const SETTLED: f64 = 0.01;
/// How long after a Leap the drill looks at most for the game to show the ship as it moves. It took the game up to
/// 0.5 s after the order to stop. One look at the ship is one request, and the looks of a second fit in the 40 that the
/// game takes at once.
const SETTLES_WITHIN: Duration = Duration::from_secs(1);
/// The game tells of a hit within this time after the slug should be there.
const TOLD_WITHIN_S: f64 = 1.5;
/// The game lists an NPC ship some seconds after the ship comes near it, by a cast or by a Leap. After 6 landings
/// near NPC ships it had listed them all within this time.
const SHIPS_LISTED: Duration = Duration::from_secs(9);
/// Attempts to fire that may fail in a row.
const MISFIRES: usize = 3;
/// Time constant with which a coasting ship slows down.
const COAST_TAU_S: f64 = 4.0;
/// A ship that goes faster than this is in a Leap or coasts from one, as no engine drives a ship so fast. Whether a Leap
/// still drives it, its speed over the newest looks of at least so long tells, against its speed over as long before.
const LEAPS_FROM_MPS: f64 = 500.0;
const LEAP_SEEN_OVER_S: f64 = 0.4;
/// Ships fly no faster than this without a Leap.
pub(crate) const CRUISE_MPS: f64 = 80.0;
/// How near a drill has to come to the point from which it shoots at a target that was out of reach.
const MOVE_UP_GAP_M: f64 = 2_000.0;
/// Owners with these ids are the game's own factions. An owner that is a player has a larger one.
const FACTION_IDS: RangeInclusive<u64> = 500_000..=599_999;

/// Exact constant-relative-velocity intercept solver: returns `(aim_point, flight_time_s)`
/// where `aim_point = target + (target_velocity - firer_velocity) * t`.
pub fn lead_point(
    muzzle: Vec3,
    firer_velocity: Vec3,
    target: Vec3,
    target_velocity: Vec3,
    speed: f64,
) -> Option<(Vec3, f64)> {
    if speed <= 0.0 {
        return None;
    }
    let d = sub(target, muzzle);
    let w = sub(target_velocity, firer_velocity);
    let a = dot(w, w) - speed * speed;
    let b = 2.0 * dot(d, w);
    let c = dot(d, d);
    if c < BALLISTICS_EPSILON {
        return Some((target, 0.0));
    }
    let t = if a.abs() < BALLISTICS_EPSILON {
        if b >= 0.0 {
            return None;
        }
        -c / b
    } else {
        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return None;
        }
        let root = discriminant.sqrt();
        let r1 = (-b - root) / (2.0 * a);
        let r2 = (-b + root) / (2.0 * a);
        match (r1 > 0.0, r2 > 0.0) {
            (true, true) => r1.min(r2),
            (true, false) => r1,
            (false, true) => r2,
            (false, false) => return None,
        }
    };
    Some((add(target, scale(w, t)), t))
}

fn is_blank_field(obj: &Value, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_str)
        .is_none_or(|s| s.trim().is_empty())
}

fn is_one_of(ship_type: &str, allowed_types: &[String]) -> bool {
    allowed_types.iter().any(|allowed| allowed.eq_ignore_ascii_case(ship_type))
}

/// Whether `pilot` flies `ship`, as the game lists it.
fn is_pilot(ship: &Value, pilot: &str) -> bool {
    ship["pilot_name"].as_str().is_some_and(|name| name.eq_ignore_ascii_case(pilot))
}

fn ship_type_label(ship: &Value) -> Option<&str> {
    ship["type_name"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| ship["name"].as_str().filter(|s| !s.trim().is_empty()))
}

/// Strict ROE gate: only NPC ships whose `type_name` (or non-empty `name`) matches `allowed_types`,
/// that nobody flies and that belong to nobody but a faction of the game may be targeted by `KiteDrill`.
pub fn is_allowed_drill_target(ship: &Value, allowed_types: &[String]) -> bool {
    let owned_by_a_faction = ship["owner_id"].as_u64().is_some_and(|id| FACTION_IDS.contains(&id));
    ship["npc"] == true
        && is_blank_field(ship, "pilot_name")
        && (is_blank_field(ship, "owner_name") || owned_by_a_faction)
        && ship_type_label(ship).is_some_and(|label| is_one_of(label, allowed_types))
}

/// Planned short Leap pulse to hold the ship inside `[min_range_m, max_range_m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeapPulsePlan {
    pub heading: Vec3,
    pub pulse_s: f64,
    pub angle_deg: f64,
    pub predicted_gain_m: f64,
}

/// Projects `(ship_pos, ship_vel, target_pos)` forward across the launch delay `delay_s`, modeling
/// exponential coasting deceleration when moving above sublight max speed (`> 90 m/s`).
pub fn predict_coasting_launch(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    tau_s: f64,
    delay_s: f64,
) -> (Vec3, Vec3, Vec3) {
    let tau = tau_s.clamp(2.0, 15.0);
    let speed = norm(ship_vel);
    let (p_launch, v_launch) = if speed > 90.0 {
        let decay = (-delay_s / tau).exp();
        let disp = tau * (1.0 - decay);
        (add(ship_pos, scale(ship_vel, disp)), scale(ship_vel, decay))
    } else {
        (add(ship_pos, scale(ship_vel, delay_s)), ship_vel)
    };
    let t_launch = add(target_pos, scale(target_vel, delay_s));
    (p_launch, v_launch, t_launch)
}

/// Plans a short Leap pulse (`0.32..=1.00 s`) when the target closes near `min_range_m`, choosing
/// an oblique outward heading when a straight-away minimum pulse would overshoot `max_range_m`.
pub fn plan_leap_pulse(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    min_range_m: f64,
    max_range_m: f64,
    tau_s: f64,
) -> Option<LeapPulsePlan> {
    let diff = sub(ship_pos, target_pos);
    let r = norm(diff);
    if r >= max_range_m {
        return None;
    }
    let away = normalize(diff).unwrap_or([1.0, 0.0, 0.0]);
    let tau = tau_s.clamp(2.0, 15.0);
    let v_rad_away = dot(ship_vel, away);
    let v_close = dot(target_vel, away);
    let r_pred = r + v_rad_away * tau - v_close.max(0.0) * (tau + 4.0);
    let r_mid = 0.5 * (min_range_m + max_range_m);

    let need_pulse =
        r < min_range_m + 1_500.0 || (r_pred < min_range_m + 1_000.0 && r < r_mid + 500.0);
    if !need_pulse {
        return None;
    }

    let max_safe_gain = (max_range_m - r - 800.0).max(1_000.0);
    let desired_gain = (r_mid - r_pred).clamp(1_000.0, max_safe_gain);

    let (heading, pulse_s, angle_deg, predicted_gain_m) =
        if desired_gain < MIN_PULSE_COAST_M {
            let cos_t = (desired_gain / MIN_PULSE_COAST_M).clamp(0.30, 1.0);
            let sin_t = (1.0 - cos_t * cos_t).sqrt();
            let ref_axis = if away[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let perp = normalize([
                away[1] * ref_axis[2] - away[2] * ref_axis[1],
                away[2] * ref_axis[0] - away[0] * ref_axis[2],
                away[0] * ref_axis[1] - away[1] * ref_axis[0],
            ])
            .unwrap_or([0.0, 1.0, 0.0]);
            let h = normalize(add(scale(away, cos_t), scale(perp, sin_t))).unwrap_or(away);
            (h, 0.32, cos_t.acos().to_degrees(), MIN_PULSE_COAST_M * cos_t)
        } else {
            let p_s = (desired_gain / LEAP_PULSE_GAIN_PER_S_M).clamp(0.32, 1.00);
            (away, p_s, 0.0, p_s * LEAP_PULSE_GAIN_PER_S_M)
        };

    Some(LeapPulsePlan {
        heading,
        pulse_s,
        angle_deg,
        predicted_gain_m,
    })
}

/// Computes `(unit_aim_direction, flight_time_s)` using `lead_point`.
pub fn compute_railgun_lead(
    ship_pos: Vec3,
    ship_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    slug_speed_mps: f64,
) -> Option<(Vec3, f64)> {
    let (aim_point, t) = lead_point(ship_pos, ship_vel, target_pos, target_vel, slug_speed_mps)?;
    let dir = normalize(sub(aim_point, ship_pos))?;
    Some((dir, t))
}

/// Parameters for `execute_kite_drill`.
pub struct KiteDrillParams<'a> {
    /// The guns to fire, as `weapon` of the step names them.
    pub weapon: ModuleTarget,
    /// Types of the NPC ships to shoot at. Frail Mycenas when empty.
    pub allowed_types: &'a [String],
    pub target_ball_id: Option<&'a str>,
    pub max_shots: usize,
    pub max_kills: Option<u32>,
    /// The kinds to shoot at with the kills still wanted of each, when the mission counts them.
    pub kills_wanted: &'a BTreeMap<String, u32>,
    /// Whether the drill loots what its kills left.
    pub loot_kills: bool,
    /// Room in the hold, in m3, that has to be free for a loot.
    pub room_m3: f64,
    /// The ship leaps away from a target closer than this. Without it, the ship stays where it is.
    pub min_range_m: Option<f64>,
    pub max_range_m: f64,
    /// The farthest target that the drill moves up to.
    pub move_up_m: f64,
    /// How long the drill watches for a target while none is in reach.
    pub watch: Duration,
    pub slug_speed_mps: f64,
    /// The drill ends when any other ship but a friend's is this close.
    pub abort_other_m: Option<f64>,
    /// Whether a lock by a target ends the drill, or only damage to the ship.
    pub break_on_lock: bool,
    /// Whether the aim follows the target's lead after each order to fire, until the gun shows its cooldown.
    pub follow_lead: bool,
    /// Whether every second slug leaves with the other aim than `follow_lead` gives.
    pub alternate_follow_lead: bool,
    /// How long after each order to fire the drill takes it that the slug leaves the gun, which it aims by.
    pub launch_s: f64,
    /// The other time to aim by, for the third and fourth of every four slugs.
    pub alternate_launch_s: Option<f64>,
    /// Whether the drill fires no slug and leaves the gun as it is.
    pub unarmed: bool,
    /// The fastest that the ship may fly for the drill to fire.
    pub max_ship_mps: f64,
    /// The speed to which the drill leaps across the line to its target before each slug.
    pub cross_mps: Option<f64>,
    /// How the ship moves round its target while it fires, by the lines of a strategy.
    pub moves: Option<ghost_world::strategy::Strategy>,
    pub offline_after: bool,
    /// A drill against the one manned ship whose pilot agrees to each slug, in place of NPC ships.
    pub spar: Option<SparParams<'a>>,
}

/// A drill against one manned ship whose pilot agrees to each slug over gmind comms.
pub struct SparParams<'a> {
    /// The peer on the roster of gmind comms who agrees for the target.
    pub with: &'a str,
    /// The target's pilot, as the game lists the ship.
    pub pilot: &'a str,
    /// The spar ends after this many hits.
    pub max_hits: usize,
    /// It ends when the target tells fewer hull points left than these.
    pub min_target_hull: f64,
    /// It ends after a slug that did more damage than this.
    pub max_slug_damage: f64,
}

/// How far from where the slug met a target that it destroyed the drill looks for what the target left.
const LEFT_WITHIN_M: f64 = 1_000.0;

/// How far a Leap away from close raiders may take the ship, as shares of the drill's reach.
const LEAP_OUT_SHARES: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// What makes a place that a Leap could take the ship to worse than another, the most first.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
struct Worth {
    /// The danger estimate would make the ship leave.
    must_leave: bool,
    /// A raider that could hit the ship stands closer than the drill leaps back from, so that it would leap again.
    is_close: bool,
    /// The target would be out of reach, or closer than the drill leaps back from.
    loses_target: bool,
    /// Hull points that the raiders would take on average.
    damage: f64,
}

impl Worth {
    /// How good `point` is to be at, with ships of the game at these places, the target at `target`, the distances
    /// that the drill leaps back from and reaches, and `raid_by` the danger estimate.
    fn at(
        point: Vec3,
        places: &[(NearbyShipSummary, Vec3)],
        target: Option<Vec3>,
        (min_m, max_m): (f64, f64),
        raid_by: &impl Fn(Vec<NearbyShipSummary>) -> Raid,
    ) -> Self {
        let from_there = places.iter().map(|(ship, at)| NearbyShipSummary { distance_m: norm(sub(*at, point)), ..ship.clone() });
        let raid = raid_by(from_there.collect());
        let is_close = raid.raiders.iter().any(|raider| raider.distance_m <= min_m);
        let loses_target = target.is_some_and(|at| !(min_m..=max_m).contains(&norm(sub(at, point))));
        Self { must_leave: raid.must_leave(), is_close, loses_target, damage: raid.damage }
    }
}

/// A target that the drill destroyed.
struct Kill {
    ball_id: Value,
    type_name: Value,
    /// Where the slug met it, which is where it left what it had.
    at: Vec3,
}

impl Kill {
    /// What `drill_summary` tells of a kill that the drill left, and why.
    fn left(&self, why: &str) -> Value {
        json!({"ball_id": self.ball_id, "type_name": self.type_name, "at": self.at, "why": why})
    }
}

/// Where the ship and its target are, and how they move.
#[derive(Debug, Clone)]
struct Sight {
    /// When the ship looked.
    at: Instant,
    ship: Vec3,
    ship_velocity: Vec3,
    /// Where the target is, by its course where that is known.
    target: Vec3,
    /// How the target moves and turns by the looks of the last few seconds. `None` while they are too few to tell,
    /// which fires no slug.
    course: Option<Course>,
    /// The target's direction as seen from the ship: ahead, right and up.
    bearing: [Value; 3],
    /// How far the target's hull reaches from its centre.
    target_radius_m: f64,
    /// The system that the ship is in.
    solar_system_id: Option<u64>,
    /// The time constant with which the ship slows down as it coasts.
    coast_tau_s: f64,
    /// Whether the ship's state showed the speed limit of a Leap.
    leaping: bool,
    /// Whether a Leap drove the target at the newest look, and how fast it went over the newest looks, by
    /// [`Track::target_leaps`].
    target_leap: Option<(bool, f64)>,
}

struct Shot {
    at: Instant,
    at_ms: u64,
    target: Value,
    sight: Sight,
    aim: Vec3,
    /// Time until the slug is at the target.
    flight_s: f64,
    /// Where the target was when the slug got there, from the first looks around then. The drill keeps its looks for a
    /// short while only, and may leap while the slug flies.
    seen: Option<Vec3>,
    /// Time of the game's last message before the shot, by its own clock.
    after: Option<f64>,
    /// Charges aboard before the shot.
    slugs: Option<f64>,
    /// What the game told of it.
    told: Option<Value>,
    /// Time until the weapon could fire again.
    ready_s: Option<f64>,
    /// Its `drill_shot` record but for `ready_s`, once the drill knows what it did.
    outcome: Option<Value>,
    /// Which slug of a spar it is.
    slug: Option<u32>,
    /// Whether the aim was to follow the target's lead until the slug left, and how it did where the drill turned it.
    follow_lead: bool,
    follows: Option<Value>,
    /// Which of the drill's guns fired it, and after how many of the drill's Leaps.
    gun: usize,
    leaps: usize,
    /// How long after the order the drill took it that the slug would leave, which it aimed by.
    launch_s: f64,
    /// How old the look by which the drill aimed it was when it gave the order.
    look_age_s: f64,
    /// When the other slugs were fired whose hits the game's messages cannot tell from this one's.
    mixed_with: Vec<u64>,
}

/// A gun that the drill fires.
struct Weapon {
    module: ResolvedModule,
    /// Charges aboard for it, in it and in the hold, as the drill counted them after its last shot.
    slugs: Option<f64>,
    /// Whether it loads on an order of the drill, which it does until it can fire.
    loading: bool,
    /// Whether it is empty and nothing in the hold fits it.
    spent: bool,
    /// When it fired the shot whose cycle it is in, and whether a look since has shown it held up. It still reads ready
    /// just after the order, until the game starts the cycle.
    cycle: Option<(Instant, bool)>,
    /// How soon after a shot it could fire again, at the soonest that the drill has seen.
    ready_after_s: Option<f64>,
}

impl Weapon {
    fn new(module: ResolvedModule) -> Self {
        Self { module, slugs: None, loading: false, spent: false, cycle: None, ready_after_s: None }
    }
}

/// The shots at one target between two Leaps of the drill, against which a target that heals has the least time.
struct Burst {
    ball_id: Value,
    kind: Option<String>,
    leaps: usize,
    /// When the first and the last shot were fired.
    from_ms: u64,
    to_ms: u64,
    shots: usize,
    /// The damage of each hit, in order.
    damage: Vec<f64>,
}

impl Burst {
    fn record(&self) -> Value {
        json!({
            "target_ball_id": self.ball_id,
            "target_type": self.kind,
            "fired_ms": self.from_ms,
            "span_s": self.to_ms.saturating_sub(self.from_ms) as f64 / 1_000.0,
            "shots": self.shots,
            "hits": self.damage.len(),
            "damage": self.damage,
        })
    }
}

struct Drill<'a> {
    params: &'a KiteDrillParams<'a>,
    allowed_types: &'a [String],
    /// The guns to fire, each at its own pace, and the name of the first.
    weapons: Vec<Weapon>,
    weapon: String,
    /// The other guns of the name, which join the drill once the game shows them online.
    idle: Vec<ResolvedModule>,
    capacitor_mj: f64,
    /// What the drill saw of the ship at its last look.
    snapshot: Option<SafetySnapshot>,
    /// The ship at which the target's pilot last agreed to a slug, in a spar.
    spar_ship: Option<Value>,
    /// The raiders close to the ship when the drill last judged where to be, by ball id in order.
    judged_close: Vec<String>,
    ship_mps: f64,
    /// When the drill last looked at its target, by a look of its own or of its eyes.
    sighted: Option<Instant>,
    eyes: &'a Eyes,
    /// How far off the course of each look put a target [`AHEAD_S`] later, by kind.
    ahead: BTreeMap<String, Vec<f64>>,
    /// Since when the ship has flown no faster than it does without a Leap, as far as the drill has seen.
    slow_since: Option<Instant>,
    /// The ship to shoot at as `list_ships` gives it, where it was at the last looks, the ships of friends and the
    /// others.
    target: Option<Value>,
    track: Track,
    friends: Vec<Value>,
    others: Vec<Value>,
    /// The players' ships among them within a slug's reach, with the looks at each.
    passers: Passers,
    /// Ball ids of the targets passed over for a friend near the line of fire, which the drill takes again once it
    /// has passed over every target in reach.
    passed: Vec<Value>,
    /// How often a friend near the line of fire held a shot.
    held_for_friends: usize,
    /// Ball ids of the targets in reach to which something blocks the line from where the ship stands, and what that is,
    /// until the drill moves round.
    blocked: Vec<(Value, String)>,
    /// How often the drill has moved round a target since a slug last hit, and which way. A slug that hits nothing tells
    /// of no clear line, and what no look shows may stand on every way round.
    rounds: usize,
    round_way: Option<Vec3>,
    /// The target of the last slugs that should have met it and brought no hit, and how many in a row.
    unmet: Option<(Value, usize)>,
    /// The targets to which a cast quote checked the line since the drill last went round, and the one of them to which
    /// the quote saw something in the way or could not be had: the drill fires one slug at a time at that one until one
    /// hits, and leaves it after the first that should have met it and brought no hit.
    quoted: Vec<Value>,
    doubted: Option<Value>,
    /// The missions on the daemon's stack when the drill began.
    stacked: Vec<String>,
    /// A mission that needs the ship and was put on the stack since then, for which the drill ends.
    yields_to: Option<String>,
    /// The ships of the kinds to shoot at that the game lists, nearest first, also those of which no kill is wanted.
    raiders: Vec<Value>,
    /// Ball ids of the targets to which the drill tried to move up since it last destroyed one or stopped short.
    tried_moving_up: Vec<Value>,
    /// How far away the target was that the ship last moved up to.
    moved_up_from_m: Option<f64>,
    /// The kills still wanted of each kind, when the mission counts them.
    still_wanted: BTreeMap<String, u32>,
    /// The kills whose leftovers the drill has not tried to loot, and how many it looted.
    unlooted: Vec<Kill>,
    looted: usize,
    /// The kills that a target kept the drill from, each with the target and why, and those targets, at which it
    /// shoots whether or not more kills of their kind are wanted.
    guarded: Vec<(Kill, Value, String)>,
    guards: Vec<Value>,
    /// The kills that it left for good, and why.
    left: Vec<(Kill, String)>,
    /// When the drill last had a target in reach, began or moved up, from which it watches for another.
    watch_from: Instant,
    /// Whether the ship can still back off.
    leaps: bool,
    leap_pulses: usize,
    /// Which way the last Leap across the line to the target went and from where, and how much longer than by the model
    /// the next one has to be for the speed across that the mission names.
    crossed: Option<(Vec3, Vec3)>,
    cross_gain: f64,
    /// How many slugs the guns have fired.
    slugs_fired: usize,
    /// When the first slug was ordered, and the first that hit, in ms since the epoch.
    first_shot_ms: Option<u64>,
    first_hit_ms: Option<u64>,
    /// The `drill_look` records of the looks at the target that the drill has yet to log.
    looks: Vec<Value>,
    /// Why the last attempts to fire failed, since a shot.
    misfires: Vec<String>,
    /// The times of the game's messages of hits that the drill has put down to its shots, which take them in the order
    /// that they come.
    claimed: Vec<f64>,
    /// The targets of the slugs on their way, one for each, and the targets in reach that those should destroy, which the
    /// drill leaves to them.
    on_way: Vec<Value>,
    doomed: Vec<Value>,
    /// The most damage that destroyed a target of each kind, as the drill saw.
    destroyed_by: BTreeMap<String, f64>,
    bursts: Vec<Burst>,
    shots: usize,
    hits: usize,
    misses: usize,
    kills: u32,
    /// The targets that it destroyed, by ball id.
    killed: Vec<Value>,
    /// The targets that its slugs hit, each with when the last of those slugs was fired and where it met the target.
    last_hits: Vec<(Value, u64, Vec3)>,
    /// When the drill last read which ships the game lists, and the targets in reach that it listed before and no
    /// longer lists, which the drill has yet to look into.
    listed_at: Option<Instant>,
    dropped: Vec<Value>,
    damage: f64,
    /// The most damage that one shot did.
    hardest: f64,
}

/// Executes `Step::KiteDrill`: brings the weapon online, shoots at one allowed NPC ship after the other
/// and logs a `drill_shot` for each shot. A drill that leaps back from a close target also moves up once to one
/// that the game lists out of reach, and once again after each kill when it goes by the kills still wanted of each
/// kind. It may loot what its kills left. Its targets may lock the ship and shoot at it. The first damage ends the
/// drill, as does danger from anyone else, and the ship gets away. The ships of friends, as the overlay and the
/// ship's tribe make them, neither end a drill nor hold it up, but it fires no shot that passes near one.
pub async fn execute_kite_drill(
    client: &mut impl GhostClient,
    params: &KiteDrillParams<'_>,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    let frail = ["Frail Mycena".to_owned()];
    let fitted = resolve_modules(client, &params.weapon).await.context("kite_drill weapon not fitted")?;
    // Every gun of the name that is online, or else the first, which the drill switches on. The others join it once
    // they come online, as one does that a mission switched on just before. A spar fires one.
    let (mut online, mut idle): (Vec<_>, Vec<_>) = fitted.into_iter().partition(|module| module.online);
    if online.is_empty() && !idle.is_empty() {
        online.push(idle.remove(0));
    }
    if params.spar.is_some() {
        (online, idle) = (online.into_iter().take(1).collect(), Vec::new());
    }
    let weapons: Vec<Weapon> = online.into_iter().map(Weapon::new).collect();
    let eyes = Eyes::default();
    let link = client.beside().await.ok();
    let mut helm = match &params.moves {
        Some(moves) => Some(helm_for(client, moves.clone(), params.max_range_m, link.is_some()).await?),
        None => None,
    };
    eyes.steers.set(helm.is_some());
    let mut drill = Drill {
        params,
        allowed_types: if params.allowed_types.is_empty() { &frail } else { params.allowed_types },
        weapon: weapons[0].module.type_name.clone(),
        weapons,
        idle,
        capacitor_mj: 0.0,
        snapshot: None,
        spar_ship: None,
        judged_close: Vec::new(),
        ship_mps: 0.0,
        sighted: None,
        eyes: &eyes,
        ahead: BTreeMap::new(),
        slow_since: None,
        target: None,
        track: Track::default(),
        friends: Vec::new(),
        others: Vec::new(),
        passers: Passers::default(),
        passed: Vec::new(),
        held_for_friends: 0,
        blocked: Vec::new(),
        rounds: 0,
        round_way: None,
        unmet: None,
        quoted: Vec::new(),
        doubted: None,
        stacked: stacked_ids(ctx.options),
        yields_to: None,
        raiders: Vec::new(),
        tried_moving_up: Vec::new(),
        moved_up_from_m: None,
        still_wanted: params.kills_wanted.clone(),
        unlooted: Vec::new(),
        looted: 0,
        guarded: Vec::new(),
        guards: Vec::new(),
        left: Vec::new(),
        watch_from: Instant::now(),
        leaps: true,
        leap_pulses: 0,
        crossed: None,
        cross_gain: 1.0,
        slugs_fired: 0,
        first_shot_ms: None,
        first_hit_ms: None,
        looks: Vec::new(),
        misfires: Vec::new(),
        claimed: Vec::new(),
        on_way: Vec::new(),
        doomed: Vec::new(),
        destroyed_by: BTreeMap::new(),
        bursts: Vec::new(),
        shots: 0,
        hits: 0,
        misses: 0,
        kills: 0,
        killed: Vec::new(),
        last_hits: Vec::new(),
        listed_at: None,
        dropped: Vec::new(),
        damage: 0.0,
        hardest: 0.0,
    };
    let flown = async {
        match &params.spar {
            Some(spar) => drill.spar(client, spar, ctx).await,
            None => drill.run(client, ctx).await,
        }
    };
    let ended = eyes.look_during(link, helm.as_mut(), flown).await;
    // On the drill's own connection, which no order of the helm may have been cut off on.
    if let Some((helm, _)) = helm.as_mut() {
        helm.let_go(client).await;
        eyes.moved.borrow_mut().append(&mut helm.records);
    }
    drill.log_moved(ctx);
    if params.offline_after {
        for weapon in &drill.weapons {
            let _ = client.call("set_module_online", json!({"module_id": weapon.module.module_id, "online": false})).await;
        }
    }
    let mut summary = json!({
        "weapon": drill.weapon,
        "guns": drill.weapons.len(),
        "shots_fired": drill.shots,
        "hits": drill.hits,
        "first_shot_ms": drill.first_shot_ms,
        "first_hit_ms": drill.first_hit_ms,
        "misses": drill.misses,
        "kills": drill.kills,
        "damage": drill.damage,
        "leap_pulses": drill.leap_pulses,
        "moved_up_from_m": drill.moved_up_from_m,
        "held_for_friends": drill.held_for_friends,
        "bursts": drill.bursts.iter().map(Burst::record).collect::<Vec<_>>(),
        "ahead_4s": drill.ahead.iter().map(|(kind, off_m)| (kind.clone(), off_record(off_m))).collect::<serde_json::Map<_, _>>(),
        "ended": match &ended { Ok(why) => why.clone(), Err(err) => format!("{err:#}") },
    });
    if params.unarmed {
        summary["unarmed"] = json!(true);
    }
    if !params.kills_wanted.is_empty() {
        summary["kills_wanted"] = json!(drill.still_wanted);
    }
    if params.loot_kills {
        summary["looted"] = json!(drill.looted);
        let guarded = drill.guarded.iter().map(|(kill, _, why)| kill.left(why));
        let untried = drill.unlooted.iter().map(|kill| kill.left("the drill ended first"));
        let left = drill.left.iter().map(|(kill, why)| kill.left(why));
        summary["left"] = json!(left.chain(guarded).chain(untried).collect::<Vec<_>>());
    }
    if let Some(ref sink) = ctx.options.log {
        sink.write("decision", "drill_summary", summary.clone());
    }
    let why = ended?;
    if drill.shots == 0 {
        bail!("kite_drill fired 0 shots: {why}");
    }
    Ok(summary)
}

/// The helm of a drill that moves by `moves`, with a connection of its own for its orders, where the drill's eyes have one
/// for their looks, by which it flies, as `has_eyes` says.
async fn helm_for<G: GhostClient>(
    client: &mut G,
    moves: ghost_world::strategy::Strategy,
    reach_m: f64,
    has_eyes: bool,
) -> Result<(Helm, G::Beside)> {
    anyhow::ensure!(has_eyes, "a drill that moves needs a connection of its own for its looks at the target");
    let helm = helm_of(client, moves, reach_m).await?;
    let link = client.beside().await.context("a drill that moves needs a connection of its own for its orders")?;
    Ok((helm, link))
}

/// A helm that flies `moves` with the ship's Leap, by the ship's rules of flight, where its guns reach `reach_m`.
pub(crate) async fn helm_of(client: &mut impl GhostClient, moves: ghost_world::strategy::Strategy, reach_m: f64) -> Result<Helm> {
    let leap = resolve_ability(client, "Leap").await.ok().and_then(|leap| leap.module_id);
    let leap = leap.context("moving by a strategy needs a Leap")?;
    let ship = client.call("get_ship_state", json!({})).await?["ball_id"].as_str().map(str::to_owned);
    let leap_mps = leap_speed_mps(client, ship.as_deref()).await;
    let stats = client.call("get_ship_stats", json!({})).await?;
    let flyer = helm::flyer(&stats, leap_mps).context("the ship's mass is not known, by which it moves by a strategy")?;
    Ok(Helm::new(moves, reach_m, leap, flyer))
}

/// How fast the Leap of the ship `ship` goes: as the client measured it, or else as the fitted modules have it.
async fn leap_speed_mps(client: &mut impl GhostClient, ship: Option<&str>) -> f64 {
    let measured = client.kept().and_then(|kept| kept.leap.clone()).filter(|(id, _)| Some(id.as_str()) == ship);
    match measured {
        Some((_, leap_mps)) => leap_mps,
        None => parse_fitted_modules(&client.call("list_modules", json!({})).await.unwrap_or_default()).estimated_leap_speed_mps,
    }
}

impl Drill<'_> {
    /// Shoots until there is a reason to end, which it returns, and then counts and logs the shots still on their way,
    /// with what is known of them by then.
    async fn run(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        let mut pending = Vec::new();
        let ended = self.shoot(client, &mut pending, ctx).await;
        self.log_rest(client, &mut pending, ended.is_ok(), ctx).await;
        ended
    }

    /// Shoots until there is a reason to end, which it returns. `pending` holds the shots whose records it has not logged.
    async fn shoot(
        &mut self,
        client: &mut impl GhostClient,
        pending: &mut Vec<Shot>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        let vitals = client.call("get_vitals", json!({})).await?;
        ctx.baseline_hull_damage = vitals["hull_damage"].as_f64().unwrap_or(0.0);
        let weapon = self.weapon.clone();
        loop {
            self.eyes.fires.set(false);
            if let Some(why) = self.settle(client, pending, ctx).await? {
                return Ok(format!("the {weapon} stays \"{why}\""));
            }
            if let Some(id) = self.yields_to.take() {
                return Ok(format!("mission \"{id}\" was put on the stack"));
            }
            if self.misfires.len() >= MISFIRES {
                return Ok(format!("the {weapon} does not fire: {}", self.misfires.join("; ")));
            }
            let done = if self.shots >= self.params.max_shots.max(1) {
                Some("all shots fired")
            } else {
                self.has_enough_kills().then_some("enough targets destroyed")
            };
            if let Some(why) = done {
                self.eyes.steers.set(false);
                self.eyes.let_go_first().await;
                if self.loot_next(client, ctx).await? {
                    continue;
                }
                return Ok(why.into());
            }
            let near = self.params.abort_other_m.unwrap_or(0.0);
            if let Some(ship) = self.others.iter().find(|ship| within(ship, near)) {
                let label = ship_type_label(ship).unwrap_or("another ship");
                return Ok(format!("{label} within {:.0} km", near / 1000.0));
            }
            if self.leap_out(client, ctx).await? {
                continue;
            }
            let is_doubted = |ball_id: &Value| self.doubted.as_ref() == Some(ball_id);
            if let Some((ball_id, unmet)) = self.unmet.take_if(|(ball_id, unmet)| *unmet >= UNMET || is_doubted(ball_id)) {
                let what = format!("what no look shows: {} that should have met the target hit nothing", slugs(unmet));
                self.doubted = None;
                self.block_beside(client, ball_id, unmet, what, ctx).await;
                continue;
            }
            if self.target.is_none() {
                self.eyes.let_go_first().await;
                // A target that kept it from a kill and has gone keeps it from none, now that the drill knows what its
                // slugs did.
                self.guards.retain(|guard| self.raiders.iter().any(|ship| ship["ball_id"] == *guard));
                if self.loot_next(client, ctx).await? {
                    continue;
                }
                if let Some((_, what)) = self.blocked.first().cloned() {
                    if self.go_round(client, ctx).await? {
                        continue;
                    }
                    return Ok(format!("line blocked by {what}"));
                }
                if let Some((from_m, point)) = self.plan_move_up(client, ctx).await {
                    self.move_up(client, from_m, point, ctx).await?;
                    continue;
                }
                if self.watch_from.elapsed() < self.params.watch {
                    wait_out(client, LOOK).await;
                    continue;
                }
                let types: Vec<_> = self.allowed_types.iter().filter(|kind| self.wants_kind(kind)).collect();
                let reach_km = self.params.max_range_m / 1000.0;
                return Ok(format!("{NO_TARGET} {types:?} within {reach_km:.0} km"));
            }
            if self.params.moves.is_some() {
                // No slug leaves during a Leap, and right after one the game may show the ship faster than it moves.
                match self.eyes.hold_leaps().await {
                    (false, _) => continue,
                    (true, true) => self.wait_for_true_state(client).await,
                    (true, false) => {}
                }
            }
            let Some(sight) = self.sight(client).await.filter(|sight| sight.course.is_some()) else {
                continue;
            };
            if self.back_off(client, &sight, ctx).await {
                continue;
            }
            let sight = match self.params.cross_mps {
                Some(cross_mps) => match self.cross(client, &sight, cross_mps, ctx).await {
                    Ok(Some(sight)) => sight,
                    Ok(None) => continue,
                    Err(why) => return Ok(why),
                },
                None => sight,
            };
            // The game answers a look at a ship that it has removed with where that ship was, but lists it no more. A drill
            // that has not read the list within a look, as during a Leap across, reads it again and fires at no target that
            // the game no longer lists.
            let sight = if self.listed_at.is_none_or(|at| at.elapsed() >= LOOK) {
                let aimed_at = self.target.as_ref().map(|target| target["ball_id"].clone());
                self.look(client, ctx).await?;
                if self.yields_to.is_some() || self.target.as_ref().map(|target| &target["ball_id"]) != aimed_at.as_ref() {
                    continue;
                }
                // The ship has moved on meanwhile, fast after a Leap.
                match self.sight(client).await.filter(|sight| sight.course.is_some()) {
                    Some(sight) => sight,
                    None => continue,
                }
            } else {
                sight
            };
            let Some(ways) = self.ways(&sight) else {
                let why = if sight.course.is_some() { "the target is too fast to hit" } else { "the target's course is not known" };
                return Ok(why.into());
            };
            match self.passes_players(client, &ways).await {
                Ok(true) => {}
                Ok(false) => continue,
                Err(why) => return Ok(why),
            }
            let ball_id = self.target.as_ref().map_or(Value::Null, |target| target["ball_id"].clone());
            if let Some(what) = slug_blocker(&sight, ctx.options) {
                self.block(ball_id, what, ctx);
                continue;
            }
            if let Some(what) = blocker(client, &ball_id, norm(sub(sight.target, sight.ship))).await {
                self.block(ball_id, what, ctx);
                continue;
            }
            let stands = sight.course.is_some_and(|course| norm(course.velocity) < STILL_MPS);
            if stands && !self.quoted.contains(&ball_id) {
                self.quote_line(client, ball_id, &sight, ctx).await;
            }
            match self.fire(client).await {
                Some(shot) => pending.push(shot),
                None => {
                    wait_for(client, &[], SOON.min(ctx.options.poll_interval)).await;
                }
            }
        }
    }

    /// Counts and logs the shots of `pending` that are left once the drill has stopped waiting for its guns, with what is
    /// known of them by then.
    async fn log_rest(
        &mut self,
        client: &mut impl GhostClient,
        pending: &mut Vec<Shot>,
        stayed: bool,
        ctx: &ExecContext<'_>,
    ) {
        for mut fired in std::mem::take(pending) {
            if fired.outcome.is_some() || self.judge(client, &mut fired, stayed).await {
                fired.log(ctx.options.log.as_ref());
            }
        }
    }

    /// Waits until a gun can fire and the course of the target is known, following meanwhile what each shot of `pending`
    /// does. Each gun fires at its own pace while the slugs of the others are on their way: it can fire again once a
    /// look after its last shot has shown it in its cycle and then ready, and the drill looks for that from a little
    /// before it could after an earlier shot. A shot counts as soon as it is known what it did, and is logged once its
    /// gun could fire again, or at once when it ends the drill, which then waits for nothing more. A spar fires its next
    /// slug only once it knows what the last did. Returns what is still missing when the time for that is over.
    async fn settle(
        &mut self,
        client: &mut impl GhostClient,
        pending: &mut Vec<Shot>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Option<String>> {
        let pause = SOON.min(ctx.options.poll_interval);
        let mut patience = Patience::new(READY_LOOKS, pause);
        let mut looked: Option<Instant> = None;
        let mut switching = vec![false; self.weapons.len()];
        self.on_way = on_way(pending);
        loop {
            self.take_in();
            self.log_moved(ctx);
            if looked.is_none_or(|at| at.elapsed() >= LOOK) {
                self.look(client, ctx).await?;
                looked = Some(Instant::now());
                if self.yields_to.is_some() {
                    return Ok(None);
                }
            }
            self.credit_late_kills(pending, ctx);
            let held_up = self.held_up(client).await;
            switching.resize(self.weapons.len(), false);
            // The game's message of a hit names no slug, so two slugs at one target that get there within the time it
            // takes to tell cannot be told apart. Each says so in its record.
            let pairs = (0..pending.len()).flat_map(|one| (0..pending.len()).map(move |other| (one, other)));
            let mixed: Vec<(usize, u64)> = pairs
                .filter(|&(one, other)| one != other && pending[one].is_mixed_with(&pending[other]))
                .map(|(one, other)| (one, pending[other].at_ms))
                .collect();
            for (one, at_ms) in mixed {
                if !pending[one].mixed_with.contains(&at_ms) {
                    pending[one].mixed_with.push(at_ms);
                }
            }
            let (mut known, mut index) = (true, 0);
            while let Some(fired) = pending.get_mut(index) {
                if fired.seen.is_none() {
                    fired.seen = self.track.place_at(&fired.target["ball_id"], fired.arrives());
                }
                let is_known = fired.follow(client, &mut self.claimed).await;
                if is_known && fired.outcome.is_none() {
                    if !self.judge(client, fired, true).await {
                        pending.remove(index);
                        continue;
                    }
                    // What it did may leave a target to the drill again, or take one away.
                    looked = None;
                }
                known &= is_known;
                index += 1;
            }
            self.on_way = on_way(pending);
            // A gun can fire again once a look after its last shot has shown it in its cycle and then ready, or else once
            // what the shot did is known.
            for (gun, (weapon, why)) in self.weapons.iter_mut().zip(&held_up).enumerate() {
                weapon.loading &= why.is_some();
                let Some((at, shown)) = weapon.cycle.as_mut() else {
                    continue;
                };
                *shown |= why.is_some();
                let (at, shown) = (*at, *shown);
                let shot = pending.iter_mut().find(|fired| fired.gun == gun && fired.at == at);
                if why.is_none() && (shown || shot.as_ref().is_none_or(|shot| shot.outcome.is_some())) {
                    let ready_s = at.elapsed().as_secs_f64();
                    if shown {
                        weapon.ready_after_s = Some(weapon.ready_after_s.map_or(ready_s, |soonest| soonest.min(ready_s)));
                        shot.into_iter().for_each(|shot| shot.ready_s = Some(ready_s));
                    }
                    weapon.cycle = None;
                }
            }
            let done = self.is_done();
            let cycles: Vec<Option<Instant>> = self.weapons.iter().map(|weapon| weapon.cycle.map(|(at, _)| at)).collect();
            for fired in pending.extract_if(.., |fired| fired.outcome.is_some() && (done || cycles[fired.gun] != Some(fired.at))) {
                fired.log(ctx.options.log.as_ref());
            }
            if done {
                return Ok(None);
            }
            // A gun is due as soon after its last shot as it could fire after an earlier one, and the drill looks quickly
            // from a pause before, as it may have seen that a pause late.
            let due = self.weapons.iter().filter_map(|weapon| match weapon.cycle {
                Some((at, true)) => weapon.ready_after_s.map(|ready_s| at + Duration::from_secs_f64(ready_s)),
                _ => None,
            });
            let wait = due.min().map_or(pause, |due| {
                due.saturating_duration_since(Instant::now() + pause).clamp(QUICK.min(pause), pause)
            });
            for ((weapon, why), switching) in self.weapons.iter_mut().zip(&held_up).zip(&mut switching) {
                if why.as_deref() == Some("empty") && !weapon.loading && !weapon.spent {
                    weapon.loading = true;
                    weapon.spent = load(client, &weapon.module.module_id).await.is_none();
                }
                // The gun goes offline some time after a drill before this one switched it off.
                if why.as_deref() == Some("offline") && !*switching {
                    let on = json!({"module_id": weapon.module.module_id, "online": true});
                    *switching = client.call("set_module_online", on).await.is_ok();
                }
            }
            if self.weapons.iter().all(|weapon| weapon.spent) {
                return Ok(Some("out of charges".into()));
            }
            let can_fire = |gun: usize| held_up[gun].is_none() && self.weapons[gun].cycle.is_none();
            let missing = if !(0..held_up.len()).any(can_fire) {
                // A gun that has fired is in its cycle, also before the look shows it.
                let mut whys: Vec<&str> = held_up.iter().map(|why| why.as_deref().unwrap_or("cooldown")).collect();
                whys.sort_unstable();
                whys.dedup();
                Some(whys.join(", "))
            } else if self.shots + self.on_way.len() >= self.params.max_shots.max(1) {
                Some("its last slugs on their way".into())
            } else if self.capacitor_mj < SHOT_MIN_CAP_MJ {
                Some("short of capacitor".into())
            } else if self.target.is_none() && !self.doomed.is_empty() {
                Some("waiting for the slugs on their way".into())
            } else {
                // A spar, and a drill at a target to which the line is in doubt, fire a slug only once they know what the
                // last did.
                let target = self.target.as_ref().map(|target| &target["ball_id"]);
                let one_by_one = self.params.spar.is_some() || self.doubted.is_some() && self.doubted.as_ref() == target;
                let has_aim = (known || !one_by_one) && self.has_looked_enough();
                (!has_aim).then(|| "without an aim".into())
            };
            // Without a target, the drill waits for the ship to slow down until the game lists the ships around, which
            // takes some 12 s after a Leap at 2 km/s, and only then for an aim.
            if self.target.is_none() && self.slow_since.is_none() {
                patience = Patience::new(READY_LOOKS, pause);
            }
            if missing.is_none() || !patience.lasts(wait) {
                return Ok(missing);
            }
            // The last slug has left a gun, which may load while it cools down. It reads empty while it loads, and
            // another order could start that over, so the drill orders the load again after the cooldown only when the
            // game refuses this one.
            if let Some(event) = self.wait_looking(client, wait, looked.map(|at| at + LOOK)).await {
                let is_empty = event["event"] == "module_empty";
                let emptied = self.weapons.iter_mut().find(|weapon| {
                    is_empty && !weapon.loading && event["payload"]["module_id"] == weapon.module.module_id
                });
                match emptied {
                    Some(weapon) => weapon.loading = load(client, &weapon.module.module_id).await == Some(true),
                    None => looked = None,
                }
            }
        }
    }

    /// Waits up to `wait` for the game to tell that a gun is empty, and looks at the target meanwhile as often as
    /// [`LOOKS_EVERY`] has it, where the eyes do not, but for a look that would come less than half that before the
    /// drill's next look around is due, which sees the target as well.
    async fn wait_looking(&mut self, client: &mut impl GhostClient, wait: Duration, looks_around: Option<Instant>) -> Option<Value> {
        let until = Instant::now() + wait;
        loop {
            self.take_in();
            let look_at = self.sighted.filter(|_| self.target.is_some()).map(|at| at + LOOKS_EVERY);
            let look_at = look_at.filter(|look_at| looks_around.is_none_or(|due| *look_at + LOOKS_EVERY / 2 < due));
            let ends = look_at.map_or(until, |look_at| look_at.min(until));
            let event = client.wait_event(&["module_empty"], ends.saturating_duration_since(Instant::now())).await;
            if let Ok(Some(event)) = event {
                return Some(event);
            }
            if ends >= until {
                return None;
            }
            self.sight(client).await;
        }
    }

    /// Looks after the ship, and then for the target.
    async fn look(
        &mut self,
        client: &mut impl GhostClient,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let options = ctx.options;
        if let Some((true, reason)) = check_stop_or_combat_signal(options, &ctx.limits) {
            let _ = client.call("stop", json!({})).await;
            bail!("kite_drill stopped cleanly: {reason}");
        }
        if let Some(id) = self.newly_stacked(options) {
            self.yields_to = Some(id);
            return Ok(());
        }
        // Its targets may attack the ship, so what is told of that calls for no escape after the drill. The target of a
        // spar does not, so then it is left to the loop.
        if let Some(signals) = options.signals.as_ref().filter(|_| self.params.spar.is_none()) {
            signals.take_under_fire();
            signals.take_locked();
        }
        // One batch tells what the guard needs, the ships around and where the target is.
        let sighted = self.target.as_ref().map(|target| target["ball_id"].clone());
        let also: Vec<(&str, Value)> = sighted.iter().map(|ball_id| ("get_direction", json!({"ball_id": ball_id}))).collect();
        let asked = Instant::now();
        let (snap, [state, mut ships], mut way) = read_safety_snapshot_with(client, &ctx.limits, &also).await?;
        let mut without_targets = snap.clone();
        if !self.params.break_on_lock {
            let is_target = |ship: &NearbyShipSummary| {
                ship.npc && is_one_of(&ship.type_name, self.allowed_types)
            };
            without_targets.aggressors.retain(|ship| !is_target(ship));
        }
        let verdict = evaluate_inflight(&without_targets, ctx.baseline_hull_damage, &ctx.limits);
        if let SafetyVerdict::Refuse(reasons) = verdict {
            let label = "aborted during kite_drill";
            return Err(break_off(client, label, &reasons).await);
        }
        ctx.baseline_hull_damage = ctx.baseline_hull_damage.min(snap.hull_damage);
        self.capacitor_mj = snap.capacitor;
        self.slow_since = (snap.speed <= CRUISE_MPS).then(|| self.slow_since.unwrap_or_else(Instant::now));
        self.snapshot = Some(snap);

        recall(client, &mut ships);
        // A target that the game no longer lists may have been destroyed by a slug that the drill has judged already.
        if let Some(now) = ships["ships"].as_array() {
            let reach_m = self.params.max_range_m;
            let lists = |ship: &&Value| now.iter().any(|listed| listed["ball_id"] == ship["ball_id"]);
            let gone: Vec<Value> = self.raiders.iter().filter(|ship| within(ship, reach_m) && !lists(ship)).cloned().collect();
            self.dropped.extend(gone);
            self.listed_at = Some(Instant::now());
        }
        let listed = ships["ships"].as_array().cloned().unwrap_or_default();
        // In a spar the ship of the target's pilot is no stranger, but only the one that they agreed for is a target.
        let is_target = |ship: &Value| match &self.params.spar {
            Some(spar) => ship["npc"] == false && is_pilot(ship, spar.pilot),
            None => is_allowed_drill_target(ship, self.allowed_types),
        };
        let (raiders, others): (Vec<_>, Vec<_>) = listed.into_iter().partition(is_target);
        let friends = Friends::of(client, &options.limits);
        let is_friend = |ship: &Value| friends.is_friend(&NearbyShipSummary::read(ship));
        (self.friends, self.others) = others.into_iter().partition(is_friend);
        let players = self.players();
        self.passers.keep(&players);
        *self.eyes.players.borrow_mut() = players;
        self.raiders = raiders;
        let reach_m = self.params.max_range_m;
        let is_wanted = |ship: &Value| match self.params.spar {
            Some(_) => self.spar_ship.as_ref().is_some_and(|id| ship["ball_id"] == *id),
            None => self.is_wanted(ship),
        };
        let in_reach = |ship: &&Value| within(ship, reach_m) && is_wanted(ship);
        let targets: Vec<Value> = self.raiders.iter().filter(in_reach).cloned().collect();
        // A target that leaves reach may come back on another line.
        self.blocked.retain(|(id, _)| targets.iter().any(|ship| ship["ball_id"] == *id));
        // The slugs on their way to a target that they should destroy are left to it, and the drill counts on that kill:
        // it turns to a target that it would still want then, or waits.
        let (doomed, targets): (Vec<Value>, Vec<Value>) = targets.into_iter().partition(|ship| self.is_doomed(ship));
        let mut targets: Vec<Value> = targets.into_iter().filter(|ship| self.still_wants(ship, &doomed)).collect();
        self.doomed = doomed;
        targets.retain(|ship| self.blocked.iter().all(|(id, _)| ship["ball_id"] != *id));
        if targets.iter().all(|ship| self.passed.contains(&ship["ball_id"])) {
            self.passed.clear();
        }
        targets.retain(|ship| !self.passed.contains(&ship["ball_id"]));
        let last = self.target.take();
        let same = targets.iter().find(|ship| last.as_ref().is_some_and(|last| last["ball_id"] == ship["ball_id"]));
        if same.is_none() {
            self.track.clear();
        }
        // The game lists the nearest first.
        self.target = same.or(targets.first()).cloned();
        if self.target.is_some() {
            self.watch_from = Instant::now();
        }
        self.eyes.watch(self.target.as_ref());
        self.take_in();
        let way = way.pop().and_then(Result::ok);
        match (sighted, self.target.as_ref().map(|target| target["ball_id"].clone())) {
            (Some(was), Some(ball_id)) if was == ball_id => _ = self.saw(&ball_id, asked, Some(state), way),
            _ => _ = self.sight(client).await,
        }
        Ok(())
    }

    /// Leaves the target for a friend near the line of fire until the next look, when the drill turns to the next
    /// target, or to this one anew.
    async fn pass_over(&mut self, client: &mut impl GhostClient) {
        if let Some(target) = self.target.take() {
            self.passed.push(target["ball_id"].clone());
        }
        self.eyes.watch(None);
        self.held_for_friends += 1;
        wait_out(client, LOOK).await;
    }

    /// Leaves the target `ball_id`, to which `what` blocks the line from where the ship stands, until the drill moves
    /// round.
    fn block(&mut self, ball_id: Value, what: String, ctx: &ExecContext<'_>) {
        if self.target.as_ref().is_some_and(|target| target["ball_id"] == ball_id) {
            self.target = None;
            self.eyes.watch(None);
        }
        let kind = self.raiders.iter().find(|ship| ship["ball_id"] == ball_id).map(|ship| ship["type_name"].clone());
        ctx.options.log_decision("drill_line_blocked", json!({"target_ball_id": ball_id, "type_name": kind, "by": what}));
        self.blocked.push((ball_id, what));
    }

    /// Asks the game before the first slug at the target `ball_id`, which stands still, whether a cast along the line to
    /// [`QUOTE_SHORT_M`] short of its hull would break on the way. The game's quote counts what stands along a cast from
    /// where the ship is, also where the thin look before each slug saw the line clear. Where the cast would break, or
    /// the game gives no quote, the line is in doubt.
    async fn quote_line(&mut self, client: &mut impl GhostClient, ball_id: Value, sight: &Sight, ctx: &ExecContext<'_>) {
        let way = sub(sight.target, sight.ship);
        let hop_m = norm(way) - sight.target_radius_m - QUOTE_SHORT_M;
        let quote = match normalize(way).filter(|_| hop_m >= SHORTEST_HOP_M) {
            Some(along) => {
                let [x, y, z] = add(sight.ship, scale(along, hop_m));
                let hop = json!({"target_id": 0, "x": x, "y": y, "z": z, "distance": hop_m});
                client.call("get_cast_quote", hop).await.map_err(|err| format!("{err:#}"))
            }
            None => Err(format!("its hull is within {:.0} m", SHORTEST_HOP_M + QUOTE_SHORT_M)),
        };
        // A quote without its arrival tells nothing of the line.
        let quoted = quote.as_ref().ok().filter(|quote| quote["arrival"].is_number()).and_then(parse_cast_quote);
        let in_doubt = quoted.as_ref().is_none_or(|quote| quote.may_break());
        ctx.options.log_decision("drill_line_quoted", json!({
            "target_ball_id": ball_id,
            "type_name": self.target.as_ref().and_then(ship_type_label),
            "range_m": norm(way),
            "arrival": quoted.map(|quote| quote.arrival),
            "in_doubt": in_doubt,
            "why": quote.err(),
        }));
        self.quoted.push(ball_id.clone());
        if in_doubt {
            self.doubted = Some(ball_id);
        }
    }

    /// Leaves the target `ball_id`, which `unmet` slugs that should have met it missed for `what`, until the drill moves
    /// round, and with it the other targets in reach that stand within [`BESIDE_M`] of it.
    async fn block_beside(
        &mut self,
        client: &mut impl GhostClient,
        ball_id: Value,
        unmet: usize,
        what: String,
        ctx: &ExecContext<'_>,
    ) {
        let reach_m = self.params.max_range_m;
        let is_left = |ship: &Value| self.blocked.iter().any(|(id, _)| ship["ball_id"] == *id);
        let others: Vec<Value> =
            self.raiders.iter().filter(|ship| ship["ball_id"] != ball_id && within(ship, reach_m) && !is_left(ship)).cloned().collect();
        let missed = self.raiders.iter().find(|ship| ship["ball_id"] == ball_id).cloned();
        self.block(ball_id, what, ctx);
        let Some(missed) = missed.filter(|_| !others.is_empty()) else {
            return;
        };
        // Only how far they stand from each other counts, so their places are taken from the ship.
        let Some(at) = place_in_view(client, &missed, [0.0; 3]).await else {
            return;
        };
        let kind = ship_type_label(&missed).unwrap_or("target");
        for ship in others {
            let Some(apart_m) = place_in_view(client, &ship, [0.0; 3]).await.map(|place| norm(sub(place, at))) else {
                continue;
            };
            if apart_m <= BESIDE_M {
                let what = format!("what kept {} from the {kind} {apart_m:.0} m away", slugs(unmet));
                self.block(ship["ball_id"].clone(), what, ctx);
            }
        }
    }

    /// A mission that needs the ship and was put on the stack since the drill began. A drill fires for as long as
    /// nothing else is asked of the ship, and a mission that only works the machines goes on beside it.
    fn newly_stacked(&self, options: &RunOptions) -> Option<String> {
        let path = options.stack_file.as_deref()?;
        let stack = load_stack_file(path).ok()?;
        let saved = SavedWork::default();
        let flies = |entry: &StackFileEntry| saved.progress(path, entry).is_ok_and(|now| now.state == StackedState::Flies);
        let is_new = |entry: &&StackFileEntry| !self.stacked.contains(&entry.id) && flies(entry);
        stack.missions.iter().find(is_new).map(|entry| entry.id.clone())
    }

    /// Leaps round the nearest target to which the line is blocked, to where the ship stands as far from it and
    /// `ROUND_DEG` further round, the same way each time: at most `ROUNDS` times before a slug hits, only to a place
    /// that the overlay allows, and where no other ship stands near. Whether the ship leapt.
    async fn go_round(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let Some((ball_id, _)) = self.blocked.first().cloned() else {
            return Ok(false);
        };
        match self.round_place(client, &ball_id, ctx).await {
            Ok((way, point)) => {
                let round = self.rounds + 1;
                ctx.options.log_decision("drill_goes_round", json!({"target_ball_id": ball_id, "point": point, "round": round}));
                (self.rounds, self.round_way) = (round, Some(way));
                self.blocked.clear();
                self.quoted.clear();
                Ok(self.leap_to(client, point, ctx).await)
            }
            Err(why) => {
                ctx.options.log_decision("drill_cannot_go_round", json!({"target_ball_id": ball_id, "why": why}));
                Ok(false)
            }
        }
    }

    /// Where the drill would go round the target `ball_id` to, and which way round that is, or why it may not.
    async fn round_place(
        &self,
        client: &mut impl GhostClient,
        ball_id: &Value,
        ctx: &ExecContext<'_>,
    ) -> Result<(Vec3, Vec3), String> {
        if self.rounds >= ROUNDS {
            return Err(format!("it went round {ROUNDS} times since a slug last hit"));
        }
        let unknown = || "where the ship and the target stand is not known".to_owned();
        let ship = client.call("get_ship_state", json!({})).await.map_err(|err| format!("{err:#}"))?;
        let (here, system) = (parse_vec3(&ship["position"]).ok_or_else(unknown)?, ship["solar_system_id"].as_u64());
        let target = self.raiders.iter().find(|ship| ship["ball_id"] == *ball_id).ok_or_else(unknown)?;
        let centre = place_in_view(client, target, here).await.ok_or_else(unknown)?;
        let from = sub(here, centre);
        let line = normalize(from).ok_or_else(unknown)?;
        let kept = self.round_way.and_then(|way| normalize(sub(way, scale(line, dot(way, line)))));
        let way = kept.or_else(|| perpendicular(line)).ok_or_else(unknown)?;
        let (sin, cos) = ROUND_DEG.to_radians().sin_cos();
        let point = add(centre, add(scale(from, cos), scale(way, norm(from) * sin)));
        ctx.options.check_destination(system.unwrap_or(0), point).map_err(|why| format!("{why:#}"))?;
        if let Some(zone) = ctx.options.overlay.slug_blocker(system.unwrap_or(0), point, centre, now_ms()) {
            return Err(format!("\"{}\", which stops slugs, stands in the line from there", zone.name));
        }
        match self.crowd_near(client, here, point).await {
            Some((why, _)) => Err(why),
            None => Ok((way, point)),
        }
    }

    /// Chooses a target out of reach to move up to, when it may leap back from a close target. It tries each target
    /// once, and again after it destroyed one or stopped short on its way. It takes the one that stands farthest from
    /// the other ships that the game lists, friends' aside, up to the drill's reach, and the nearest of those that
    /// stand as far apart. It shoots at it from some 4 km inside its reach, or halfway to where the ship would leap
    /// back when that is farther, on the way from the target to the ship. The drill chooses to go there, so it keeps
    /// away from any company that it might shoot near or be shot by: no other ship but a friend's may be within the
    /// drill's reach of there, nor within `abort_other_m`. Where it finds no such place, the log says why. Returns how
    /// far away the target is, and the point.
    async fn plan_move_up(&mut self, client: &mut impl GhostClient, ctx: &ExecContext<'_>) -> Option<(f64, Vec3)> {
        // A drill moves up no farther than `move_up_m`, by default twice its reach, so that it stays near where the
        // mission brought the ship.
        let (max_m, move_up_m) = (self.params.max_range_m, self.params.move_up_m);
        let untried = |ship: &&Value| !self.tried_moving_up.contains(&ship["ball_id"]) && self.is_wanted(ship);
        let out_of_reach = |ship: &&Value| !within(ship, max_m) && within(ship, move_up_m);
        let chosen_from: Vec<Value> = self.raiders.iter().filter(untried).filter(out_of_reach).cloned().collect();
        if chosen_from.is_empty() {
            return None;
        }
        let Some(min_m) = self.params.min_range_m else {
            self.tried_moving_up.extend(chosen_from.iter().map(|ship| ship["ball_id"].clone()));
            let why = "it moves up only where it leaps back from a close target, as hop_trigger_m or min_range_m asks unless \
                       leap_backoff is false";
            ctx.options.log_decision("drill_cannot_move_up", json!({"why": why, "targets": chosen_from.len()}));
            return None;
        };
        if !self.leaps {
            return None;
        }
        // Each choice is made once, as reading where all these ships are takes many requests.
        self.tried_moving_up.extend(chosen_from.iter().map(|ship| ship["ball_id"].clone()));
        let ship = client.call("get_ship_state", json!({})).await.ok()?;
        let (here, system) = (parse_vec3(&ship["position"])?, ship["solar_system_id"].as_u64().unwrap_or(0));
        let near_m = max_m.max(self.params.abort_other_m.unwrap_or(0.0));
        let label = |ship: &Value| ship_type_label(ship).unwrap_or("another ship").to_owned();
        // Only ships this close can be near a target or a point, and the places of all of them have to be known.
        let mut others = Vec::new();
        for other in self.others.iter().filter(|other| within(other, move_up_m + near_m)) {
            let Some(at) = place_in_view(client, other, here).await else {
                let why = format!("where {} stands is not known", label(other));
                ctx.options.log_decision("drill_cannot_move_up", json!({"why": why}));
                return None;
            };
            others.push((other, at));
        }
        let mut targets = Vec::new();
        for target in self.raiders.iter().filter(|target| within(target, move_up_m + max_m)) {
            targets.extend(place_in_view(client, target, here).await.map(|at| (target, at)));
        }
        let apart_m = |(target, at): &(&Value, Vec3)| {
            let all = targets.iter().filter(|(other, _)| other["ball_id"] != target["ball_id"]).map(|(_, place)| place);
            all.chain(others.iter().map(|(_, place)| place)).map(|place| norm(sub(*place, *at))).fold(max_m, f64::min)
        };
        let may_go = |(target, _): &&(&Value, Vec3)| chosen_from.iter().any(|ship| ship["ball_id"] == target["ball_id"]);
        let mut ranked: Vec<_> = targets.iter().filter(may_go).map(|target| (target, apart_m(target))).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let back_m = (max_m - 2.0 * MOVE_UP_GAP_M).max((min_m + max_m) / 2.0);
        let mut refused = Vec::new();
        for ((target, there), apart_m) in ranked {
            let (Some(way), from_m) = (normalize(sub(here, *there)), norm(sub(*there, here))) else {
                continue;
            };
            let point = add(*there, scale(way, back_m));
            let off_m = |(_, place): &&(&Value, Vec3)| norm(sub(*place, point));
            let nearest = others.iter().filter(|other| off_m(other) <= near_m).min_by(|a, b| off_m(a).total_cmp(&off_m(b)));
            let stopper = ctx.options.overlay.slug_blocker(system, point, *there, now_ms());
            let why = match (nearest, ctx.options.check_destination(system, point), stopper) {
                (Some(other), _, _) => format!("{} stands {:.1} km from where it would shoot from", label(other.0), off_m(&other) / 1000.0),
                (None, Err(why), _) => format!("{why:#}"),
                (None, Ok(()), Some(zone)) => format!("\"{}\", which stops slugs, stands in the line from there", zone.name),
                (None, Ok(()), None) => {
                    let (id, kind) = (&target["ball_id"], &target["type_name"]);
                    let why = json!({"target_ball_id": id, "type_name": kind, "from_m": from_m.round(), "apart_m": apart_m.round()});
                    ctx.options.log_decision("drill_moves_up", why);
                    return Some((from_m, point));
                }
            };
            refused.push(json!({"target_ball_id": target["ball_id"], "type_name": target["type_name"], "from_m": from_m.round(), "why": why}));
        }
        ctx.options.log_decision("drill_cannot_move_up", json!({"targets": refused}));
        None
    }

    /// Flies to `point`, from where the drill shoots at a target `from_m` away. The ship stops short where the game
    /// lists a ship that it did not when the ship set out, but one of the kinds that the drill shoots at, and then the
    /// drill judges anew where to move up to.
    async fn move_up(
        &mut self,
        client: &mut impl GhostClient,
        from_m: f64,
        point: Vec3,
        ctx: &mut ExecContext<'_>,
    ) -> Result<()> {
        let listed = list_ships(client).await?;
        let listed = listed["ships"].as_array().into_iter().flatten();
        let listed = listed.map(|ship| NearbyShipSummary::read(ship).ball_id).collect();
        ctx.lookout = Some(Lookout { listed, expected: self.allowed_types.to_vec() });
        let flown = fly_point(client, point, MOVE_UP_GAP_M, ctx).await;
        ctx.lookout = None;
        if flown?["multihop"]["stopped_short"] == true {
            self.tried_moving_up.clear();
        }
        self.moved_up_from_m = Some(from_m);
        self.watch_from = Instant::now();
        Ok(())
    }

    /// Loots what the nearest kill left that the drill has not tried to loot, as long as no ship but a friend's
    /// stands near it: no target within the distance that the drill leaps back from, nor another ship within its
    /// reach or `abort_other_m`, of those that the game listed at the last look. A kill that a target keeps it from
    /// it tries again once that target is gone. Whether there was such a kill.
    async fn loot_next(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let guards = &self.guards;
        let free = self.guarded.extract_if(.., |(_, guard, _)| !guards.contains(guard)).map(|(kill, ..)| kill);
        self.unlooted.extend(free);
        if self.unlooted.is_empty() {
            return Ok(false);
        }
        let ship = client.call("get_ship_state", json!({})).await?;
        let Some(here) = parse_vec3(&ship["position"]) else {
            return Ok(false);
        };
        let off_m = |kill: &Kill| norm(sub(kill.at, here));
        let nearest = (0..self.unlooted.len()).min_by(|&a, &b| off_m(&self.unlooted[a]).total_cmp(&off_m(&self.unlooted[b])));
        let kill = self.unlooted.swap_remove(nearest.unwrap_or(0));
        let tried = match self.crowd_near(client, here, kill.at).await {
            Some(crowd) => Err(crowd),
            None => self.loot_kill(client, &kill, here, ctx).await?.map_err(|why| (why, None)),
        };
        match tried {
            Ok(()) => self.looted += 1,
            Err((why, guard)) => {
                let what = json!({"ball_id": kill.ball_id, "type_name": kill.type_name});
                ctx.options.log_decision("kill_not_looted", json!({"kill": what, "why": why}));
                match guard {
                    Some(guard) => {
                        if !self.guards.contains(&guard) {
                            self.guards.push(guard.clone());
                        }
                        self.guarded.push((kill, guard, why));
                    }
                    None => self.left.push((kill, why)),
                }
            }
        }
        self.watch_from = Instant::now();
        Ok(true)
    }

    /// Flies to what `kill` left, loots it and stays until the game has emptied it. Why it does not.
    async fn loot_kill(
        &self,
        client: &mut impl GhostClient,
        kill: &Kill,
        here: Vec3,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Result<(), String>> {
        let to_m = norm(sub(kill.at, here));
        let lootable = lootable_within(client, to_m + LEFT_WITHIN_M).await?;
        let mut left: Option<(String, &Value, Vec3)> = None;
        for (id, object) in matching_loot_targets(&lootable, None) {
            // The game tells how far away the surface of each is.
            if object["distance"].as_f64().is_none_or(|m| m < to_m - 2.0 * LEFT_WITHIN_M) {
                continue;
            }
            let Some(at) = place_in_view(client, object, here).await else {
                continue;
            };
            let is_nearest = left.as_ref().is_none_or(|(_, _, best)| norm(sub(at, kill.at)) < norm(sub(*best, kill.at)));
            if norm(sub(at, kill.at)) <= LEFT_WITHIN_M && is_nearest {
                left = Some((id, object, at));
            }
        }
        let Some((id, object, at)) = left else {
            return Ok(Err("nothing lies where it was destroyed".into()));
        };
        let way = client.call("get_direction", json!({"ball_id": object["ball_id"]})).await.ok();
        if let Some(why) = come_into_reach(client, &id, way.and_then(|way| way["distance"].as_f64()).unwrap_or(0.0), ctx).await? {
            return Ok(Err(why));
        }
        let answer = match loot_with_room(client, &id, self.params.room_m3, ctx).await? {
            Ok(answer) => answer,
            Err(err) => return Ok(Err(format!("{err:#}"))),
        };
        let killed = json!({"ball_id": kill.ball_id, "type_name": kill.type_name});
        let (kind, group, contents) = (&object["type_name"], &object["group_name"], &answer["contents"]);
        let looted = json!({"ball_id": id, "type": kind, "group": group, "at": at, "kill": killed, "contents": contents});
        ctx.options.log_decision("looted", looted);
        see_emptied(client, None, ctx).await?;
        Ok(Ok(()))
    }

    /// Why the drill keeps away from `point`: a target within the distance that it leaps back from, which it also
    /// returns, or another ship but a friend's within its reach or `abort_other_m`, of those that the game listed at
    /// the last look.
    async fn crowd_near(&self, client: &mut impl GhostClient, here: Vec3, point: Vec3) -> Option<(String, Option<Value>)> {
        let to_m = norm(sub(point, here));
        let close_m = self.params.min_range_m.unwrap_or(0.0);
        let near_m = self.params.max_range_m.max(self.params.abort_other_m.unwrap_or(0.0));
        let raiders = self.raiders.iter().map(|ship| (ship, close_m, true));
        for (ship, keep_m, is_target) in raiders.chain(self.others.iter().map(|ship| (ship, near_m, false))) {
            // Only a ship this close to the ship can be that close to the point.
            if keep_m <= 0.0 || !within(ship, to_m + keep_m) {
                continue;
            }
            let label = ship_type_label(ship).unwrap_or("another ship");
            let Some(at) = place_in_view(client, ship, here).await else {
                return Some((format!("where {label} stands is not known"), None));
            };
            let apart_m = norm(sub(at, point));
            if apart_m <= keep_m {
                let guard = is_target.then(|| ship["ball_id"].clone());
                return Some((format!("{label} stands {:.1} km from it", apart_m / 1000.0), guard));
            }
        }
        None
    }

    /// Whether the ship flies no faster than the drill may fire at, as after a Leap once it has slowed down, and has
    /// watched the target for long enough to know its course. Without a target, whether the game has had the time to
    /// list the ships around since the ship slowed down.
    fn has_looked_enough(&self) -> bool {
        match &self.target {
            Some(_) if self.ship_mps > self.params.max_ship_mps => false,
            Some(_) => self.track.knows_course() && self.track.tells_turn(),
            None => self.slow_since.is_some_and(|since| since.elapsed() >= SHIPS_LISTED),
        }
    }

    /// Looks at the ship after a Leap until the game shows it as it moves. For a moment after a Leap ends, the game goes
    /// on moving the ship as the Leap would have, until the server's word that it ended arrives, and then puts it back,
    /// so that a look then shows the ship hundreds of m/s too fast. The game shows it as it moves once two looks in a row
    /// show it slowing down as it coasts, timed by how far it has come between them, as the game's places are of its
    /// last tick. A ship too slow to time by its way is shown as it moves.
    async fn wait_for_true_state(&self, client: &mut impl GhostClient) {
        let tau_s = self.track.coast_tau_s.unwrap_or(COAST_TAU_S);
        let ends = Instant::now() + SETTLES_WITHIN;
        let mut last: Option<(Vec3, Vec3)> = None;
        while Instant::now() < ends {
            let state = client.call("get_ship_state", json!({})).await.unwrap_or_default();
            let Some(now) = parse_vec3(&state["position"]).zip(parse_vec3(&state["velocity"])) else {
                return;
            };
            let coasts = |was: (Vec3, Vec3)| flown_s(was, now).is_none() || coasted_s(was, now, tau_s).is_some();
            if last.is_some_and(coasts) {
                return;
            }
            last = Some(now);
        }
    }

    /// Looks where the target is, after taking in what the eyes saw, so that a shot aims by a look of this moment, and in
    /// the same tick where each player's ship within a slug's reach is. `None` when there is no target, or the look at it
    /// cannot be read.
    async fn sight(&mut self, client: &mut impl GhostClient) -> Option<Sight> {
        let ball_id = self.target.as_ref().map(|target| target["ball_id"].clone())?;
        self.take_in();
        let players = self.players();
        let asked = Instant::now();
        let ([state, way], found) = Track::ask_with(client, &ball_id, &players).await;
        self.passers.saw_all(&players, asked, state.as_ref(), found);
        self.saw(&ball_id, asked, state, way)
    }

    /// Whether a slug along `ways` keeps clear of where each player's ship will be as it flies past, by their courses, or
    /// else why the drill ends where it would pass near a stranger's. Where it would pass near a friend's, the drill passes
    /// over its target first, and where the course of one is not known yet, it waits for the next looks, which tell it
    /// within a second of the first.
    async fn passes_players(&mut self, client: &mut impl GhostClient, ways: &[SlugWay]) -> Result<bool, String> {
        match (self.passers.clear_of(ways, &self.others), self.passers.clear_of(ways, &self.friends)) {
            (Some(false), _) => Err("a player ship is near the line of fire".into()),
            (_, Some(false)) => {
                self.pass_over(client).await;
                Ok(false)
            }
            (None, _) | (_, None) => {
                wait_out(client, EYES_EVERY).await;
                Ok(false)
            }
            (Some(true), Some(true)) => Ok(true),
        }
    }

    /// The players' ships, of friends and strangers, within the reach of a slug, at which the drill looks with its target
    /// so that each slug keeps clear of them.
    fn players(&self) -> Vec<Value> {
        near_players(&self.others).chain(near_players(&self.friends)).cloned().collect()
    }

    /// Looks at the target until its course is known and could show a turn, for at most as long as the looks that tell it
    /// span, as after a Leap that saw no look at it.
    async fn sight_course(&mut self, client: &mut impl GhostClient) -> Option<Sight> {
        let until = Instant::now() + Duration::from_secs_f64(ghost_world::track::WINDOW_S);
        loop {
            let sight = self.sight(client).await;
            let known = sight.as_ref().is_none_or(|sight| sight.course.is_some() && self.track.tells_turn());
            if known || Instant::now() >= until {
                return sight;
            }
            wait_out(client, LOOKS_EVERY).await;
        }
    }

    /// Takes in the looks of the eyes at the drill's target and at the players' ships, oldest first.
    fn take_in(&mut self) {
        let mut looks = std::mem::take(&mut *self.eyes.seen.borrow_mut());
        looks.sort_by_key(|look| look.1);
        let target = self.target.as_ref().map(|target| target["ball_id"].clone());
        for (ball_id, asked, state, way) in looks.into_iter().filter(|look| target.as_ref() == Some(&look.0)) {
            self.saw(&ball_id, asked, Some(state), Some(way));
        }
        let mut looks = std::mem::take(&mut *self.eyes.players_seen.borrow_mut());
        looks.sort_by_key(|look| look.1);
        for (ball_id, asked, state, way) in looks {
            self.passers.saw(&ball_id, asked, &state, way);
        }
    }

    /// Takes in what the game told of the ship's state and the direction to the target `ball_id` for a question asked at
    /// `asked`, and how far off its course put the target where the looks now tell.
    fn saw(&mut self, ball_id: &Value, asked: Instant, state: Option<Value>, way: Option<Value>) -> Option<Sight> {
        self.sighted = self.sighted.max(Some(asked));
        let sight = self.track.saw(ball_id, asked, state, way);
        let checked = std::mem::take(&mut self.track.checks);
        if let Some(target) = self.target.as_ref().filter(|_| !checked.is_empty()) {
            let kind = ship_type_label(target).unwrap_or("target").to_owned();
            self.ahead.entry(kind).or_default().extend(checked);
        }
        let sight = sight?;
        if let Some(seen) = self.track.seen.last().filter(|seen| seen.asked == asked) {
            self.looks.push(look_record(ball_id, seen, sight.target_velocity()));
        }
        self.ship_mps = norm(sight.ship_velocity);
        if let Some(velocity) = sight.target_velocity() {
            self.eyes.target_velocity.set(velocity);
        }
        Some(sight)
    }

    /// Logs the looks at the target, and how the ship moved round each target that the helm has left, since the drill
    /// last did.
    fn log_moved(&mut self, ctx: &ExecContext<'_>) {
        for record in self.looks.drain(..) {
            ctx.options.log_decision("drill_look", record);
        }
        for record in self.eyes.moved.take() {
            ctx.options.log_decision("drill_moved", record);
        }
    }

    /// Why each gun cannot fire now, by one look at what the ship can do, once the guns that this look shows online
    /// have joined the drill. An unarmed drill's guns count as ready as they are, so that the drill neither loads them
    /// nor switches them on.
    async fn held_up(&mut self, client: &mut impl GhostClient) -> Vec<Option<String>> {
        if self.params.unarmed {
            return vec![None; self.weapons.len()];
        }
        let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
        let is_online = |module: &ResolvedModule| {
            let mut modules = abilities["modules"].as_array().into_iter().flatten();
            modules.any(|listed| listed["module_id"] == module.module_id && listed["online"] == true)
        };
        let (joined, idle): (Vec<_>, Vec<_>) = std::mem::take(&mut self.idle).into_iter().partition(is_online);
        self.idle = idle;
        self.weapons.extend(joined.into_iter().map(Weapon::new));
        self.weapons.iter().map(|weapon| why_held_up(&abilities, &weapon.module.module_id)).collect()
    }

    /// Leaps away from a target that is closer than the mission wants. Whether the ship did.
    async fn back_off(
        &mut self,
        client: &mut impl GhostClient,
        sight: &Sight,
        ctx: &mut ExecContext<'_>,
    ) -> bool {
        let pulse = self.params.min_range_m.filter(|_| self.leaps).and_then(|min_m| {
            let max_m = self.params.max_range_m.max(min_m + 2_000.0);
            let (ship, ship_velocity, target, velocity) = (sight.ship, sight.ship_velocity, sight.target, sight.target_velocity());
            plan_leap_pulse(ship, ship_velocity, target, velocity.unwrap_or_default(), min_m, max_m, COAST_TAU_S)
        });
        let Some(pulse) = pulse else {
            return false;
        };
        self.leap_to(client, add(sight.ship, scale(pulse.heading, pulse.predicted_gain_m + 2_000.0)), ctx).await
    }

    /// Leaps away when NPC ships that could hit the ship, by the danger estimate, stand closer than the drill leaps
    /// back from, other than the target, from which it backs off. It goes to the best place a Leap of up to the drill's
    /// reach away in 26 directions, by [`Worth`], when that is better than staying. It judges this once for each set of
    /// raiders that close, and again when one comes or goes. When the Leap does not engage, for heat or capacitor, the
    /// drill breaks off, so that the ship casts away. Whether the ship leapt.
    async fn leap_out(&mut self, client: &mut impl GhostClient, ctx: &mut ExecContext<'_>) -> Result<bool> {
        let (Some(min_m), Some(snap)) = (self.params.min_range_m, self.snapshot.as_ref()) else {
            return Ok(false);
        };
        let limits = &ctx.options.limits;
        let npcs: Vec<&Value> = self.raiders.iter().chain(&self.others).filter(|ship| ship["npc"] == true).collect();
        let target = self.target.as_ref().map(|target| target["ball_id"].clone());
        let close = npcs.iter().filter(|ship| within(ship, min_m) && target.as_ref() != Some(&ship["ball_id"]));
        let close = snap.raid_by(close.map(|ship| NearbyShipSummary::read(ship)), limits).raiders;
        let mut ids: Vec<String> = close.iter().map(|raider| raider.ball_id.clone()).collect();
        ids.sort();
        if ids.is_empty() || ids == self.judged_close {
            self.judged_close = ids;
            return Ok(false);
        }
        let Ok(state) = client.call("get_ship_state", json!({})).await else {
            return Ok(false);
        };
        let Some(here) = parse_vec3(&state["position"]) else {
            return Ok(false);
        };
        let (system, max_m) = (state["solar_system_id"].as_u64().unwrap_or(0), self.params.max_range_m);
        // Only these could hurt the ship where a Leap takes it, and the target has to stay in reach.
        let could_hurt = |ship: &NearbyShipSummary| {
            let nearest = NearbyShipSummary { distance_m: (ship.distance_m - max_m).max(0.0), ..ship.clone() };
            target.as_ref().is_some_and(|id| ship.ball_id == *id) || !snap.raid_by([nearest].into_iter(), limits).raiders.is_empty()
        };
        let mut places = Vec::new();
        for ship in npcs.iter().map(|ship| (*ship, NearbyShipSummary::read(ship))).filter(|(_, read)| could_hurt(read)) {
            places.extend(place_in_view(client, ship.0, here).await.map(|at| (ship.1, at)));
        }
        let target = places.iter().find(|(ship, _)| target.as_ref().is_some_and(|id| ship.ball_id == *id));
        let target = target.map(|(_, at)| *at);
        let raid_by = |raiders: Vec<NearbyShipSummary>| snap.raid_by(raiders.into_iter(), limits);
        let worth = |point| Worth::at(point, &places, target, (min_m, max_m), &raid_by);
        let steps = [-1.0, 0.0, 1.0];
        let ways = steps.into_iter().flat_map(|x| steps.into_iter().flat_map(move |y| steps.map(move |z| [x, y, z])));
        let points = ways.filter_map(normalize).flat_map(|way| LEAP_OUT_SHARES.map(|share| add(here, scale(way, share * max_m))));
        let points = points.filter(|point| ctx.options.check_destination(system, *point).is_ok());
        let stay = worth(here);
        let mut best = (here, stay);
        for point in points {
            let there = worth(point);
            if there < best.1 {
                best = (point, there);
            }
        }
        self.judged_close = ids;
        let near: Vec<_> = close.iter().map(|raider| json!({"type_name": raider.type_name, "distance_m": raider.distance_m.round()})).collect();
        let damage = |of: f64| (of * 10.0).round() / 10.0;
        if best.0 == here {
            ctx.options.log_decision("drill_stays", json!({"close": near, "damage_here": damage(stay.damage)}));
            return Ok(false);
        }
        let (leap_m, there_hp) = (norm(sub(best.0, here)).round(), damage(best.1.damage));
        let why = json!({"close": near, "leap_m": leap_m, "damage_here": damage(stay.damage), "damage_there": there_hp});
        ctx.options.log_decision("drill_leaps_out", why);
        if self.leap_to(client, best.0, ctx).await {
            return Ok(true);
        }
        let listed = close.iter().map(|raider| format!("{} {:.1} km", raider.label(), raider.distance_m / 1000.0));
        let why = format!("{} within {:.0} km, and the Leap away did not engage", listed.collect::<Vec<_>>().join(", "), min_m / 1000.0);
        Err(break_off(client, "aborted during kite_drill", &[why]).await)
    }

    /// Leaps to `point`. Whether the Leap engaged, which it has to for the drill to back off again.
    async fn leap_to(&mut self, client: &mut impl GhostClient, point: Vec3, ctx: &mut ExecContext<'_>) -> bool {
        self.leaps = false;
        if let Ok(leap) = resolve_ability(client, "Leap").await
            && let Some(module) = leap.module_id
        {
            let [x, y, z] = point;
            let flight = json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 500.0, "go_around": false});
            let _ = order_flight(client, flight).await;
            let mut leg = LeapLeg::toward(client, module, point, 500.0, ctx.options).await;
            self.leaps = leg.fly(client, true).await;
            self.leap_pulses += usize::from(self.leaps);
        }
        self.leaps
    }

    /// Leaps across the line to the target before a slug, to the other side than the last time, so that the ship stays
    /// where it is: square to the line from halfway between here and where the last Leap across began, so that the two
    /// go opposite ways. A ship let go after `t` s comes to rest `leap_mps * t` beyond where it would have without the
    /// Leap, and the Leap goes as far beyond that as the model has the ship let go at `cross_mps`, times what the speed
    /// across at the look after the last one called for. That look is the one by which the guns fire, and is `None`
    /// where there was none. `Err` says why the drill ends, when the ship cannot leap across.
    async fn cross(
        &mut self,
        client: &mut impl GhostClient,
        sight: &Sight,
        cross_mps: f64,
        ctx: &mut ExecContext<'_>,
    ) -> Result<Option<Sight>, String> {
        let from = self.crossed.map_or(sight.ship, |(_, began)| scale(add(sight.ship, began), 0.5));
        let line = normalize(sub(sight.target, from)).unwrap_or([1.0, 0.0, 0.0]);
        let square = |way: Vec3| normalize(sub(way, scale(line, dot(way, line))));
        let way = self.crossed.and_then(|(way, _)| square(scale(way, -1.0))).or_else(|| perpendicular(line));
        let module = resolve_ability(client, "Leap").await.ok().and_then(|leap| leap.module_id);
        let (Some(way), Some(module)) = (way, module) else {
            return Err("the ship has no Leap to cross the line with".into());
        };
        let ship = self.snapshot.as_ref().and_then(|snap| snap.ship_ball_id.clone());
        let leap_mps = leap_speed_mps(client, ship.as_deref()).await;
        if leap_mps <= cross_mps {
            return Err(format!("the ship leaps at {leap_mps:.0} m/s, too slow to cross the line at {cross_mps:.0} m/s"));
        }
        let tau_s = coast_tau_s(client).await;
        self.track.coast_tau_s = Some(tau_s);
        let beyond_m = self.cross_gain * leap_mps * tau_s * (leap_mps / (leap_mps - cross_mps)).ln();
        let rests = add(sight.ship, scale(sight.ship_velocity, tau_s));
        let system = self.snapshot.as_ref().map_or(0, |snap| snap.solar_system_id);
        let to = |way: Vec3| (way, add(rests, scale(way, beyond_m)));
        let allowed = [to(way), to(scale(way, -1.0))].into_iter().find(|(_, point)| ctx.options.check_destination(system, *point).is_ok());
        let Some((way, point)) = allowed else {
            return Err("no place across the line to the target is allowed".into());
        };
        let [x, y, z] = point;
        let _ = order_flight(client, json!({"ball_id": 0, "x": x, "y": y, "z": z, "distance": 500.0, "go_around": false})).await;
        let mut leg = LeapLeg::into(client, module, point, leap_mps, ctx.options).await;
        if !leg.fly(client, true).await {
            return Err("the Leap across the line to the target did not engage".into());
        }
        (self.leap_pulses, self.crossed) = (self.leap_pulses + 1, Some((way, sight.ship)));
        self.wait_for_true_state(client).await;
        let after = self.sight_course(client).await;
        let across_mps = after.as_ref().map_or(0.0, |after| dot(after.ship_velocity, way));
        if across_mps > 0.0 {
            self.cross_gain = (self.cross_gain * cross_mps / across_mps).clamp(0.5, 2.0);
        }
        Ok(after)
    }

    /// Fires the first gun that can, with the lead of this moment, while the capacitor holds its slug and the Leap away and
    /// the drill has shots left that are not on their way. `None` when none fired.
    async fn fire(&mut self, client: &mut impl GhostClient) -> Option<Shot> {
        let target = self.target.clone()?;
        let held_up = self.held_up(client).await;
        let gun = (0..held_up.len()).find(|gun| held_up[*gun].is_none() && self.weapons[*gun].cycle.is_none())?;
        let has_shots = self.shots + self.on_way.len() < self.params.max_shots.max(1);
        if !has_shots || self.capacitor_mj < SHOT_MIN_CAP_MJ {
            return None;
        }
        let weapon = &mut self.weapons[gun];
        if weapon.slugs.is_none() {
            weapon.slugs = charges(client, &weapon.module.module_id).await.map(|charges| count(&charges));
        }
        let clear_of: Vec<Value> = self.others.iter().chain(&self.friends).cloned().collect();
        // What the game tells from here on is of this slug or a later one.
        let after = messages(client).await.map(|told| told.last().and_then(|m| m["time"].as_f64()).unwrap_or(0.0));
        // The slug aims by a look of this moment, as the questions since the drill's last look can take half a second, and
        // its way keeps clear of where the players' ships will be as it flies past them, by their courses up to that look.
        let sight = self.sight(client).await?;
        if !self.ways(&sight).is_some_and(|ways| self.passers.clear_of(&ways, &clear_of) == Some(true)) {
            return None;
        }
        let shot = self.fire_gun(client, gun, &target, sight, after, &clear_of).await?;
        let unarmed = self.params.unarmed;
        let weapon = &mut self.weapons[gun];
        weapon.cycle = Some((shot.at, false));
        // Its next shot counts from one slug fewer, also where the drill has not counted them since.
        weapon.slugs = weapon.slugs.map(|slugs| if unarmed { slugs } else { slugs - 1.0 });
        self.slugs_fired += 1;
        self.first_shot_ms.get_or_insert(shot.at_ms);
        Some(shot)
    }

    /// Whether the gun of the next slug turns its aim along the target's lead until the slug has left: as the mission
    /// says, or the other way for every second slug where it alternates.
    fn follows_lead(&self) -> bool {
        self.params.follow_lead != (self.params.alternate_follow_lead && self.slugs_fired % 2 == 1)
    }

    /// How long after its order to fire the drill takes it that the next slug leaves, which it aims by: as the mission
    /// says, or the other time for the third and fourth of every four slugs where it alternates, so that each time sees
    /// the ship leap across the line to both sides.
    fn launch_s(&self) -> f64 {
        let other = self.params.alternate_launch_s.filter(|_| (self.slugs_fired / 2) % 2 == 1);
        other.unwrap_or(self.params.launch_s)
    }

    /// The ways that a slug fired now by `sight`, with the aim of the next slug, could take: from where the ship is when
    /// it leaves by the time that the slug aims by, and by the other where the drill alternates, as only one of them is
    /// right. `None` when the target is too fast to hit.
    fn ways(&self, sight: &Sight) -> Option<Vec<SlugWay>> {
        let speed_mps = self.params.slug_speed_mps;
        let to = aim_after(sight, speed_mps, self.launch_s())?.to;
        let times = [Some(self.params.launch_s), self.params.alternate_launch_s].into_iter().flatten();
        Some(times.map(|leaves_s| way_after(sight, to, speed_mps, leaves_s)).collect())
    }

    /// Fires the gun `gun` at `target` by `sight`, and turns its aim where the mission says so. `None` when the game
    /// refuses that.
    async fn fire_gun(
        &mut self,
        client: &mut impl GhostClient,
        gun: usize,
        target: &Value,
        sight: Sight,
        after: Option<f64>,
        clear_of: &[Value],
    ) -> Option<Shot> {
        let (module_id, slugs, launch_s) = (self.weapons[gun].module.module_id.clone(), self.weapons[gun].slugs, self.launch_s());
        let Aim { to: aim, lead_s: flight_s, .. } = aim_after(&sight, self.params.slug_speed_mps, launch_s)?;
        let look_age_s = sight.at.elapsed().as_secs_f64();
        let [x, y, z] = aim;
        let order = json!({"module_id": module_id, "x": x, "y": y, "z": z});
        if !self.params.unarmed {
            if let Err(err) = client.call("fire_weapon", order).await {
                self.misfires.push(err.to_string());
                return None;
            }
            self.capacitor_mj -= SLUG_MJ;
        }
        let (at, at_ms, turns) = (Instant::now(), now_ms(), self.follows_lead());
        self.eyes.slug_leaves.set(Some(at + Duration::from_secs_f64(launch_s) + LEAVES_WITHIN));
        let (mut aim, mut flight_s, mut follows) = (aim, flight_s, None);
        if turns && !self.params.unarmed {
            let fired = Fired { module_id: &module_id, at, aim, slug_speed_mps: self.params.slug_speed_mps, launch_s };
            // On the heap, so that the drill's other ways to fire leave room on the stack for the loop around it.
            let followed =
                on_heap(|| follow_lead(client, &fired, &mut self.track, &mut self.passers, &target["ball_id"], clear_of))
                    .await;
            (aim, flight_s, follows) = (followed.aim, followed.lead_s.unwrap_or(flight_s), Some(followed.record));
        }
        let (target, told, ready_s, outcome, slug, leaps) = (target.clone(), None, None, None, None, self.leap_pulses);
        Some(Shot {
            at, at_ms, target, sight, aim, flight_s, seen: None, after, slugs, told, ready_s, outcome, slug, follow_lead: turns,
            follows, gun, leaps, launch_s, look_age_s, mixed_with: Vec::new(),
        })
    }

    /// Whether the drill has fired all its shots, or destroyed as many targets as it may.
    fn is_done(&self) -> bool {
        let has_all_hits = self.params.spar.as_ref().is_some_and(|spar| self.hits >= spar.max_hits);
        self.shots >= self.params.max_shots.max(1) || self.has_enough_kills() || has_all_hits
    }

    /// Whether the drill has destroyed as many targets as it may, or all that it wants of each kind.
    fn has_enough_kills(&self) -> bool {
        // The targets that keep it from its kills are wanted as well.
        let has_all_wanted = !self.still_wanted.is_empty() && self.still_wanted.values().all(|left| *left == 0);
        (has_all_wanted && self.guards.is_empty()) || self.params.max_kills.is_some_and(|most| self.kills >= most)
    }

    /// Whether the drill shoots at `ship`, of a kind that it may shoot at: the target that the mission names if it
    /// does, and of a kind of which kills are still wanted.
    fn is_wanted(&self, ship: &Value) -> bool {
        let named = self.params.target_ball_id.is_none_or(|id| ship["ball_id"].as_str() == Some(id));
        let is_guard = self.guards.contains(&ship["ball_id"]);
        named && (is_guard || ship_type_label(ship).is_some_and(|kind| self.wants_kind(kind)))
    }

    /// Counts `target` among the drill's kills, with where its wreck should be, `at`.
    fn count_kill(&mut self, target: &Value, at: Vec3) {
        let ball_id = &target["ball_id"];
        let kind = ship_type_label(target).unwrap_or_default();
        let dealt: f64 = self.bursts.iter().filter(|burst| burst.ball_id == *ball_id).flat_map(|burst| &burst.damage).sum();
        let most = self.destroyed_by.entry(kind.to_owned()).or_default();
        *most = most.max(dealt);
        if let Some(left) = self.still_wanted.iter_mut().find(|(wanted, _)| wanted.eq_ignore_ascii_case(kind)) {
            *left.1 = left.1.saturating_sub(1);
        }
        // The drill goes on to the next target, wherever that is. Its last look may still list this one, which the game no
        // longer knows, and that would keep the drill from its own wreck.
        self.tried_moving_up.clear();
        self.guards.retain(|guard| guard != ball_id);
        self.raiders.retain(|ship| ship["ball_id"] != *ball_id);
        self.kills += 1;
        self.killed.push(ball_id.clone());
        if self.params.loot_kills {
            let (ball_id, type_name) = (ball_id.clone(), target["type_name"].clone());
            self.unlooted.push(Kill { ball_id, type_name, at });
        }
    }

    /// Counts among the kills each target that the drill's slugs hit and that the game stopped listing while it was in
    /// reach. The game lists a ship that a slug destroyed for a while longer, so the drill may have judged that slug before
    /// it knew. The last slug that hit the target takes the kill: its `drill_shot` says so where the drill has not logged
    /// it yet, and a `drill_kill` record names its `fired_ms` otherwise.
    fn credit_late_kills(&mut self, pending: &mut [Shot], ctx: &ExecContext<'_>) {
        let mut undecided = Vec::new();
        for target in std::mem::take(&mut self.dropped) {
            let ball_id = &target["ball_id"];
            // A slug of which the drill does not know yet what it did may be the one that destroyed it.
            if pending.iter().any(|shot| shot.outcome.is_none() && shot.target["ball_id"] == *ball_id) {
                undecided.push(target);
                continue;
            }
            let Some(&(_, fired_ms, at)) = self.last_hits.iter().find(|(id, ..)| id == ball_id) else {
                continue;
            };
            if self.killed.contains(ball_id) {
                continue;
            }
            let shot = pending.iter_mut().find(|shot| shot.at_ms == fired_ms && shot.target["ball_id"] == *ball_id);
            match shot.and_then(|shot| shot.outcome.as_mut()) {
                Some(record) => record["kill"] = json!(true),
                None => {
                    let record = json!({"target_ball_id": ball_id, "target_type": ship_type_label(&target), "fired_ms": fired_ms});
                    ctx.options.log_decision("drill_kill", record);
                }
            }
            self.count_kill(&target, at);
        }
        self.dropped = undecided;
    }

    /// Whether the slugs on their way to `ship` should destroy it, by the most damage that destroyed one of its kind and
    /// what the hits on its kind did on average, as the drill saw both. A target that took more than that already is
    /// tougher than those, and only what is known of it counts.
    fn is_doomed(&self, ship: &Value) -> bool {
        let ball_id = &ship["ball_id"];
        let on_way = self.on_way.iter().filter(|id| *id == ball_id).count();
        let Some(kind) = ship_type_label(ship).filter(|_| on_way > 0) else {
            return false;
        };
        let Some(destroys) = self.destroyed_by.get(kind) else {
            return false;
        };
        let hits = |of: &dyn Fn(&Burst) -> bool| -> Vec<f64> {
            self.bursts.iter().filter(|burst| of(burst)).flat_map(|burst| burst.damage.iter().copied()).collect()
        };
        let on_kind = hits(&|burst| burst.kind.as_deref() == Some(kind));
        let dealt: f64 = hits(&|burst| burst.ball_id == *ball_id).iter().sum();
        let per_hit = on_kind.iter().sum::<f64>() / on_kind.len().max(1) as f64;
        dealt < *destroys && dealt + on_way as f64 * per_hit >= *destroys
    }

    /// Whether the drill still wants to destroy `ship` once the `doomed` targets are destroyed, which it then counts
    /// among its kills. A target that keeps it from a kill is wanted as well.
    fn still_wants(&self, ship: &Value, doomed: &[Value]) -> bool {
        if self.guards.contains(&ship["ball_id"]) {
            return true;
        }
        let kind = ship_type_label(ship).unwrap_or_default();
        let of_kind = doomed.iter().filter(|other| ship_type_label(other).is_some_and(|other| other.eq_ignore_ascii_case(kind)));
        let left = self.still_wanted.iter().find(|(wanted, _)| wanted.eq_ignore_ascii_case(kind)).map(|(_, left)| *left as usize);
        let kills = self.kills as usize + doomed.len();
        let has_room = self.params.max_kills.is_none_or(|most| kills < most as usize);
        has_room && left.is_none_or(|left| left > of_kind.count())
    }

    /// Whether kills of `kind` are still wanted, which they all are when the mission does not count them.
    fn wants_kind(&self, kind: &str) -> bool {
        let is_wanted = |(wanted, left): (&String, &u32)| *left > 0 && wanted.eq_ignore_ascii_case(kind);
        self.still_wanted.is_empty() || self.still_wanted.iter().any(is_wanted)
    }

    /// Counts what `shot` did and keeps its record in it. False when no slug left the weapon. A target that was
    /// hit and is gone while the ship `stayed` is destroyed, and a slug still on its way is neither a hit nor a
    /// miss.
    async fn judge(&mut self, client: &mut impl GhostClient, shot: &mut Shot, stayed: bool) -> bool {
        let told = match &shot.told {
            Some(told) => Some(told.clone()),
            None => told_after(client, shot.after, &mut self.claimed).await,
        };
        // A drill can end while its slug is on its way, and then what the slug did is not known.
        let known = told.is_some() || shot.is_due();
        let weapon = &mut self.weapons[shot.gun];
        let left = charges(client, &weapon.module.module_id).await.map(|charges| count(&charges));
        // The slugs that a gun loads may show nowhere until they are in. A count from then would make its next shot
        // look as if no slug left.
        weapon.slugs = left.filter(|_| !weapon.loading);
        if !self.params.unarmed && told.is_none() && shot.slugs.zip(left).is_some_and(|(before, left)| left >= before) {
            self.misfires.push("no slug left it".into());
            return false;
        }
        self.misfires.clear();
        let told = told.unwrap_or_default();
        let (hit, damage) = (told["hit"] == true, told["damage"].as_f64().unwrap_or(0.0));
        let ball_id = &shot.target["ball_id"];
        let ships = client.call("list_ships", json!({})).await.unwrap_or_default();
        let gone = ships["ships"].as_array().is_some_and(|s| s.iter().all(|s| s["ball_id"] != *ball_id));
        // Two slugs that both hit a target that the second destroys may both be judged once it is gone, and the first
        // takes the kill.
        let kill = !self.killed.contains(ball_id) && (told["kill"] == true || (stayed && hit && gone));
        self.shots += 1;
        self.hits += usize::from(hit);
        self.misses += usize::from(known && !hit);
        self.damage += damage;
        self.hardest = self.hardest.max(damage);
        if self.bursts.last().is_none_or(|burst| burst.ball_id != *ball_id || burst.leaps != shot.leaps) {
            let (ball_id, kind, from_ms) = (ball_id.clone(), ship_type_label(&shot.target).map(str::to_owned), shot.at_ms);
            self.bursts.push(Burst { ball_id, kind, leaps: shot.leaps, from_ms, to_ms: from_ms, shots: 0, damage: Vec::new() });
        }
        if let Some(burst) = self.bursts.last_mut() {
            (burst.shots, burst.to_ms) = (burst.shots + 1, burst.to_ms.max(shot.at_ms));
            burst.damage.extend(hit.then_some(damage));
        }
        let Sight { at: looked, ship, ship_velocity, target, course, ref bearing, .. } = shot.sight;
        // Where the slug was to meet the target, which is where a target that it destroys leaves its wreck.
        let meets_s = (shot.at - looked).as_secs_f64() + shot.flight_s;
        let meets_at = course.map_or(target, |course| course.place_after(meets_s));
        if hit {
            self.first_hit_ms = Some(self.first_hit_ms.map_or(shot.at_ms, |first| first.min(shot.at_ms)));
            self.last_hits.retain(|(id, ..)| id != ball_id);
            self.last_hits.push((ball_id.clone(), shot.at_ms, meets_at));
        }
        let target_velocity = course.map(|course| course.velocity);
        // Where the target was when the slug got there, as the drill saw it, and how far that was from the slug's way.
        let seen = shot.seen.or_else(|| self.track.place_at(ball_id, shot.arrives()));
        let (muzzle, slug_velocity) = shot.slug_way(self.params.slug_speed_mps);
        let line = normalize(slug_velocity);
        let across = |way: Vec3| line.map_or(norm(way), |line| norm(sub(way, scale(line, dot(way, line)))));
        let miss_m = seen.map(|at| across(sub(at, muzzle)));
        if hit {
            (self.unmet, self.rounds, self.round_way) = (None, 0, None);
            self.doubted.take_if(|doubted| doubted == ball_id);
        } else if known && !self.params.unarmed && miss_m.is_some_and(|miss_m| miss_m <= MET_M) {
            let unmet = self.unmet.take().filter(|(id, _)| id == ball_id).map_or(1, |(_, unmet)| unmet + 1);
            self.unmet = Some((ball_id.clone(), unmet));
        }
        if kill {
            self.count_kill(&shot.target, meets_at);
        }
        shot.outcome = Some(json!({
            "shot": self.shots,
            "fired_ms": shot.at_ms,
            "weapon": self.weapons[shot.gun].module.type_name,
            "module_id": self.weapons[shot.gun].module.module_id,
            "target_ball_id": ball_id,
            "target_type": ship_type_label(&shot.target),
            "range_m": norm(sub(target, ship)),
            "target_mps": target_velocity.map(norm),
            "turn_deg_s": course.map(|course| norm(course.turns).to_degrees()),
            "ship_mps": norm(ship_velocity),
            "ahead_right_up": bearing,
            "aim": shot.aim,
            "meets_at": meets_at,
            "lead_s": shot.flight_s,
            "launch_s": shot.launch_s,
            "look_age_s": shot.look_age_s,
            "crossing_mps": target_velocity.map(across),
            "swerve_m": seen.map(|at| norm(sub(at, meets_at))),
            "miss_m": miss_m,
            "hit": known.then_some(hit),
            "damage": known.then_some(damage),
            "text": told["text"],
            "kill": known.then_some(kill),
            "mixed_with": (!shot.mixed_with.is_empty()).then(|| shot.mixed_with.clone()),
            "slugs_left": left,
            "follow_lead": shot.follow_lead,
            "follows": shot.follows,
            "unarmed": self.params.unarmed.then_some(true),
        }));
        if let (Some(slug), Some(record)) = (shot.slug, shot.outcome.as_mut()) {
            record["slug"] = json!(slug);
        }
        true
    }
}

impl Shot {
    /// Looks at what the shot did and whether its gun is `ready` again. Whether the first is known. A message of a hit
    /// that it takes counts among those `claimed`.
    async fn follow(&mut self, client: &mut impl GhostClient, claimed: &mut Vec<f64>) -> bool {
        let since_s = self.at.elapsed().as_secs_f64();
        if self.outcome.is_some() {
            return true;
        }
        if self.told.is_none() && since_s >= self.flight_s {
            self.told = told_after(client, self.after, claimed).await;
        }
        self.told.is_some() || self.is_due()
    }

    /// Where its slug left the gun, by the drill's lead for a ship that coasts from its look on, and the slug's velocity,
    /// with the ship's on top of its own. A ship that crosses the line at speed carries a slug kilometres beside the
    /// line of its aim.
    fn slug_way(&self, slug_speed_mps: f64) -> (Vec3, Vec3) {
        let leaves_s = (self.at - self.sight.at).as_secs_f64() + self.launch_s;
        let (muzzle, velocity) = coasted(&self.sight, leaves_s);
        (muzzle, add(scale(self.aim, slug_speed_mps), velocity))
    }

    /// When the slug is at the target.
    fn arrives(&self) -> Instant {
        self.at + Duration::from_secs_f64(self.flight_s)
    }

    /// Whether a message of a hit could be of this slug as well as of `other`: both go to one target and get there
    /// within the time that the game takes to tell.
    fn is_mixed_with(&self, other: &Shot) -> bool {
        let apart = self.arrives().max(other.arrives()) - self.arrives().min(other.arrives());
        self.target["ball_id"] == other.target["ball_id"] && apart.as_secs_f64() < TOLD_WITHIN_S
    }

    /// Whether the game would have told by now what the slug did.
    fn is_due(&self) -> bool {
        self.at.elapsed().as_secs_f64() >= self.flight_s + TOLD_WITHIN_S
    }

    /// Logs the `drill_shot` record, with the time until the weapon could fire again, which is null when the
    /// drill ended before it could.
    fn log(self, log: Option<&LogSink>) {
        if let (Some(mut record), Some(sink)) = (self.outcome, log) {
            record["ready_s"] = json!(self.ready_s);
            sink.write("decision", "drill_shot", record);
        }
    }
}

/// Where the ship has seen another, to know how that one moves, how far off its course was a while later, and how the ship
/// itself slows down as it coasts, where that is known.
#[derive(Debug, Default)]
pub struct Track {
    ball_id: Value,
    seen: Vec<Seen>,
    coast_tau_s: Option<f64>,
    /// When the course of a look is due to be checked, and where it put the other ship by then.
    forecasts: Vec<(Instant, Vec3)>,
    /// How far off such places were, in metres, since the owner last took them.
    pub checks: Vec<f64>,
}

/// One look at the other ship.
#[derive(Debug, Clone, Copy)]
struct Seen {
    /// When the ship asked, and the time of the game's tick that the look showed, in seconds from an earlier look.
    asked: Instant,
    tick_s: f64,
    ship: Vec3,
    ship_velocity: Vec3,
    target: Vec3,
}

/// The `drill_look` record of the look `seen` at the target `ball_id`: when it was, where the target and the ship were,
/// how fast and which way the ship went, and the target as its course of the last few seconds tells, where that is known.
fn look_record(ball_id: &Value, seen: &Seen, target_velocity: Option<Vec3>) -> Value {
    let at_ms = now_ms().saturating_sub(u64::try_from(seen.asked.elapsed().as_millis()).unwrap_or(u64::MAX));
    let metres = |way: Vec3| way.map(f64::round);
    let tenths = |way: Vec3| way.map(|part| (part * 10.0).round() / 10.0);
    json!({
        "at_ms": at_ms,
        "target_ball_id": ball_id,
        "distance_m": norm(sub(seen.target, seen.ship)).round(),
        "target": metres(seen.target),
        "target_velocity": target_velocity.map(tenths),
        "target_mps": target_velocity.map(|velocity| (norm(velocity) * 10.0).round() / 10.0),
        "ship": metres(seen.ship),
        "ship_velocity": tenths(seen.ship_velocity),
    })
}

impl Track {
    /// Where `ball_id` was at `at`, between two looks around then.
    fn place_at(&self, ball_id: &Value, at: Instant) -> Option<Vec3> {
        let before = self.seen.iter().rev().find(|seen| seen.asked <= at).filter(|_| self.ball_id == *ball_id)?;
        let after = self.seen.iter().find(|seen| seen.asked >= at)?;
        let span_s = (after.asked - before.asked).as_secs_f64();
        let share = if span_s > 0.0 { (at - before.asked).as_secs_f64() / span_s } else { 0.0 };
        Some(add(before.target, scale(sub(after.target, before.target), share)))
    }

    /// Looks where the ship is and how it moves, and where `ball_id` is and how that one moves by its course. `None`
    /// when either cannot be read.
    async fn look(&mut self, client: &mut impl GhostClient, ball_id: &Value) -> Option<Sight> {
        // The game tells how the ships were when it got the question, which counts for a ship that flies fast.
        let asked = Instant::now();
        let [state, way] = Self::ask(client, ball_id).await;
        self.saw(ball_id, asked, state, way)
    }

    /// Asks the game for the ship's state and the direction to `ball_id` in one batch, so that both are of one tick.
    async fn ask(client: &mut impl GhostClient, ball_id: &Value) -> [Option<Value>; 2] {
        let ([state, way], _) = Self::ask_with(client, ball_id, &[]).await;
        [state, way]
    }

    /// The ship's state and the direction to `ball_id` in one batch with the directions to each of `others`, so that all
    /// are of one tick. Each of those is `None` where the look fails.
    async fn ask_with(
        client: &mut impl GhostClient,
        ball_id: &Value,
        others: &[Value],
    ) -> ([Option<Value>; 2], Vec<Option<Value>>) {
        let ([state, way, _], found) = Self::ask_more(client, ball_id, false, others).await;
        ([state, way], found)
    }

    /// The same, and where `with_nose`, the flight input with where the nose points.
    async fn ask_more(
        client: &mut impl GhostClient,
        ball_id: &Value,
        with_nose: bool,
        others: &[Value],
    ) -> ([Option<Value>; 3], Vec<Option<Value>>) {
        let mut calls = vec![("get_ship_state", json!({})), ("get_direction", json!({"ball_id": ball_id}))];
        if with_nose {
            calls.push(("get_flight_input", json!({})));
        }
        calls.extend(others.iter().map(|other| ("get_direction", json!({"ball_id": other["ball_id"]}))));
        let mut replies = client.call_batch(&calls).await.unwrap_or_default().into_iter().map(Result::ok);
        let mut next = || replies.next().flatten();
        let look = [next(), next(), if with_nose { next() } else { None }];
        (look, others.iter().map(|_| next()).collect())
    }

    /// Takes in what the game told of the ship's state and the direction to `ball_id` for a question asked at `asked`.
    /// `None` also for a look asked before the newest, which tells nothing new.
    fn saw(&mut self, ball_id: &Value, asked: Instant, state: Option<Value>, way: Option<Value>) -> Option<Sight> {
        if self.ball_id != *ball_id {
            (self.ball_id, self.seen, self.forecasts) = (ball_id.clone(), Vec::new(), Vec::new());
        }
        if self.seen.last().is_some_and(|newest| newest.asked >= asked) {
            return None;
        }
        let read = state.zip(way).and_then(|(state, way)| {
            let ship = parse_vec3(&state["position"])?;
            let to_target = scale(parse_vec3(&way["direction"])?, way["centre_distance"].as_f64()?);
            Some((state, way, ship, add(ship, to_target)))
        });
        let Some((state, way, ship, target)) = read else {
            self.clear();
            return None;
        };
        let ship_velocity = parse_vec3(&state["velocity"]).unwrap_or([0.0; 3]);
        // The game shows the places of its last tick, which the ship's own way since the last look times where it coasts
        // fast enough to tell, and else the clock.
        let tau_s = self.coast_tau_s.unwrap_or(COAST_TAU_S);
        let tick_s = self.seen.last().map_or(0.0, |was| {
            let clock_s = (asked - was.asked).as_secs_f64();
            let coasted = coasted_s((was.ship, was.ship_velocity), (ship, ship_velocity), tau_s);
            was.tick_s + coasted.filter(|coasted_s| *coasted_s < 2.0 * clock_s + 0.2).unwrap_or(clock_s)
        });
        self.seen.retain(|seen| asked - seen.asked < COURSE_KEPT);
        self.seen.push(Seen { asked, tick_s, ship, ship_velocity, target });
        self.check(asked);
        let course = self.course();
        if let Some(course) = course {
            self.forecasts.push((asked + Duration::from_secs_f64(AHEAD_S), course.place_after(AHEAD_S)));
        }
        Some(Sight {
            at: asked,
            ship,
            ship_velocity,
            target: course.map_or(target, |course| course.place),
            course,
            bearing: ["ahead", "right", "up"].map(|axis| way[axis].clone()),
            target_radius_m: way["centre_distance"].as_f64().zip(way["distance"].as_f64()).map_or(0.0, |(centre_m, m)| centre_m - m),
            solar_system_id: state["solar_system_id"].as_u64(),
            coast_tau_s: self.coast_tau_s.unwrap_or(COAST_TAU_S),
            leaping: shows_leap(&state),
            target_leap: self.target_leaps(),
        })
    }

    /// Whether a Leap drove the other ship at the newest look, and how fast it went over the newest looks of
    /// [`LEAP_SEEN_OVER_S`] or more: a Leap drove it if it went faster than [`LEAPS_FROM_MPS`] and lost speed against the
    /// looks before them less than half as fast as a ship that coasts. `None` until the looks reach back so far twice.
    fn target_leaps(&self) -> Option<(bool, f64)> {
        let newest = self.seen.last()?;
        let before = |seen: &Seen| self.seen.iter().rev().find(|was| seen.tick_s - was.tick_s >= LEAP_SEEN_OVER_S);
        let middle = before(newest)?;
        let oldest = before(middle)?;
        let speed = |from: &Seen, to: &Seen| norm(sub(to.target, from.target)) / (to.tick_s - from.tick_s);
        let (now_mps, was_mps) = (speed(middle, newest), speed(oldest, middle));
        let keeps = (-0.5 * (newest.tick_s - oldest.tick_s) / (2.0 * COAST_TAU_S)).exp();
        Some((now_mps > LEAPS_FROM_MPS && now_mps > was_mps * keeps, now_mps))
    }

    /// The course of the other ship by the looks at it.
    fn course(&self) -> Option<Course> {
        Course::through(&self.looks())
    }

    /// Each look as the time of its tick and where it showed the other ship.
    fn looks(&self) -> Vec<(f64, Vec3)> {
        self.seen.iter().map(|seen| (seen.tick_s, seen.target)).collect()
    }

    /// Checks each place that a course put the other ship in by a time that the looks have now passed, against where
    /// the looks around then show it, if one came within [`CHECKED_WITHIN`] before and one after.
    fn check(&mut self, now: Instant) {
        let due: Vec<(Instant, Vec3)> = self.forecasts.extract_if(.., |(at, _)| *at <= now).collect();
        for (at, place) in due {
            let near = |seen: &&Seen| seen.asked.max(at) - seen.asked.min(at) <= CHECKED_WITHIN;
            let around = self.seen.iter().rev().find(|seen| seen.asked <= at).filter(near).is_some()
                && self.seen.iter().find(|seen| seen.asked >= at).filter(near).is_some();
            if let Some(was) = self.place_at(&self.ball_id, at).filter(|_| around) {
                self.checks.push(norm(sub(was, place)));
            }
        }
    }

    /// Whether the looks of the last few seconds tell the other ship's course, the newest of them young enough.
    fn knows_course(&self) -> bool {
        self.seen.last().is_some_and(|seen| seen.asked.elapsed() < COURSE_FRESH) && self.course().is_some()
    }

    /// Whether the looks are enough to tell a turn of the other ship, which a drill waits for before its first slug.
    fn tells_turn(&self) -> bool {
        Course::tells_turn(&self.looks())
    }

    fn clear(&mut self) {
        (self.seen, self.forecasts) = (Vec::new(), Vec::new());
    }
}

/// A look at the ship and a target, by the target's ball id, when it was asked, and the game's answers to
/// `get_ship_state` and `get_direction`.
type Look = (Value, Instant, Value, Value);

/// What a drill shares with its eyes, which look at its target every [`EYES_EVERY`] on a connection of their own, so
/// that the drill's connection keeps room for its orders and the course is known also right after a Leap: the target
/// to look at, and the looks that the drill has not taken in yet. A drill that moves shares with its helm, which flies
/// by the eyes' looks: whether it still moves, whether it fires now, whether the helm holds the ship or a Leap and when
/// its last Leap ended, how the target moves by the drill's track, and how the ship moved round each target.
#[derive(Default)]
struct Eyes {
    target: RefCell<Option<Value>>,
    seen: RefCell<Vec<Look>>,
    /// The players' ships within a slug's reach, as `list_ships` gives them, at one of which every second look looks as
    /// well, each in turn, those looks, and how many looks the eyes took.
    players: RefCell<Vec<Value>>,
    players_seen: RefCell<Vec<Look>>,
    looks: Cell<usize>,
    for_helm: RefCell<Option<(Value, helm::Look)>>,
    steers: Cell<bool>,
    fires: Cell<bool>,
    /// Until when the last slug may still be in the gun.
    slug_leaves: Cell<Option<Instant>>,
    holds: Cell<bool>,
    leaps: Cell<bool>,
    leap_ended: Cell<Option<Instant>>,
    target_velocity: Cell<Vec3>,
    moved: RefCell<Vec<Value>>,
}

/// How long the drill waits for the helm to let go of the ship or of its Leap.
const LET_GO_WITHIN: Duration = Duration::from_secs(3);
/// A slug leaves the gun within so long of the time after the order by which the drill aims it, and no Leap may start
/// before: one would carry the slug off with the ship.
const LEAVES_WITHIN: Duration = Duration::from_millis(100);

impl Eyes {
    /// Turns the eyes to `target`, as `list_ships` gives it.
    fn watch(&self, target: Option<&Value>) {
        let ball_id = target.map(|target| target["ball_id"].clone());
        if *self.target.borrow() != ball_id {
            self.target_velocity.set([0.0; 3]);
        }
        *self.target.borrow_mut() = ball_id;
    }

    /// The players' ships to look at with the target this time: on every second look, one of those within a slug's reach,
    /// each in turn.
    fn players_now(&self) -> Vec<Value> {
        let looks = self.looks.replace(self.looks.get() + 1);
        in_turn(&self.players.borrow(), looks)
    }

    /// Waits until the helm has let go of the ship, as it does once the eyes watch no target or the drill no longer moves.
    async fn let_go_first(&self) {
        let gives_up = Instant::now() + LET_GO_WITHIN;
        while self.holds.get() && Instant::now() < gives_up {
            tokio::time::sleep(QUICK).await;
        }
    }

    /// Whether the drill fires now or its last slug may not have left yet, so that no Leap may be on.
    fn fires(&self) -> bool {
        self.fires.get() || self.slug_leaves.get().is_some_and(|until| Instant::now() < until)
    }

    /// Holds back the helm's Leaps for a slug and waits until none is on. Whether none is, and whether one ended so lately
    /// that the game may still show the ship faster than it moves.
    async fn hold_leaps(&self) -> (bool, bool) {
        self.fires.set(true);
        let gives_up = Instant::now() + LET_GO_WITHIN;
        while self.leaps.get() && Instant::now() < gives_up {
            tokio::time::sleep(QUICK).await;
        }
        (!self.leaps.get(), self.leap_ended.get().is_some_and(|ended| ended.elapsed() < SETTLES_WITHIN))
    }

    /// Looks on `link` while `flown` runs, where the game takes another connection, and else leaves the looks to the
    /// drill. With a `helm` and its connection, the eyes look four times a second, and the helm flies by each look until
    /// `flown` is over, when it may still hold the ship.
    async fn look_during<T>(
        &self,
        link: Option<impl GhostClient>,
        mut helm: Option<&mut (Helm, impl GhostClient)>,
        flown: impl Future<Output = T>,
    ) -> T {
        let Some(mut link) = link else {
            return flown.await;
        };
        let moves = helm.is_some();
        let looks = async {
            loop {
                let next = Instant::now() + if moves { helm::LOOK } else { EYES_EVERY };
                let target = self.target.borrow().clone();
                if let Some(ball_id) = target {
                    let players = self.players_now();
                    let asked = Instant::now();
                    // Only what can be read: the drill's own looks tell when the target cannot be.
                    let ([state, way, input], found) = Track::ask_more(&mut link, &ball_id, moves, &players).await;
                    if let Some(state) = &state {
                        let read = players.iter().zip(found);
                        let read = read.filter_map(|(player, way)| Some((player["ball_id"].clone(), asked, state.clone(), way?)));
                        self.players_seen.borrow_mut().extend(read);
                    }
                    if let (Some(state), Some(way)) = (state, way) {
                        let look = input.and_then(|input| helm::Look::read(asked, &state, &way, &input));
                        if let Some(look) = look {
                            *self.for_helm.borrow_mut() = Some((ball_id.clone(), look));
                        }
                        self.seen.borrow_mut().push((ball_id, asked, state, way));
                    }
                }
                tokio::time::sleep_until(next).await;
            }
        };
        let steers = async {
            let Some((helm, link)) = helm.as_deref_mut() else {
                return std::future::pending().await;
            };
            loop {
                self.steer(helm, link).await;
            }
        };
        tokio::select! {
            biased;
            told = flown => told,
            () = looks => unreachable!("the eyes look until the drill ends"),
            () = steers => unreachable!("the helm steers until the drill ends"),
        }
    }

    /// Flies by the newest look that the helm has not flown by, while the drill moves and the eyes watch the target of that
    /// look, lets go of the ship once either ends, and of the Leap at once when the drill fires, or else waits a moment.
    async fn steer(&self, helm: &mut Helm, link: &mut impl GhostClient) {
        let look = self.for_helm.borrow_mut().take();
        let watched = self.target.borrow().clone().filter(|_| self.steers.get());
        let leapt = helm.leaps();
        match look {
            Some((ball_id, look)) if watched.as_ref() == Some(&ball_id) => {
                (helm.fires, helm.target_velocity) = (self.fires(), self.target_velocity.get());
                let orders = helm.steer(&ball_id, &look, SHOT_MIN_CAP_MJ);
                // A Leap counts as on until the game has taken the order to let go of it.
                self.holds.set(true);
                self.leaps.set(leapt || helm.leaps());
                helm.give(link, orders).await;
            }
            _ if watched.is_none() && helm.holds() => helm.let_go(link).await,
            _ if leapt && (self.fires() || helm.is_blind()) => helm.drop_leap(link).await,
            _ => tokio::time::sleep(QUICK).await,
        }
        if leapt && !helm.leaps() {
            self.leap_ended.set(Some(Instant::now()));
        }
        self.holds.set(helm.holds());
        self.leaps.set(helm.leaps());
        self.moved.borrow_mut().append(&mut helm.records);
    }
}

/// Why the weapon `module_id` cannot fire now, in the words of `list_abilities`. `None` when it can.
async fn held_up(client: &mut impl GhostClient, module_id: &Value) -> Option<String> {
    let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
    why_held_up(&abilities, module_id)
}

/// Why the weapon `module_id` cannot fire, by what `list_abilities` told.
fn why_held_up(abilities: &Value, module_id: &Value) -> Option<String> {
    let mut modules = abilities["modules"].as_array().into_iter().flatten();
    let weapon = modules.find(|module| module["module_id"] == *module_id);
    let abilities = weapon.and_then(|weapon| weapon["abilities"].as_array());
    let fires = abilities.into_iter().flatten().find(|ability| {
        ability["commands"].as_array().is_some_and(|c| c.contains(&json!("fire_weapon")))
    });
    match fires {
        Some(ability) if ability["usable"] == true => None,
        Some(ability) => Some(ability["reason"].as_str().unwrap_or("not ready").to_owned()),
        None => Some("not listed".into()),
    }
}

async fn charges(client: &mut impl GhostClient, module_id: &Value) -> Option<Value> {
    client.call("list_charges", json!({"module_id": module_id})).await.ok()
}

/// Orders the weapon `module_id` loaded from the hold, which puts back in cargo whatever the weapon holds.
/// Whether the game took the order, or `None` when the weapon is empty and nothing in the hold fits.
async fn load(client: &mut impl GhostClient, module_id: &Value) -> Option<bool> {
    let Some(charges) = charges(client, module_id).await else {
        return Some(false);
    };
    let spare = &charges["available"][0]["type_id"];
    if spare.is_null() {
        return (!charges["loaded"].is_null()).then_some(false);
    }
    Some(client.call("load_charge", json!({"module_id": module_id, "type_id": spare})).await.is_ok())
}

/// The player ships among `ships` that are near enough for the way of a slug to pass them.
fn near_players(ships: &[Value]) -> impl Iterator<Item = &Value> {
    ships.iter().filter(|other| other["npc"] != true && within(other, SLUG_REACH_M))
}

/// The players' ships within a slug's reach, each with the looks at it and its size by them, so that a slug's way keeps
/// clear of where each will be as the slug flies past it.
#[derive(Debug, Default)]
struct Passers(Vec<(Track, f64)>);

impl Passers {
    /// Takes in what one look told of the directions `found` to each of the ships `players`, in that order, with the
    /// ship's own `state` of the same tick, asked at `asked`. A look that cannot be read tells nothing.
    fn saw_all(&mut self, players: &[Value], asked: Instant, state: Option<&Value>, found: Vec<Option<Value>>) {
        let Some(state) = state else {
            return;
        };
        for (player, way) in players.iter().zip(found) {
            if let Some(way) = way {
                self.saw(&player["ball_id"], asked, state, way);
            }
        }
    }

    /// Takes in a look at the player's ship `ball_id`.
    fn saw(&mut self, ball_id: &Value, asked: Instant, state: &Value, way: Value) {
        let index = self.0.iter().position(|(track, _)| track.ball_id == *ball_id).unwrap_or_else(|| {
            self.0.push((Track::default(), 0.0));
            self.0.len() - 1
        });
        let (track, radius_m) = &mut self.0[index];
        if let Some(sight) = track.saw(ball_id, asked, Some(state.clone()), Some(way)) {
            *radius_m = sight.target_radius_m;
        }
        track.checks.clear();
    }

    /// Forgets the ships that are not among `players`.
    fn keep(&mut self, players: &[Value]) {
        self.0.retain(|(track, _)| players.iter().any(|player| player["ball_id"] == track.ball_id));
    }

    /// Whether a slug along each of `ways` passes each of the players' ships among `ships` that are within its reach no
    /// nearer than [`passes_from_m`]: where the ship's course by the looks has it at each moment of the flight, and also
    /// anywhere along the way from where the newest look shows it, as a ship that jumped may be off its course. `false`
    /// where one comes nearer, and else `None` while the course of one of them is not known.
    fn clear_of(&self, ways: &[SlugWay], ships: &[Value]) -> Option<bool> {
        let mut known = true;
        for ship in near_players(ships) {
            let Some((track, radius_m)) = self.0.iter().find(|(track, _)| track.ball_id == ship["ball_id"]) else {
                known = false;
                continue;
            };
            let passes_m = passes_from_m(*radius_m);
            let is_on_way = |place: Vec3| ways.iter().any(|way| way.misses_m(place) < passes_m);
            if track.seen.last().is_some_and(|newest| is_on_way(newest.target)) {
                return Some(false);
            }
            let course = track.seen.last().filter(|_| track.knows_course()).zip(track.course());
            let Some((newest, course)) = course else {
                known = false;
                continue;
            };
            let age_s = newest.asked.elapsed().as_secs_f64();
            if ways.iter().any(|way| nearest_pass_m(way, &course, age_s) < passes_m) {
                return Some(false);
            }
        }
        known.then_some(true)
    }
}

/// On the turn of `looks`, one of `players` on every second, each in turn, and none on the others.
fn in_turn(players: &[Value], looks: usize) -> Vec<Value> {
    if looks % 2 == 1 || players.is_empty() {
        return Vec::new();
    }
    vec![players[(looks / 2) % players.len()].clone()]
}

/// How near a slug along `way` comes to a ship that keeps to `course`, of a look `age_s` ago, while the slug flies.
fn nearest_pass_m(way: &SlugWay, course: &Course, age_s: f64) -> f64 {
    let steps = (way.flight_s / PASS_STEP_S).ceil().max(1.0) as usize;
    let apart = |step: usize| {
        let flown_s = (step as f64 * PASS_STEP_S).min(way.flight_s);
        sub(add(way.from, scale(way.velocity, flown_s)), course.place_after(age_s + way.leaves_in_s + flown_s))
    };
    let apart: Vec<Vec3> = (0..=steps).map(apart).collect();
    apart.windows(2).map(|pair| point_to_segment_distance([0.0; 3], pair[0], pair[1])).fold(f64::INFINITY, f64::min)
}

/// How near a slug may come to a player's ship of `radius_m`: as near as the beam corridor of ghost-world lets a way as
/// long as a slug's come to a ship that cruises, some 500 m beyond its hull.
fn passes_from_m(radius_m: f64) -> f64 {
    radius_m.max(25.0) + CRUISE_MPS * BEAM_STOP_REACTION_S + BEAM_STATIC_CLEARANCE_M
}

/// Which place of the overlay that stops slugs stands in the line from the ship to the target by `sight`, in words.
fn slug_blocker(sight: &Sight, options: &RunOptions) -> Option<String> {
    let zone = options.overlay.slug_blocker(sight.solar_system_id?, sight.ship, sight.target, now_ms())?;
    Some(format!("\"{}\", which stops slugs", zone.name))
}

/// What blocks the line from the ship to the object `ball_id`, `range_m` away, where the game's thin look toward it meets
/// another hull first: what that is and how far away, or `None` where nothing does or the look fails. The look reaches
/// only as far as the object's centre, so that what stands behind it holds nothing.
async fn blocker(client: &mut impl GhostClient, ball_id: &Value, range_m: f64) -> Option<String> {
    let reach = range_m.clamp(100.0, LONGEST_LOOK_M);
    let args = json!({"directions": "six", "reach": reach, "width": 0.0, "ball_id": ball_id});
    let around = client.call("look_around", args).await.ok()?;
    let mut looks = around["looks"].as_array()?.iter();
    let toward = looks.find(|look| look["name"] == "toward" && look["clear"] == false)?;
    let kind = toward["type_name"].as_str().filter(|kind| !kind.is_empty()).unwrap_or("a hull without a name");
    let at_m = toward["distance"].as_f64().unwrap_or(range_m);
    Some(format!("{kind} {:.1} km away", at_m / 1000.0))
}

/// Where fight-back has seen the ship it shoots at, kept from one look of the daemon to the next, and the guns that
/// load on its order.
#[derive(Debug, Default)]
pub struct FightTrack {
    track: Mutex<Track>,
    loading: Mutex<Vec<Value>>,
    /// The ship that fight-back last shot at or watched, and when.
    watched: Mutex<Option<(Value, Instant)>>,
    /// The moves by which fight-back's last tick asked to fly, until the daemon takes them.
    moves: Mutex<Option<FightMoves>>,
    /// The guns that fight-back fires, each with when it last gave the order to fire.
    guns: Mutex<Vec<(Value, Option<Instant>)>>,
    /// How many slugs fight-back fired, and the record of each that is on its way, with when it gets to the target.
    slugs: Mutex<(u64, Vec<(Instant, Value)>)>,
    /// The players' ships within a slug's reach at fight-back's last look before a slug, at one of which every second look
    /// between the daemon's ticks looks as well, each in turn, with how many such looks there were, and the looks at each.
    players: Mutex<(Vec<Value>, usize)>,
    passers: Mutex<Passers>,
}

/// How the ship moves while it fights a pilot by the strategy that the duel policy gives for them: its lines, and how far
/// the guns reach, which is `my reach` to them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FightMoves {
    /// The name that the policy gives the strategy.
    pub name: Option<String>,
    pub lines: Vec<String>,
    pub reach_m: f64,
}

impl FightTrack {
    /// The ship that fight-back has shot at or watched within the last [`FIGHT_WATCHED`].
    pub(crate) fn watched(&self) -> Option<Value> {
        let watched = self.watched.lock().expect("nothing panics while holding it");
        watched.as_ref().filter(|(_, at)| at.elapsed() < FIGHT_WATCHED).map(|(ball_id, _)| ball_id.clone())
    }

    /// When fight-back's next look at the ship it watches is due: [`EYES_EVERY`] after the newest look at it, or
    /// [`helm::LOOK`] where a helm `steers` by the looks, so that the looks keep their pace however often the daemon's
    /// waits between its ticks end early. `None` while it watches none.
    pub(crate) fn next_look(&self, steers: bool) -> Option<Instant> {
        self.watched()?;
        let every = if steers { helm::LOOK } else { EYES_EVERY };
        let track = self.track.lock().expect("nothing panics while holding it");
        Some(track.seen.last().map_or_else(Instant::now, |newest| newest.asked + every))
    }

    /// Looks at the ship that fight-back watches on `link`, a connection of its own, so that its course comes from more
    /// looks than the daemon's one each tick. Where a helm steers by the looks, `with_nose`, it also asks where the nose
    /// points, and returns the ship looked at, what the look tells the helm, and how the ship moves by its course.
    pub(crate) async fn look(&self, link: &mut impl GhostClient, with_nose: bool) -> Option<(Value, helm::Look, Vec3)> {
        let ball_id = self.watched()?;
        let players = self.players_now();
        let asked = Instant::now();
        let ([state, way, input], found) = Track::ask_more(link, &ball_id, with_nose, &players).await;
        self.passers.lock().expect("nothing panics while holding it").saw_all(&players, asked, state.as_ref(), found);
        // Only what can be read: fire-back's own look tells when the target cannot be.
        let (state, way) = state.zip(way)?;
        let look = input.and_then(|input| helm::Look::read(asked, &state, &way, &input));
        let mut track = self.track.lock().expect("nothing panics while holding it");
        let sight = track.saw(&ball_id, asked, Some(state), Some(way));
        let velocity = sight.and_then(|sight| sight.target_velocity()).unwrap_or([0.0; 3]);
        Some((ball_id, look?, velocity))
    }

    /// Looks at the ship `target` right before an order to fire, and in the same tick at each of the players' ships
    /// `players`, at which the looks between the daemon's ticks look from then on as well. No sight where the look cannot
    /// be read, or the looks do not tell the target's course.
    async fn sight_with(&self, client: &mut impl GhostClient, target: &str, players: &[Value]) -> Option<Sight> {
        let (ball_id, asked) = (json!(target), Instant::now());
        let ([state, way], found) = Track::ask_with(client, &ball_id, players).await;
        self.players.lock().expect("nothing panics while holding it").0 = players.to_vec();
        let mut passers = self.passers.lock().expect("nothing panics while holding it");
        passers.keep(players);
        passers.saw_all(players, asked, state.as_ref(), found);
        drop(passers);
        let mut track = self.track.lock().expect("nothing panics while holding it");
        track.saw(&ball_id, asked, state, way).filter(|_| track.knows_course())
    }

    /// The players' ships to look at with the watched ship this time: on every second look, one of those within a slug's
    /// reach at fight-back's last look before a slug, each in turn.
    fn players_now(&self) -> Vec<Value> {
        let mut players = self.players.lock().expect("nothing panics while holding it");
        players.1 += 1;
        in_turn(&players.0, players.1 - 1)
    }

    /// Keeps the slug that fight-back fired now at `target`, which gets there in `lead_s`, with whether a Leap drove the
    /// target as it left and how fast it went, and gives its number.
    fn fired(&self, target: &str, lead_s: f64, leap: Option<(bool, f64)>) -> u64 {
        let mut slugs = self.slugs.lock().expect("nothing panics while holding it");
        slugs.0 += 1;
        let record = json!({
            "slug": slugs.0,
            "target_ball_id": target,
            "lead_s": lead_s,
            "arrives_ms": now_ms() + (lead_s * 1_000.0) as u64,
            "leaping_at_launch": leap.map(|(leaps, _)| leaps),
            "mps_at_launch": leap.map(|(_, mps)| mps),
        });
        slugs.1.push((Instant::now() + Duration::from_secs_f64(lead_s), record));
        slugs.0
    }

    /// The `fight_slug` records of the slugs that got to their target by the newest look, each with whether a Leap drove
    /// the target then and how fast it went, and how long after the slug that look came. A slug whose target the looks no
    /// longer follow comes without them, once the game would have told what it did.
    pub(crate) fn arrived(&self) -> Vec<Value> {
        let track = self.track.lock().expect("nothing panics while holding it");
        let (newest, watched, leap) = (track.seen.last().map(|seen| seen.asked), ball_id_text(&track.ball_id), track.target_leaps());
        let mut slugs = self.slugs.lock().expect("nothing panics while holding it");
        let mut arrived = Vec::new();
        slugs.1.retain_mut(|(arrives, record)| {
            let seen = newest.filter(|seen| seen >= arrives && watched.as_deref() == record["target_ball_id"].as_str());
            if let Some(seen) = seen {
                record["leaping_at_arrival"] = json!(leap.map(|(leaps, _)| leaps));
                record["mps_at_arrival"] = json!(leap.map(|(_, mps)| mps));
                record["seen_after_s"] = json!((seen - *arrives).as_secs_f64());
            } else if arrives.elapsed().as_secs_f64() <= TOLD_WITHIN_S {
                return true;
            }
            arrived.push(record.take());
            false
        });
        arrived
    }

    /// The moves that fight-back asked for since the daemon last took them, at the ship that it shoots at.
    pub(crate) fn take_moves(&self) -> Option<(Value, FightMoves)> {
        let moves = self.moves.lock().expect("nothing panics while holding it").take()?;
        Some((self.watched()?, moves))
    }

    /// Whether no Leap may be on, by what the guns did: right after an order to fire, as its slug may not have left yet,
    /// and from `before` the tick at `tick` on, when a gun may be ready to fire then.
    pub(crate) fn holds_leaps(&self, tick: Instant, before: Duration) -> bool {
        let guns = self.guns.lock().expect("nothing panics while holding it");
        let loading = self.loading.lock().expect("nothing panics while holding it");
        let leaves_within = Duration::from_secs_f64(LAUNCH_S) + LEAVES_WITHIN;
        let fires_now = guns.iter().any(|(_, fired)| fired.is_some_and(|fired| fired.elapsed() < leaves_within));
        let ready = |(gun, fired): &(Value, Option<Instant>)| !loading.contains(gun) && fired.is_none_or(|at| tick >= at + CYCLES_FROM);
        fires_now || Instant::now() + before >= tick && guns.iter().any(ready)
    }
}

/// One look of fight-back at the ship `target`, with the gun `module_id` that the pilot aims and every other gun of its
/// name that is online, so that each fires at its own pace. Each that can fire, once the course of the target is known,
/// fires with a lead, unless another player's ship is near the way of its slug or something stands in it, and only while
/// the capacitor that the daemon read at this tick, `capacitor_mj`, holds its slug and after it the Leap away, so that
/// two at once take 100 MJ. It loads an empty gun from the hold, and fails when none can fire for good, unpowered or
/// with nothing left to fire, which ends the fight.
pub(crate) async fn shoot_back(
    client: &mut impl GhostClient,
    module_id: &Value,
    target: &str,
    moves: Option<FightMoves>,
    mut capacitor_mj: f64,
    options: &RunOptions,
) -> Result<Value> {
    let kept = || options.fight_track.track.lock().expect("nothing panics while holding it");
    *options.fight_track.watched.lock().expect("nothing panics while holding it") = Some((json!(target), Instant::now()));
    let moves_on = moves.is_some();
    *options.fight_track.moves.lock().expect("nothing panics while holding it") = moves;
    let mut track = std::mem::take(&mut *kept());
    let sight = track.look(client, &json!(target)).await;
    let knows_course = track.knows_course();
    for off_m in std::mem::take(&mut track.checks) {
        options.log_decision("fight_track", json!({"target_ball_id": target, "ahead_s": AHEAD_S, "off_m": off_m}));
    }
    *kept() = track;
    let sight = sight.filter(|_| knows_course);
    let abilities = client.call("list_abilities", json!({})).await.unwrap_or_default();
    let modules = abilities["modules"].as_array().map_or(&[][..], Vec::as_slice);
    let name = modules.iter().find(|module| module["module_id"] == *module_id).map(|module| &module["name"]);
    let others = modules.iter().filter(|module| module["module_id"] != *module_id && module["online"] == true);
    let others = others.filter(|module| name.is_some_and(|name| module["name"] == *name)).map(|module| &module["module_id"]);
    let (mut guns, mut failed) = (Vec::new(), None);
    let ids: Vec<Value> = std::iter::once(module_id).chain(others).cloned().collect();
    // The helm of a fight by moves lets go of its Leaps for a gun that may fire, and no slug leaves during one.
    let leaping = moves_on && sight.as_ref().is_some_and(|sight| sight.leaping);
    // A gun reads ready until the game starts the cycle of an order, and a look that comes early may find it so.
    let ordered = options.fight_track.guns.lock().expect("nothing panics while holding it").clone();
    let cycles = |gun: &Value| ordered.iter().any(|(id, at)| id == gun && at.is_some_and(|at| at.elapsed() < CYCLES_FROM));
    for gun in &ids {
        let why = if leaping {
            Some("leaping".to_owned())
        } else if cycles(gun) {
            Some("cooldown".to_owned())
        } else {
            // A slug takes 30 MJ, and after the last one the capacitor still has to hold the Leap that gets the ship away.
            let short = capacitor_mj < SHOT_MIN_CAP_MJ;
            why_held_up(&abilities, gun).or_else(|| short.then(|| "capacitor".to_owned()))
        };
        match fire_back(client, gun, why.as_deref(), target, sight.as_ref(), options).await {
            Ok(answer) => {
                if answer["fired"] == true {
                    capacitor_mj -= SLUG_MJ;
                }
                guns.push(answer);
            }
            Err(err) => failed = failed.or(Some(err)),
        }
    }
    let mut fired = options.fight_track.guns.lock().expect("nothing panics while holding it");
    let last = |gun: &Value| fired.iter().find(|(id, _)| id == gun).and_then(|(_, at)| *at);
    let now = Instant::now();
    let fires = |gun: &Value| guns.iter().any(|answer| answer["module_id"] == *gun && answer["fired"] == true);
    *fired = ids.iter().map(|gun| (gun.clone(), if fires(gun) { Some(now) } else { last(gun) })).collect();
    drop(fired);
    match failed.filter(|_| guns.is_empty()) {
        Some(err) => Err(err),
        None => Ok(json!({"fired": guns.iter().any(|gun| gun["fired"] == true), "guns": guns})),
    }
}

/// Fires the gun `module_id`, which the last look at what the ship can do holds up for `why`, at the ship `target` by
/// `sight`, once the course of the target is known.
async fn fire_back(
    client: &mut impl GhostClient,
    module_id: &Value,
    why: Option<&str>,
    target: &str,
    sight: Option<&Sight>,
    options: &RunOptions,
) -> Result<Value> {
    let not_now = |why: &str| Ok(json!({"module_id": module_id, "fired": false, "why": why}));
    // The gun reads empty while it loads, and another order could start that over.
    let loading = || options.fight_track.loading.lock().expect("nothing panics while holding it");
    let was_loading = {
        let mut loading = loading();
        let was = loading.contains(module_id);
        loading.retain(|gun| gun != module_id);
        was
    };
    match why {
        None => {}
        // It fires again once its cycle is over, or the Leap.
        Some(why @ ("cooldown" | "active" | "leaping" | "capacitor")) => return not_now(why),
        Some("empty") => {
            if was_loading || load(client, module_id).await.context("the gun is out of charges")? {
                loading().push(module_id.clone());
            }
            return not_now("loading");
        }
        Some(why) => bail!("the gun cannot fire: {why}"),
    }
    let Some(sight) = sight else {
        return not_now("watching the target");
    };
    let Some(aim) = aim_after(sight, DEFAULT_SLUG_SPEED_MPS, LAUNCH_S) else {
        return not_now("the target is too fast to hit");
    };
    if (aim.lead_s - LAUNCH_S) * DEFAULT_SLUG_SPEED_MPS > SLUG_REACH_M {
        return not_now("the target is beyond the reach of a slug");
    }
    if let Some(what) = slug_blocker(sight, options) {
        return not_now(&format!("line blocked by {what}"));
    }
    if let Some(what) = blocker(client, &json!(target), norm(sub(sight.target, sight.ship))).await {
        return not_now(&format!("line blocked by {what}"));
    }
    let ships = list_ships(client).await?;
    let mut others = ships["ships"].as_array().cloned().unwrap_or_default();
    others.retain(|ship| ball_id_text(&ship["ball_id"]).as_deref() != Some(target));
    // The slug aims by a look of this moment, as the questions since the last one take time and a gun before this one may
    // have fired, and its way keeps clear of where the players' ships will be as it flies past them.
    let players: Vec<Value> = near_players(&others).cloned().collect();
    let Some(sight) = options.fight_track.sight_with(client, target, &players).await else {
        return not_now("watching the target");
    };
    let Some(Aim { to: aim, lead_s, way }) = aim_after(&sight, DEFAULT_SLUG_SPEED_MPS, LAUNCH_S) else {
        return not_now("the target is too fast to hit");
    };
    match options.fight_track.passers.lock().expect("nothing panics while holding it").clear_of(&[way], &players) {
        Some(true) => {}
        Some(false) => return not_now("a player ship is near the line of fire"),
        None => return not_now("watching the players' ships within reach"),
    }
    let look_age_s = sight.at.elapsed().as_secs_f64();
    let [x, y, z] = aim;
    if let Err(err) = client.call("fire_weapon", json!({"module_id": module_id, "x": x, "y": y, "z": z})).await {
        // It can still be cycling when it was ready just before.
        if format!("{err:#}").contains("cooldown") {
            return not_now("cooldown");
        }
        return Err(err).context("fire_weapon refused");
    }
    let slug = options.fight_track.fired(target, lead_s, sight.target_leap);
    let shot = json!({
        "fired": true,
        "slug": slug,
        "module_id": module_id,
        "target_ball_id": target,
        "range_m": norm(sub(sight.target, sight.ship)),
        "target_mps": sight.target_velocity().map(norm),
        "target_leaping": sight.target_leap.map(|(leaps, _)| leaps),
        "ship_mps": norm(sight.ship_velocity),
        "aim": aim,
        "lead_s": lead_s,
        "look_age_s": look_age_s,
    });
    if let Some(ref sink) = options.log {
        sink.write("decision", "fight_shot", shot.clone());
    }
    Ok(shot)
}

/// The ids of the missions on the daemon's stack, when there is one.
fn stacked_ids(options: &RunOptions) -> Vec<String> {
    let stack = options.stack_file.as_deref().and_then(|path| load_stack_file(path).ok());
    stack.map(|stack| stack.missions.into_iter().map(|entry| entry.id).collect()).unwrap_or_default()
}

/// Where the ship or other object that the game lists as `object` is, as seen from `here`.
async fn place_in_view(client: &mut impl GhostClient, object: &Value, here: Vec3) -> Option<Vec3> {
    let way = client.call("get_direction", json!({"ball_id": object["ball_id"]})).await.ok()?;
    place_told(&way, here).map(|body| body.center)
}

/// A ball id as text, which the game gives as a number or a string.
fn ball_id_text(id: &Value) -> Option<String> {
    id.as_str().map(str::to_owned).or_else(|| id.as_u64().map(|n| n.to_string()))
}

fn within(ship: &Value, reach_m: f64) -> bool {
    ship["distance"].as_f64().is_some_and(|distance_m| distance_m <= reach_m)
}

/// A shot's aim at its target.
#[derive(Clone, Copy)]
struct Aim {
    /// The direction to fire in.
    to: Vec3,
    /// The time from now until the slug is at the target.
    lead_s: f64,
    /// The way that the slug takes.
    way: SlugWay,
}

/// The way of a slug: where it leaves the gun, how fast and which way it flies from there, with the ship's velocity then
/// on top of its own, how long from now it leaves, and how long it flies until its reach ends.
#[derive(Debug, Clone, Copy)]
struct SlugWay {
    from: Vec3,
    velocity: Vec3,
    leaves_in_s: f64,
    flight_s: f64,
}

impl SlugWay {
    /// How near the way comes to `place`, anywhere from where the slug leaves to where its reach ends.
    fn misses_m(&self, place: Vec3) -> f64 {
        point_to_segment_distance(place, self.from, add(self.from, scale(self.velocity, self.flight_s)))
    }
}

/// The direction in which a slug fired now meets the target of `sight`, should it leave `delay_s` from now, and the
/// time from now until it does. The ship coasts from its look on, and the target keeps to its course, turning as it
/// turned. `None` while the course of the target is not known, or when no slug can catch it.
fn aim_after(sight: &Sight, slug_speed_mps: f64, delay_s: f64) -> Option<Aim> {
    let course = sight.course?;
    let after_s = sight.at.elapsed().as_secs_f64() + delay_s;
    let ((muzzle, ship_velocity), target) = (coasted(sight, after_s), course.place_after(after_s));
    // The lead meets a target that turns with the velocity that takes it from where it is when the slug leaves to where
    // its course has it when the slug gets there, which the time of flight tells in turn.
    let mut flight_s = norm(sub(target, muzzle)) / slug_speed_mps;
    let mut to = None;
    for _ in 0..3 {
        let velocity = scale(sub(course.place_after(after_s + flight_s), target), 1.0 / flight_s.max(1e-3));
        let (way, next_s) = compute_railgun_lead(muzzle, ship_velocity, target, velocity, slug_speed_mps)?;
        (to, flight_s) = (Some(way), next_s);
    }
    let to = to?;
    Some(Aim { to, lead_s: delay_s + flight_s, way: way_after(sight, to, slug_speed_mps, delay_s) })
}

/// The way of a slug fired now along `to` by `sight`, should it leave `delay_s` from now: from where the ship is then,
/// with the ship's velocity then on top of its own, for as long as the slug takes to fly as far as it can.
fn way_after(sight: &Sight, to: Vec3, slug_speed_mps: f64, delay_s: f64) -> SlugWay {
    let (from, ship_velocity) = coasted(sight, sight.at.elapsed().as_secs_f64() + delay_s);
    let velocity = add(scale(to, slug_speed_mps), ship_velocity);
    SlugWay { from, velocity, leaves_in_s: delay_s, flight_s: SLUG_REACH_M / slug_speed_mps }
}

/// Where the ship of `sight` is `after_s` after the look and how it moves then. It slows down from the look on, also
/// before the order: in the game the looks by which the drill fired came 0.2 to 0.5 s before it, and a ship that came out
/// of a Leap at 1.3 km/s had lost some 80 m/s by then.
fn coasted(sight: &Sight, after_s: f64) -> (Vec3, Vec3) {
    let Sight { ship, ship_velocity, coast_tau_s, .. } = *sight;
    let (muzzle, velocity, _) = predict_coasting_launch(ship, ship_velocity, ship, [0.0; 3], coast_tau_s, after_s);
    (muzzle, velocity)
}

/// The seconds between two looks of the ship at itself by its own way, where it was fast enough to tell and coasted from
/// one to the other: its speed fell as a coast takes it in that time, within [`SETTLED`]. Just after a Leap, the game
/// shows the ship hundreds of m/s too fast for a moment.
fn coasted_s(was: (Vec3, Vec3), now: (Vec3, Vec3), tau_s: f64) -> Option<f64> {
    let flown_s = flown_s(was, now).filter(|flown_s| *flown_s > 0.0)?;
    let slows = norm(now.1) / norm(was.1).max(1.0);
    ((slows - (-flown_s / tau_s).exp()).abs() <= SETTLED).then_some(flown_s)
}

impl Sight {
    /// How the target moves, where its course is known.
    fn target_velocity(&self) -> Option<Vec3> {
        self.course.map(|course| course.velocity)
    }
}

/// The count, middle, 90th percentile and most of how far off the course of looks put targets [`AHEAD_S`] on.
fn off_record(off_m: &[f64]) -> Value {
    let mut sorted = off_m.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |share: f64| sorted.get(((sorted.len() - 1) as f64 * share).round() as usize).copied();
    json!({"checks": sorted.len(), "median_m": at(0.5), "p90_m": at(0.9), "max_m": sorted.last()})
}

/// An order to fire that the game has taken: from which gun, when, along what aim, how fast its slug flies, and how
/// long after the order the drill takes it that the slug leaves.
struct Fired<'a> {
    module_id: &'a Value,
    at: Instant,
    aim: Vec3,
    slug_speed_mps: f64,
    launch_s: f64,
}

/// How the aim followed the target's lead after an order to fire.
struct Followed {
    /// The last aim that the game took before the slug left, by `launch_s`, along which it left.
    aim: Vec3,
    /// The time from the order until the slug was due at the target by that aim, when the game took any.
    lead_s: Option<f64>,
    /// What the drill logs of it with the shot.
    record: Value,
}

/// Turns the aim of the gun that has `fired` along the lead of the target `ball_id`, from a new look every
/// [`AIM_EVERY`], until the gun shows its cooldown: a single-shot weapon takes a new aim for the rest of its cycle. The
/// slug leaves along the last aim that the game took before the drill takes it to have left, which for the Railgun is
/// before the first new aim, as its slug leaves some 75 ms after the order and its cooldown shows long after. Each new
/// aim has to keep the slug's way as clear of the player ships `clear_of` as the shot's own had to, by the looks at them
/// in `passers` and those that come with each new look at the target, and the first that does not ends the turning.
async fn follow_lead(
    client: &mut impl GhostClient,
    fired: &Fired<'_>,
    track: &mut Track,
    passers: &mut Passers,
    ball_id: &Value,
    clear_of: &[Value],
) -> Followed {
    let mut followed = Followed { aim: fired.aim, lead_s: None, record: Value::Null };
    // When the game took each new aim, from the order on.
    let (mut taken, mut refused, mut refusal) = (Vec::new(), 0, None);
    let since_s = || fired.at.elapsed().as_secs_f64();
    let ended = loop {
        wait_out(client, AIM_EVERY).await;
        // The gun reads ready until its cycle starts, and active until the slug has left.
        match held_up(client, fired.module_id).await {
            Some(why) if why != "active" => break why,
            _ if since_s() >= AIM_FOR_AT_MOST_S => break "the gun showed no cooldown".into(),
            _ => {}
        }
        let players: Vec<Value> = near_players(clear_of).cloned().collect();
        let asked = Instant::now();
        let ([state, way], found) = Track::ask_with(client, ball_id, &players).await;
        passers.saw_all(&players, asked, state.as_ref(), found);
        let Some(sight) = track.saw(ball_id, asked, state, way) else {
            break "the target was out of sight".into();
        };
        // From the time that the look tells of until the slug leaves.
        let aimed_s = sight.at.saturating_duration_since(fired.at).as_secs_f64();
        let left_s = (fired.launch_s - aimed_s).max(0.0);
        let Some(Aim { to: aim, lead_s, way }) = aim_after(&sight, fired.slug_speed_mps, left_s) else {
            break if sight.course.is_some() { "the target was too fast to hit" } else { "the target's course was not known" }.into();
        };
        match passers.clear_of(&[way], clear_of) {
            Some(true) => {}
            Some(false) => break "a player ship was near the new line of fire".into(),
            None => break "the course of a player ship within reach was not known".into(),
        }
        let [x, y, z] = aim;
        match client.call("aim_weapon", json!({"module_id": fired.module_id, "x": x, "y": y, "z": z})).await {
            Ok(_) => {
                let taken_s = since_s();
                taken.push((taken_s * 1_000.0).round() / 1_000.0);
                if taken_s < fired.launch_s {
                    (followed.aim, followed.lead_s) = (aim, Some(aimed_s + lead_s));
                }
            }
            Err(err) => {
                refused += 1;
                refusal.get_or_insert_with(|| format!("{err:#}"));
            }
        }
    };
    // Nought for an aim that did not turn, where the arc cosine of a dot product rounded below 1 is not.
    let turned_deg = norm(cross(fired.aim, followed.aim)).atan2(dot(fired.aim, followed.aim)).to_degrees();
    followed.record = json!({
        "aims_s": taken, "refused": refused, "refusal": refusal, "turned_deg": turned_deg, "ended": ended,
    });
    followed
}

/// Charges in the weapon and in the hold.
fn count(charges: &Value) -> f64 {
    let stacks = charges["available"].as_array().into_iter().flatten().chain([&charges["loaded"]]);
    stacks.map(|stack| stack["quantity"].as_f64().unwrap_or(0.0)).sum()
}

/// The latest messages of the game, oldest first.
async fn messages(client: &mut impl GhostClient) -> Option<Vec<Value>> {
    let told = client.call("list_game_messages", json!({"limit": 50})).await.ok()?;
    told["messages"].as_array().cloned()
}

/// What the game has told of the ship's own fire since `after`: the first message of a hit that no other shot took, by
/// the times of those in `claimed`, which then holds this one too. The game tells of a hit and of no miss, so a slug that
/// missed may take the message of a later slug's hit, which leaves the totals right.
async fn told_after(client: &mut impl GhostClient, after: Option<f64>, claimed: &mut Vec<f64>) -> Option<Value> {
    let after = after?;
    let told = messages(client).await?;
    let mut new = told.iter().filter_map(|message| Some((message["time"].as_f64()?, message)));
    let (at, dealt) = new.find_map(|(at, message)| {
        let dealt = parse_combat_game_message(message).filter(|told| told["direction"] == "dealt");
        dealt.filter(|_| at > after && !claimed.contains(&at)).map(|dealt| (at, dealt))
    })?;
    claimed.push(at);
    Some(dealt)
}

/// The targets of the slugs of `pending` that are on their way, one for each.
/// `n` slugs in words.
fn slugs(n: usize) -> String {
    if n == 1 { "a slug".into() } else { format!("{n} slugs") }
}

fn on_way(pending: &[Shot]) -> Vec<Value> {
    pending.iter().filter(|shot| shot.outcome.is_none()).map(|shot| shot.target["ball_id"].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::write_stop_request;
    use crate::exec::gun_game::{Gun, NPCS_LISTED_S, Npc};
    use crate::exec::leap_game::{Change, LeapGame, RAILGUN_ID, SECOND_RAILGUN_ID};
    use crate::overlay::{AvoidZone, LocalOverlay};
    use crate::raid::Target;
    use crate::runner::{RunOptions, execute_step};
    use crate::safety::SafetyLimits;
    use std::sync::Arc;

    const SHIP: Vec3 = [500_000.0, 0.0, 0.0];

    #[test]
    fn lead_point_intercepts_moving_target() {
        let muzzle = [0.0, 0.0, 0.0];
        let target = [40_000.0, 0.0, 0.0];
        let target_vel = [0.0, 100.0, 0.0];
        let (aim, t) = lead_point(muzzle, [0.0; 3], target, target_vel, 8_000.0).unwrap();
        let expected_target = add(target, scale(target_vel, t));
        assert!(norm(sub(aim, expected_target)) < 1e-3);
        assert!((t - 5.0).abs() < 0.02, "t={t}");
    }

    #[test]
    fn only_npc_ships_of_the_allowed_types_are_targets() {
        let allowed = vec!["Frail Mycena".to_owned()];
        let ship = json!({
            "npc": true, "type_name": "Frail Mycena", "name": "", "pilot_name": null,
            "owner_id": 500_021, "owner_name": "Unknown"
        });
        assert!(is_allowed_drill_target(&ship, &allowed));
        for (field, value, allows) in [
            ("owner_name", json!(""), true),
            ("npc", json!(false), false),
            ("npc", json!(null), false),
            ("type_name", json!("Heavy Watcher"), false),
            ("pilot_name", json!("Pilot"), false),
            ("owner_id", json!(1_900_000_001), false),
            ("owner_id", json!(null), false),
        ] {
            let mut other = ship.clone();
            other[field] = value;
            assert_eq!(is_allowed_drill_target(&other, &allowed), allows, "{other}");
        }
    }

    #[test]
    fn plan_leap_pulse_uses_oblique_heading_to_avoid_overshoot() {
        let plan = plan_leap_pulse(
            [39_000.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [80.0, 0.0, 0.0],
            38_500.0,
            43_000.0,
            4.0,
        )
        .expect("should plan pulse near min range");
        assert!(plan.angle_deg > 0.0, "expected oblique angle: {plan:?}");
    }

    /// A ship with a gun in the wide shadow of a rock, and Mycenas at these places as seen from it.
    fn range(places: &[Vec3]) -> LeapGame {
        let mut game = LeapGame::new(SHIP, [0.0; 3], 0.0);
        game.rock = Some((sub(SHIP, [90_000.0, 0.0, 0.0]), 60_000.0));
        game.gun = Some(Gun::default());
        let npc = |(id, place): (_, &Vec3)| Npc::new(id, "Frail Mycena", add(SHIP, *place));
        game.npcs = ["npc-1", "npc-2", "npc-3", "npc-4", "npc-5"].into_iter().zip(places).map(npc).collect();
        game
    }

    /// Takes the step with these fields. Returns how it ended and the shots it logged.
    async fn drill(game: &mut LeapGame, fields: Value, options: RunOptions) -> (Result<Value>, Vec<Value>) {
        let (out, shots, _) = drill_and_log(game, fields, options).await;
        (out, shots)
    }

    /// Takes the step with these fields. Returns how it ended, the shots it logged and all that it logged.
    async fn drill_and_log(game: &mut LeapGame, fields: Value, options: RunOptions) -> (Result<Value>, Vec<Value>, Vec<Value>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut step = json!({"do": "kite_drill", "offline_after": true});
        step.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        let step = serde_json::from_value(step).unwrap();
        let signals = Some(game.signals.clone());
        let options = RunOptions { log: Some(sink.clone()), signals, ..options };
        let out = game.share(async |mut link| execute_step(&mut link, &step, 0.0, &options).await).await;
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let named = |name| lines.iter().filter(move |line| line["name"] == name);
        let ends: Vec<_> = named("drill_summary").collect();
        assert_eq!(ends.len(), 1);
        let shots: Vec<_> = named("drill_shot").map(|line| line["payload"].clone()).collect();
        assert_eq!(ends[0]["payload"]["shots_fired"], shots.len());
        let missed = shots.iter().filter(|shot| shot["hit"] == false).count();
        assert_eq!(ends[0]["payload"]["misses"], missed);
        let guns = [&game.gun, &game.second_gun].map(|gun| gun.as_ref().map_or(0, |gun| gun.shots.len()));
        assert_eq!(guns.iter().sum::<usize>(), shots.len(), "{out:?}");
        // A test with two guns sees for itself which the drill switched off.
        if game.second_gun.is_none() {
            assert!(game.gun.as_ref().unwrap().offline_s.is_finite(), "{out:?}");
        }
        (out, shots, lines)
    }

    /// The payloads of the decisions named `name` in `log`.
    fn decisions<'a>(log: &'a [Value], name: &str) -> Vec<&'a Value> {
        log.iter().filter(|line| line["name"] == name).map(|line| &line["payload"]).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn the_lead_meets_a_target_that_goes_round_where_its_circle_takes_it() {
        let course = Course { at_s: 0.0, place: [0.0, 14_000.0, 0.0], velocity: [400.0, 0.0, 0.0], turns: [0.0, 0.0, 0.1] };
        let (at, ship, bearing) = (Instant::now(), [0.0; 3], Default::default());
        let sight = Sight { at, ship, ship_velocity: [0.0; 3], target: course.place, course: Some(course), bearing, target_radius_m: 0.0, solar_system_id: None, coast_tau_s: COAST_TAU_S, leaping: false, target_leap: None };
        let aim = aim_after(&sight, 8_000.0, 0.05).unwrap();
        let closest_m = (500..40_000)
            .map(|step| f64::from(step) * 1e-4)
            .map(|s| norm(sub(scale(aim.to, 8_000.0 * (s - 0.05)), course.place_after(s))))
            .fold(f64::INFINITY, f64::min);
        assert!(closest_m < 3.0, "{closest_m:.1} m, {:?} in {:.2} s", aim.to, aim.lead_s);
        // Looks every 500 ms for 3 s, as the game shows them by its ticks of 10 ms.
        let looks: Vec<(f64, Vec3)> = (0..7).map(|step| f64::from(step) * 0.5 + 0.003 * f64::from(step % 3)).map(|s| ((s / 0.01).floor() * 0.01 + 0.0, course.place_after(s - 3.0))).collect();
        let seen = Course::through(&looks).unwrap();
        let off_m = norm(sub(seen.place_after(2.0), course.place_after(2.0)));
        assert!(off_m < 5.0, "{off_m:.1} m off, {seen:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_hits_a_target_that_goes_round_by_the_turn_of_its_course() {
        // A feral 14 km away goes round at 400 m/s on a circle of 4 km. Led as if it flew straight on, a slug would pass
        // some 60 m beside it, where the game counts a hit within 25 m. This game takes 0.25 s for an order, so that the
        // slug leaves 0.3 s after it is sent.
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        (game.npcs[0].velocity, game.npcs[0].turns, game.npcs[0].hull) = ([400.0, 0.0, 0.0], [0.0, 0.0, 0.1], 1e9);
        let (out, shots) = drill(&mut game, json!({"max_shots": 6, "launch_s": 0.3}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(6), &json!(6)), "{shots:?}");
        // It turns by 5.73 degrees a second, which four to seven looks tell within some 15%.
        let turns = |shot: &Value| shot["turn_deg_s"].as_f64().is_some_and(|deg_s| (deg_s - 5.73).abs() < 0.9);
        assert!(shots.iter().all(turns), "{shots:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_looks_at_its_target_five_times_a_second_on_a_connection_of_its_own_or_twice_on_its_one_and_tells_how_far_off_its_course_was_4_s_on() {
        for (has_no_link, least) in [(false, 4.5), (true, 1.5)] {
            let mut game = range(&[[0.0, 14_000.0, 0.0]]);
            (game.npcs[0].velocity, game.npcs[0].hull) = ([40.0, 0.0, 0.0], 1e9);
            game.printer.borrow_mut().has_no_link = has_no_link;
            let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4}), RunOptions::default()).await;
            assert_eq!(out.unwrap()["shots_fired"], 4, "{has_no_link}");
            assert!(shots.iter().all(|shot| shot["hit"] == true), "{has_no_link}: {shots:?}");
            let looks = game.calls["get_direction"] as f64;
            assert!(looks / game.time_s >= least, "{has_no_link}: {looks} looks in {:.1} s", game.time_s);
            let summary = &decisions(&log, "drill_summary")[0];
            let checked = &summary["ahead_4s"]["Frail Mycena"];
            assert!(checked["checks"].as_u64() > Some(10) && checked["max_m"].as_f64() < Some(1.0), "{has_no_link}: {summary}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_hits_a_moving_target_from_where_it_is_and_logs_each_shot() {
        let mut game = range(&[[14_000.0, 3_000.0, 0.0]]);
        game.npcs[0].velocity = [-20.0, 38.0, 0.0];
        // The target shoots back all the while.
        let missed = |at: u32| (f64::from(at) * 0.7, "Frail Mycena misses you completely".to_owned());
        game.gun.as_mut().unwrap().told = (0..100).map(missed).collect();
        let (out, shots) = drill(&mut game, json!({"max_shots": 6}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["hits"], &out["misses"], &out["damage"]), (&json!(6), &json!(0), &json!(852.0)));
        assert_eq!((&out["ended"], &out["kills"]), (&json!("all shots fired"), &json!(0)));
        assert!(game.engaged.is_empty(), "leapt without a distance to keep");
        // The drill counts the charges after each shot, before the first, for the load and before the first shot
        // after it.
        assert_eq!(game.calls["list_charges"], 9);
        let gun = game.gun.unwrap();
        assert_eq!(gun.loads, 1);
        // The game tells of a hit 0.2 s after it.
        let hits = gun.told.iter().filter(|(_, text)| text.ends_with("Railgun - Hits"));
        let hit_s: Vec<f64> = hits.map(|(at_s, _)| at_s - 0.2).collect();
        // Two looks tell the target's course, and the slug leaves 0.075 s after the order.
        let listed_s = game.npcs[0].seen_s.unwrap() + NPCS_LISTED_S;
        assert!(gun.shots[0].0 < listed_s + 3.0, "first shot after {} s", gun.shots[0].0);
        for (n, (shot, (at_s, aim, _))) in shots.iter().zip(&gun.shots).enumerate() {
            assert_eq!((&shot["shot"], &shot["hit"], &shot["damage"]), (&json!(n + 1), &json!(true), &json!(142.0)));
            assert_eq!((&shot["aim"], &shot["target_type"]), (&json!(aim), &json!("Frail Mycena")));
            assert_eq!(shot["text"], "142 to Frail Mycena - Railgun - Hits");
            // The four slugs that the gun loads once the fourth has left show nowhere until they are in.
            assert_eq!(shot["slugs_left"], if n == 3 { 42.0 } else { 49.0 - n as f64 });
            let place = add([14_000.0, 3_000.0, 0.0], scale(game.npcs[0].velocity, *at_s));
            let near = |field: &str, value: f64, by: f64| {
                let logged = shot[field].as_f64().unwrap();
                assert!((logged - value).abs() < by, "shot {}: {field} {logged}, not {value}", n + 1);
            };
            near("range_m", norm(place), 30.0);
            // Where the slug met the target, which is where a target that it destroys leaves its wreck.
            let met = add(game.npcs[0].from, scale(game.npcs[0].velocity, hit_s[n]));
            let meets_at = parse_vec3(&shot["meets_at"]).unwrap();
            assert!(norm(sub(meets_at, met)) < 5.0, "shot {}: meets at {meets_at:?}, not {met:?}", n + 1);
            near("target_mps", 42.94, 0.5);
            near("lead_s", LAUNCH_S + norm(place) / 8_000.0, 0.05);
            // The weapon cools down for 4 s, and loads for 5 s more after the fourth shot. The drill looks at it
            // often from when it was ready after the shot before, and waits for it no more after its last shot.
            match n {
                0 => near("ready_s", 4.2, 0.4),
                // The gun loads from the time that the last slug leaves, while it cools down.
                3 => near("ready_s", 11.2, 0.3),
                5 => assert!(shot["ready_s"].is_null(), "after the last shot: {}", shot["ready_s"]),
                _ => near("ready_s", 4.05, 0.05),
            }
            let ahead = shot["ahead_right_up"][0].as_f64().unwrap();
            assert!((ahead + dot(normalize(place).unwrap(), [1.0, 0.0, 0.0])).abs() < 0.01, "{ahead}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_loads_once_the_gun_reads_empty_when_the_game_will_not_load_it_while_it_cools_down() {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.gun.as_mut().unwrap().no_loads_cooling = true;
        let (out, shots) = drill(&mut game, json!({"max_shots": 5}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "all shots fired");
        // The game refuses the order as the last slug leaves, and takes the one after the cooldown.
        assert_eq!((game.calls["load_charge"], game.gun.unwrap().loads), (2, 1));
        let ready_s = shots[3]["ready_s"].as_f64().unwrap();
        assert!((14.7..15.3).contains(&ready_s), "ready {ready_s} s after the fourth shot");
    }

    #[tokio::test(start_paused = true)]
    async fn a_shot_that_misses_is_logged_as_a_miss() {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.npcs[0].swing = [400.0, 0.0, 0.0];
        let (out, shots) = drill(&mut game, json!({"max_shots": 8}), RunOptions::default()).await;
        let told = game.gun.unwrap().told.len();
        let out = out.unwrap();
        assert_eq!(out["hits"], told);
        assert_eq!(shots.iter().filter(|shot| shot["hit"] == true).count(), told);
        let misses = shots.iter().filter(|shot| shot["hit"] == false && shot["damage"] == 0.0);
        assert_eq!(misses.count(), 8 - told);
        assert!(told < 6, "{told} hits on a target that swings");
        // Its burst lists the damage of the hits alone.
        assert_eq!((&out["bursts"][0]["shots"], &out["bursts"][0]["damage"]), (&json!(8), &json!(vec![142.0; told])));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_turns_to_the_next_target_when_one_is_destroyed() {
        for (most, kills, shots_fired) in [(None, 2, 4), (Some(1), 1, 2)] {
            let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]);
            for npc in &mut game.npcs {
                npc.hull = 250.0;
            }
            let (out, shots) = drill(&mut game, json!({"max_kills": most}), RunOptions::default()).await;
            let out = out.unwrap();
            assert_eq!((&out["kills"], &out["shots_fired"]), (&json!(kills), &json!(shots_fired)), "{out}");
            let killed: Vec<_> = shots.iter().map(|shot| shot["kill"] == true).collect();
            assert_eq!(killed, [false, true, false, true][..shots_fired]);
            // The shots at each target are a burst of their own.
            let bursts = out["bursts"].as_array().unwrap().iter().map(|burst| (&burst["target_ball_id"], &burst["shots"]));
            let each = [(json!("npc-1"), json!(2)), (json!("npc-2"), json!(2))];
            assert!(bursts.eq(each[..kills].iter().map(|(ball_id, shots)| (ball_id, shots))), "{out}");
        }
    }

    /// A range with a second Railgun of the same kind, which hits harder, and both guns online.
    fn two_guns(places: &[Vec3]) -> LeapGame {
        let mut game = range(places);
        game.gun = Some(Gun { online_s: 0.0, ..Gun::default() });
        game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, damage: 200.0, ..Gun::default() });
        game
    }

    /// When the slugs of `gun` left.
    fn fired_s(gun: &Option<Gun>) -> Vec<f64> {
        gun.as_ref().unwrap().shots.iter().map(|shot| shot.0).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_each_online_gun_of_its_name_at_its_own_pace_while_the_slugs_of_the_others_fly() {
        // Two guns that cycle in 3.8 and 4.5 s, as two Railguns did, at a target so far away that the game tells of a
        // hit some 5.1 s after the order.
        let mut game = two_guns(&[[39_000.0, 0.0, 0.0]]);
        (game.npcs[0].hull, game.npcs[0].seen_s, game.order_s) = (100_000.0, Some(-10.0), 0.02);
        for (gun, cycle_s) in [(&mut game.gun, 3.8), (&mut game.second_gun, 4.5)] {
            let gun = gun.as_mut().unwrap();
            (gun.cycle_s, gun.loaded) = (cycle_s, 20);
        }
        // The second gun cools down after an earlier shot, and the first does not wait for it.
        game.second_gun.as_mut().unwrap().ready_s = 2.0;
        // As many slugs as the capacitor holds without a wait.
        let (out, shots) = drill(&mut game, json!({"max_shots": 7}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["guns"], &out["shots_fired"], &out["hits"]), (&json!(2), &json!(7), &json!(7)), "{out}");
        assert_eq!(out["bursts"].as_array().unwrap().len(), 1);
        // Each shot has the hit of its own gun.
        let damage = |shot: &Value| if shot["module_id"] == RAILGUN_ID { 142.0 } else { 200.0 };
        assert!(shots.iter().all(|shot| shot["damage"] == damage(shot)), "{shots:?}");
        let (first, second) = (fired_s(&game.gun), fired_s(&game.second_gun));
        assert!(first[0] < 2.0 && second[0] >= 2.0, "{first:?} {second:?}");
        // From its second cycle on each gun fires soon after it can, long before the game tells what its last slug did.
        for (fired, cycle_s) in [(&first, 3.8), (&second, 4.5)] {
            let gaps: Vec<f64> = fired.windows(2).map(|pair| pair[1] - pair[0]).collect();
            assert!(gaps[1..].iter().all(|gap| (cycle_s..cycle_s + 0.3).contains(gap)), "{gaps:?}");
        }
        for gun in [&game.gun, &game.second_gun] {
            assert!(gun.as_ref().unwrap().offline_s.is_finite());
        }
        // Slugs that get there within 1.5 s of each other say that their hits cannot be told apart.
        let fired_ms = |shot: &Value| shot["fired_ms"].as_u64().unwrap();
        let mixed = |shot: &Value, other: &Value| {
            shot["mixed_with"].as_array().is_some_and(|mixed| mixed.contains(&json!(fired_ms(other))))
        };
        let mut pairs = 0;
        for (i, shot) in shots.iter().enumerate() {
            for other in &shots[i + 1..] {
                let apart_ms = fired_ms(shot).abs_diff(fired_ms(other));
                assert!(apart_ms > 1_000 || (mixed(shot, other) && mixed(other, shot)), "{shot} {other}");
                assert!(apart_ms < 2_000 || !(mixed(shot, other) || mixed(other, shot)), "{shot} {other}");
                pairs += usize::from(apart_ms < 1_000);
            }
        }
        assert!(pairs > 0, "{shots:?}");
    }

    /// Three Frail Mycenas that three slugs destroy, at which two guns fire about every 2 s while a slug takes some 4 s
    /// to tell what it did.
    fn three_to_destroy() -> LeapGame {
        let mut game = two_guns(&[[29_000.0, 0.0, 0.0], [0.0, 30_000.0, 0.0], [0.0, 0.0, 31_000.0]]);
        let second = game.second_gun.as_mut().unwrap();
        (second.damage, second.ready_s) = (142.0, 2.0);
        for npc in &mut game.npcs {
            (npc.hull, npc.seen_s) = (300.0, Some(-10.0));
        }
        game
    }

    /// How many of `shots` went to `id`.
    fn shots_at(shots: &[Value], id: &str) -> usize {
        shots.iter().filter(|shot| shot["target_ball_id"] == id).count()
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_turns_to_the_next_target_once_the_slugs_on_their_way_should_destroy_this_one() {
        let mut game = three_to_destroy();
        let (out, shots) = drill(&mut game, json!({"max_shots": 20, "max_kills": 3}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &out["ended"]), (&json!(3), &json!("enough targets destroyed")), "{out}");
        // The first kill shows what destroys one of the kind, and no slug more goes to the others.
        assert_eq!((shots_at(&shots, "npc-2"), shots_at(&shots, "npc-3")), (3, 3), "{shots:?}");
        // The first slug to the third left while the slug that destroyed the second was on its way.
        let mut second = shots.iter().filter(|shot| shot["target_ball_id"] == "npc-2");
        let killer = second.find(|shot| shot["kill"] == true).unwrap();
        let arrived_ms = killer["fired_ms"].as_f64().unwrap() + killer["lead_s"].as_f64().unwrap() * 1_000.0;
        let third = shots.iter().find(|shot| shot["target_ball_id"] == "npc-3").unwrap();
        assert!(third["fired_ms"].as_f64().unwrap() < arrived_ms, "{third} {killer}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_at_no_further_target_where_the_slugs_on_their_way_should_make_the_last_kill_that_it_wants() {
        let mut game = three_to_destroy();
        let fields = json!({"max_shots": 20, "kills_wanted": {"Frail Mycena": 2}});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &out["ended"]), (&json!(2), &json!("enough targets destroyed")), "{out}");
        assert_eq!((shots_at(&shots, "npc-2"), shots_at(&shots, "npc-3")), (3, 0), "{shots:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_no_gun_of_its_name_that_is_offline_and_only_the_one_that_it_names_by_module_id() {
        for (weapon, fired) in [(json!("Railgun"), (5, 0)), (json!(SECOND_RAILGUN_ID), (0, 5))] {
            let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
            if weapon == "Railgun" {
                game.second_gun.as_mut().unwrap().online_s = f64::INFINITY;
            }
            let other = |game: &LeapGame| {
                let gun = if fired.0 == 0 { &game.gun } else { &game.second_gun };
                gun.as_ref().map(|gun| (gun.online_s, gun.offline_s))
            };
            let was = other(&game);
            let (out, _) = drill(&mut game, json!({"weapon": weapon, "max_shots": 5}), RunOptions::default()).await;
            assert_eq!(out.unwrap()["guns"], 1, "{weapon}");
            assert_eq!((fired_s(&game.gun).len(), fired_s(&game.second_gun).len()), fired, "{weapon}");
            // The other gun stays as it was.
            assert_eq!(other(&game), was, "{weapon}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_takes_in_a_gun_of_its_name_that_comes_online_after_it_started() {
        // A mission switched the second gun on just before the drill, and the game shows it online 3 s later.
        let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
        game.second_gun.as_mut().unwrap().online_s = 3.0;
        let (out, _) = drill(&mut game, json!({"max_shots": 6}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["guns"], 2);
        let (first, second) = (fired_s(&game.gun), fired_s(&game.second_gun));
        assert!(!first.is_empty() && second.first() > Some(&3.0), "{first:?} {second:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_whose_second_gun_alone_is_online_fires_that_one_and_leaves_the_first_as_it_is() {
        let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
        game.gun.as_mut().unwrap().online_s = f64::INFINITY;
        let (out, _) = drill(&mut game, json!({"max_shots": 5}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["guns"], 1);
        assert_eq!((fired_s(&game.gun).len(), fired_s(&game.second_gun).len()), (0, 5));
        let first = game.gun.as_ref().unwrap();
        assert_eq!((first.online_s, first.offline_s), (f64::INFINITY, f64::INFINITY));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_on_with_the_guns_that_still_hold_charges_once_one_has_none_left() {
        let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
        (game.second_gun.as_mut().unwrap().loaded, game.second_gun.as_mut().unwrap().spare) = (1, 0);
        let (out, _) = drill(&mut game, json!({"max_shots": 5}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "all shots fired");
        assert_eq!((fired_s(&game.gun).len(), fired_s(&game.second_gun).len()), (4, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_loads_the_gun_that_the_game_tells_is_empty() {
        let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
        game.second_gun.as_mut().unwrap().loaded = 1;
        let (out, _) = drill(&mut game, json!({"max_shots": 4}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["shots_fired"], 4);
        assert_eq!([&game.gun, &game.second_gun].map(|gun| gun.as_ref().unwrap().loads), [0, 1]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_counts_the_hits_between_two_of_its_leaps_as_one_burst() {
        // The target comes on, and the drill leaps back from it between its shots.
        let mut game = range(&[[0.0, 20_000.0, 0.0]]);
        (game.npcs[0].velocity, game.npcs[0].hull) = ([0.0, -300.0, 0.0], 100_000.0);
        let (out, _) = drill(&mut game, json!({"max_shots": 6, "min_range_m": 15_000.0}), RunOptions::default()).await;
        let out = out.unwrap();
        let shots = fired_s(&game.gun);
        let between = game.engaged.iter().filter(|(at_s, _)| (shots[0]..shots[5]).contains(at_s)).count();
        let bursts = out["bursts"].as_array().unwrap();
        assert!(between > 0 && bursts.len() == between + 1, "{between} Leaps between shots: {out}");
        // Each burst ends where the next Leap begins.
        let fired_ms = |burst: &Value| burst["fired_ms"].as_u64().unwrap();
        let ends_ms = bursts.iter().map(|burst| fired_ms(burst) + (burst["span_s"].as_f64().unwrap() * 1e3) as u64);
        assert!(ends_ms.zip(&bursts[1..]).all(|(end, next)| end < fired_ms(next)), "{out}");
        let total = bursts.iter().map(|burst| (burst["shots"].as_u64().unwrap(), burst["damage"].as_array().unwrap().len()));
        assert_eq!(total.fold((0, 0), |sum, (shots, hits)| (sum.0 + shots, sum.1 + hits as u64)), (6, 6));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_ends_once_it_knows_that_its_last_target_is_destroyed() {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.npcs[0].hull = 250.0;
        // The shot that destroys the target is the last one loaded, so the weapon would cool down and load.
        game.gun.as_mut().unwrap().loaded = 2;
        let (out, shots) = drill(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["ended"], &out["kills"]), (&json!("enough targets destroyed"), &json!(1)), "{out}");
        assert_eq!((&shots[1]["kill"], &shots[1]["ready_s"]), (&json!(true), &Value::Null));
        let gun = game.gun.unwrap();
        let told_s = gun.told.iter().rfind(|(_, text)| text.ends_with("Railgun - Hits")).unwrap().0;
        assert!(game.time_s < told_s + 1.0, "ended {:.2} s after the game told of the hit", game.time_s - told_s);
        // It orders the load as the last slug leaves, but waits for nothing of it.
        assert!(gun.loads == 1 && game.time_s < gun.loaded_s, "{} loads", gun.loads);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_in_the_daemon_leaves_no_lock_or_shot_of_its_targets_to_escape_from() {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        // The target locks the ship and fires at it, for no damage.
        game.hits = vec![(3.0, 0.0)];
        let options = RunOptions { auto_escape: false, ..RunOptions::default() };
        let (out, shots) = drill(&mut game, json!({"max_shots": 2}), options).await;
        assert_eq!((&out.unwrap()["ended"], shots.len()), (&json!("all shots fired"), 2));
        let tells = game.signals.tells_of_hit() || game.signals.tells_of_lock();
        assert!(!tells, "the daemon's loop would escape after the drill");
    }

    #[tokio::test(start_paused = true)]
    async fn damage_since_its_start_ends_a_drill() {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        // The first is older than the drill.
        game.hits = vec![(0.0, 45.0), (13.0, 30.0)];
        game.npcs[0].locks_s = 0.0;
        let (out, shots) = drill(&mut game, json!({"max_shots": 20}), RunOptions::default()).await;
        let err = format!("{:#}", out.unwrap_err());
        assert!(err.contains("hull damage increased from 45.0 to 75.0"), "{err}");
        assert_eq!(shots.len(), 2, "{err}");
        assert_eq!(shots[0]["hit"], true, "{shots:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_lock_by_a_target_ends_a_drill_only_when_the_mission_says_so() {
        for (break_on_lock, ends) in [(false, false), (true, true)] {
            let mut game = range(&[[0.0, 14_000.0, 0.0]]);
            game.npcs[0].locks_s = 5.0;
            let fields = json!({"max_shots": 3, "break_on_lock": break_on_lock});
            let (out, _) = drill(&mut game, fields, RunOptions::default()).await;
            assert_eq!(out.is_err(), ends, "{out:?}");
        }
        let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 20_000.0, 0.0]]);
        (game.npcs[1].kind, game.npcs[1].locks_s) = ("Heavy Watcher", 5.0);
        let (out, _) = drill(&mut game, json!({"max_shots": 3}), RunOptions::default()).await;
        assert!(format!("{:#}", out.unwrap_err()).contains("Heavy Watcher"), "locked by another ship");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_does_not_shoot_past_a_player() {
        for (place, shoots) in [
            ([300.0, 9_000.0, 0.0], false),
            ([0.0, 30_000.0, 400.0], false),
            ([9_000.0, 9_000.0, 0.0], true),
            ([0.0, -9_000.0, 0.0], true),
        ] {
            let mut game = range(&[[0.0, 14_000.0, 0.0]]);
            game.players = vec![("Bystander", add(SHIP, place), [0.0; 3])];
            let limits = SafetyLimits { parked_ok: true, parked_ok_limit: Some(12), ..SafetyLimits::default() };
            let options = RunOptions { limits, ..RunOptions::default() };
            let (out, _) = drill(&mut game, json!({"max_shots": 1}), options).await;
            assert_eq!(out.is_ok(), shoots, "{place:?}: {out:?}");
            if !shoots {
                let err = format!("{:#}", out.unwrap_err());
                assert!(err.contains("player ship is near the line of fire"), "{err}");
            }
        }
    }

    /// Puts the player `who` at `place` as seen from the ship, flying with `velocity`. Mate is a member of the ship's
    /// tribe. Returns limits under which the drill goes on with a stranger in view.
    fn among(game: &mut LeapGame, who: &'static str, place: Vec3, velocity: Vec3) -> RunOptions {
        game.players = vec![(who, add(SHIP, place), velocity)];
        game.tribe = Some(vec!["Mate"]);
        let limits = SafetyLimits { parked_ok: true, parked_ok_limit: Some(12), ..SafetyLimits::default() };
        RunOptions { limits, ..RunOptions::default() }
    }

    /// A drill that holds its fire for a friend, which it would do without end while the friend stayed in its line.
    async fn held<T>(drill: impl Future<Output = T>) -> T {
        tokio::time::timeout(Duration::from_secs(600), drill).await.expect("the drill went on for 10 minutes")
    }

    /// How near the player `who` came to the line of any slug, at the time it was fired.
    fn nearest_to_shots(game: &LeapGame, who: &str) -> f64 {
        let (_, start, velocity) = game.players.iter().find(|(name, ..)| *name == who).unwrap();
        let shots = game.gun.as_ref().unwrap().shots.iter();
        let off = shots.map(|(at_s, aim, from)| {
            let there = add(*start, scale(*velocity, *at_s));
            let along_m = dot(sub(there, *from), *aim).clamp(0.0, SLUG_REACH_M);
            norm(sub(there, add(*from, scale(*aim, along_m))))
        });
        off.fold(f64::INFINITY, f64::min)
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_friend_may_stand_within_abort_other_m_of_a_drill() {
        let locks: Change = |game| game.attackers = vec!["Mate"];
        for (who, then, ends) in [
            ("Mate", None, None),
            ("Pal", None, Some("Assembly within 60 km")),
            // One who locks the ship is no friend, and the ship gets away from them.
            ("Mate", Some(locks), Some("aborted during kite_drill: Mate (20.0 km) is attacking your ship")),
        ] {
            let mut game = range(&[[0.0, 14_000.0, 0.0]]);
            let options = among(&mut game, who, [20_000.0, 0.0, 0.0], [0.0; 3]);
            game.later = then.into_iter().map(|then| (0.0, then)).collect();
            let fields = json!({"max_shots": 2, "abort_other_m": 60_000.0});
            let (out, shots) = drill(&mut game, fields, options).await;
            assert_eq!(shots.len(), if ends.is_some() { 0 } else { 2 }, "{who}: {out:?}");
            if let Some(why) = ends {
                let err = format!("{:#}", out.unwrap_err());
                assert!(err.contains(why), "{who}: {err}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_friend_does_not_hold_up_a_drill_that_moves_up() {
        // The target is out of reach, and the other ship 6 km from where the drill would shoot from.
        for (who, moves) in [("Mate", true), ("Pal", false)] {
            let mut game = range(&[[49_000.0, 0.0, 0.0]]);
            game.npcs[0].seen_s = Some(-10.0);
            let options = among(&mut game, who, [30_000.0, 5_000.0, 0.0], [0.0; 3]);
            let fields = json!({"max_shots": 1, "max_range_m": 35_000.0, "hop_trigger_m": 9_000.0});
            let (out, shots) = drill(&mut game, fields, options).await;
            assert_eq!(shots.len(), usize::from(moves), "{who}: {out:?}");
            assert_eq!(norm(sub(game.position, SHIP)) > 10_000.0, moves, "{who}: {out:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_shoots_past_no_friend_and_turns_to_a_target_clear_of_them() {
        // A member of the tribe stands in the line of fire to the nearest target.
        let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, -16_000.0, 0.0]]);
        let options = among(&mut game, "Mate", [300.0, 9_000.0, 0.0], [0.0; 3]);
        let (out, shots) = held(drill(&mut game, json!({"max_shots": 3}), options)).await;
        let out = out.unwrap();
        assert!(shots.len() == 3 && shots.iter().all(|shot| shot["target_ball_id"] == "npc-2"), "{shots:?}");
        assert!(out["held_for_friends"].as_u64() >= Some(1), "{out}");
        let off_m = nearest_to_shots(&game, "Mate");
        assert!(off_m > 8_000.0, "a slug passed {off_m:.0} m from the friend");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_no_slug_where_a_friend_that_circles_across_its_line_of_fire_will_be_as_the_slug_passes() {
        // A friend circles 1.5 km round a point 5 km out on the line to the target at 2 km/s, across the line twice in
        // each 4.7 s, and flies 0.9 to 1.6 km while a slug gets to it, from each twelfth of its circle in turn.
        for twelfth in 0..12 {
            let (sin, cos) = (f64::from(twelfth) * std::f64::consts::PI / 6.0).sin_cos();
            let mut game = range(&[[0.0, 14_000.0, 0.0]]);
            let options = among(&mut game, "Mate", [0.0; 3], [0.0; 3]);
            // Orders reach the ship within 5 ms, so that a slug leaves some 0.08 s after its order, as in the game.
            (game.players, game.order_s) = (Vec::new(), 0.005);
            let mut mate = Npc::new("mate-1", "Assembly", add(SHIP, [1_500.0 * cos, 5_000.0 + 1_500.0 * sin, 0.0]));
            (mate.velocity, mate.turns) = ([-2_000.0 * sin, 2_000.0 * cos, 0.0], [0.0, 0.0, 2.0 / 1.5]);
            (mate.pilot, mate.hull) = (Some("Mate"), 1e9);
            game.npcs.push(mate);
            let (out, shots, _) = held(drill_and_log(&mut game, json!({"max_shots": 6}), options)).await;
            assert_eq!((out.unwrap()["ended"].clone(), shots.len()), (json!("all shots fired"), 6), "twelfth {twelfth}");
            let mate = game.npcs.iter().find(|npc| npc.id == "mate-1").unwrap();
            let passed_m = nearest_pass(&game, "mate-1");
            assert!(mate.hull == 1e9 && passed_m > 200.0, "twelfth {twelfth}: a slug passed {passed_m:.0} m from the friend");
        }
    }

    /// How near any slug came to the ship `id` of the game while it flew, as far as it reaches.
    fn nearest_pass(game: &LeapGame, id: &str) -> f64 {
        let flights = &game.gun.as_ref().unwrap().flights;
        let passes = flights.iter().flat_map(|&(left_s, from, velocity)| {
            (0..=5_625).map(move |ms| {
                let flown_s = f64::from(ms) / 1_000.0;
                norm(sub(add(from, scale(velocity, flown_s)), game.ship_at(id, left_s + flown_s).unwrap()))
            })
        });
        passes.fold(f64::INFINITY, f64::min)
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_aims_each_slug_by_a_look_taken_right_before_its_order_also_beside_friends() {
        // Four friends stand within the slugs' reach, far from the line, and each check of the line asks where they are.
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let options = among(&mut game, "Mate", [20_000.0, 0.0, 0.0], [0.0; 3]);
        let friends = ["Mate", "Mate 2", "Mate 3", "Mate 4"];
        let place = |n: f64| add(SHIP, [20_000.0, 0.0, 5_000.0 * n]);
        game.players = friends.iter().zip(1..).map(|(who, n)| (*who, place(f64::from(n)), [0.0; 3])).collect();
        game.tribe = Some(friends.to_vec());
        let (out, shots, _) = drill_and_log(&mut game, json!({"max_shots": 3}), options).await;
        out.unwrap();
        let ages: Vec<f64> = shots.iter().map(|shot| shot["look_age_s"].as_f64().unwrap()).collect();
        assert!(ages.len() == 3 && ages.iter().all(|age_s| *age_s < 0.04), "{ages:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_at_no_target_behind_a_rock_and_turns_to_one_with_a_clear_line() {
        let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]));
        game.others = vec![("rock-2", add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0)];
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
        assert!(!shots.is_empty() && shots.iter().all(|shot| shot["target_ball_id"] == "npc-2"), "{shots:?}");
        let blocked = decisions(&log, "drill_line_blocked");
        assert_eq!((&blocked[0]["target_ball_id"], &blocked[0]["by"]), (&json!("npc-1"), &json!("Rock 6.0 km away")));
        assert!(decisions(&log, "drill_goes_round").is_empty());
    }

    /// The game with targets that two hits destroy.
    fn weak(mut game: LeapGame) -> LeapGame {
        for npc in &mut game.npcs {
            npc.hull = 250.0;
        }
        game
    }

    /// How close to the centre of the rock `rock` the way of each slug of the game's gun at `target` passes.
    fn shots_past(game: &LeapGame, rock: (Vec3, f64), target: Vec3) -> Vec<f64> {
        let shots = &game.gun.as_ref().unwrap().shots;
        let past = |from: Vec3| {
            let line = normalize(sub(target, from)).unwrap();
            let to = sub(rock.0, from);
            norm(sub(to, scale(line, dot(to, line))))
        };
        shots.iter().map(|shot| past(shot.2)).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_leaps_round_its_target_at_the_same_distance_until_a_rock_no_longer_blocks_the_line() {
        // The rock is as wide as the ship stands from it, and the first place round it clears the line.
        let (target, rock) = (add(SHIP, [0.0, 14_000.0, 0.0]), (add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0));
        let mut game = weak(range(&[[0.0, 14_000.0, 0.0]]));
        game.others = vec![("rock-2", rock.0, rock.1)];
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
        let round = decisions(&log, "drill_goes_round");
        assert_eq!(round.len(), 1, "{round:?}");
        let point = parse_vec3(&round[0]["point"]).unwrap();
        assert!((norm(sub(point, target)) - 14_000.0).abs() < 1.0, "{point:?}");
        assert!(!shots.is_empty());
        assert!(shots_past(&game, rock, target).iter().all(|past_m| *past_m > 2_000.0), "{:?}", shots_past(&game, rock, target));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_ends_once_the_line_to_its_target_stays_blocked_after_going_round_three_times() {
        // The target stands inside a rock, which is in the line from every place round it.
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let (rock, rock_m) = (add(SHIP, [0.0, 10_000.0, 0.0]), 5_000.0);
        game.others = vec![("rock-2", rock, rock_m)];
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
        let ended = format!("{:#}", out.unwrap_err());
        // How far the rock is along the line to the target from where the ship has come to after going round.
        let way = normalize(sub(add(SHIP, [0.0, 14_000.0, 0.0]), game.position)).unwrap();
        let (level, off) = (dot(sub(rock, game.position), way), norm(sub(rock, game.position)));
        let rock_km = (level - (rock_m * rock_m - off * off + level * level).sqrt()) / 1000.0;
        let km = ended.strip_prefix("kite_drill fired 0 shots: line blocked by Rock ").and_then(|rest| rest.strip_suffix(" km away"));
        assert!(km.and_then(|km| km.parse::<f64>().ok()).is_some_and(|km| (km - rock_km).abs() < 0.2), "{ended}, {rock_km:.1} km");
        // Each Leap round stops a little short, and the next goes on from there.
        let target = add(SHIP, [0.0, 14_000.0, 0.0]);
        let round_deg = dot(normalize(sub(SHIP, target)).unwrap(), normalize(sub(game.position, target)).unwrap()).acos().to_degrees();
        assert!(round_deg > 50.0, "{round_deg:.0} degrees round");
        assert!(shots.is_empty(), "{shots:?}");
        assert_eq!(decisions(&log, "drill_goes_round").len(), 3);
        let refused = decisions(&log, "drill_cannot_go_round");
        assert_eq!(refused[0]["why"], "it went round 3 times since a slug last hit");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_takes_two_slugs_that_should_have_met_the_target_and_hit_nothing_for_a_blocked_line() {
        // A wall that no look shows stands in the line to the nearer target.
        let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]));
        game.gun.as_mut().unwrap().walls = vec![(add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0)];
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
        let to: Vec<_> = shots.iter().map(|shot| shot["target_ball_id"].as_str().unwrap()).collect();
        assert!(to.len() > 2 && to[..2] == ["npc-1", "npc-1"] && to[2..].iter().all(|id| *id == "npc-2"), "{to:?}");
        assert!(shots[..2].iter().all(|shot| shot["hit"] == false && shot["miss_m"].as_f64() < Some(MET_M)), "{shots:?}");
        let blocked = decisions(&log, "drill_line_blocked");
        assert_eq!((blocked.len(), &blocked[0]["target_ball_id"]), (1, &json!("npc-1")), "{blocked:?}");
        // The cast quote along the line saw nothing in the way either.
        let quoted = decisions(&log, "drill_line_quoted");
        assert_eq!((&quoted[0]["target_ball_id"], &quoted[0]["arrival"], &quoted[0]["in_doubt"]), (&json!("npc-1"), &json!(1.0), &json!(false)));
    }

    /// A game whose ship flies by the rules of flight that the helm of a drill that moves flies by, in manual flight.
    fn by_rules(mut game: LeapGame) -> LeapGame {
        let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
        game.flyer = helm::flyer(&stats, game.leap_mps);
        game
    }

    #[tokio::test(start_paused = true)]
    async fn both_guns_hit_a_ship_that_crosses_close_by_while_the_drill_closes_in_on_it() {
        // Both Railguns, while the ship closes in from 20 km to 15 km by its moves, at a ship that crosses at 40 m/s, as a
        // Frail Mycena flies, or at 150 m/s.
        for crossing_mps in [40.0, 150.0] {
            let mut game = by_rules(two_guns(&[[0.0, 0.0, 20_000.0]]));
            let target = &mut game.npcs[0];
            (target.velocity, target.hull, target.seen_s) = ([crossing_mps, 0.0, 0.0], 100_000.0, Some(-10.0));
            game.order_s = 0.005;
            for gun in [&mut game.gun, &mut game.second_gun] {
                gun.as_mut().unwrap().loaded = 20;
            }
            let moves = json!(["when distance > 16 km: close to 15 km", "otherwise: hold"]);
            let fields = json!({"max_shots": 8, "max_range_m": 42_000.0, "moves": moves});
            let (out, shots, _) = drill_and_log(&mut game, fields, RunOptions::default()).await;
            assert_eq!(out.unwrap()["ended"], "all shots fired", "{crossing_mps} m/s");
            let mut guns: Vec<String> = shots.iter().map(|shot| shot["module_id"].to_string()).collect();
            guns.sort();
            guns.dedup();
            let how = |key: &str| shots.iter().map(|shot| shot[key].as_f64().unwrap_or(f64::NAN).round()).collect::<Vec<_>>();
            let (ranges, speeds, misses) = (how("range_m"), how("ship_mps"), how("miss_m"));
            assert_eq!(guns.len(), 2, "{crossing_mps} m/s: {guns:?}");
            assert!(shots.iter().all(|shot| shot["hit"] == true), "{crossing_mps} m/s: {ranges:?} {speeds:?} {misses:?}");
            // Some of them while the ship moves fast after a Leap.
            assert!(speeds.iter().any(|mps| *mps > 100.0), "{crossing_mps} m/s: {speeds:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_moves_round_one_feral_and_hits_it_while_no_leap_is_on() {
        // The game panics at a slug fired during a Leap. The last is the rule that the simulator found best for a new ship.
        let circle = json!(["otherwise: keep 2 km, circle"]);
        let side = json!(["otherwise: keep 10 km, jump 0.25 s every 1 s"]);
        let closes = json!(["when distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s", "otherwise: hold, jump 0.25 s every 1 s"]);
        for (moves, distances_m) in [(circle, 2_500.0..7_500.0), (side, 9_000.0..14_000.0), (closes, 4_000.0..8_000.0)] {
            // A slug leaves 0.075 s after the order is sent, as in the game, where the test game answers the order first.
            let mut game = by_rules(range(&[[0.0, 0.0, 10_000.0]]));
            game.order_s = 0.005;
            let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4, "moves": moves}), RunOptions::default()).await;
            let out = out.unwrap();
            assert_eq!(out["ended"], "all shots fired", "{moves}: {out}");
            let speeds: Vec<f64> = shots.iter().map(|shot| shot["ship_mps"].as_f64().unwrap()).collect();
            let misses: Vec<f64> = shots.iter().map(|shot| shot["miss_m"].as_f64().unwrap_or(-1.0)).collect();
            assert!(shots.len() == 4 && shots.iter().all(|shot| shot["hit"] == true), "{moves}: {speeds:.0?} {misses:.0?}");
            assert!(speeds.iter().any(|mps| *mps > 300.0), "{moves}: {speeds:.0?}");
            let moved = decisions(&log, "drill_moved");
            assert_eq!(moved.len(), 1, "{moves}");
            let median_m = moved[0]["distance_m"]["median"].as_f64().unwrap();
            assert!(distances_m.contains(&median_m) && moved[0]["leaps"].as_u64() > Some(2), "{moves}: {}", moved[0]);
            assert!(moved[0]["leap_share"].as_f64().is_some_and(|share| share > 0.05), "{moves}: {}", moved[0]);
            // Each line gave the order for a while, and the drill ends where the second holds.
            let lines = moves.as_array().unwrap().len();
            let rule_looks: Vec<u64> = moved[0]["rule_looks"].as_array().unwrap().iter().filter_map(Value::as_u64).collect();
            assert!(rule_looks.len() == lines + 1 && rule_looks[..lines].iter().all(|looks| *looks > 4), "{moves}: {rule_looks:?}");
            assert!(lines == 1 || moved[0]["distance_m"]["last"].as_f64() < Some(4_500.0), "{moves}: {}", moved[0]);
            // It has let go of the ship.
            assert!(game.assisted && (game.pitch, game.yaw) == (0.0, 0.0) && !game.leaping(), "{moves}");
            // Each look at the target is logged, four a second, with where the target and the ship were and how they moved.
            let looks = decisions(&log, "drill_look");
            let at_s = |look: &Value| look["at_ms"].as_f64().unwrap() / 1e3;
            let (first, last) = (looks[0], looks[looks.len() - 1]);
            let span_s = at_s(last) - at_s(first);
            assert!(span_s > 5.0 && looks.len() as f64 >= 3.0 * span_s, "{moves}: {} looks in {span_s:.1} s", looks.len());
            assert!(looks.windows(2).all(|pair| at_s(pair[0]) <= at_s(pair[1])), "{moves}");
            assert_eq!(first["distance_m"], 10_000.0, "{first}");
            let place = |look: &Value, key: &str| parse_vec3(&look[key]).unwrap();
            for look in &looks {
                assert_eq!((&look["target_ball_id"], &look["target"]), (&json!("npc-1"), &first["target"]), "{look}");
                let apart_m = norm(sub(place(look, "target"), place(look, "ship")));
                assert!((apart_m - look["distance_m"].as_f64().unwrap()).abs() <= 1.0, "{look}");
                // The feral stands still.
                assert!(look["target_mps"].as_f64().is_none_or(|mps| mps < 1.0), "{look}");
            }
            assert!(looks.iter().any(|look| look["target_mps"].is_f64()), "{moves}");
            assert!(looks.iter().any(|look| norm(place(look, "ship_velocity")) > 300.0), "{moves}");
            // And when the first slug went, and the first that hit.
            let summary = &decisions(&log, "drill_summary")[0];
            let fired = |hit: bool| shots.iter().filter(|shot| !hit || shot["hit"] == true).filter_map(|shot| shot["fired_ms"].as_u64()).min();
            assert_eq!((summary["first_shot_ms"].as_u64(), summary["first_hit_ms"].as_u64()), (fired(false), fired(true)), "{summary}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_no_slug_through_a_slug_blocker_of_the_overlay_while_it_holds() {
        // It stands in the line to the nearer target.
        let wall = (add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0);
        for (until_s, first) in [(None, "npc-2"), (Some(1), "npc-1")] {
            let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]));
            let blocker = AvoidZone { name: "Wall".into(), solar_system_id: None, position: wall.0, radius_m: wall.1 };
            let overlay = LocalOverlay { slug_blockers: vec![blocker], slug_blockers_until_s: until_s, ..LocalOverlay::default() };
            let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::by(overlay)).await;
            assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
            assert_eq!((&shots[0]["target_ball_id"], &shots[0]["hit"]), (&json!(first), &json!(true)), "{until_s:?}: {shots:?}");
            let blocked = decisions(&log, "drill_line_blocked");
            let by: Vec<_> = blocked.iter().map(|left| (left["target_ball_id"].clone(), left["by"].clone())).collect();
            let wanted = if until_s.is_none() { vec![(json!("npc-1"), json!("\"Wall\", which stops slugs"))] } else { vec![] };
            assert_eq!(by, wanted, "{until_s:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_one_slug_along_a_line_that_a_cast_quote_doubts_and_leaves_the_targets_within_15_km_when_it_hits_nothing() {
        // A wall that no look shows, but a cast quote does, stands in the line to the nearest target. The next stands
        // 5 km from that one with a clear line, and the third 24 km.
        let mut game = weak(range(&[[0.0, 14_000.0, 0.0], [5_000.0, 14_000.0, 0.0], [0.0, 0.0, -20_000.0]]));
        game.gun.as_mut().unwrap().walls = vec![(add(SHIP, [0.0, 7_000.0, 0.0]), 1_000.0)];
        game.quotes_walls = true;
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
        let to: Vec<_> = shots.iter().map(|shot| shot["target_ball_id"].as_str().unwrap()).collect();
        assert!(to.len() > 1 && to[0] == "npc-1" && to[1..].iter().all(|id| *id == "npc-3"), "{to:?}");
        assert!(shots[0]["hit"] == false && shots[0]["miss_m"].as_f64() < Some(MET_M), "{shots:?}");
        let quoted = decisions(&log, "drill_line_quoted");
        let doubts: Vec<_> = quoted.iter().map(|quote| (quote["target_ball_id"].clone(), quote["in_doubt"].clone())).collect();
        assert_eq!(doubts, [(json!("npc-1"), json!(true)), (json!("npc-3"), json!(false))], "{quoted:?}");
        let blocked: Vec<_> = decisions(&log, "drill_line_blocked").iter().map(|left| left["by"].clone()).collect();
        let by = ["what no look shows: a slug that should have met the target hit nothing", "what kept a slug from the Frail Mycena 5000 m away"];
        assert_eq!(blocked, by.map(|by| json!(by)));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_leaves_the_targets_beside_one_that_its_slugs_could_not_meet_and_goes_round_them_three_times_at_most() {
        // Five targets stand within 1 km of each other inside a wall that no look shows, which no slug gets through from
        // anywhere.
        let mut game = range(&[
            [0.0, 14_000.0, 0.0],
            [300.0, 14_200.0, 0.0],
            [-400.0, 13_800.0, 200.0],
            [200.0, 14_100.0, -500.0],
            [-100.0, 14_300.0, 300.0],
        ]);
        game.gun.as_mut().unwrap().walls = vec![(add(SHIP, [0.0, 14_000.0, 0.0]), 800.0)];
        let (out, _, log) = drill_and_log(&mut game, json!({"max_shots": 40}), RunOptions::default()).await;
        let out = out.unwrap();
        // Two slugs from where the ship stood, and three from each of three places round, after which it goes round no
        // more. The first of those three leaves while the ship still coasts from its Leap, and passes farther from the
        // target than a slug that is sure to meet it.
        assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(11), &json!(0)), "{out}");
        assert_eq!(out["ended"], "line blocked by what no look shows: 2 slugs that should have met the target hit nothing");
        let blocked = decisions(&log, "drill_line_blocked");
        let beside = blocked.iter().filter(|left| left["by"].as_str().unwrap().starts_with("what kept 2 slugs from the"));
        assert_eq!((blocked.len(), beside.count()), (4 * 5, 4 * 4), "{blocked:?}");
        assert_eq!(decisions(&log, "drill_goes_round").len(), 3);
        let refused = decisions(&log, "drill_cannot_go_round");
        assert_eq!(refused[0]["why"], "it went round 3 times since a slug last hit");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_ends_at_its_next_look_once_another_mission_that_needs_the_ship_is_put_on_the_stack() {
        use crate::mission::declared;
        use crate::stack::{StackFile, save_stack_file};
        let dir = tempfile::tempdir().unwrap();
        let stack = dir.path().join("stack.toml");
        let missions = [
            ("drill", r#"{"do": "kite_drill"}"#),
            ("print", r#"{"do": "craft", "module": "Emergency Printer", "recipe_id": 68, "runs": 2}"#),
            ("next", r#"{"do": "travel", "point": [20000, 0, 0]}"#),
        ];
        for (id, step) in missions {
            std::fs::write(dir.path().join(format!("{id}.json")), declared(&format!("[{step}]"))).unwrap();
        }
        let entry = |id: &str| StackFileEntry { id: id.into(), priority: 1, path: format!("{id}.json"), params: BTreeMap::new() };
        let save = |ids: &[&str]| save_stack_file(&stack, &StackFile { format: 1, missions: ids.iter().map(|id| entry(id)).collect() });
        save(&["drill"]).unwrap();
        let options = RunOptions { stack_file: Some(stack.clone()), active_goal_id: Some("drill".into()), ..RunOptions::default() };
        // A mission that only works the machines comes at 20 s, and one that flies at 40 s.
        let stacks = async {
            tokio::time::sleep(Duration::from_secs(20)).await;
            save(&["drill", "print"]).unwrap();
            tokio::time::sleep(Duration::from_secs(20)).await;
            save(&["drill", "print", "next"]).unwrap();
        };
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let ((out, _), ()) = tokio::join!(drill(&mut game, json!({"max_shots": 40}), options), stacks);
        assert_eq!(out.unwrap()["ended"], "mission \"next\" was put on the stack");
        let fired_s: Vec<f64> = game.gun.unwrap().shots.iter().map(|shot| shot.0).collect();
        assert!(fired_s.iter().any(|at_s| *at_s > 30.0) && fired_s.iter().all(|at_s| *at_s < 41.5), "{fired_s:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_rock_behind_the_target_holds_no_slug_of_a_drill() {
        let mut game = weak(range(&[[0.0, 14_000.0, 0.0]]));
        game.others = vec![("rock-2", add(SHIP, [0.0, 20_000.0, 0.0]), 3_000.0)];
        let (out, _, log) = drill_and_log(&mut game, json!({"max_kills": 1}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["ended"], "enough targets destroyed");
        assert!(decisions(&log, "drill_line_blocked").is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_holds_its_fire_while_a_friend_stands_in_the_line_to_its_only_target() {
        // The friend flies out of the line at 10 m/s, and is clear of it by the margin for a ship at cruise speed
        // after some 50 s.
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        let options = among(&mut game, "Mate", [0.0, 9_000.0, 0.0], [10.0, 0.0, 0.0]);
        let (out, shots) = held(drill(&mut game, json!({"max_shots": 2}), options)).await;
        let out = out.unwrap();
        let first_s = game.gun.as_ref().unwrap().shots.first().map(|shot| shot.0);
        assert!(shots.len() == 2 && first_s > Some(50.0), "first shot at {first_s:?} s: {out}");
        assert!(out["held_for_friends"].as_u64() > Some(10), "{out}");
        let off_m = nearest_to_shots(&game, "Mate");
        assert!(off_m > 500.0, "a slug passed {off_m:.0} m from the friend");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_leaps_away_from_a_target_only_to_keep_the_distance_the_mission_gives() {
        for (fields, leaps) in [
            (json!({"min_range_m": 20_000.0}), true),
            (json!({"min_range_m": 38_500.0, "hop_trigger_m": 20_000.0}), true),
            (json!({"min_range_m": 20_000.0, "leap_backoff": false}), false),
            (json!({"min_range_m": 8_000.0}), false),
        ] {
            let mut game = range(&[[0.0, 14_000.0, 0.0]]);
            let (out, shots) = drill(&mut game, fields.clone(), RunOptions::default()).await;
            let out = out.unwrap();
            assert_eq!((&out["shots_fired"], &out["hits"]), (&json!(5), &json!(5)), "{fields}: {shots:?}");
            assert_eq!((game.engaged.len(), &out["leap_pulses"]), (usize::from(leaps), &json!(usize::from(leaps))));
            let ranges = shots.iter().map(|shot| shot["range_m"].as_f64().unwrap());
            let within = if leaps { 21_500.0..30_000.0 } else { 13_900.0..14_100.0 };
            assert!(ranges.clone().all(|m| within.contains(&m)), "{fields}: {:?}", ranges.collect::<Vec<_>>());
            assert!(shots.iter().all(|shot| shot["ship_mps"].as_f64().unwrap() < CRUISE_MPS));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_moves_up_to_a_target_that_the_game_lists_out_of_reach() {
        // Another ship 40 km away stays 44 km from where the drill shoots from.
        let mut game = range(&[[49_000.0, 0.0, 0.0], [0.0, 0.0, 40_000.0]]);
        game.npcs[1].kind = "Heavy Watcher";
        // The game listed them when they were nearer, before the drill.
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        let fields = json!({"max_shots": 1, "hop_trigger_m": 9_000.0, "max_range_m": 35_000.0});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((shots.len(), &shots[0]["hit"]), (1, &json!(true)), "{out}");
        let from_m = out["moved_up_from_m"].as_f64().unwrap();
        assert!((from_m - 49_000.0).abs() < 100.0, "moved up from {from_m:.0} m");
        // It shoots from the far edge of its reach of 35 km.
        let range_m = shots[0]["range_m"].as_f64().unwrap();
        assert!((29_000.0..35_000.0).contains(&range_m), "shot from {range_m:.0} m");
    }

    /// A drill that sets out for a target 80 km away some 9 s after it began, and leaps from 14 s on, while another ship
    /// `comes` into view at 9.5 s, which the game lists 4.8 s later. Returns how it ended, its shots and log, and how
    /// far from the target it came to rest.
    async fn moves_up_as_one(comes: Change) -> (Value, Vec<Value>, Vec<Value>, f64) {
        let mut game = range(&[[80_000.0, 0.0, 0.0]]);
        (game.npcs[0].seen_s, game.later) = (Some(-10.0), vec![(9.5, comes)]);
        let fields = json!({"max_shots": 1, "hop_trigger_m": 9_000.0});
        let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        let from_m = norm(sub(add(SHIP, [80_000.0, 0.0, 0.0]), game.position));
        (out.unwrap(), shots, log, from_m)
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_moves_up_goes_on_where_the_game_lists_another_ship_of_the_kinds_that_it_shoots_at() {
        let comes: Change = |game| game.npcs.push(Npc::new("npc-8", "Frail Mycena", add(SHIP, [15_000.0, 25_000.0, 0.0])));
        let (out, shots, log, from_m) = moves_up_as_one(comes).await;
        assert!(decisions(&log, "travel_stopped_short").is_empty(), "{out}");
        assert!(from_m < 45_000.0 && shots.len() == 1, "came to rest {from_m:.0} m from the target it moved up to");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_stops_short_where_the_game_lists_a_ship_of_another_kind_on_the_way_and_then_moves_up_anew() {
        // 48 km from where the drill shoots from.
        let comes: Change = |game| game.npcs.push(Npc::new("npc-8", "Heavy Watcher", add(SHIP, [0.0, -25_000.0, 0.0])));
        let (out, shots, log, from_m) = moves_up_as_one(comes).await;
        let (stops, moves) = (decisions(&log, "travel_stopped_short"), decisions(&log, "drill_moves_up"));
        assert_eq!((stops.len(), moves.len()), (1, 2), "{out}");
        assert_eq!(shots[0]["target_ball_id"], json!("npc-1"));
        assert!(from_m < 45_000.0, "came to rest {from_m:.0} m from the target it moved up to");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_finds_no_place_to_move_up_to_says_why() {
        // It wants a Frail Mycena 49 km away, and of the Ostler beside where it would shoot from no kill.
        let mut game = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0]]);
        game.npcs[1].kind = "Ostler";
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        let fields = json!({"kills_wanted": {"Frail Mycena": 1}, "max_range_m": 35_000.0, "hop_trigger_m": 9_000.0});
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert!(format!("{:#}", out.unwrap_err()).contains(NO_TARGET));
        let why = json!("Ostler stands 13.0 km from where it would shoot from");
        let refused = json!({"target_ball_id": "npc-1", "type_name": "Frail Mycena", "from_m": 49_000.0, "why": why});
        assert_eq!(decisions(&log, "drill_cannot_move_up"), [&json!({"targets": [refused]})]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_does_not_leap_back_says_once_that_it_does_not_move_up_either() {
        // Two that it wants 53 km away, which it watches for 60 s.
        let mut game = range(&[[53_000.0, 0.0, 0.0], [53_000.0, 2_000.0, 0.0]]);
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        let fields = json!({"max_shots": 1, "move_up_m": 90_000.0, "watch_s": 60.0});
        let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert!(shots.is_empty() && format!("{:#}", out.unwrap_err()).contains(NO_TARGET));
        let why = "it moves up only where it leaps back from a close target, as hop_trigger_m or min_range_m asks unless \
                   leap_backoff is false";
        assert_eq!(decisions(&log, "drill_cannot_move_up"), [&json!({"why": why, "targets": 2})]);
    }

    /// Two targets some 14 km away, which one slug destroys each and the game lists for `dying_s` after that slug.
    fn dying(game: &mut LeapGame, dying_s: f64) {
        for npc in &mut game.npcs {
            (npc.hull, npc.dying_s) = (100.0, dying_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_no_slug_at_a_target_that_the_game_stopped_listing_during_its_leap_across() {
        // The first flies on at 25 m/s for 2 s after the slug that destroys it, as a Frail Mycena did, and the game then
        // answers a look at it with where it was last. The drill leaps across the line meanwhile, and the second gun is
        // ready when the Leap is over, but the drill has not read the list since it aimed the first slug.
        let mut game = two_guns(&[[0.0, 14_000.0, 0.0], [2_000.0, 14_000.0, 0.0]]);
        dying(&mut game, 0.5);
        (game.npcs[0].velocity, game.npcs[0].dying_s) = ([25.0, 0.0, 0.0], 2.0);
        // The game takes an order as fast as an order to fire, so that the slug leaves as soon after the aim as in the
        // game.
        game.order_s = 0.02;
        let fields = json!({"max_shots": 3, "max_kills": 2, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        let targets: Vec<_> = shots.iter().map(|shot| (shot["target_ball_id"].clone(), shot["kill"].clone())).collect();
        assert_eq!(targets, [(json!("npc-1"), json!(true)), (json!("npc-2"), json!(true))], "{out}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_counts_a_kill_that_the_game_shows_only_after_the_drill_has_judged_the_slug() {
        // The game tells of each hit 0.2 s after it and lists the target for 1 s more, which is all before the gun is ready.
        let mut game = range(&[[0.0, 14_000.0, 0.0], [2_000.0, 14_000.0, 0.0]]);
        dying(&mut game, 1.0);
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4, "max_kills": 2}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &out["shots_fired"]), (&json!(2), &json!(2)), "{out}");
        assert!(shots.iter().all(|shot| shot["kill"] == true), "{shots:?}");
        assert!(decisions(&log, "drill_kill").is_empty());
        // Listed until after the drill has logged the slug, the target may take another, and the kill goes to the one
        // that hit.
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        dying(&mut game, 3.0);
        let (out, shots, log) = drill_and_log(&mut game, json!({"max_shots": 4, "max_kills": 1}), RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &shots[0]["hit"], &shots[0]["kill"]), (&json!(1), &json!(true), &json!(false)), "{out}");
        assert!(shots[1..].iter().all(|shot| shot["kill"] != true), "{shots:?}");
        let kill = json!({"target_ball_id": "npc-1", "target_type": "Frail Mycena", "fired_ms": shots[0]["fired_ms"]});
        assert_eq!(decisions(&log, "drill_kill"), [&kill]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_moves_up_as_far_as_the_mission_says() {
        // The target is 150 km away in the shadow of the rock, beyond twice the reach of 43 km.
        for (fields, moves) in [
            (json!({"max_shots": 1, "hop_trigger_m": 9_000.0}), false),
            (json!({"max_shots": 1, "hop_trigger_m": 9_000.0, "move_up_m": 200_000.0}), true),
        ] {
            let mut game = range(&[[150_000.0, 0.0, 0.0]]);
            game.npcs[0].seen_s = Some(-10.0);
            let (out, shots) = drill(&mut game, fields.clone(), RunOptions::default()).await;
            assert_eq!(shots.len(), usize::from(moves), "{fields}: {out:?}");
            if moves {
                let range_m = shots[0]["range_m"].as_f64().unwrap();
                assert!((37_000.0..43_000.0).contains(&range_m), "shot from {range_m:.0} m");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_moves_up_to_the_target_that_stands_apart() {
        // The nearer target out of reach has another ship behind it: one that the drill does not shoot at, or a
        // target farther than the drill moves up to. The farther one stands alone.
        for (behind, kind) in [([70_000.0, 0.0, 0.0], "Heavy Watcher"), ([95_000.0, 0.0, 0.0], "Frail Mycena")] {
            let mut game = range(&[[60_000.0, 0.0, 0.0], behind, [0.0, 75_000.0, 0.0]]);
            game.npcs[1].kind = kind;
            for npc in &mut game.npcs {
                npc.seen_s = Some(-10.0);
            }
            let fields = json!({"max_shots": 1, "hop_trigger_m": 9_000.0});
            let out = drill(&mut game, fields, RunOptions::default()).await;
            let (out, shots) = (out.0.unwrap(), out.1);
            assert_eq!((&shots[0]["target_ball_id"], &out["moved_up_from_m"]), (&json!("npc-3"), &json!(75_000.0)), "{kind}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_does_not_move_up_near_another_ship_or_to_a_target_twice_its_reach_away() {
        // Another ship 6 km from where the drill would shoot from, and 30 km from the ship.
        let mut beside = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0]]);
        beside.npcs[1].kind = "Heavy Watcher";
        let mut far = range(&[[71_000.0, 0.0, 0.0]]);
        let mut still = range(&[[49_000.0, 0.0, 0.0]]);
        for (game, fields) in [
            (&mut beside, json!({"max_range_m": 35_000.0, "hop_trigger_m": 9_000.0})),
            (&mut far, json!({"max_range_m": 35_000.0, "hop_trigger_m": 9_000.0})),
            (&mut still, json!({"max_range_m": 35_000.0})),
        ] {
            for npc in &mut game.npcs {
                npc.seen_s = Some(-10.0);
            }
            let (out, shots) = drill(game, fields, RunOptions::default()).await;
            let err = format!("{:#}", out.unwrap_err());
            assert!(err.contains(NO_TARGET) && shots.is_empty(), "{err}");
            assert!(norm(sub(game.position, SHIP)) < 1_000.0, "the ship moved: {err}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_watches_reads_where_ships_stand_once_for_each_target_out_of_reach() {
        // Another ship stands 6 km from where the drill would shoot from, so it does not move up while it watches.
        let mut game = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0]]);
        game.npcs[1].kind = "Heavy Watcher";
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        let fields = json!({"max_range_m": 35_000.0, "hop_trigger_m": 9_000.0, "watch_s": 60.0});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let err = format!("{:#}", out.unwrap_err());
        assert!(err.contains(NO_TARGET) && shots.is_empty(), "{err}");
        assert_eq!(game.calls.get("get_direction"), Some(&2), "{:?}", game.calls);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_shoots_only_at_kinds_of_which_kills_are_still_wanted_and_ends_when_none_is() {
        // The nearest ship is an Ostler, and the others are Frail Mycenas, of which the drill shoots only those that
        // the mission wants. Without `types` it shoots at the kinds that `kills_wanted` names.
        for (types, wanted, kills, kind) in [
            (json!(["Ostler", "Frail Mycena"]), json!({"Ostler": 0, "Frail Mycena": 2}), 2, "Frail Mycena"),
            (json!([]), json!({"Ostler": 1}), 1, "Ostler"),
        ] {
            let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0], [0.0, 0.0, -18_000.0]]);
            game.npcs[0].kind = "Ostler";
            for npc in &mut game.npcs {
                npc.hull = 250.0;
            }
            let fields = json!({"max_shots": 10, "types": types, "kills_wanted": wanted});
            let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
            let out = out.unwrap();
            let left = json!(wanted.as_object().unwrap().keys().map(|kind| (kind.clone(), 0)).collect::<BTreeMap<_, _>>());
            let ended = (&out["ended"], &out["kills"], &out["kills_wanted"]);
            assert_eq!(ended, (&json!("enough targets destroyed"), &json!(kills), &left), "{out}");
            assert!(shots.iter().all(|shot| shot["target_type"] == kind), "{shots:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_loots_what_its_kills_left_once_it_has_shot_all_targets_in_reach() {
        let mut game = range(&[[0.0, 14_000.0, 0.0], [0.0, 0.0, 16_000.0]]);
        for npc in &mut game.npcs {
            npc.hull = 250.0;
        }
        let fields = json!({"max_kills": 2, "loot_kills": true});
        let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &out["looted"]), (&json!(2), &json!(2)), "{out}");
        assert_eq!(game.looted, ["wreck-of-npc-1", "wreck-of-npc-2"]);
        // The ship stayed where it was until both were destroyed.
        let ranges: Vec<_> = shots.iter().map(|shot| shot["range_m"].as_f64().unwrap().round()).collect();
        assert_eq!(ranges, [14_000.0, 14_000.0, 16_000.0, 16_000.0]);
        let looted = decisions(&log, "looted");
        let what = |loot: &&Value| (loot["kill"]["ball_id"].clone(), loot["kill"]["type_name"].clone(), loot["contents"].clone());
        let feral = json!([{"type_name": "Feral Data", "quantity": 1}]);
        let kills = [(json!("npc-1"), json!("Frail Mycena"), feral.clone()), (json!("npc-2"), json!("Frail Mycena"), feral)];
        assert_eq!(looted.iter().map(what).collect::<Vec<_>>(), kills);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_loots_the_kill_of_its_last_slug_which_its_last_look_still_listed_as_a_target() {
        // One gun or two fire two slugs, and the last destroys the target.
        for game in [range(&[[0.0, 14_000.0, 0.0]]), two_guns(&[[0.0, 14_000.0, 0.0]])] {
            let mut game = game;
            game.npcs[0].hull = 250.0;
            let fields = json!({"max_shots": 2, "loot_kills": true, "hop_trigger_m": 9_000.0});
            let (out, shots, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
            let out = out.unwrap();
            let left = decisions(&log, "kill_not_looted");
            assert_eq!((&out["kills"], &out["looted"]), (&json!(1), &json!(1)), "{out} {left:?}");
            assert_eq!(game.looted, ["wreck-of-npc-1"]);
            assert_eq!(shots.iter().filter(|shot| shot["kill"] == true).count(), 1, "{shots:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_goes_by_the_kills_wanted_loots_each_kill_and_moves_up_to_the_next_target() {
        let mut game = range(&[[0.0, 0.0, 14_000.0], [60_000.0, 0.0, 0.0]]);
        for npc in &mut game.npcs {
            (npc.hull, npc.seen_s) = (250.0, Some(-10.0));
        }
        let fields = json!({"max_shots": 10, "kills_wanted": {"Frail Mycena": 2}, "loot_kills": true, "hop_trigger_m": 9_000.0});
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &out["looted"], &out["ended"]), (&json!(2), &json!(2), &json!("enough targets destroyed")), "{out}");
        assert_eq!(game.looted, ["wreck-of-npc-1", "wreck-of-npc-2"]);
        // It looted the first kill before it moved up to the second target.
        let first_loot = log.iter().position(|line| line["name"] == "looted").unwrap();
        let moved_up = log.iter().position(|line| line["name"] == "drill_moves_up").unwrap();
        assert!(first_loot < moved_up, "{first_loot} {moved_up}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fights_a_target_that_keeps_it_from_a_kill_unless_it_has_made_its_kills_and_says_what_it_left() {
        // An Ostler, of which no kills are wanted, stands 6 km beyond the target and out of the drill's reach. Without
        // `max_kills` the drill moves up to it and loots both kills, and with one kill at most it leaves the first.
        let why = "Ostler stands 6.0 km from it";
        for (max_kills, looted) in [(None, vec!["wreck-of-npc-1", "wreck-of-npc-2"]), (Some(1), vec![])] {
            let mut game = range(&[[0.0, 40_000.0, 0.0], [0.0, 46_000.0, 0.0]]);
            game.npcs[1].kind = "Ostler";
            for npc in &mut game.npcs {
                (npc.hull, npc.seen_s) = (250.0, Some(-10.0));
            }
            let types = json!(["Ostler", "Frail Mycena"]);
            // The first kill of each kind may take a slug more, which leaves before the drill knows what destroys one.
            let mut fields = json!({
                "types": types, "kills_wanted": {"Frail Mycena": 1}, "loot_kills": true, "hop_trigger_m": 9_000.0, "max_shots": 8
            });
            if let Some(most) = max_kills {
                fields["max_kills"] = json!(most);
            }
            let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
            let out = out.unwrap();
            let kills = if max_kills.is_some() { 1 } else { 2 };
            let ended = (&out["kills"], &out["looted"], &out["ended"]);
            assert_eq!(ended, (&json!(kills), &json!(looted.len()), &json!("enough targets destroyed")), "{out}");
            assert_eq!(game.looted, looted);
            let tried: Vec<_> = decisions(&log, "kill_not_looted").iter().map(|left| left["why"].clone()).collect();
            assert_eq!(tried, [json!(why)]);
            let left = out["left"].as_array().unwrap();
            match max_kills {
                Some(_) => {
                    assert_eq!((&left[0]["ball_id"], &left[0]["type_name"], &left[0]["why"]), (&json!("npc-1"), &json!("Frail Mycena"), &json!(why)));
                    let at = parse_vec3(&left[0]["at"]).unwrap();
                    assert!(norm(sub(at, add(SHIP, [0.0, 40_000.0, 0.0]))) < 100.0, "{at:?}");
                }
                None => assert!(left.is_empty(), "{left:?}"),
            }
        }
    }

    /// A ship that drills at a Frail Mycena 35 km away, and a Caird 12 km from it that the game lists only once the
    /// drill has begun, as drones come after a landing.
    fn caird_comes_close() -> LeapGame {
        let mut game = range(&[[35_000.0, 0.0, 0.0], [0.0, 0.0, 12_000.0]]);
        game.npcs[1].kind = "Caird";
        (game.npcs[0].hull, game.npcs[0].seen_s, game.npcs[1].seen_s) = (250.0, Some(-10.0), Some(0.0));
        game
    }

    const CAIRD_COMES_CLOSE: &str = r#"{"types": ["Frail Mycena", "Caird"], "max_kills": 1, "hop_trigger_m": 30000.0}"#;

    #[tokio::test(start_paused = true)]
    async fn a_drill_leaps_away_from_a_raider_that_comes_close_and_shoots_on() {
        let mut game = caird_comes_close();
        let fields = serde_json::from_str(CAIRD_COMES_CLOSE).unwrap();
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert_eq!(out.unwrap()["kills"], json!(1));
        let leaps = decisions(&log, "drill_leaps_out");
        assert_eq!(leaps.len(), 1, "{leaps:?}");
        assert_eq!(leaps[0]["close"][0]["type_name"], json!("Caird"), "{leaps:?}");
        // It leapt to where the Caird is beyond the distance that the drill leaps back from, and the target in reach.
        let (left_s, there) = *game.released.last().unwrap();
        let from = |npc: usize| norm(sub(game.npcs[npc].from, there));
        assert!(from(1) > 30_000.0 && (30_000.0..=43_000.0).contains(&from(0)), "{:.0} {:.0}", from(0), from(1));
        let gun = game.gun.as_ref().unwrap();
        assert!(gun.shots.iter().any(|(at_s, ..)| *at_s > left_s), "no shot after the Leap: {:?}", gun.shots);
        assert!(decisions(&log, "drill_moves_up").is_empty());
        // Away from the Caird.
        assert!(there[2] < 0.0, "{there:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_leaps_away_from_a_raider_keeps_away_from_one_that_hits_from_farther_too() {
        // A Wright 80 km away on the far side of the ship from the Caird.
        let mut game = caird_comes_close();
        let mut wright = Npc::new("npc-3", "Wright", add(SHIP, [0.0, 0.0, -80_000.0]));
        wright.seen_s = Some(-10.0);
        game.npcs.push(wright);
        let fields = serde_json::from_str(CAIRD_COMES_CLOSE).unwrap();
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert_eq!(out.unwrap()["kills"], json!(1));
        assert_eq!(decisions(&log, "drill_leaps_out").len(), 1);
        let (_, there) = *game.released.last().unwrap();
        assert!(there[2] > 0.0 && norm(sub(game.npcs[1].from, there)) > 30_000.0, "{there:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_breaks_off_for_a_cast_when_it_cannot_leap_away_from_a_raider_that_comes_close() {
        let mut game = caird_comes_close();
        game.most_leaps = 0;
        let fields = serde_json::from_str(CAIRD_COMES_CLOSE).unwrap();
        let (out, _, _) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        let error = out.unwrap_err();
        let why = format!("{error:#}");
        assert!(error.is::<crate::exec::escape::Interrupted>(), "{why}");
        assert!(why.contains("Caird 12.0 km within 30 km, and the Leap away did not engage"), "{why}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_leaps_away_from_no_ship_that_could_not_hurt_the_ship_or_stands_beyond_where_it_leaps_back() {
        // A Silphid leaves the ship alone, and the Caird stands 31 km away.
        let mut game = range(&[[35_000.0, 0.0, 0.0], [0.0, 0.0, 12_000.0], [0.0, 0.0, -31_000.0]]);
        (game.npcs[1].kind, game.npcs[2].kind) = ("Silphid", "Caird");
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        game.npcs[0].hull = 250.0;
        let fields = json!({"max_kills": 1, "hop_trigger_m": 30_000.0});
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert_eq!(out.unwrap()["kills"], json!(1));
        assert!(decisions(&log, "drill_leaps_out").is_empty());
        assert!(game.released.is_empty(), "{:?}", game.released);
    }

    /// Watches for a minute with no target in reach, and with a local avoid zone that takes in all that a Leap could
    /// reach, beside Cairds at these places. Returns how often it read where a ship stood, and how often it stayed.
    async fn stays_beside(cairds: Vec<Npc>) -> (usize, usize) {
        let mut game = range(&[]);
        game.npcs = cairds;
        let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position: SHIP, radius_m: 50_000.0 };
        let overlay = Arc::new(LocalOverlay { avoid_zones: vec![zone], ..LocalOverlay::default() });
        let fields = json!({"hop_trigger_m": 30_000.0, "watch_s": 60.0});
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions { overlay, ..RunOptions::default() }).await;
        assert!(format!("{:#}", out.unwrap_err()).contains(NO_TARGET));
        assert!(decisions(&log, "drill_leaps_out").is_empty());
        (game.calls.get("get_direction").copied().unwrap_or(0), decisions(&log, "drill_stays").len())
    }

    fn caird(id: &'static str, place: Vec3, seen_s: f64) -> Npc {
        Npc { seen_s: Some(seen_s), ..Npc::new(id, "Caird", add(SHIP, place)) }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_finds_no_better_place_than_where_it_is_judges_again_only_when_a_raider_comes_or_goes() {
        let still = caird("npc-1", [0.0, 0.0, 12_000.0], -10.0);
        assert_eq!(stays_beside(vec![still]).await, (1, 1));
        // Another that the game lists later: both are read again.
        let (still, later) = (caird("npc-1", [0.0, 0.0, 12_000.0], -10.0), caird("npc-2", [0.0, 12_000.0, 0.0], 20.0));
        assert_eq!(stays_beside(vec![still, later]).await, (3, 2));
        // One that swings in and out of the distance that the drill leaps back from, every 6.3 s.
        let swings = Npc { swing: [0.0, 0.0, 1_500.0], ..caird("npc-1", [0.0, 0.0, 30_500.0], -10.0) };
        let (read, stayed) = stays_beside(vec![swings]).await;
        assert!(read == stayed && stayed > 3, "{read} {stayed}");
    }

    #[test]
    fn a_place_to_leap_to_is_judged_by_whether_the_ship_would_leave_then_by_raiders_close_then_by_the_target() {
        let ship = Target { hull_left: 2_100.0, hull: 2_100.0, ..Target::default() };
        let raid_by = |raiders: Vec<NearbyShipSummary>| Raid::new(raiders.into_iter(), ship);
        let ship = |kind: &str, n: usize| NearbyShipSummary { ball_id: format!("{kind}-{n}"), type_name: kind.into(), npc: true, ..NearbyShipSummary::default() };
        let at = |places: &[(NearbyShipSummary, Vec3)], target, x: f64| Worth::at([x, 0.0, 0.0], places, target, (30_000.0, 43_000.0), &raid_by);
        // Five Shamblers beside a place, of which a ship with 2,100 hull points stays beside four.
        let shamblers: Vec<_> = (0..5).map(|n| (ship("Shambler", n), [0.0; 3])).collect();
        assert!(at(&shamblers, None, 0.0).must_leave && !at(&shamblers, None, 200_000.0).must_leave);
        let caird = [(ship("Caird", 0), [0.0; 3])];
        let [near, far] = [20_000.0, 31_000.0].map(|x| at(&caird, None, x));
        assert!(near.is_close && !near.must_leave && !far.is_close && far.damage < near.damage, "{near:?} {far:?}");
        // Neither a Silphid that leaves the ship alone, nor a target too close or out of reach.
        assert!(!at(&[(ship("Silphid", 0), [0.0; 3])], None, 1_000.0).is_close);
        let target = Some([0.0; 3]);
        assert_eq!([29_000.0, 35_000.0, 44_000.0].map(|x| at(&[], target, x).loses_target), [true, false, true]);
        let worth = |must_leave, is_close, loses_target, damage| Worth { must_leave, is_close, loses_target, damage };
        assert!(worth(false, true, true, 900.0) < worth(true, false, false, 0.0));
        assert!(worth(false, false, true, 900.0) < worth(false, true, false, 0.0));
        assert!(worth(false, false, false, 900.0) < worth(false, false, true, 0.0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_backs_off_from_a_target_that_stands_close_by_itself_without_leaping_out() {
        let mut game = range(&[]);
        game.npcs = vec![caird("npc-1", [20_000.0, 0.0, 0.0], -10.0)];
        let fields = json!({"types": ["Caird"], "max_shots": 3, "hop_trigger_m": 30_000.0});
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert!(out.unwrap()["leap_pulses"].as_u64() > Some(0));
        assert!(decisions(&log, "drill_leaps_out").is_empty() && decisions(&log, "drill_stays").is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_takes_no_other_wreck_for_what_its_kill_left() {
        // What the target leaves does not show, but an older wreck lies 3 km from where it was.
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.npcs[0].hull = 250.0;
        game.veiled = vec!["wreck-of-npc-1"];
        game.wrecks = vec![("old", "Wreck", add(SHIP, [0.0, 14_000.0, 3_000.0]))];
        let fields = json!({"max_kills": 1, "loot_kills": true});
        let (out, _, log) = drill_and_log(&mut game, fields, RunOptions::default()).await;
        assert_eq!(out.unwrap()["looted"], json!(0));
        let left: Vec<_> = decisions(&log, "kill_not_looted").iter().map(|left| left["why"].clone()).collect();
        assert_eq!(left, [json!("nothing lies where it was destroyed")]);
        assert!(game.looted.is_empty(), "{:?}", game.looted);
        let summary = &decisions(&log, "drill_summary")[0];
        assert_eq!(summary["left"][0]["why"], json!("nothing lies where it was destroyed"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_moves_up_again_after_each_kill() {
        // Both targets stand out of reach and within twice the reach, so that the drill tries to move up to each, and the
        // second stands 63 km from where it shoots at the first.
        for (wanted, kills) in [(json!({"max_kills": 2}), 2), (json!({"kills_wanted": {"Frail Mycena": 2}}), 2)] {
            let mut game = range(&[[60_000.0, 0.0, 0.0], [60_000.0, 0.0, 50_000.0]]);
            for npc in &mut game.npcs {
                (npc.hull, npc.seen_s) = (250.0, Some(-10.0));
            }
            let mut fields = json!({"max_shots": 10, "hop_trigger_m": 9_000.0});
            fields.as_object_mut().unwrap().extend(wanted.as_object().unwrap().clone());
            let (out, _) = drill(&mut game, fields, RunOptions::default()).await;
            let out = out.unwrap();
            assert_eq!(out["kills"], json!(kills), "{wanted}: {out}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_ends_when_it_has_nothing_to_shoot_at_or_with() {
        let mut far = range(&[[0.0, 34_000.0, 0.0]]);
        let mut other = range(&[[0.0, 14_000.0, 0.0]]);
        other.npcs[0].kind = "Heavy Watcher";
        let mut company = range(&[[0.0, 14_000.0, 0.0], [0.0, 30_000.0, 0.0]]);
        company.npcs[1].kind = "Heavy Watcher";
        let mut empty = range(&[[0.0, 14_000.0, 0.0]]);
        let gun = empty.gun.as_mut().unwrap();
        (gun.loaded, gun.spare) = (2, 0);
        for (game, fields, shots_fired, why) in [
            (&mut far, json!({"max_range_m": 30_000.0}), 0, "no ROE-allowed NPC [\"Frail Mycena\"] within 30 km"),
            (&mut other, json!({}), 0, "no ROE-allowed NPC"),
            (&mut company, json!({"abort_other_m": 32_000.0}), 0, "Heavy Watcher within 32 km"),
            (&mut empty, json!({}), 2, "the Railgun stays \"out of charges\""),
        ] {
            let (out, shots) = drill(game, fields, RunOptions::default()).await;
            assert_eq!(shots.len(), shots_fired, "{why}");
            let ended = out.map_or_else(|err| format!("{err:#}"), |out| out["ended"].to_string());
            assert!(ended.replace('\\', "").contains(why), "{ended}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_waits_for_the_game_to_list_the_ships_where_a_leap_brings_it() {
        // The ship coasts in after a Leap, and comes within 35 km of the Mycena 8.6 s later.
        let mut game = range(&[[40_000.0, 0.0, 0.0]]);
        game.velocity = [1_500.0, 0.0, 0.0];
        let (out, shots) = drill(&mut game, json!({"max_shots": 1}), RunOptions::default()).await;
        assert_eq!(shots.len(), 1, "{out:?}");
        assert!(shots[0]["ship_mps"].as_f64().unwrap() <= CRUISE_MPS, "{shots:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_brings_the_gun_back_online_when_the_drill_before_has_just_switched_it_off() {
        let mut game = range(&[[20_000.0, 0.0, 0.0], [20_000.0, 2_000.0, 0.0]]);
        for _ in 0..2 {
            let (out, shots) = drill(&mut game, json!({"max_shots": 1}), RunOptions::default()).await;
            assert_eq!(shots.len(), 1, "{out:?}");
            game.gun.as_mut().unwrap().shots.clear();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_fires_only_with_the_capacitor_for_a_shot_and_a_leap_away() {
        // The game model charges 2 MJ a second, and the game's time goes on with the test's, so each game
        // starts right before its drill.
        let mut weak = range(&[[0.0, 14_000.0, 0.0]]);
        weak.capacitor_mj = 1.0;
        let (out, shots) = drill(&mut weak, json!({}), RunOptions::default()).await;
        let ended = format!("{:#}", out.unwrap_err());
        assert!(shots.is_empty() && ended.contains("short of capacitor"), "{ended}");
        let mut low = range(&[[0.0, 14_000.0, 0.0]]);
        low.capacitor_mj = 50.0;
        let (out, shots) = drill(&mut low, json!({}), RunOptions::default()).await;
        assert_eq!((out.unwrap()["shots_fired"].clone(), shots.len()), (json!(5), 5));
        let charged_s = (SHOT_MIN_CAP_MJ - 50.0) / 2.0;
        let first_s = low.gun.as_ref().unwrap().shots[0].0;
        assert!(first_s >= charged_s, "first shot at {first_s:.1} s, before {charged_s:.1} s");
        // With two guns, each slug waits until the capacitor holds it and the Leap.
        let mut two = two_guns(&[[0.0, 14_000.0, 0.0]]);
        two.capacitor_mj = 50.0;
        let (out, _) = drill(&mut two, json!({}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["shots_fired"], 5);
        let mut fired = [fired_s(&two.gun), fired_s(&two.second_gun)].concat();
        fired.sort_by(f64::total_cmp);
        assert!(fired.windows(2).all(|two| two[1] - two[0] >= SLUG_MJ / 2.0 - 1.0), "{fired:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn an_order_that_fires_nothing_is_no_shot() {
        for (jams, refusals, shots_fired, why) in [
            (1, 1, 3, "all shots fired"),
            (9, 0, 0, "no slug left it"),
            (0, 9, 0, "The game refused it"),
        ] {
            let mut game = range(&[[0.0, 14_000.0, 0.0]]);
            let gun = game.gun.as_mut().unwrap();
            (gun.jams, gun.refusals) = (jams, refusals);
            let (out, shots) = drill(&mut game, json!({"max_shots": 3}), RunOptions::default()).await;
            assert_eq!(shots.len(), shots_fired, "{out:?}");
            let ended = out.map_or_else(|err| format!("{err:#}"), |out| out["ended"].to_string());
            assert!(ended.contains(why), "{ended}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_waits_for_the_ships_around_after_a_landing() {
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.landed_s = 0.0;
        let (out, _) = drill(&mut game, json!({"max_shots": 1}), RunOptions::default()).await;
        assert_eq!(out.unwrap()["hits"], 1);

        let mut game = range(&[]);
        game.landed_s = 0.0;
        let (out, _) = drill(&mut game, json!({}), RunOptions::default()).await;
        assert!(format!("{:#}", out.unwrap_err()).contains("no ROE-allowed NPC"));
        assert!((9.0..11.0).contains(&game.time_s), "gave up after {} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_watches_for_a_target_as_long_as_the_mission_says() {
        // A Mycena comes 300 s after the landing.
        let comes: Change = |game| game.npcs.push(Npc::new("npc-9", "Frail Mycena", add(SHIP, [0.0, 20_000.0, 0.0])));
        for (fields, shoots, ends_s) in [
            (json!({"max_shots": 1}), false, 9.0..11.0),
            (json!({"max_shots": 1, "watch_s": 200.0}), false, 200.0..203.0),
            (json!({"max_shots": 1, "watch_s": 400.0}), true, 300.0..330.0),
        ] {
            let mut game = range(&[]);
            (game.landed_s, game.later) = (0.0, vec![(300.0, comes)]);
            let (out, shots) = drill(&mut game, fields.clone(), RunOptions::default()).await;
            assert_eq!(shots.len(), usize::from(shoots), "{fields}: {out:?}");
            assert!(ends_s.contains(&game.time_s), "{fields}: ended after {:.1} s", game.time_s);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_watches_moves_up_to_the_next_target_when_another_ship_is_near_the_first() {
        // Another ship stands 6 km from where the drill would shoot at the nearer target out of reach from.
        let mut game = range(&[[49_000.0, 0.0, 0.0], [30_000.0, 5_000.0, 0.0], [0.0, -52_000.0, 0.0]]);
        game.npcs[1].kind = "Heavy Watcher";
        for npc in &mut game.npcs {
            npc.seen_s = Some(-10.0);
        }
        let fields = json!({"max_shots": 1, "max_range_m": 35_000.0, "hop_trigger_m": 9_000.0, "watch_s": 60.0});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((shots.len(), &shots[0]["target_ball_id"]), (1, &json!("npc-3")), "{out}");
        let from_m = out["moved_up_from_m"].as_f64().unwrap();
        assert!((from_m - 52_000.0).abs() < 100.0, "moved up from {from_m:.0} m");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_watches_anew_once_its_last_target_has_left() {
        // A Mycena flies out of reach after some 97 s, and another comes at 190 s, which one hit destroys.
        let comes: Change = |game| {
            let mut npc = Npc::new("npc-9", "Frail Mycena", add(SHIP, [0.0, -20_000.0, 0.0]));
            npc.hull = 100.0;
            game.npcs.push(npc);
        };
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        (game.npcs[0].velocity, game.npcs[0].hull, game.later) = ([0.0, 300.0, 0.0], 1e9, vec![(190.0, comes)]);
        let fields = json!({"max_shots": 100, "max_kills": 1, "watch_s": 150.0});
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        let out = out.unwrap();
        assert_eq!((&out["kills"], &shots.last().unwrap()["target_ball_id"]), (&json!(1), &json!("npc-9")), "{out}");
        assert!(shots.iter().any(|shot| shot["target_ball_id"] == "npc-1"), "{shots:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_shot_still_on_its_way_when_a_drill_stops_is_neither_a_hit_nor_a_miss() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("control.json");
        let options = RunOptions { control_file: Some(file.clone()), ..RunOptions::default() };
        let mut game = range(&[[0.0, 34_000.0, 0.0]]);
        // The daemon is asked to stop while the first slug is on its way.
        game.then = Some((8.0, Box::new(move || write_stop_request(&file, "test").unwrap())));
        let (out, shots) = drill(&mut game, json!({"max_shots": 3}), options).await;
        assert!(out.is_err() && shots.len() == 1, "{out:?}");
        let outcome = (&shots[0]["hit"], &shots[0]["damage"], &shots[0]["kill"]);
        assert_eq!(outcome, (&Value::Null, &Value::Null, &Value::Null), "{}", shots[0]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_request_ends_a_drill() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("control.json");
        let options = RunOptions { control_file: Some(file.clone()), ..RunOptions::default() };
        let mut game = range(&[[0.0, 14_000.0, 0.0]]);
        game.then = Some((12.0, Box::new(move || write_stop_request(&file, "test").unwrap())));
        let (out, shots) = drill(&mut game, json!({"max_shots": 20}), options).await;
        let err = format!("{:#}", out.unwrap_err());
        assert!(err.contains("stopped cleanly"), "{err}");
        assert_eq!((shots.len(), game.stops), (2, 1));
        assert!(game.time_s < 13.6, "stopped at {} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_leaps_across_the_line_before_each_slug_to_the_speed_that_it_names_and_back_the_other_way() {
        let mut game = range(&[[20_000.0, 0.0, 0.0]]);
        let fields = json!({"max_shots": 6, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0, "alternate_follow_lead": true});
        let (out, shots) = held(drill(&mut game, fields, RunOptions::default())).await;
        assert_eq!(out.as_ref().unwrap()["shots_fired"], 6, "{out:?}");
        assert_eq!((game.engaged.len(), game.released.len()), (6, 6), "{out:?}");
        // Each Leap goes square to the line to the target, which stands still, to the other side than the one before, and
        // the gun fires right after it.
        let (target, mut side) = (add(SHIP, [20_000.0, 0.0, 0.0]), 0.0);
        for ((engaged, released), fired_s) in game.engaged.iter().zip(&game.released).zip(fired_s(&game.gun)) {
            let (pushed, line) = (sub(released.1, engaged.1), normalize(sub(target, engaged.1)).unwrap());
            assert!(dot(pushed, line).abs() < 0.2 * norm(pushed) && pushed[1] * side <= 0.0, "{pushed:?} after {side}");
            side = pushed[1];
            assert!(fired_s > released.0 && fired_s - released.0 < 1.0, "fired at {fired_s} s, let go at {} s", released.0);
        }
        // The ship stays where it is, and so does the range.
        assert!(game.released.iter().all(|(_, at)| norm(sub(*at, SHIP)) < 10_000.0), "{:?}", game.released);
        let ranges: Vec<f64> = shots.iter().map(|shot| shot["range_m"].as_f64().unwrap()).collect();
        assert!(ranges.iter().all(|range_m| (range_m - ranges[0]).abs() < 1_200.0), "{ranges:?}");
        // At each look by which the gun fires, the ship is as fast as the mission names, from the second Leap on, which
        // goes by what the first gave.
        let mps: Vec<f64> = shots.iter().map(|shot| shot["ship_mps"].as_f64().unwrap()).collect();
        assert!(mps[1..].iter().all(|mps| (mps - 1_250.0).abs() < 125.0), "{mps:?}");
        let turns: Vec<_> = shots.iter().map(|shot| shot["follow_lead"].as_bool().unwrap()).collect();
        assert_eq!(turns, [false, true, false, true, false, true]);
        // How far the target was from each slug, along the slug's own way, which the ship's speed takes 3 km beside the
        // line of its aim.
        assert!(shots.iter().all(|shot| shot["miss_m"].as_f64().unwrap() < 150.0), "{shots:?}");
    }

    /// A drill that leaps across the line before each slug leads a target that moves at 40 m/s, as a Frail Mycena did in
    /// the game. The target's course comes from looks before the turn and the Leap across, which the game took 5 to 9 s
    /// for. The lead slows the ship from the look on, as it coasts out of the Leap. Where the game goes on showing the
    /// ship as if the Leap went on for 0.3 s after it ended, the drill fires by a look once the game shows the ship as it
    /// moves. Every slug hits.
    #[tokio::test(start_paused = true)]
    async fn a_drill_that_leaps_across_the_line_leads_a_moving_target_by_where_the_ship_really_is() {
        for pushes_on_s in [0.0, 0.3] {
            let mut game = range(&[[20_000.0, 0.0, 0.0]]);
            game.npcs[0].velocity = [0.0, 0.0, 40.0];
            // The game takes an order as fast as it does an order to fire, so that the slug leaves as soon after the aim
            // as in the game.
            (game.order_s, game.pushes_on_s) = (0.02, pushes_on_s);
            let fields = json!({"max_shots": 4, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
            let (out, shots) = held(drill(&mut game, fields, RunOptions::default())).await;
            let out = out.unwrap();
            assert_eq!(out["shots_fired"], 4, "{pushes_on_s}: {out:?}");
            let target_mps: Vec<f64> = shots.iter().map(|shot| shot["target_mps"].as_f64().unwrap()).collect();
            assert!(target_mps.iter().all(|mps| (mps - 40.0).abs() < 2.0), "{pushes_on_s}: {target_mps:?}");
            let ship_mps: Vec<f64> = shots.iter().map(|shot| shot["ship_mps"].as_f64().unwrap()).collect();
            assert_eq!(out["hits"], 4, "{pushes_on_s}: ship at {ship_mps:?}, {shots:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_cannot_leap_across_the_line_ends_without_a_shot() {
        let mut game = range(&[[20_000.0, 0.0, 0.0]]);
        game.most_leaps = 0;
        let fields = json!({"max_shots": 2, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
        let (out, shots) = held(drill(&mut game, fields, RunOptions::default())).await;
        let why = format!("{:#}", out.unwrap_err());
        assert!(why.contains("the Leap across the line to the target did not engage"), "{why}");
        assert!(shots.is_empty() && game.gun.unwrap().shots.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_leaps_across_the_line_only_to_a_place_that_the_overlay_allows() {
        let mut game = range(&[[20_000.0, 0.0, 0.0]]);
        // Where the first Leap would take the ship otherwise.
        let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position: add(SHIP, [0.0, -5_500.0, 0.0]), radius_m: 3_000.0 };
        let overlay = Arc::new(LocalOverlay { avoid_zones: vec![zone], ..LocalOverlay::default() });
        let fields = json!({"max_shots": 2, "cross_mps": 1_250.0, "max_ship_mps": 1_500.0});
        let (out, _) = held(drill(&mut game, fields, RunOptions { overlay, ..RunOptions::default() })).await;
        assert_eq!(out.as_ref().unwrap()["shots_fired"], 2, "{out:?}");
        let pushed: Vec<f64> = game.engaged.iter().zip(&game.released).map(|(from, to)| to.1[1] - from.1[1]).collect();
        assert!(pushed.len() == 2 && pushed[0] > 0.0 && pushed[1] < 0.0, "{pushed:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_alternates_its_aim_turns_it_for_every_second_slug_and_says_which_in_each_shot() {
        for follow_lead in [false, true] {
            let mut game = range(&[[14_000.0, 3_000.0, 0.0]]);
            let fields = json!({"max_shots": 4, "follow_lead": follow_lead, "alternate_follow_lead": true});
            let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
            let gun = game.gun.unwrap();
            let turned = |at_s: f64| gun.aims.iter().any(|(aimed_s, _)| *aimed_s > at_s && *aimed_s < at_s + 0.5);
            let told: Vec<_> = shots.iter().map(|shot| (shot["follow_lead"].clone(), shot["follows"].is_object())).collect();
            let did: Vec<_> = gun.shots.iter().map(|(at_s, ..)| turned(*at_s)).collect();
            let wanted: Vec<bool> = (0..4).map(|slug| (slug % 2 == 1) != follow_lead).collect();
            assert_eq!(told, wanted.iter().map(|turns| (json!(turns), *turns)).collect::<Vec<_>>(), "{out:?}");
            assert_eq!(did, wanted, "{:?}", gun.aims);
        }
        // Of two guns, each slug takes the other aim than the one before, by a look of its own, which sees the target
        // farther on.
        let mut game = two_guns(&[[14_000.0, 3_000.0, 0.0]]);
        game.npcs[0].velocity = [-20.0, 38.0, 0.0];
        let (out, shots) = drill(&mut game, json!({"max_shots": 4, "alternate_follow_lead": true}), RunOptions::default()).await;
        let seen: Vec<_> = shots.iter().map(|shot| (shot["follow_lead"].clone(), shot["range_m"].as_f64())).collect();
        assert_eq!(seen.iter().map(|seen| &seen.0).collect::<Vec<_>>(), [false, true, false, true].map(|turns| json!(turns)).each_ref());
        assert!(seen.windows(2).all(|pair| pair[0].1 != pair[1].1), "{out:?}");
    }

    /// One slug of a drill at a Mycena 4 km away, from a ship that flies across the line to it at 1 km/s under thrust
    /// from 0.2 s on, which the drill's lead takes for a ship that coasts and slows down, with these fields and what
    /// `prepare` adds. The gun's slug leaves as long after the order as the drill's `launch_s` says. The ship stands
    /// still at the first look, which tells it its tribe.
    async fn across(fields: Value, prepare: impl FnOnce(&mut LeapGame)) -> (LeapGame, Value) {
        let mut game = range(&[[0.0, 4_000.0, 0.0]]);
        game.npcs[0].seen_s = Some(-10.0);
        (game.nose, game.cruise_mps) = ([0.0, 0.0, 1.0], 1_000.0);
        game.gun.as_mut().unwrap().launch_s = fields["launch_s"].as_f64().unwrap_or(LAUNCH_S);
        prepare(&mut game);
        game.later.push((0.2, |game| (game.velocity, game.throttle) = ([0.0, 0.0, 1_000.0], 1.0)));
        let mut fields = fields;
        (fields["max_shots"], fields["max_ship_mps"]) = (json!(1), json!(1_500.0));
        let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
        assert_eq!(shots.len(), 1, "{out:?}");
        (game, shots[0].clone())
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_follows_the_lead_turns_its_aim_until_the_slug_has_left_and_hits_where_its_first_aim_misses() {
        // A gun whose slug leaves 0.5 s after the order, which the turning can reach.
        let (game, shot) = across(json!({"launch_s": 0.5}), |_| ()).await;
        assert_eq!((&shot["hit"], &shot["follows"]), (&json!(false), &Value::Null), "{shot}");
        assert!(shot["ship_mps"].as_f64().unwrap() > 900.0, "{shot}");
        assert!(game.gun.unwrap().aims.is_empty());
        let (game, shot) = across(json!({"follow_lead": true, "launch_s": 0.5}), |_| ()).await;
        let gun = game.gun.unwrap();
        let (follows, (fired_s, aim, _)) = (&shot["follows"], gun.shots[0]);
        assert_eq!(shot["hit"], true, "{shot}");
        // A new aim from each look, 0.1 s and the calls apart, from the order until the slug left 0.5 s after it, which
        // went along the last of them.
        assert_eq!((&follows["refused"], &follows["ended"]), (&json!(0), &json!("cooldown")), "{follows}");
        assert!(gun.aims.len() >= 3 && gun.aims.windows(2).all(|two| two[1].0 - two[0].0 >= 0.1), "{:?}", gun.aims);
        assert!(gun.aims.iter().all(|(at_s, _)| *at_s > fired_s && *at_s < fired_s + 0.5), "{:?}", gun.aims);
        let taken_s = follows["aims_s"].as_array().unwrap();
        assert_eq!((taken_s.len(), gun.aims.last().unwrap().1, &shot["aim"]), (gun.aims.len(), aim, &json!(aim)));
        assert!(follows["turned_deg"].as_f64().unwrap() > 0.1, "{follows}");
        // Where the game takes no new aim, the slug leaves along the first.
        let (game, shot) = across(json!({"follow_lead": true, "launch_s": 0.5}), |game| game.gun.as_mut().unwrap().refuses_aims = true).await;
        let follows = &shot["follows"];
        assert_eq!((&shot["hit"], &follows["aims_s"], &follows["ended"]), (&json!(false), &json!([]), &json!("cooldown")));
        assert!(follows["refused"].as_u64().unwrap() >= 3, "{follows}");
        assert!(follows["refusal"].as_str().unwrap().contains("refused"), "{follows}");
        assert!(game.gun.unwrap().aims.is_empty());
        // A slug that leaves 0.075 s after the order, as the Railgun's does, leaves before the first new aim, and the shot
        // says that it went along the aim of the order.
        let (game, shot) = across(json!({"follow_lead": true}), |_| ()).await;
        let gun = game.gun.unwrap();
        assert!(!gun.aims.is_empty() && shot["follows"]["turned_deg"].as_f64().unwrap() < 1e-6, "{shot}");
        assert_eq!((&shot["aim"], &shot["launch_s"]), (&json!(gun.shots[0].1), &json!(LAUNCH_S)), "{shot}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_turns_its_aim_no_nearer_a_players_ship_than_it_may_fire() {
        // A friend's ship comes onto the way of the slug just after the order, some 5 km past the target.
        let onto_the_way: Change = |game| {
            let Some(&(fired_s, aim, _)) = game.gun.as_ref().unwrap().shots.last() else { return };
            if game.time_s > fired_s && game.time_s < fired_s + 0.1 {
                let muzzle = add(game.position, scale(game.velocity, fired_s + 0.5 - game.time_s));
                let way = normalize(add(scale(aim, 8_000.0), game.velocity)).unwrap();
                game.players[0].1 = add(muzzle, scale(way, 9_000.0));
            }
        };
        let (game, shot) = across(json!({"follow_lead": true, "launch_s": 0.5}), |game| {
            (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
            game.later = (0..1_000).map(|n| (f64::from(n) * 0.02, onto_the_way)).collect();
        })
        .await;
        let follows = &shot["follows"];
        assert_eq!((&follows["aims_s"], &follows["ended"]), (&json!([]), &json!("a player ship was near the new line of fire")));
        let gun = game.gun.unwrap();
        assert!(gun.aims.is_empty(), "{:?}", gun.aims);
        assert_eq!(shot["aim"], json!(gun.shots[0].1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_follows_the_lead_fires_its_next_gun_only_where_that_slug_would_pass_near_no_player() {
        // For 10 s from the first slug on, a friend's ship stands 5 km past the target, on the way of every slug after
        // it, and then far away.
        let behind: Change = |game| {
            let Some(&(first_s, ..)) = game.gun.as_ref().unwrap().shots.first() else { return };
            let target = game.npc_ball("npc-1").unwrap().0;
            let past = add(target, scale(normalize(sub(target, game.position)).unwrap(), 5_000.0));
            game.players[0].1 = if game.time_s < first_s + 10.0 { past } else { add(SHIP, [0.0, -40_000.0, 0.0]) };
        };
        let mut game = two_guns(&[[0.0, 14_000.0, 0.0]]);
        (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
        game.later = (0..5_000).map(|n| (f64::from(n) * 0.02, behind)).collect();
        let (out, _) = held(drill(&mut game, json!({"follow_lead": true, "max_shots": 2}), RunOptions::default())).await;
        // The second slug waits for the friend to leave, and comes from the first gun, which is ready again by then.
        let first = fired_s(&game.gun);
        assert_eq!((first.len(), fired_s(&game.second_gun).len()), (2, 0), "{out:?}");
        assert!(first[1] - first[0] >= 10.0, "{first:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_fast_drill_holds_its_fire_for_a_ship_on_the_way_of_its_slug_and_not_for_one_on_the_line_of_its_aim() {
        /// Puts a friend's ship 20 km out on the way that a slug would fly from the ship now, with the ship's velocity
        /// on top of its own, or on the line of the aim for that, until 8 s, and far behind the ship after.
        fn place(game: &mut LeapGame, on_the_way: bool) {
            let muzzle = add(game.position, scale(game.velocity, 0.5));
            let to = normalize(sub(game.npcs[0].from, muzzle)).unwrap();
            let (along, ship_mps) = (dot(to, game.velocity), norm(game.velocity));
            let slug_mps = along + (along * along - ship_mps * ship_mps + 8_000.0_f64.powi(2)).sqrt();
            let aim = scale(sub(scale(to, slug_mps), game.velocity), 1.0 / 8_000.0);
            let (from, way) = if on_the_way { (muzzle, to) } else { (game.position, aim) };
            let behind = add(SHIP, [0.0, -40_000.0, 0.0]);
            game.players[0].1 = if game.time_s < 8.0 { add(from, scale(way, 20_000.0)) } else { behind };
        }
        let on_the_way: Change = |game| place(game, true);
        let on_the_aim: Change = |game| place(game, false);
        for (change, holds) in [(on_the_way, true), (on_the_aim, false)] {
            let (game, _) = across(json!({"launch_s": 0.5}), |game| {
                (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
                game.later = (0..1_000).map(|n| (f64::from(n) * 0.02, change)).collect();
            })
            .await;
            let fired_s = game.gun.unwrap().shots[0].0;
            assert_eq!(fired_s >= 8.0, holds, "fired at {fired_s:.2} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_aims_for_a_slug_that_leaves_as_long_after_the_order_as_launch_s_says() {
        // The gun's slug leaves 0.075 s after the order, as the Railgun's does, and the game answers at once. Aimed by
        // 0.5 s, it passes some 450 m from the target, as the ship flies at 1 km/s.
        for (launch_s, hits) in [(None, true), (Some(0.5), false)] {
            let fields = launch_s.map_or_else(|| json!({}), |launch_s| json!({"launch_s": launch_s}));
            let (_, shot) = across(fields, |game| (game.gun.as_mut().unwrap().launch_s, game.order_s) = (LAUNCH_S, 0.005)).await;
            let aimed_by = (&shot["hit"], &shot["launch_s"]);
            assert_eq!(aimed_by, (&json!(hits), &json!(launch_s.unwrap_or(LAUNCH_S))), "{shot}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_alternates_its_launch_time_aims_by_each_for_two_slugs_in_turn_and_says_which_in_each_shot() {
        // With one gun or two, each two slugs in turn aim by one time.
        let times = vec![LAUNCH_S, LAUNCH_S, 0.5, 0.5, LAUNCH_S, LAUNCH_S];
        let one_gun = (range as fn(&[Vec3]) -> LeapGame, 6, times.clone());
        for (game, shots, times) in [one_gun, (two_guns, 6, times)] {
            let mut game = game(&[[0.0, 14_000.0, 0.0]]);
            game.npcs[0].hull = 10_000.0;
            let fields = json!({"max_shots": shots, "alternate_launch_s": 0.5});
            let (out, shots) = drill(&mut game, fields, RunOptions::default()).await;
            let aimed_by: Vec<_> = shots.iter().map(|shot| shot["launch_s"].as_f64().unwrap()).collect();
            assert_eq!(aimed_by, times, "{out:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_drill_that_alternates_its_launch_time_fires_only_where_its_slug_would_pass_near_no_player_by_either() {
        // Until 8 s, a friend's ship stands 8 km out on the way that the first slug, aimed for leaving
        // 0.05 s after the order, would take by the drill's lead if it left 1.5 s after, and far behind the ship after.
        let on_the_late_way: Change = |game| {
            let (ship, ship_velocity, target) = (game.position, game.velocity, game.npcs[0].from);
            let (at, bearing, coast_tau_s) = (Instant::now(), Default::default(), COAST_TAU_S);
            let course = Some(Course { at_s: 0.0, place: target, velocity: [0.0; 3], turns: [0.0; 3] });
            let sight = Sight { at, ship, ship_velocity, target, course, bearing, target_radius_m: 0.0, solar_system_id: None, coast_tau_s, leaping: false, target_leap: None };
            let way = way_after(&sight, aim_after(&sight, 8_000.0, 0.05).unwrap().to, 8_000.0, 1.5);
            let out = add(way.from, scale(normalize(way.velocity).unwrap(), 8_000.0));
            game.players[0].1 = if game.time_s < 8.0 { out } else { add(SHIP, [0.0, -40_000.0, 0.0]) };
        };
        for (alternate_launch_s, holds) in [(None, false), (Some(1.5), true)] {
            let fields = json!({"launch_s": 0.05, "alternate_launch_s": alternate_launch_s});
            let (game, _) = across(fields, |game| {
                (game.players, game.tribe) = (vec![("Mate", add(SHIP, [0.0, -40_000.0, 0.0]), [0.0; 3])], Some(vec!["Mate"]));
                game.later = (0..1_000).map(|n| (f64::from(n) * 0.02, on_the_late_way)).collect();
            })
            .await;
            let fired_s = game.gun.unwrap().shots[0].0;
            assert_eq!(fired_s >= 8.0, holds, "fired at {fired_s:.2} s");
        }
    }
}
