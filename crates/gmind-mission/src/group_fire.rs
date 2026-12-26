//! Whether the ship could still get away if every player around it attacked at this moment.
//!
//! What goes in is how far away each player is now, what they fly, the hull points the ship has left
//! and its own Leap. What comes out is the damage it would take and its chance of dying. No distance is
//! a limit of its own.
//!
//! At 0 s everyone whose weapon reaches the ship opens fire. The others Leap toward it and open fire at
//! the edge of their reach, because nobody fires under Leap. The ship notices the first hit after
//! [`REACT_S`] and an approach after [`SEE_APPROACH_S`], needs one of [`LEAP_STARTS_S`] to turn and start
//! its Leap, and then flies out of their reach. Each player's damage adds up from the first shot until
//! then.
//!
//! The ship's Leap starts sooner or later, a laser hits as often as it was crafted to and may carry a
//! stronger lens, and a ship may fire several lasers as one. So the total is a distribution, and
//! [`Exposure::death_chance`] is the part of it at or above the hull points the ship has left.
//!
//! Every hit counts as landing, nobody needs time to lock, and attackers already point at the ship.
//! [`Arms`] holds what is known about other players. Anyone else counts as firing Cutting Lasers, which
//! nearly every player ship carries, and as flying with two plain Leap Boosters.
//!
//! [`Company`] tells the same for other places than the ship's own, so that it can go on working beside
//! players from a place where they are no danger.

use crate::duel::{CuttingLens, LensDistribution};
use crate::guard::LASER_KILL_RANGE_M;
use crate::safety::{NearbyShipSummary, SafetyLimits};
use anyhow::{Context, Result};
use ghost_world::shapes::{Sphere, Vec3, add, norm, normalize, scale, sub};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

/// Another ship that ours would lose a whole fight against too often, by the odds in the pilot's own duel policy. It is
/// a reason to leave from the moment the game names it, however far away it is and before it has done anything.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stronger {
    pub ball_id: String,
    pub name: String,
    pub distance_m: f64,
    /// The chance that ours is lost.
    pub loss: f64,
}

impl Stronger {
    /// Those among `players` who are no friends and against whom the ship is lost more often than `limits` allow, the
    /// nearest first.
    pub(crate) fn among(players: &[NearbyShipSummary], limits: &SafetyLimits) -> Vec<Self> {
        let Some(policy) = &limits.duel_policy else { return Vec::new() };
        let odds = |ship: &NearbyShipSummary| {
            let loss = policy.loss_to(&ship.ship_name, &ship.name).filter(|loss| *loss > limits.leave_on_sight_above)?;
            Some(Self { ball_id: ship.ball_id.clone(), name: ship.label().into(), distance_m: ship.distance_m, loss })
        };
        let mut stronger: Vec<_> = players.iter().filter(|ship| !ship.friend).filter_map(odds).collect();
        stronger.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        stronger
    }

    pub(crate) fn reason(&self) -> String {
        let (name, km, percent) = (&self.name, self.distance_m / 1_000.0, 100.0 * self.loss);
        format!("\"{name}\" ({km:.1} km) would win a fight against the ship ({percent:.0}% likely)")
    }
}

/// From the first hit until the ship acts: hits arrive as events, which end every wait.
pub(crate) const REACT_S: f64 = 1.0;
/// Until a look shows that someone is coming, when nobody has hit the ship yet.
const SEE_APPROACH_S: f64 = 2.5;
/// From the order until the ship is off at Leap speed, turning included: 21 Leaps from rest, all equally
/// likely. The one in the middle is the usual one.
pub(crate) const LEAP_STARTS_S: [f64; 21] = [
    3.6, 3.9, 5.0, 5.2, 5.4, 5.8, 5.8, 5.9, 6.0, 6.3, 6.5, 6.6, 6.6, 6.7, 7.0, 7.1, 7.3, 7.9, 8.0, 8.2,
    15.8,
];
/// The same for an attacker, who already points at the ship: the median of nine Leaps from switching the
/// Leap on.
const ATTACKER_START_S: f64 = 0.5;
/// From a landing until the game lets the ship move, on average over 167 landings that took 6.1 to 18.8 s.
/// None of 44 orders sent before that moved the ship.
const LANDING_HOLD_S: f64 = 7.1;
/// The ship leaves once its chance of dying, if they all attack, is above this.
pub(crate) const MAX_DEATH_CHANCE: f64 = 0.10;
/// Step of the damage distribution in hull points. Damage is rounded up to it.
const BIN_HP: f64 = 5.0;

const CUTTING_LASER: &str = "Cutting Laser";
/// A Cutting Laser with the standard lens, as in the attacks we logged: the first hit does 26 points of
/// damage, and within 16 s of fire the hits grow to 2.3 times as much.
const FIRST_HIT_HP: f64 = 26.0;
const RAMP_PEAK: f64 = 2.3;
const RAMP_S: f64 = 16.0;

/// Average speed over the first 20 km of a Leap whose boosters give it `top_mps` by estimate. It was
/// 4,000 m/s with two Twin Boosters, estimated at 6,500 m/s.
pub(crate) fn leap_out_mps(top_mps: f64) -> f64 {
    top_mps * (4_000.0 / 6_500.0)
}

/// The same for another ship, whose top speed is known: 4,000 of 7,116 m/s with two Twin Boosters, and
/// 1,230 of 2,078 m/s with two plain ones.
fn leap_in_mps(top_mps: f64) -> f64 {
    top_mps * if top_mps > 5_000.0 { 0.562 } else { 0.592 }
}

/// Top speed of the Leap of a ship that is not listed, with two plain boosters, as most have.
const UNKNOWN_LEAP_MPS: f64 = 2_078.0;
/// What few ships go beyond: the top speed with two Twin Boosters, and the reach of a Railgun. A ship that is not listed
/// counts with these where ours could no longer turn away from it.
const FAST_LEAP_MPS: f64 = 7_118.0;
const LONG_REACH_M: f64 = 45_000.0;

/// How much longer the game holds a ship that landed so many seconds ago.
pub(crate) fn hold_left_s(since_landing_s: Option<f64>) -> f64 {
    since_landing_s.map_or(0.0, |since_s| (LANDING_HOLD_S - since_s).max(0.0))
}

/// Damage from one laser with the standard lens, hitting every `hit_s`, by `t` seconds after it opens
/// fire.
fn laser_damage_by(t: f64, hit_s: f64) -> f64 {
    (0..=(t / hit_s) as u32)
        .map(|n| 1.0 + (RAMP_PEAK - 1.0) * (f64::from(n) * hit_s / RAMP_S).min(1.0))
        .sum::<f64>()
        * FIRST_HIT_HP
}

/// Seconds between the hits of a laser: the least, the usual and the most, depending on how it was
/// crafted.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
struct Cadence(f64, f64, f64);

/// The three lasers that hit us.
impl Default for Cadence {
    fn default() -> Self {
        Self(0.39, 0.45, 0.52)
    }
}

impl Cadence {
    /// Five equally likely ones: the middles of five equal shares of the triangle between the least and
    /// the most with its tip at the usual one.
    fn likely(self) -> [f64; 5] {
        let Self(least, usual, most) = self;
        let width = most - least;
        [0.1, 0.3, 0.5, 0.7, 0.9].map(|share| {
            if share * width < usual - least {
                least + (share * width * (usual - least)).sqrt()
            } else {
                most - ((1.0 - share) * width * (most - usual)).sqrt()
            }
        })
    }
}

/// A weapon other than the Cutting Laser.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Weapon {
    range_m: f64,
    /// Speed of its shots. Without one they arrive at once.
    speed_mps: Option<f64>,
    /// What one of them has done by 0, 1, 2 and more seconds after it opens fire, had its shots arrived
    /// at once.
    damage_by_s: Vec<f64>,
}

impl Weapon {
    fn damage_by(&self, t: f64, distance_m: f64) -> f64 {
        let since_first_s = t - self.speed_mps.map_or(0.0, |speed| distance_m / speed);
        if since_first_s < 0.0 {
            return 0.0;
        }
        let last = self.damage_by_s.len().saturating_sub(1);
        self.damage_by_s.get((since_first_s as usize).min(last)).copied().unwrap_or_default()
    }
}

/// What players shoot with and how fast they Leap, as far as it is known.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default)]
pub struct Arms {
    /// Chance and number of Cutting Lasers that fire as one, on a ship that is not listed.
    unknown: Vec<(f64, f64)>,
    /// By pilot: the weapons aboard, and how many of each fire as one.
    pilots: HashMap<String, HashMap<String, f64>>,
    /// By pilot: how likely each lens is, in the order of [`CuttingLens::ALL`].
    lens: HashMap<String, [f64; 5]>,
    /// By pilot: top speed of their Leap, 0 without one.
    leap_mps: HashMap<String, f64>,
    laser_hit_s: Cadence,
    weapons: HashMap<String, Weapon>,
}

/// Nobody is known, and linked lasers are as common as on the player ships whose modules are known.
impl Default for Arms {
    fn default() -> Self {
        Self {
            unknown: vec![(0.835, 1.0), (0.142, 2.0), (0.023, 4.0)],
            pilots: HashMap::new(),
            lens: HashMap::new(),
            leap_mps: HashMap::new(),
            laser_hit_s: Cadence::default(),
            weapons: HashMap::new(),
        }
    }
}

impl Arms {
    /// Reads the JSON file at `path`, if there is one.
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading player weapons {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("parsing player weapons {}", path.display()))
    }

    /// How many pilots are listed.
    pub fn known_pilots(&self) -> usize {
        self.pilots.len()
    }

    /// In how many seconds `player` could have the ship in reach at the soonest: they come at the top speed of their Leap
    /// from now on.
    fn comes_in_s(&self, player: &NearbyShipSummary) -> f64 {
        let reach_m = |name: &String| match &name[..] {
            CUTTING_LASER => LASER_KILL_RANGE_M,
            other => self.weapons.get(other).map_or(LONG_REACH_M, |weapon| weapon.range_m),
        };
        let listed = self.pilots.get(&player.name).into_iter().flatten();
        let reach_m = listed.map(|(name, _)| reach_m(name)).reduce(f64::max).unwrap_or(LONG_REACH_M);
        let leap_mps = self.leap_mps.get(&player.name).copied().unwrap_or(FAST_LEAP_MPS);
        let short_m = player.distance_m - reach_m;
        if short_m > 0.0 { short_m / leap_mps } else { 0.0 }
    }

    /// In how many seconds the first of these `players` around a ship at `here` could have one at `place` in reach at the
    /// soonest, 0 when one has. A player without a position counts as being as near to it as they can be.
    pub(crate) fn first_comes_in_s(&self, players: &[NearbyShipSummary], here: Vec3, place: Vec3) -> f64 {
        seen_from(players, here, place).iter().map(|player| self.comes_in_s(player)).fold(f64::INFINITY, f64::min)
    }

    /// The weapons of `player`.
    fn shots<'a>(&'a self, player: &'a NearbyShipSummary) -> Vec<Shot<'a>> {
        let leap_mps = self.leap_mps.get(&player.name).copied().unwrap_or(UNKNOWN_LEAP_MPS);
        let shot = |name, together, other: Option<&'a Weapon>| {
            let range_m = other.map_or(LASER_KILL_RANGE_M, |weapon| weapon.range_m);
            let short_m = player.distance_m - range_m;
            let from_s = if short_m > 0.0 {
                ATTACKER_START_S + short_m / leap_in_mps(leap_mps)
            } else {
                0.0
            };
            Shot { player, name, together, other, range_m, from_s, until_s: f64::INFINITY }
        };
        let listed = self.pilots.get(&player.name).into_iter().flatten();
        let mut shots: Vec<Shot<'a>> = listed
            .filter_map(|(name, together)| {
                let together = vec![(1.0, *together)];
                if name == CUTTING_LASER {
                    return Some(shot(CUTTING_LASER, together, None));
                }
                Some(shot(name, together, Some(self.weapons.get(name)?)))
            })
            .collect();
        if shots.is_empty() {
            shots.push(shot(CUTTING_LASER, self.unknown.clone(), None));
        }
        shots
    }

    fn lenses(&self, pilot: &str) -> LensDistribution {
        self.lens.get(pilot).copied().map(LensDistribution::normalized).unwrap_or_default()
    }

    /// Damage from one of the weapons of `shot`, with a standard lens. A laser hits every `hit_s`.
    fn damage(shot: &Shot, hit_s: f64) -> f64 {
        let t = shot.until_s - shot.from_s;
        let distance_m = shot.player.distance_m.min(shot.range_m);
        shot.other
            .map_or_else(|| laser_damage_by(t, hit_s), |weapon| weapon.damage_by(t, distance_m))
    }

    /// Damage from all weapons of `shot`, with standard lenses, the usual cadence and the likeliest
    /// number of them.
    fn usual_damage(&self, shot: &Shot) -> f64 {
        shot.likeliest() * Self::damage(shot, self.laser_hit_s.1)
    }

    /// The chance that `shots` together do `hull_left` points of damage or more.
    fn death_chance(&self, shots: &[Shot], hull_left: f64) -> f64 {
        if shots.is_empty() {
            return 0.0;
        }
        // The chance of each amount of damage. The last one is a dead ship.
        let dead = (hull_left / BIN_HP).ceil().max(0.0) as usize;
        let mut chances = vec![0.0; dead + 1];
        chances[0] = 1.0;
        for shot in shots {
            let lenses = self.lenses(&shot.player.name);
            // Only a Cutting Laser takes a lens and is crafted to a cadence.
            let each: Vec<(f64, f64)> = if shot.other.is_some() {
                vec![(1.0, Self::damage(shot, 0.0))]
            } else {
                let crafted = self.laser_hit_s.likely().map(|hit_s| Self::damage(shot, hit_s));
                let share = 1.0 / crafted.len() as f64;
                let lens = |lens: CuttingLens| {
                    let chance = lenses.prob(lens) * share;
                    crafted.map(|damage| (chance, damage * lens.default_damage_ratio()))
                };
                CuttingLens::ALL.into_iter().flat_map(lens).collect()
            };
            let mut next = vec![0.0; dead + 1];
            for (count_chance, together) in &shot.together {
                for (each_chance, damage) in &each {
                    let step = (damage * together / BIN_HP).ceil() as usize;
                    for (taken, chance) in chances.iter().enumerate().filter(|(_, c)| **c > 0.0) {
                        next[(taken + step).min(dead)] += chance * count_chance * each_chance;
                    }
                }
            }
            chances = next;
        }
        chances[dead]
    }
}

/// A player's weapon, and when it fires on the ship.
#[derive(Clone)]
struct Shot<'a> {
    player: &'a NearbyShipSummary,
    name: &'a str,
    /// The chance of each number of them that fire as one.
    together: Vec<(f64, f64)>,
    other: Option<&'a Weapon>,
    range_m: f64,
    /// Seconds until it can open fire, and until the ship is out of its reach.
    from_s: f64,
    until_s: f64,
}

impl Shot<'_> {
    /// The likeliest number that fire as one.
    fn likeliest(&self) -> f64 {
        let likeliest = self.together.iter().max_by(|a, b| a.0.total_cmp(&b.0));
        likeliest.map_or(1.0, |(_, together)| *together)
    }
}

/// The weapons of each player, nearest first.
fn weapons<'a>(players: &'a [NearbyShipSummary], arms: &'a Arms) -> Vec<Vec<Shot<'a>>> {
    let mut nearest_first: Vec<&NearbyShipSummary> = players.iter().collect();
    nearest_first.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    nearest_first.into_iter().map(|player| arms.shots(player)).collect()
}

/// What `players`, nearest first and each with their weapons, fire at the ship before it is out of their
/// reach, if it can give no order for `busy_s` and its Leap starts `start_s` after the order.
fn fired_on<'a>(
    players: &[Vec<Shot<'a>>],
    arms: &Arms,
    leap_out_mps: f64,
    busy_s: f64,
    start_s: f64,
) -> Vec<Shot<'a>> {
    let first_shot_s = players.iter().flatten().map(|shot| shot.from_s).fold(f64::INFINITY, f64::min);
    let off_s = (first_shot_s + REACT_S).min(SEE_APPROACH_S).max(busy_s) + start_s;
    let fired = players.iter().enumerate().filter_map(|(i, shots)| {
        // Everyone uses the weapon that does the most before the ship is out of its reach.
        let in_time = shots.iter().filter_map(|shot| {
            let (range_m, distance_m) = (shot.range_m, shot.player.distance_m);
            // Whoever has to come closer has the ship at the edge of their reach, which it leaves as soon
            // as it moves. It flies straight away from the nearest player. Only distances are known, so
            // the others count as abeam of it.
            let way_m = if distance_m > range_m {
                0.0
            } else if i == 0 {
                range_m - distance_m
            } else {
                (range_m.powi(2) - distance_m.powi(2)).sqrt()
            };
            let until_s = off_s + way_m / leap_out_mps;
            (shot.from_s < until_s).then(|| Shot { until_s, ..shot.clone() })
        });
        in_time.max_by(|a, b| arms.usual_damage(a).total_cmp(&arms.usual_damage(b)))
    });
    fired.collect()
}

/// The chance that `players` kill a ship that stays where it is for `gone_s` more seconds, and is then gone.
pub(crate) fn chance_to_die_by(gone_s: f64, players: &[NearbyShipSummary], arms: &Arms, hull_left: f64) -> f64 {
    let players = weapons(players, arms);
    let fired_on = players.iter().filter_map(|shots| {
        let in_time = shots.iter().filter(|shot| shot.from_s < gone_s).map(|shot| Shot { until_s: gone_s, ..shot.clone() });
        in_time.max_by(|a, b| arms.usual_damage(a).total_cmp(&arms.usual_damage(b)))
    });
    arms.death_chance(&fired_on.collect::<Vec<_>>(), hull_left)
}

/// A player who could hit the ship before it got away.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attacker {
    pub ball_id: String,
    pub name: String,
    pub distance_m: f64,
    pub weapon: String,
    /// How many of them fire as one, where that is known.
    pub together: Option<f64>,
    /// Seconds until they have the ship in reach.
    pub from_s: f64,
}

/// What the players around the ship could do to it before it got away.
///
/// All but `death_chance` is for a Leap that starts as fast as usual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exposure {
    /// Those who could hit the ship before it got away, nearest first.
    pub attackers: Vec<Attacker>,
    pub hull_left: f64,
    /// How fast the ship's Leap would carry it away, in m/s on average.
    pub leap_out_mps: f64,
    /// Seconds for which the game still holds the ship after a landing. The other numbers leave them out,
    /// because until then the ship can no more leave than decide to stay.
    pub held_s: f64,
    /// Damage by the time the ship is out of everyone's reach, if they all use standard lenses and the
    /// likeliest number of weapons.
    pub damage_at_escape: f64,
    /// Seconds until then.
    pub seconds_to_safety: f64,
    pub death_chance: f64,
}

impl Exposure {
    /// `players` are the player ships around the ship, and `leap_out_mps` is its [`leap_out_mps`].
    pub fn new(players: &[NearbyShipSummary], arms: &Arms, hull_left: f64, leap_out_mps: f64) -> Self {
        Self::when_busy(players, arms, hull_left, leap_out_mps, 0.0)
    }

    /// The same for a ship that can give no order to leave for `busy_s` from now.
    pub(crate) fn when_busy(
        players: &[NearbyShipSummary],
        arms: &Arms,
        hull_left: f64,
        leap_out_mps: f64,
        busy_s: f64,
    ) -> Self {
        let players = weapons(players, arms);
        let fired_on = LEAP_STARTS_S.map(|start_s| fired_on(&players, arms, leap_out_mps, busy_s, start_s));
        let chances = fired_on.iter().map(|shots| arms.death_chance(shots, hull_left));
        let death_chance = chances.sum::<f64>() / LEAP_STARTS_S.len() as f64;
        // When only a slow start would let anyone hit the ship, the slowest one tells who.
        let usual = &fired_on[LEAP_STARTS_S.len() / 2];
        let shots = if usual.is_empty() { &fired_on[LEAP_STARTS_S.len() - 1] } else { usual };
        let attackers = shots.iter().map(|shot| Attacker {
            ball_id: shot.player.ball_id.clone(),
            name: shot.player.label().to_owned(),
            distance_m: shot.player.distance_m,
            weapon: shot.name.to_owned(),
            together: (shot.together.len() == 1).then(|| shot.likeliest()),
            from_s: shot.from_s,
        });
        Self {
            attackers: attackers.collect(),
            hull_left,
            leap_out_mps,
            held_s: 0.0,
            damage_at_escape: shots.iter().fold(0.0, |sum, shot| sum + arms.usual_damage(shot)),
            seconds_to_safety: shots.iter().map(|shot| shot.until_s).fold(0.0, f64::max),
            death_chance,
        }
    }

    /// The players to leave behind, nearest first: those who have the ship in reach now, or else all who
    /// would come.
    pub fn to_leave(&self) -> impl Iterator<Item = &Attacker> {
        let in_reach = self.attackers.iter().any(|player| player.from_s == 0.0);
        self.attackers.iter().filter(move |player| !in_reach || player.from_s == 0.0)
    }

    /// Whether the player ship with this id could hit the ship before it got away.
    pub fn counts(&self, ball_id: &str) -> bool {
        self.attackers.iter().any(|player| player.ball_id == ball_id)
    }

    pub fn must_leave(&self) -> bool {
        self.death_chance > MAX_DEATH_CHANCE
    }

    /// Who could hit the ship, in words.
    pub fn who(&self) -> String {
        let players = self.attackers.iter().map(|p| {
            let known = p.together.map(|n| format!(" with {n} x {}", p.weapon)).unwrap_or_default();
            let comes = if p.from_s > 0.0 {
                format!(", in reach after {:.1} s", p.from_s)
            } else {
                String::new()
            };
            format!("\"{}\" {:.1} km{known}{comes}", p.name, p.distance_m / 1000.0)
        });
        players.collect::<Vec<_>>().join("; ")
    }

    /// The numbers in words, for a refusal.
    pub fn reason(&self) -> String {
        format!(
            "if every player attacked now ({}), the ship would take {:.0} damage on {:.0} hull points in the {:.1} s it usually needs to get away ({:.0}% chance of dying)",
            self.who(),
            self.damage_at_escape,
            self.hull_left,
            self.seconds_to_safety,
            100.0 * self.death_chance,
        )
    }
}

/// How far apart the places are at which the danger on a way is worked out.
const WAY_STEP_M: f64 = 2_000.0;

/// Directions spread evenly all round.
pub(crate) fn all_round() -> impl Iterator<Item = Vec3> {
    const COUNT: u32 = 32;
    let golden_angle = PI * (3.0 - 5f64.sqrt());
    (0..COUNT).map(f64::from).map(move |n| {
        let up = 1.0 - (2.0 * n + 1.0) / f64::from(COUNT);
        let (sin, cos) = (n * golden_angle).sin_cos();
        let out = (1.0 - up * up).sqrt();
        [out * cos, up, out * sin]
    })
}

/// The players around the ship and where they are, to work out the danger at other places than its own.
#[derive(Debug, Clone)]
pub struct Company {
    here: Vec3,
    players: Vec<NearbyShipSummary>,
    arms: Arc<Arms>,
    hull_left: f64,
    leap_out_mps: f64,
}

impl Company {
    /// `danger` is the danger at `here`, where the ship is. A player without a position counts as being as
    /// near to any other place as they can be.
    pub fn new(here: Vec3, players: Vec<NearbyShipSummary>, arms: Arc<Arms>, danger: &Exposure) -> Self {
        let Exposure { hull_left, leap_out_mps, .. } = *danger;
        Self { here, players, arms, hull_left, leap_out_mps }
    }

    /// The danger to the ship at `place` while everyone else stays where they are.
    pub fn danger_at(&self, place: Vec3) -> Exposure {
        Exposure::new(&self.seen_from(place), &self.arms, self.hull_left, self.leap_out_mps)
    }

    /// The danger at `place`, or where the ship would first have to leave on the straight way there.
    pub fn danger_up_to(&self, place: Vec3) -> Exposure {
        let way = sub(place, self.here);
        let steps = (norm(way) / WAY_STEP_M).ceil();
        let mut on_it = (1..steps as u32).map(|n| add(self.here, scale(way, f64::from(n) / steps)));
        let first = on_it.find_map(|there| Some(self.danger_at(there)).filter(Exposure::must_leave));
        first.unwrap_or_else(|| self.danger_at(place))
    }

    /// Whether nobody could hit the ship before it got away, wherever within `around_m` of `place` it is.
    pub fn is_out_of_reach(&self, place: Vec3, around_m: f64) -> bool {
        let slowest_s = LEAP_STARTS_S[LEAP_STARTS_S.len() - 1];
        let mut players = self.seen_from(place);
        for player in &mut players {
            player.distance_m = (player.distance_m - around_m).max(0.0);
        }
        fired_on(&weapons(&players, &self.arms), &self.arms, self.leap_out_mps, 0.0, slowest_s).is_empty()
    }

    /// Where the ship can go and stay to work on `body`: `wanted`, or else the safest place `gap_m` from its
    /// surface. When there is none, the danger that keeps the ship from the safest one.
    pub fn place_beside(&self, body: &Sphere, wanted: Vec3, gap_m: f64) -> Result<Vec3, Exposure> {
        let is_safe = |place: Vec3| !self.danger_up_to(place).must_leave();
        if is_safe(wanted) {
            return Ok(wanted);
        }
        let behind = self.players.iter().filter_map(|player| normalize(sub(body.center, player.position?)));
        let around = behind.chain(all_round()).map(|way| {
            let place = add(body.center, scale(way, body.radius + gap_m));
            (self.danger_at(place).death_chance, place)
        });
        let mut around: Vec<(f64, Vec3)> = around.collect();
        around.sort_by(|a, b| a.0.total_cmp(&b.0));
        let safe = around.iter().take_while(|(chance, _)| *chance <= MAX_DEATH_CHANCE);
        let place = safe.map(|(_, place)| *place).find(|place| is_safe(*place));
        place.ok_or_else(|| {
            let danger = self.danger_at(around[0].1);
            if danger.must_leave() { danger } else { self.danger_up_to(around[0].1) }
        })
    }

    fn seen_from(&self, place: Vec3) -> Vec<NearbyShipSummary> {
        seen_from(&self.players, self.here, place)
    }
}

/// These `players` around a ship at `here`, each as far away as from `place`, or as they are at least.
fn seen_from(players: &[NearbyShipSummary], here: Vec3, place: Vec3) -> Vec<NearbyShipSummary> {
    let way_m = norm(sub(place, here));
    let seen = players.iter().map(|player| {
        let least_m = (player.distance_m - way_m).max(0.0);
        let distance_m = player.position.map_or(least_m, |at| norm(sub(at, place)));
        NearbyShipSummary { distance_m, ..player.clone() }
    });
    seen.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWIN_BOOSTERS: f64 = 6_500.0;

    /// Weapons whose shots take 1 s for 5 km and do 300 points of damage every 4 s.
    const ARMS: &str = r#"{
        "unknown": [[0.9, 1.0], [0.1, 4.0]],
        "pilots": {
            "Single": {"Cutting Laser": 1},
            "Bright": {"Cutting Laser": 1},
            "Quad": {"Cutting Laser": 4},
            "Quick Quad": {"Cutting Laser": 4},
            "Slow Quad": {"Cutting Laser": 4},
            "Gunner": {"Cutting Laser": 1, "Long Gun": 2, "Never Described": 9}
        },
        "lens": {"Bright": [0.6, 0.0, 0.0, 0.0, 0.4]},
        "leap_mps": {"Quad": 2078, "Quick Quad": 7116.5, "Slow Quad": 0},
        "weapons": {
            "Long Gun": {"range_m": 40000, "speed_mps": 5000, "damage_by_s": [300, 300, 300, 300, 600, 600, 600, 600, 900]},
            "Ray": {"range_m": 30000, "speed_mps": null, "damage_by_s": [10, 20]}
        }
    }"#;

    #[test]
    fn a_player_can_be_there_as_soon_as_their_leap_and_their_longest_weapon_allow() {
        let arms: Arms = serde_json::from_str(ARMS).unwrap();
        for (name, km, comes_s) in [
            ("Quad", 12.0, 0.0),
            ("Quad", 93.0, 81_000.0 / 2_078.0),
            ("Quick Quad", 93.0, 81_000.0 / 7_116.5),
            ("Slow Quad", 12.0, 0.0),
            ("Slow Quad", 12.1, f64::INFINITY),
            // One of its weapons, and all of a ship that is not listed, are as good as any that is common.
            ("Gunner", 45.0, 0.0),
            ("Stranger", 45.0, 0.0),
            ("Stranger", 323.0, 278_000.0 / 7_118.0),
        ] {
            assert_eq!(arms.first_comes_in_s(&ships(&[(name, km)]), [0.0; 3], [0.0; 3]), comes_s, "{name} at {km} km");
        }
        // Where the ship goes counts, for one whose place nobody knows as if they were ahead, and the first of several.
        let mut players = ships(&[("Quad", 60.0), ("Slow Quad", 50.0)]);
        let comes_in_s = |players: &[NearbyShipSummary]| arms.first_comes_in_s(players, [0.0; 3], [0.0, 0.0, -33_000.0]);
        assert_eq!(comes_in_s(&players), 15_000.0 / 2_078.0);
        players[0].position = Some([0.0, 0.0, 60_000.0]);
        assert_eq!(comes_in_s(&players), 81_000.0 / 2_078.0);
        players[1].position = Some([0.0, 0.0, -20_000.0]);
        assert_eq!(comes_in_s(&players), 81_000.0 / 2_078.0, "13 km from where one without a Leap is");
        players[1].position = Some([0.0, 0.0, -30_000.0]);
        assert_eq!(comes_in_s(&players), 0.0);
    }

    fn around(players: &[(&str, f64)], hull_left: f64, top_mps: f64) -> Exposure {
        let arms = serde_json::from_str(ARMS).unwrap();
        Exposure::new(&ships(players), &arms, hull_left, leap_out_mps(top_mps))
    }

    fn ships(players: &[(&str, f64)]) -> Vec<NearbyShipSummary> {
        let ship = |(name, km): &(&str, f64)| NearbyShipSummary {
            ball_id: (*name).into(),
            name: (*name).into(),
            distance_m: km * 1_000.0,
            ..Default::default()
        };
        players.iter().map(ship).collect()
    }

    #[test]
    fn nobody_who_could_come_in_time_is_no_danger() {
        for hull_left in [2_100.0, 0.0] {
            let far = [("a", 34.4), ("Slow Quad", 12.1), ("Quad", 34.4), ("Quick Quad", 83.7)];
            let e = around(&far, hull_left, TWIN_BOOSTERS);
            assert!(e.attackers.is_empty() && !e.must_leave(), "{e:?}");
            assert_eq!((e.death_chance, e.damage_at_escape, e.seconds_to_safety), (0.0, 0.0, 0.0));
        }
    }

    #[test]
    fn a_player_out_of_reach_counts_by_what_they_could_do_once_they_have_leapt_in() {
        for (name, km, damage, chance) in [
            ("Single", 3.0, 791.6, 0.015),
            ("Quad", 14.0, 2_120.3, 0.493),
            ("Quad", 20.0, 558.0, 0.053),
            ("Quad", 40.0, 0.0, 0.0),
            ("Quick Quad", 20.0, 1_959.3, 0.365),
            ("Quick Quad", 30.0, 1_072.9, 0.079),
        ] {
            let e = around(&[(name, km)], 2_100.0, TWIN_BOOSTERS);
            let off = (e.damage_at_escape - damage, e.death_chance - chance);
            assert!(off.0.abs() < 0.1 && off.1.abs() < 0.001, "{name} at {km} km: {e:?}");
        }
        // 8 km at 1,230 m/s. The ship saw them come and was away 2.5 + 6.5 s after they started.
        let e = around(&[("Quad", 20.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((e.attackers[0].from_s - 7.0).abs() < 0.01, "{e:?}");
        assert_eq!(e.seconds_to_safety, 9.0);
        let words = e.reason();
        assert!(words.contains("\"Quad\" 20.0 km with 4 x Cutting Laser, in reach after 7.0 s"), "{words}");
    }

    #[test]
    fn a_ship_that_stays_is_hit_until_it_is_gone_by_those_who_can_reach_it_by_then() {
        let arms = serde_json::from_str(ARMS).unwrap();
        let chance = |name, km, gone_s, hull_left| chance_to_die_by(gone_s, &ships(&[(name, km)]), &arms, hull_left);
        let staying = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0].map(|gone_s| chance("Single", 3.0, gone_s, 2_100.0));
        assert!(staying.is_sorted() && staying[0] == 0.0 && staying[5] > 0.9, "{staying:?}");
        // 28 km at 1,230 m/s take 23.3 s.
        assert_eq!(chance("Quad", 40.0, 23.0, 1.0), 0.0);
        assert!(chance("Quad", 40.0, 33.0, 2_100.0) > 0.9);
        // Each player fires what does the most: two guns 1,800 points in 13 s, where a laser does some 1,200.
        assert_eq!(chance("Gunner", 3.0, 13.0, 1_800.0), 1.0);
        assert!(chance("Single", 3.0, 13.0, 1_800.0) < 0.1);
        assert_eq!(chance("Gunner", 3.0, 13.0, 1_810.0), 0.0);
    }

    #[test]
    fn a_slow_start_of_the_leap_is_a_risk_of_its_own() {
        // They would be too late for all but the slowest of 21 starts, by which time they have done enough.
        let e = around(&[("Quick Quad", 50.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((e.death_chance - 1.0 / 21.0).abs() < 1e-9 && !e.must_leave(), "{e:?}");
        assert!(e.counts("Quick Quad") && e.damage_at_escape > 2_100.0, "{e:?}");
        assert!((e.seconds_to_safety - (2.5 + 15.8)).abs() < 1e-9, "{e:?}");
    }

    #[test]
    fn a_landing_holds_the_ship_for_seven_seconds() {
        assert_eq!([None, Some(20.0)].map(hold_left_s), [0.0, 0.0]);
        assert!((hold_left_s(Some(2.0)) - 5.1).abs() < 1e-9);
    }

    #[test]
    fn a_laser_does_what_the_logged_ones_did() {
        // One laser and two that fired as one, by the game's clock, each with the cadence it showed.
        for (seconds, lasers, hit_s, logged) in [
            (9.0, 1.0, 0.45, 678.0),
            (11.0, 1.0, 0.45, 897.0),
            (20.0, 1.0, 0.45, 1_968.0),
            (9.0, 2.0, 0.52, 1_406.0),
        ] {
            let off = lasers * laser_damage_by(seconds, hit_s) / logged - 1.0;
            assert!(off.abs() < 0.11, "{lasers} after {seconds} s: {:.0}% off", 100.0 * off);
        }
    }

    #[test]
    fn a_laser_may_be_crafted_to_hit_more_or_less_often() {
        let likely = Cadence(0.3, 0.4, 0.6).likely();
        assert!(likely.windows(2).all(|w| w[0] < w[1]) && likely[0] > 0.3 && likely[4] < 0.6, "{likely:?}");
        // Half of the triangle lies below 0.4268.
        assert!((likely[2] - (0.6 - 0.03_f64.sqrt())).abs() < 1e-9, "{likely:?}");

        let with = |laser_hit_s: &str| {
            let arms = ARMS.replacen('{', &format!("{{\"laser_hit_s\": {laser_hit_s},"), 1);
            let arms = serde_json::from_str(&arms).unwrap();
            let quad = ships(&[("Quad", 20.0)]);
            Exposure::new(&quad, &arms, 2_100.0, leap_out_mps(TWIN_BOOSTERS))
        };
        assert_eq!(with("[0.39, 0.45, 0.52]"), around(&[("Quad", 20.0)], 2_100.0, TWIN_BOOSTERS));
        let (quick, slow) = (with("[0.2, 0.21, 0.22]"), with("[0.8, 0.81, 0.82]"));
        assert!(quick.damage_at_escape > 2.0 * slow.damage_at_escape, "{quick:?} {slow:?}");
        assert!(quick.death_chance > slow.death_chance, "{quick:?} {slow:?}");
    }

    #[test]
    fn more_players_a_weaker_hull_or_a_slower_leap_make_the_ship_leave() {
        let one = around(&[("Single", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert!(one.death_chance > 0.01 && !one.must_leave(), "{one:?}");
        assert!(around(&[("Single", 3.0); 2], 2_100.0, TWIN_BOOSTERS).must_leave());
        assert!(around(&[("Single", 3.0)], 900.0, TWIN_BOOSTERS).must_leave());
        // Two plain boosters.
        let slower = around(&[("Single", 3.0)], 2_100.0, 2_000.0);
        assert!(slower.death_chance > 2.0 * one.death_chance, "{slower:?}");
    }

    #[test]
    fn linked_lasers_count_as_many_as_the_ship_has_or_may_have() {
        let near = |name| around(&[(name, 3.0)], 2_100.0, TWIN_BOOSTERS);
        let (single, quad, unknown) = (near("Single"), near("Quad"), near("Stranger"));
        assert!(quad.death_chance > 0.9, "{quad:?}");
        let words = quad.reason();
        assert!(words.contains("\"Quad\" 3.0 km with 4 x Cutting Laser)"), "{words}");
        // One unknown ship in ten has four.
        let mixed = 0.1 * quad.death_chance + 0.9 * single.death_chance;
        assert!((unknown.death_chance - mixed).abs() < 1e-9, "{unknown:?}");
        assert_eq!(unknown.attackers[0].together, None);
        // One stranger is a small risk by default, two are not.
        let alone = |players: usize| {
            let players = ships(&vec![("Stranger", 3.0); players]);
            Exposure::new(&players, &Arms::default(), 2_100.0, leap_out_mps(TWIN_BOOSTERS))
        };
        assert!(!alone(1).must_leave() && alone(2).must_leave(), "{:?} {:?}", alone(1), alone(2));
    }

    #[test]
    fn a_pilot_known_for_strong_lenses_is_a_bigger_risk() {
        let bright = around(&[("Bright", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert!(bright.must_leave() && bright.death_chance < 0.5, "{bright:?}");
    }

    #[test]
    fn a_weapon_that_reaches_farther_counts_from_farther() {
        let far = around(&[("Gunner", 30.0)], 2_100.0, TWIN_BOOSTERS);
        assert_eq!((&*far.attackers[0].weapon, far.attackers[0].together), ("Long Gun", Some(2.0)));
        // 10 km to go at 4 km/s after 7.5 s, less 6 s of flight: two guns with two shots each.
        assert_eq!((far.seconds_to_safety, far.damage_at_escape), (10.0, 1_200.0));
        assert_eq!(far.death_chance, 0.0);
        // Near by it is still the stronger of the two.
        assert_eq!(around(&[("Gunner", 5.0)], 2_100.0, TWIN_BOOSTERS).attackers[0].weapon, "Long Gun");
    }

    /// Players at these places, in km from a ship at the origin that has 2,100 hull points left.
    fn company(players: &[(&str, Vec3)]) -> Company {
        let arms: Arms = serde_json::from_str(ARMS).unwrap();
        let ship = |(name, km): &(&str, Vec3)| NearbyShipSummary {
            position: Some(scale(*km, 1_000.0)),
            ..ships(&[(*name, norm(*km))]).remove(0)
        };
        let players: Vec<_> = players.iter().map(ship).collect();
        let danger = Exposure::new(&players, &arms, 2_100.0, leap_out_mps(TWIN_BOOSTERS));
        Company::new([0.0; 3], players, Arc::new(arms), &danger)
    }

    #[test]
    fn the_danger_at_another_place_is_that_of_a_ship_there() {
        let mut company = company(&[("Quad", [30.0, 0.0, 0.0]), ("Single", [0.0, 9.0, 0.0])]);
        let there = company.danger_at([10_000.0, 0.0, 0.0]);
        let expected = around(&[("Quad", 20.0), ("Single", 181f64.sqrt())], 2_100.0, TWIN_BOOSTERS);
        let (Exposure { attackers, .. }, Exposure { attackers: others, .. }) = (&there, &expected);
        assert_eq!(attackers.len(), others.len());
        assert!((there.death_chance - expected.death_chance).abs() < 1e-9, "{there:?} {expected:?}");
        // The game may not tell where someone is. They could be right there.
        for player in &mut company.players {
            player.position = None;
        }
        let there = company.danger_at([10_000.0, 0.0, 0.0]);
        let expected = around(&[("Quad", 20.0), ("Single", 0.0)], 2_100.0, TWIN_BOOSTERS);
        assert!((there.death_chance - expected.death_chance).abs() < 1e-9, "{there:?} {expected:?}");
    }

    #[test]
    fn the_ship_works_from_the_side_of_a_rock_where_players_are_no_danger() {
        // Four lasers in line hit from 12 km, and their Leap is slow.
        let rock = |km: Vec3| Sphere { center: scale(km, 1_000.0), radius: 500.0 };
        let beside = |player: Vec3, rock: &Sphere, wanted: Vec3| {
            company(&[("Quad", player)]).place_beside(rock, scale(wanted, 1_000.0), 2_000.0)
        };
        let (near, far) = (rock([5.0, 0.0, 0.0]), [7.5, 0.0, 0.0]);
        // They are little enough danger from 17 km on.
        let must_leave = |km: f64| around(&[("Quad", km)], 2_100.0, TWIN_BOOSTERS).must_leave();
        assert!(must_leave(16.0) && !must_leave(17.0));
        assert_eq!(beside([26.0, 0.0, 0.0], &near, far).unwrap(), [7_500.0, 0.0, 0.0], "as it wanted to");
        let place = beside([22.0, 0.0, 0.0], &near, far).unwrap();
        assert!(norm(sub(place, [2_500.0, 0.0, 0.0])) < 1.0, "{place:?} is not on the far side from them");
        let danger = beside([18.0, 0.0, 0.0], &near, far).unwrap_err();
        assert!(danger.must_leave() && (danger.attackers[0].distance_m - 15_500.0).abs() < 1.0, "{danger:?}");
        // Far enough from them, but the way there leads past them.
        let danger = beside([20.0, 10.0, 0.0], &rock([40.0, 0.0, 0.0]), [42.5, 0.0, 0.0]).unwrap_err();
        assert!(danger.must_leave() && danger.attackers[0].distance_m < 17_000.0, "{danger:?}");
    }

    #[test]
    fn directions_all_round_leave_no_wide_gap() {
        let ways: Vec<Vec3> = all_round().collect();
        assert!(ways.iter().all(|way| (norm(*way) - 1.0).abs() < 1e-9));
        for to in (0..500).map(|n| f64::from(n) * 0.7).map(|n| [n.sin(), (1.3 * n).cos(), (0.6 * n).sin()]) {
            let to = normalize(to).unwrap();
            let nearest = ways.iter().map(|way| norm(sub(*way, to))).fold(f64::INFINITY, f64::min);
            assert!(nearest < 0.5, "nothing within 29 degrees of {to:?}");
        }
    }

    #[test]
    fn the_nearest_player_is_left_behind_first() {
        let e = around(&[("Single", 9.0), ("Single", 3.0)], 2_100.0, TWIN_BOOSTERS);
        assert_eq!(e.attackers[0].distance_m, 3_000.0);
        // 9 km from the nearest at 4 km/s, and sqrt(144 - 81) km abeam of the other, after 7.5 s.
        assert!((e.seconds_to_safety - (7.5 + 9.0 / 4.0)).abs() < 1e-9, "{e:?}");
        let by = |t| laser_damage_by(t, 0.45);
        let expected = by(7.5 + 9.0 / 4.0) + by(7.5 + 63f64.sqrt() / 4.0);
        assert!((e.damage_at_escape - expected).abs() < 1e-9, "{e:?}");
    }
}
