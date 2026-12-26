//! What the raiders around the ship could do to it before it got away, if they all attacked now.
//!
//! A raider's shot lands at once, so the ship cannot evade it, but many miss, and more of them from farther away. How
//! often a raider of each kind shoots, how hard its gun hits, how far it reaches and how fast the raider comes nearer are
//! figures of the game. Only the game's server knows how likely a shot is to hit. One rule fits the 1,005 shots by nine
//! kinds whose shooter the logs tell, however fast the ship flew: every second one hits from a sixteenth of the gun's
//! accuracy falloff. It holds from afar too: from beyond a third of the falloff it expects 7 hits of the 1,288 shots in
//! ten days of logs, and 6 were. A hit does between half and one and a half times the usual damage of its kind.
//!
//! So [`Raid`] goes through the shots that they would fire until the ship is gone, and works out the chance of each
//! number of hull points that it may have left. For a kind that it does not know, it does so for five equally likely
//! cases, from a gun much weaker than the guess to a much stronger one.
//!
//! Their guns still reach the ship after a Leap, so it gets away from them by cast. They hit it far less often from
//! there, though, and a cast takes a while. So the ship Leaps away first when it is likelier to live through both than
//! through a cast from where it is.
//!
//! A hit of an Armilla or a Mycena also brings Corruption to the pilot's shell, as none of 219 hits of other kinds did.
//! It rises by 0.5% to 3.5% a second while they go on, and for some 15 s longer. Beside an Armilla it was full after 44 s
//! and then injured the shell by 10 points every 3 s, of which 100 kill. Once nobody hits the ship any more it falls by
//! 1% a second. So the ship leaves at the first sign of it, and by Leap, because a cast alone takes nearly as long as
//! all of that.

use crate::exec::cast::FORMS_S;
use crate::exec::repair::{RUN_HP, RUN_S};
use crate::group_fire::{LEAP_STARTS_S, MAX_DEATH_CHANCE, REACT_S, hold_left_s};
use crate::safety::{LONGEST_BEAM_M, NearbyShipSummary};
use ghost_world::leap::DEFAULT_ESCAPE_LEAP_DISTANCE_M;
use ghost_world::shapes::{Vec3, add, scale};
use serde::Serialize;
use std::f64::consts::E;

/// From the decision to cast away until nothing hits the ship any more: 5 to 7 s until the cast charges, 14.4 s of
/// charge for a place 300 million km away in empty space, and the time in which it forms. In 87 s of transits and
/// landings raiders fired 3 shots, where 29 were due.
const CAST_AWAY_S: f64 = 6.0 + 14.4 + FORMS_S;
/// The same for a cast that only goes [`HOP_M`](crate::guard::HOP_M), which charges for 3.7 s.
const HOP_AWAY_S: f64 = 6.0 + 3.7 + FORMS_S;
/// From a landing until the game takes the next cast: 19.9 to 21.6 s in 94 readings.
const NEXT_CAST_S: f64 = 20.5;
/// How much less likely the ship has to die by a Leap first, because that takes it half a minute longer.
const WORTH_A_LEAP: f64 = 0.01;
/// From this share of a gun's accuracy falloff every second shot hits. The shots in the logs allow 1/17.6 to 1/14.3.
const EVERY_SECOND_HITS: f64 = 1.0 / 16.5;
/// Step of the hull points that the ship may have left.
const STEP_HP: f64 = 10.0;
/// The middles of five equal shares of all cases, in standard deviations. Neighbours lie apart, because the starts of a
/// Leap go through them in turn.
const CASES: [f64; 5] = [0.0, 0.52, 1.28, -1.28, -0.52];
/// The same shares for the damage of a hit, as shares of the usual one.
const HITS: [f64; 5] = [0.6, 0.8, 1.0, 1.2, 1.4];

/// The gun of a kind of raider, by the game's figures.
struct Gun {
    /// Hull points that a usual hit takes: its damage of all four sorts, times its "Damage Modifier". The 147 hits in the
    /// logs did just that on average.
    hit_hp: f64,
    /// Seconds between two shots, the page's "Rate of fire".
    every_s: f64,
    /// Its "Accuracy falloff".
    falloff_m: f64,
    /// How fast the raider comes nearer, its "Maximum Velocity".
    mps: f64,
    /// By what factor the damage and the reach may usually be off.
    doubt: f64,
    /// The chance that hits of this kind bring Corruption.
    corrupts: f64,
}

impl Gun {
    fn of(kind: &str) -> Self {
        let (hit_hp, every_s, falloff_m, mps) = match kind {
            "Frail Mycena" => (27.5, 9.0, 33_133.0, 40.0),
            "Mycena" => (44.0, 9.0, 33_133.0, 55.0),
            "Armilla" => (38.5, 4.0, 50_000.0, 100.0),
            // Each of these three names stands for two kinds, neither of which has been met. This is the stronger one.
            "Calliphor" => (567.0, 5.0, 975_001.0, 700.0),
            "Histerid" => (384.0, 7.0, 323_333.0, 490.0),
            "Dermestid" => (850.0, 8.0, 318_333.0, 280.0),
            "Caird" => (30.0, 7.5, 171_889.0, 45.0),
            "Luthier" => (38.7, 6.5, 196_444.0, 55.0),
            "Ostler" => (48.0, 6.0, 222_100.0, 65.0),
            "Wright" => (48.0, 5.0, 978_001.0, 75.0),
            "Shambler" => (120.0, 10.0, 110_250.0, 85.0),
            "Collier" => (59.0, 7.0, 191_444.0, 180.0),
            "Shifter" => (67.1, 5.0, 191_444.0, 180.0),
            "Quarrier" => (18.0, 10.0, 171_889.0, 100.0),
            "Hellier" => (182.8, 10.0, 342_500.0, 245.0),
            "Grave Caird" => (91.0, 7.5, 196_444.0, 55.0),
            "Grave Luthier" => (112.0, 6.5, 221_000.0, 65.0),
            "Grave Ostler" => (143.0, 6.0, 245_556.0, 75.0),
            "Grave Wright" => (149.5, 5.0, 2_333_333.0, 85.0),
            "Grave Shambler" => (360.0, 10.0, 120_750.0, 95.0),
            "Watcher" => (140.0, 12.0, 50_000.0, 0.0),
            "Grave Watcher" => (210.0, 12.0, 50_000.0, 0.0),
            "Fell Watcher" => (292.5, 12.0, 50_000.0, 0.0),
            // These have no gun.
            "Dowser" => (0.0, 10.0, 10_000.0, 200.0),
            "Scrivener" => (0.0, 10.0, 10_000.0, 300.0),
            // The game shows no figures of it. It took 260 points every 2.1 s from a ship, and its reach is a guess.
            "Silphid Guard" => (260.0, 2.1, 165_000.0, 60.0),
            // About the middle of the kinds above, and as wide a guess as they are apart. Five of them bring Corruption.
            _ => return Self { hit_hp: 120.0, every_s: 7.0, falloff_m: 250_000.0, mps: 100.0, doubt: E, corrupts: 0.2 },
        };
        let brings_corruption = matches!(kind, "Armilla" | "Mycena" | "Calliphor" | "Histerid" | "Dermestid");
        let corrupts = if brings_corruption { 1.0 } else { 0.0 };
        Self { hit_hp, every_s, falloff_m, mps, doubt: 1.0, corrupts }
    }

    /// The chance that a shot from this far away hits, and the damage of a usual hit, in one of the [`CASES`].
    fn at(&self, distance_m: f64, case: f64) -> (f64, f64) {
        let off = self.doubt.powf(case);
        let half_m = EVERY_SECOND_HITS * self.falloff_m * off;
        (1.0 / (1.0 + (distance_m / half_m).powi(2)), self.hit_hp * off)
    }
}

/// The ship that raiders would shoot at, and what it has to get away with.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Target {
    pub hull_left: f64,
    /// Hull points of the whole ship.
    pub hull: f64,
    /// Seconds until a run of the ship's repair unit could have given it points back.
    pub repaired_in_s: Option<f64>,
    /// How fast a Leap would carry it away on average, in m/s, when one can start now.
    pub leap_out_mps: Option<f64>,
    /// How long ago it has landed from a cast. The game holds it for a while then.
    pub since_landing_s: Option<f64>,
    /// Whether the sun shines on it and hardly heats it, so that its cast away need not go far.
    pub in_mild_sun: bool,
    /// How far Corruption has risen in the pilot's shell, from 0 to 1, if there is any and nothing keeps it off.
    pub corruption: Option<f64>,
    /// Whether an inoculation keeps Corruption off right now.
    pub is_immune: bool,
}

impl Target {
    /// In how many seconds a cast takes it away once the game takes one.
    fn cast_s(&self) -> f64 {
        if self.in_mild_sun { HOP_AWAY_S } else { CAST_AWAY_S }
    }
}

/// How the ship gets away.
#[derive(Clone, Copy)]
struct Way {
    /// In how many seconds a Leap carries it off before its cast, and how fast.
    leap: Option<(f64, f64)>,
    /// In how many seconds its cast has formed.
    gone_s: f64,
}

impl Way {
    fn by_cast(target: &Target) -> Self {
        Self { leap: None, gone_s: next_cast_s(target.since_landing_s) + target.cast_s() }
    }

    /// By a Leap of `mps` that starts `starts_s` after its order, and a cast from where it ends. By then the game takes
    /// a cast again, even when the ship has only just landed.
    fn by_leap(target: &Target, mps: f64, starts_s: f64) -> Self {
        let off_s = hold_left_s(target.since_landing_s) + REACT_S + starts_s;
        Self { leap: Some((off_s, mps)), gone_s: off_s + DEFAULT_ESCAPE_LEAP_DISTANCE_M / mps + target.cast_s() }
    }

    /// How far away a raider is then who is `from_m` away now and comes nearer at `mps`. Nobody knows on which side of
    /// the Leap, so it counts as abeam of it.
    fn distance_m(self, from_m: f64, mps: f64, at_s: f64) -> f64 {
        let flown_m = |(off_s, mps): (f64, f64)| (mps * (at_s - off_s)).clamp(0.0, DEFAULT_ESCAPE_LEAP_DISTANCE_M);
        (from_m - mps * at_s).max(0.0).hypot(self.leap.map_or(0.0, flown_m))
    }
}

/// In how many seconds the game takes the ship's next cast.
fn next_cast_s(since_landing_s: Option<f64>) -> f64 {
    since_landing_s.map_or(0.0, |since_s| (NEXT_CAST_S - since_s).max(0.0))
}

/// In how many seconds a cast into empty space has taken the ship away, if it is decided on now.
pub(crate) fn cast_away_s(since_landing_s: Option<f64>) -> f64 {
    next_cast_s(since_landing_s) + CAST_AWAY_S
}

/// The ways out, each as likely as the others, with a case for each.
fn with_cases(ways: &[Way]) -> impl Iterator<Item = (Way, f64)> {
    ways.iter().copied().zip(CASES.into_iter().cycle())
}

/// The mean of what `each` gives for these ways out, each with a case.
fn mean(ways: &[Way], each: impl Fn(Way, f64) -> f64) -> f64 {
    with_cases(ways).map(|(way, case)| each(way, case)).sum::<f64>() / ways.len() as f64
}

/// A shot of a raider: when, its chance to hit, and the damage of a usual hit.
struct Shot {
    at_s: f64,
    hits: f64,
    hit_hp: f64,
}

/// The shots that `raider` could fire until the ship is gone, in one of the [`CASES`].
fn shots(raider: &NearbyShipSummary, way: Way, case: f64) -> impl Iterator<Item = Shot> {
    let (gun, from_m) = (Gun::of(&raider.type_name), raider.distance_m);
    (0..(way.gone_s / gun.every_s).ceil() as u32).map(move |shot| {
        let at_s = f64::from(shot) * gun.every_s;
        let (hits, hit_hp) = gun.at(way.distance_m(from_m, gun.mps, at_s), case);
        Shot { at_s, hits, hit_hp }
    })
}

/// Hull points that `raider` takes on average from a ship that gets away in one of these ways.
fn usual_damage(raider: &NearbyShipSummary, ways: &[Way]) -> f64 {
    mean(ways, |way, case| shots(raider, way, case).map(|shot| shot.hits * shot.hit_hp).sum())
}

/// Whether `raider` is near enough to do a point of damage or more on average to a ship that casts at once.
pub(crate) fn could_harm(raider: &NearbyShipSummary, target: &Target) -> bool {
    usual_damage(raider, &[Way::by_cast(target); CASES.len()]) >= 1.0
}

/// The chance that `raiders` leave the ship no hull points before it is gone, in one of the [`CASES`].
fn death_chance(raiders: &[NearbyShipSummary], target: &Target, way: Way, case: f64) -> f64 {
    let steps = |points: f64| (points / STEP_HP).ceil().max(0.0) as usize;
    // The chance of each number of steps of hull points left. With none left the ship is gone.
    let mut chances = vec![0.0; steps(target.hull.max(target.hull_left)) + 1];
    chances[steps(target.hull_left)] = 1.0;
    // A Leap takes the charge that a run needs, and while a cast forms, the reactor hardly gives any.
    let first_s = target.repaired_in_s.filter(|_| way.leap.is_none());
    let ends_s = first_s.into_iter().flat_map(|first_s| [first_s, first_s + RUN_S]);
    let ends_s = ends_s.filter(|ends_s| ends_s - RUN_S < way.gone_s - FORMS_S);
    let repairs = ends_s.map(|ends_s| (ends_s, vec![(1.0, -RUN_HP)]));
    let shots = raiders.iter().flat_map(|raider| shots(raider, way, case)).map(|Shot { at_s, hits, hit_hp }| {
        let hit = HITS.iter().map(|share| (hits / HITS.len() as f64, share * hit_hp));
        (at_s, hit.chain([(1.0 - hits, 0.0)]).collect())
    });
    let mut changes: Vec<(f64, Vec<(f64, f64)>)> = shots.chain(repairs).collect();
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, takes) in changes {
        chances = after(&chances, &takes);
    }
    chances[0]
}

/// The chance that one of `raiders` brings Corruption to the pilot's shell before the ship is gone, in one of the
/// [`CASES`].
fn corruption_chance(raiders: &[NearbyShipSummary], way: Way, case: f64) -> f64 {
    let brings_none = |raider: &NearbyShipSummary| {
        let misses: f64 = shots(raider, way, case).map(|shot| 1.0 - shot.hits).product();
        1.0 - Gun::of(&raider.type_name).corrupts * (1.0 - misses)
    };
    1.0 - raiders.iter().map(brings_none).product::<f64>()
}

/// The chances after something that takes so many hull points, each number with a chance of its own.
fn after(chances: &[f64], takes: &[(f64, f64)]) -> Vec<f64> {
    let mut next = vec![0.0; chances.len()];
    next[0] = chances[0];
    for (chance, points) in takes {
        let steps = (points / STEP_HP).round() as i64;
        for (left, before) in (1..).zip(&chances[1..]) {
            next[(left - steps).clamp(0, chances.len() as i64 - 1) as usize] += chance * before;
        }
    }
    next
}

/// Whether a ship of the game leaves ours alone as long as no laser touches one of its kind. Silphids hovered beside
/// ships for hours, and their Guard opened fire 30 s after a laser had hit one of them.
fn is_peaceful(ship: &NearbyShipSummary) -> bool {
    ship.type_name.starts_with("Silphid") && !ship.attacking_me && !ship.targeting_me
}

/// What a pilot has to know of the ships of the game around: which of them could destroy the ship, and which could be
/// provoked by a laser.
pub(crate) fn warnings(npcs: &[NearbyShipSummary], target: Target) -> Vec<String> {
    let raid = Raid::new(npcs.iter().cloned(), target);
    let silphids = listed(npcs.iter().filter(|ship| is_peaceful(ship) && ship.distance_m < LONGEST_BEAM_M));
    let provoked = format!(
        "{silphids} leave a ship alone until a laser touches one of them, but then a Silphid Guard took 2,100 hull \
         points in 15 s. A `harvest` step keeps its beam off them, a raw `start_mining` call does not"
    );
    let raid = raid.is_to_be_avoided().then(|| raid.reason());
    raid.into_iter().chain((!silphids.is_empty()).then_some(provoked)).collect()
}

/// Ships and their distances, for a text.
fn listed<'a>(ships: impl Iterator<Item = &'a NearbyShipSummary>) -> String {
    let ships = ships.map(|ship| format!("\"{}\" {:.1} km", ship.label(), ship.distance_m / 1000.0));
    ships.collect::<Vec<_>>().join("; ")
}

/// What the raiders around the ship could do to it before it got away, if they all attacked now. Silphids that leave it
/// alone are none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Raid {
    /// Those who would do a point of damage or more on average to a ship that casts at once, nearest first.
    pub raiders: Vec<NearbyShipSummary>,
    /// Hull points that they would take together on average.
    pub damage: f64,
    pub hull_left: f64,
    pub death_chance: f64,
    /// How far Corruption has risen in the pilot's shell already, from 0 to 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corruption: Option<f64>,
    /// The chance that a hit brings Corruption before a cast at once would have taken the ship away.
    pub corruption_chance: f64,
    /// Whether the ship is better off when it Leaps away before it casts. The other numbers count for that then.
    pub leap_first: bool,
    /// In how many seconds the ship is usually gone.
    pub gone_s: f64,
}

impl Raid {
    pub fn new(raiders: impl Iterator<Item = NearbyShipSummary>, target: Target) -> Self {
        let by_cast = [Way::by_cast(&target); CASES.len()];
        let counts = |raider: &NearbyShipSummary| !is_peaceful(raider) && could_harm(raider, &target);
        let mut raiders: Vec<_> = raiders.filter(counts).collect();
        raiders.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
        let casts = Self::by(raiders, &target, &by_cast);
        let mps = target.leap_out_mps.filter(|_| casts.is_worth_a_leap());
        let leaps = mps.map(|mps| {
            let by_leap = LEAP_STARTS_S.map(|starts_s| Way::by_leap(&target, mps, starts_s));
            Self { leap_first: true, ..Self::by(casts.raiders.clone(), &target, &by_leap) }
        });
        let is_better = |leaps: &Self| leaps.is_corrupting() || leaps.death_chance + WORTH_A_LEAP < casts.death_chance;
        leaps.filter(is_better).unwrap_or(casts)
    }

    /// The same for a ship that gets away in one of these ways.
    fn by(raiders: Vec<NearbyShipSummary>, target: &Target, ways: &[Way]) -> Self {
        let by_cast = [Way::by_cast(target); CASES.len()];
        let dies = |way, case| if raiders.is_empty() { 0.0 } else { death_chance(&raiders, target, way, case) };
        let corrupts = |way, case| if target.is_immune { 0.0 } else { corruption_chance(&raiders, way, case) };
        Self {
            damage: raiders.iter().map(|raider| usual_damage(raider, ways)).sum(),
            hull_left: target.hull_left,
            death_chance: mean(ways, dies),
            corruption: target.corruption,
            corruption_chance: mean(&by_cast, corrupts),
            leap_first: false,
            gone_s: ways[ways.len() / 2].gone_s,
            raiders,
        }
    }

    /// Whether Corruption is in the pilot's shell where another hit is likely to bring more.
    fn is_corrupting(&self) -> bool {
        self.corruption.is_some() && self.brings_corruption()
    }

    /// Whether a hit that brings Corruption is likely before a cast had taken the ship away.
    pub(crate) fn brings_corruption(&self) -> bool {
        self.corruption_chance > MAX_DEATH_CHANCE
    }

    pub fn must_leave(&self) -> bool {
        self.death_chance > MAX_DEATH_CHANCE || self.is_corrupting()
    }

    /// Whether these raiders are dangerous enough for the ship to ask whether it can Leap.
    pub(crate) fn is_worth_a_leap(&self) -> bool {
        self.death_chance > WORTH_A_LEAP || self.is_corrupting()
    }

    /// Whether the ship had better not come to where they could do this. A hit that brings Corruption would end what it
    /// is there for.
    pub(crate) fn is_to_be_avoided(&self) -> bool {
        self.death_chance > MAX_DEATH_CHANCE || self.brings_corruption()
    }

    /// The middle of the raiders whose places are known, by how hard each still hits a ship that has Leapt away.
    /// Straight away from there the ship leaves them the farthest behind.
    pub(crate) fn middle(&self) -> Option<Vec3> {
        let by_cast = [Way::by_cast(&Target::default()); CASES.len()];
        let strength = |raider: &NearbyShipSummary| {
            let distance_m = DEFAULT_ESCAPE_LEAP_DISTANCE_M;
            usual_damage(&NearbyShipSummary { distance_m, ..raider.clone() }, &by_cast)
        };
        let known = || self.raiders.iter().filter_map(|raider| Some((raider.position?, strength(raider))));
        let all: f64 = known().map(|(_, strength)| strength).sum();
        (all > 0.0).then(|| known().fold([0.0; 3], |sum, (at, strength)| add(sum, scale(at, strength / all))))
    }

    /// The numbers in words, for a refusal.
    pub fn reason(&self) -> String {
        let who = listed(self.raiders.iter());
        let takes = if self.leap_first { "a Leap and then a cast have taken" } else { "a cast has taken" };
        let is_deadly = self.death_chance > MAX_DEATH_CHANCE;
        if let Some(risen) = self.corruption.filter(|_| self.is_corrupting() && !is_deadly) {
            let risen = 100.0 * risen;
            return format!("Corruption is at {risen:.0}% in the pilot's shell, with raiders in reach ({who})");
        }
        if self.is_to_be_avoided() && !is_deadly {
            let chance = 100.0 * self.corruption_chance;
            return format!(
                "if every raider attacked now ({who}), a hit would bring Corruption to the pilot's shell before a cast \
                 has taken the ship away ({chance:.0}% likely)"
            );
        }
        format!(
            "if every raider attacked now ({who}), the ship would take some {:.0} damage on {:.0} hull points in the \
             {:.0} s until {takes} it away ({:.0}% chance of dying)",
            self.damage,
            self.hull_left,
            self.gone_s,
            100.0 * self.death_chance,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::{SafetyLimits, snapshot_from_values};
    use serde_json::json;

    fn raiders(raiders: &[(&str, f64)]) -> Vec<NearbyShipSummary> {
        let raider = |(kind, km): &(&str, f64)| NearbyShipSummary {
            type_name: (*kind).to_owned(),
            npc: true,
            distance_m: km * 1_000.0,
            ..NearbyShipSummary::default()
        };
        raiders.iter().map(raider).collect()
    }

    /// A whole ship with so many hull points, no repair unit and no Leap.
    fn ship(hull: f64) -> Target {
        Target { hull_left: hull, hull, ..Target::default() }
    }

    /// What these raiders could do to such a ship.
    fn raid(kinds: &[(&str, f64)], hull: f64) -> Raid {
        Raid::new(raiders(kinds).into_iter(), ship(hull))
    }

    /// The same for a ship whose Leap can carry it off at 4 km/s.
    fn raid_before_a_leap(kinds: &[(&str, f64)], hull: f64) -> Raid {
        Raid::new(raiders(kinds).into_iter(), Target { leap_out_mps: Some(4_000.0), ..ship(hull) })
    }

    /// The fight that cost the most in eight days of logs: 1,535 hull points in 48 s.
    const WORST: [(&str, f64); 5] =
        [("Luthier", 0.4), ("Shambler", 2.0), ("Caird", 4.0), ("Caird", 5.0), ("Shambler", 7.0)];
    /// Those beside whom a drill came to rest. They took 901 hull points in 46 s, of 3,850.
    const AT_THE_DRILL: [(&str, f64); 7] = [
        ("Shambler", 22.4),
        ("Luthier", 23.1),
        ("Wright", 24.0),
        ("Shambler", 24.4),
        ("Caird", 25.4),
        ("Shambler", 29.3),
        ("Watcher", 31.0),
    ];

    #[test]
    fn raiders_are_expected_to_do_what_they_did_in_the_logs() {
        // With the few hits of one fight, chance alone puts it off by a fifth.
        for (kinds, within_s, took) in [(&WORST[..], 48.0, 1_535.0), (&AT_THE_DRILL[..], 46.0, 901.0)] {
            let by_then = [Way { leap: None, gone_s: within_s }; CASES.len()];
            let expected = Raid::by(raiders(kinds), &ship(3_850.0), &by_then).damage;
            assert!((0.7..1.3).contains(&(expected / took)), "{expected:.0} for {took}");
        }
    }

    #[test]
    fn a_ship_stays_beside_raiders_who_could_not_kill_it_and_leaves_when_its_hull_is_down() {
        let chance = |kinds: &[(&str, f64)], points| (100.0 * raid(kinds, points).death_chance).round();
        let chances = |kinds: &[(&str, f64)]| [3_850.0, 2_100.0, 1_000.0, 500.0].map(|points| chance(kinds, points));
        assert_eq!([chances(&AT_THE_DRILL), chances(&WORST)], [[0.0, 0.0, 0.0, 58.0], [0.0, 0.0, 97.0, 100.0]]);
        // Twice as many are more than twice as deadly.
        let twice: Vec<_> = AT_THE_DRILL.iter().chain(&AT_THE_DRILL).copied().collect();
        assert_eq!(chance(&twice, 1_000.0), 64.0);
        // The most beside whom a ship with 2,100 points stays, and how near five Shamblers may come.
        let leaves = |kind, km, number| raid(&vec![(kind, km); number], 2_100.0).must_leave();
        for (kind, km, most) in
            [("Frail Mycena", 0.0, 14), ("Shambler", 2.0, 4), ("Shambler", 5.0, 4), ("Shambler", 6.0, 5)]
        {
            assert_eq!([most, most + 1].map(|number| leaves(kind, km, number)), [false, true], "{kind} from {km} km");
        }
    }

    #[test]
    fn a_ship_leaps_away_before_it_casts_where_it_is_likelier_to_live_through_that() {
        let wrights = [("Wright", 5.0); 6];
        for (kinds, hull, by_cast, leap_first, chance) in [
            // Out of reach of those beside it.
            (&WORST[..], 1_000.0, 97.0, true, 0.0),
            (&[("Frail Mycena", 0.0); 16], 2_100.0, 99.0, true, 0.0),
            (&AT_THE_DRILL, 800.0, 5.0, true, 3.0),
            // Guns that reach just as far hit it for longer, which matters less the surer they are to kill it at once.
            (&wrights[..5], 2_100.0, 13.0, false, 13.0),
            (&wrights, 2_100.0, 100.0, true, 94.0),
            // Where a Leap helps little or not at all, the ship saves the time.
            (&AT_THE_DRILL, 920.0, 1.0, false, 1.0),
            (&WORST, 3_850.0, 0.0, false, 0.0),
        ] {
            let raids = [raid(kinds, hull), raid_before_a_leap(kinds, hull)];
            let found = raids.map(|raid| (raid.leap_first, (100.0 * raid.death_chance).round()));
            assert_eq!(found, [(false, by_cast), (leap_first, chance)], "{kinds:?} on {hull} points");
        }
    }

    #[test]
    fn a_ship_leaps_away_at_the_first_sign_of_corruption_from_whoever_could_bring_more() {
        for (kind, km, corruption, leaves) in [
            // As it began beside both kinds that bring it, before it had risen.
            ("Armilla", 2.4, Some(0.0), true),
            ("Mycena", 1.6, Some(0.0), true),
            ("Newcomer", 10.0, Some(0.4), true),
            ("Caird", 0.0, Some(0.4), false),
            ("Armilla", 2.4, None, false),
            // While it drains, a ship stays where they hardly reach it.
            ("Armilla", 40.0, Some(0.4), false),
            ("Mycena", 2_505.0, Some(0.34), false),
        ] {
            let target = Target { leap_out_mps: Some(4_000.0), corruption, ..ship(3_850.0) };
            let raid = Raid::new(raiders(&[(kind, km)]).into_iter(), target);
            let found = (raid.must_leave(), raid.leap_first, raid.is_worth_a_leap());
            assert_eq!(found, (leaves, leaves, leaves), "{kind} {km} km away, {corruption:?}");
            // Without a Leap it casts.
            let raid = Raid::new(raiders(&[(kind, km)]).into_iter(), Target { leap_out_mps: None, ..target });
            assert_eq!((raid.must_leave(), raid.leap_first), (leaves, false), "{kind} {km} km away, {corruption:?}");
        }
    }

    #[test]
    fn a_place_where_a_hit_would_bring_corruption_is_avoided_although_the_ship_would_survive_it() {
        let nearest = |kind, number| {
            let is_free = |km: &u32| !raid(&vec![(kind, f64::from(*km)); number], 3_850.0).is_to_be_avoided();
            (0..100).find(is_free).unwrap()
        };
        assert_eq!(["Armilla", "Mycena", "Newcomer", "Caird"].map(|kind| nearest(kind, 1)), [32, 15, 48, 0]);
        assert_eq!([2, 4].map(|number| nearest("Armilla", number)), [44, 61]);
        // A ship that is there already stays until it is hit.
        assert!(!raid(&[("Armilla", 0.0); 4], 3_850.0).must_leave());
    }

    #[test]
    fn a_ship_in_mild_sunlight_is_gone_sooner() {
        let leaves = |target: Target, kind, number| {
            Raid::new(raiders(&vec![(kind, 0.0); number]).into_iter(), target).must_leave()
        };
        let by_cast = Target { in_mild_sun: true, ..ship(2_100.0) };
        let by_leap = Target { leap_out_mps: Some(4_000.0), ..by_cast };
        for (target, kind, most) in
            [(by_cast, "Frail Mycena", 17), (by_cast, "Shambler", 5), (by_leap, "Shambler", 9)]
        {
            assert_eq!([most, most + 1].map(|number| leaves(target, kind, number)), [false, true], "{kind} {target:?}");
        }
        // A Leap first is worth it for fewer raiders then, except while the game takes no cast yet.
        for (since_landing_s, expected) in [(None, [(false, 0.0); 2]), (Some(10.0), [(false, 5.0), (true, 1.0)])] {
            let found = [by_cast, by_leap].map(|target| {
                let target = Target { hull_left: 800.0, since_landing_s, ..target };
                let raid = Raid::new(raiders(&AT_THE_DRILL).into_iter(), target);
                (raid.leap_first, (100.0 * raid.death_chance).round())
            });
            assert_eq!(found, expected, "{since_landing_s:?} s after a landing");
        }
        // The ship reads the light itself.
        for (external_k, must_leave) in [(2.7, true), (100.0, false), (480.0, true)] {
            let (none, limits) = (json!({}), SafetyLimits::default());
            let vitals = json!({"hull_hp": 2_100.0, "hull_damage": 0.0});
            let snap = snapshot_from_values(&none, &json!({"external": external_k}), &none, &vitals, &none, &limits);
            let raid = snap.raid_by(raiders(&[("Shambler", 0.0); 5]).into_iter(), &limits);
            assert_eq!(raid.must_leave(), must_leave, "{external_k} K outside");
        }
    }

    #[test]
    fn a_ship_that_has_just_landed_can_neither_cast_nor_leap_at_once() {
        for (since_s, by_cast, by_leap) in
            [(None, 5.0, 3.0), (Some(0.0), 56.0, 9.0), (Some(10.0), 23.0, 3.0), (Some(20.5), 5.0, 3.0)]
        {
            let chance = |leap_out_mps| {
                let target = Target { leap_out_mps, since_landing_s: since_s, ..ship(800.0) };
                (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), target).death_chance).round()
            };
            assert_eq!([None, Some(4_000.0)].map(chance), [by_cast, by_leap], "{since_s:?} s after the landing");
        }
    }

    #[test]
    fn the_middle_of_raiders_is_nearer_to_those_whose_guns_reach_farther() {
        let place = |raid: &Raid, places: &[Option<Vec3>]| {
            let raiders = raid.raiders.iter().cloned().zip(places);
            let raiders = raiders.map(|(raider, position)| NearbyShipSummary { position: *position, ..raider });
            Raid { raiders: raiders.collect(), ..raid.clone() }.middle().map(|at| at.map(f64::round))
        };
        let (here, there) = (Some([0.0; 3]), Some([20_000.0, 0.0, 0.0]));
        let alike = raid(&[("Caird", 1.0), ("Caird", 2.0), ("Caird", 3.0)], 2_100.0);
        assert_eq!(place(&alike, &[here, there, None]), Some([10_000.0, 0.0, 0.0]));
        assert_eq!(place(&alike, &[None; 3]), None);
        let unlike = raid(&[("Caird", 1.0), ("Wright", 2.0)], 2_100.0);
        assert_eq!(place(&unlike, &[here, there]), Some([19_457.0, 0.0, 0.0]));
    }

    #[test]
    fn a_shot_misses_more_often_from_farther_away_and_from_a_smaller_gun() {
        let damage = |kind, km| raid(&[(kind, km)], 2_100.0).damage.round();
        let from = [0.0, 5.0, 10.0, 20.0, 40.0, 80.0];
        assert_eq!(from.map(|km| damage("Caird", km)), [180.0, 155.0, 102.0, 41.0, 12.0, 3.0]);
        let kinds = ["Frail Mycena", "Caird", "Wright", "Newcomer"];
        assert_eq!(kinds.map(|kind| damage(kind, 20.0)), [1.0, 41.0, 349.0, 704.0]);
        // These two have no gun.
        assert_eq!(["Dowser", "Scrivener"].map(|kind| damage(kind, 0.0)), [0.0; 2]);
        // Who would not do a point of damage is no raider to count.
        assert!(raid(&[("Frail Mycena", 60.0), ("Shambler", 600.0)], 100.0).raiders.is_empty());
    }

    #[test]
    fn a_kind_that_nobody_knows_is_a_wide_guess() {
        // Hardly more damage is expected of one of them than of two Shamblers, but it is far more likely to kill.
        let found = [&[("Shambler", 0.0); 2][..], &[("Newcomer", 0.0)]].map(|raiders| raid(raiders, 2_100.0));
        let found = found.map(|raid| (raid.damage.round(), (100.0 * raid.death_chance).round()));
        assert_eq!(found, [(960.0, 0.0), (1_030.0, 19.0)]);
    }

    #[test]
    fn a_run_of_the_repair_unit_gives_points_back_when_it_ends_in_time() {
        let chance = |repaired_in_s| {
            let target = Target { hull_left: 700.0, repaired_in_s, ..ship(3_850.0) };
            (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), target).death_chance).round()
        };
        // No run begins once the cast forms, 20.4 s after the decision.
        assert_eq!([None, Some(34.5), Some(34.3), Some(14.0)].map(chance), [14.0, 14.0, 8.0, 0.0]);
        // A whole hull takes no points, so there only the second run counts.
        let chance = |hull| {
            let target = Target { hull_left: 500.0, repaired_in_s: Some(-1.0), ..ship(hull) };
            (100.0 * Raid::new(raiders(&AT_THE_DRILL).into_iter(), target).death_chance).round()
        };
        assert_eq!([3_850.0, 500.0].map(chance), [0.0, 9.0]);
        // A Leap takes the charge that a run needs.
        let chance = |repaired_in_s| {
            let target = Target { hull_left: 700.0, repaired_in_s, leap_out_mps: Some(4_000.0), ..ship(3_850.0) };
            (100.0 * Raid::new(raiders(&WORST).into_iter(), target).death_chance).round()
        };
        assert_eq!([None, Some(14.0)].map(chance), [8.0; 2]);
    }

    #[test]
    fn a_run_of_the_repair_unit_waits_for_its_charge() {
        let none = json!({});
        for (charge_mj, has_repair_unit, chance) in
            [(250.0, true, 0.0), (170.0, true, 7.0), (0.0, true, 14.0), (250.0, false, 14.0)]
        {
            let mut vitals = json!({"hull_hp": 3_850.0, "hull_damage": 3_150.0, "capacitor_capacity": 250.0});
            vitals["capacitor"] = json!(charge_mj);
            let limits = SafetyLimits { has_repair_unit, ..SafetyLimits::default() };
            let snap = snapshot_from_values(&none, &none, &none, &vitals, &none, &limits);
            let raid = snap.raid_by(raiders(&AT_THE_DRILL).into_iter(), &limits);
            assert_eq!((100.0 * raid.death_chance).round(), chance, "{charge_mj} MJ, {has_repair_unit}");
        }
    }

    #[test]
    fn silphids_count_only_once_one_of_them_was_provoked() {
        let guards = [("Silphid Guard", 0.1); 3];
        for nobody in [raid(&[], 0.0), raid(&guards, 0.0)] {
            assert!(!nobody.must_leave() && nobody.raiders.is_empty(), "{nobody:?}");
        }
        for (attacking_me, targeting_me) in [(true, false), (false, true)] {
            let guard = NearbyShipSummary { attacking_me, targeting_me, ..raiders(&guards)[0].clone() };
            // It took 2,100 hull points in 15 s.
            let raid = Raid::new([guard].into_iter(), ship(3_850.0));
            assert!(raid.must_leave() && raid.damage > 4_500.0, "{raid:?}");
        }
    }

    #[test]
    fn the_reason_tells_who_how_much_and_how_likely() {
        let two = [("Shambler", 7.0), ("Frail Mycena", 0.8)];
        let who = "if every raider attacked now (\"Frail Mycena\" 0.8 km; \"Shambler\" 7.0 km), the ship would take some";
        let by_cast = "411 damage on 600 hull points in the 39 s until a cast has taken it away (8% chance of dying)";
        assert_eq!(raid(&two, 600.0).reason(), format!("{who} {by_cast}"));
        let by_leap = "129 damage on 600 hull points in the 62 s until a Leap and then a cast have taken it away \
                       (0% chance of dying)";
        assert_eq!(raid_before_a_leap(&two, 600.0).reason(), format!("{who} {by_leap}"));
        // Corruption goes before what the ship would survive.
        let armilla = [("Armilla", 5.0)];
        let would = "if every raider attacked now (\"Armilla\" 5.0 km), a hit would bring Corruption to the pilot's \
                     shell before a cast has taken the ship away (100% likely)";
        assert_eq!(raid(&armilla, 3_850.0).reason(), would);
        let risen = Target { corruption: Some(0.049), ..ship(3_850.0) };
        let reason = Raid::new(raiders(&armilla).into_iter(), risen).reason();
        assert_eq!(reason, "Corruption is at 5% in the pilot's shell, with raiders in reach (\"Armilla\" 5.0 km)");
        assert!(raid(&[("Armilla", 0.0); 20], 100.0).reason().ends_with("(100% chance of dying)"));
    }

    #[test]
    fn a_pilot_is_warned_of_raiders_who_could_destroy_the_ship_and_of_silphids_that_a_laser_could_reach() {
        let hurt = Target { hull_left: 900.0, ..ship(2_100.0) };
        let warned = |npcs: &[(&str, f64)]| warnings(&raiders(npcs), hurt);
        assert!(warned(&[("Frail Mycena", 3.0), ("Silphid", 15.1)]).is_empty());
        let silphids = [("Silphid Guard", 0.126), ("Silphid", 14.0)];
        let raiders = [("Shambler", 1.0), ("Watcher", 1.5), ("Shambler", 2.0)];
        assert_eq!((warned(&silphids).len(), warned(&raiders).len()), (1, 1));
        let told = warned(&[&silphids[..], &raiders[..]].concat());
        assert_eq!(told.len(), 2, "{told:?}");
        let raiders = "if every raider attacked now (\"Shambler\" 1.0 km; \"Watcher\" 1.5 km; \"Shambler\" 2.0 km), ";
        assert!(told[0].starts_with(raiders), "{told:?}");
        let silphids = "\"Silphid Guard\" 0.1 km; \"Silphid\" 14.0 km leave a ship alone until a laser touches one ";
        assert!(told[1].starts_with(silphids), "{told:?}");
    }
}
