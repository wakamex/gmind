//! Who around the ship is no danger to it: the members of its own tribe, and pilots whom the overlay calls friends.
//! One of them who locks the ship, or has hit it in the present fight, counts like any other player. The pilot whom the
//! ship spars with may do both.

use crate::duel::{is_unknown_attacker_label, normalize_attacker_name};
use crate::overlay::PilotThreatTier;
use crate::runner::on_heap;
use crate::safety::{CRAFT_PARKED_SPEED_MPS, NearbyShipSummary, SafetyLimits, SafetySnapshot, character_id, hits_told};
use gmind_client::GhostClient;
use serde_json::json;
use std::collections::HashSet;
use std::time::Duration;
use tokio::time::Instant;

/// How long the list of the tribe's members holds. It takes the game up to 0.6 s to tell it, so a ship at rest reads it
/// before anybody comes into view.
const TRIBE_HOLDS: Duration = Duration::from_secs(600);

/// Asks who belongs to the ship's tribe, when that is not known or was long ago. The game's own tribes have no such
/// list.
pub(crate) async fn know_tribe(client: &mut impl GhostClient, snap: &SafetySnapshot) {
    let is_calm = snap.aggressors.is_empty() && snap.speed < CRAFT_PARKED_SPEED_MPS;
    let is_old = |(at, _): &(Instant, _)| at.elapsed() >= TRIBE_HOLDS;
    if !is_calm || !client.kept().is_some_and(|kept| kept.tribe.as_ref().is_none_or(is_old)) {
        return;
    }
    // Every look at the ship has room for this call, so it is made on the heap.
    let list = on_heap(|| client.call("list_tribe_members", json!({}))).await.unwrap_or_default();
    let members = list["members"].as_array().into_iter().flatten();
    let members = members.filter_map(|member| character_id(&member["character_id"])).collect();
    if let Some(kept) = client.kept() {
        kept.tribe = Some((Instant::now(), members));
    }
}

/// Takes the friends out of the players around the ship, all of whom count as ready to attack it. Those who lock or hit
/// it stay among them, marked as [friends](NearbyShipSummary::friend), unless the ship spars with them.
pub(crate) fn set_friends_apart(client: &mut impl GhostClient, snap: &mut SafetySnapshot, limits: &SafetyLimits) {
    if snap.all_players.is_empty() {
        return;
    }
    let friends = Friends::of(client, limits);
    snap.all_players.retain(|ship| !friends.is_friend(ship));
    let nearby = std::mem::take(&mut snap.nearby_players).into_iter();
    (snap.friends, snap.nearby_players) = nearby.partition(|ship| friends.is_friend(ship));
    let lists = [&mut snap.all_players, &mut snap.nearby_players, &mut snap.aggressors, &mut snap.friends];
    for ship in lists.into_iter().flatten().filter(|ship| friends.is_known(ship)) {
        ship.friend = true;
    }
}

/// Whom the ship's pilot takes for friends.
pub(crate) struct Friends<'a> {
    limits: &'a SafetyLimits,
    /// The members of the ship's tribe, when the game has told them.
    members: Option<&'a HashSet<u64>>,
    /// What the game has told of the hits on the ship in the present fight.
    hits: Vec<String>,
}

impl<'a> Friends<'a> {
    pub(crate) fn of(client: &'a mut impl GhostClient, limits: &'a SafetyLimits) -> Self {
        let hits = hits_told(client).unwrap_or_default();
        let members = client.kept().and_then(|kept| kept.tribe.as_ref()).map(|(_, members)| members);
        Self { limits, members, hits }
    }

    /// Whether the pilot of `ship` is a friend: one whom the overlay calls so, a member of the ship's tribe whom it does
    /// not avoid, or the partner in a spar.
    pub(crate) fn is_known(&self, ship: &NearbyShipSummary) -> bool {
        if self.limits.is_partner(ship) {
            return true;
        }
        let is_named = |name: &String| name.eq_ignore_ascii_case(&ship.name);
        let profile = self.limits.pilot_profiles.iter().find(|profile| is_named(&profile.name));
        ship.pilot_id.is_some_and(|id| match profile {
            Some(profile) => profile.tier == PilotThreatTier::Friend,
            None => {
                self.members.is_some_and(|members| members.contains(&id))
                    && !self.limits.avoid_pilots.iter().any(is_named)
            }
        })
    }

    /// Whether `ship` is a friend's, who neither locks the ship nor has hit it in the present fight unless they spar.
    pub(crate) fn is_friend(&self, ship: &NearbyShipSummary) -> bool {
        let hits = || self.hits.iter().any(|text| text.contains(&ship.name));
        let attacks = || ship.targeting_me || ship.attacking_me || hits();
        self.is_known(ship) && (self.limits.is_partner(ship) || !attacks())
    }
}

/// The pilot whom the ship [spars with](SafetyLimits::spars_with).
pub(crate) struct Partner {
    /// The name, when the game has told it.
    name: Option<String>,
    /// Whether nobody else in view could have hit the ship.
    pub is_alone: bool,
}

impl Partner {
    /// `None` for a ship that does not spar. The friends have to be [set apart](set_friends_apart) in `snap`.
    pub(crate) fn of(client: &mut impl GhostClient, snap: &SafetySnapshot, limits: &SafetyLimits) -> Option<Self> {
        let ball_id = limits.spars_with.as_ref()?;
        let ship = client.kept().and_then(|kept| kept.ships.get(ball_id));
        let name = ship.and_then(|ship| ship["pilot_name"].as_str()).map(str::to_owned);
        let is_alone = snap.all_players.is_empty() && (snap.npcs.is_empty() || snap.stands_raiders);
        Some(Self { name, is_alone })
    }

    /// Whether the pilot made the hit of which the game told this. One for which it names nobody can only be theirs while
    /// they are alone with the ship.
    pub(crate) fn has_hit(&self, text: &str) -> bool {
        let by = text.split_once(" from ").map_or("", |(_, by)| by);
        let who = normalize_attacker_name(by.split(" - ").next().unwrap_or(by));
        if is_unknown_attacker_label(&who) {
            return self.is_alone;
        }
        self.name.as_ref().is_some_and(|name| name.eq_ignore_ascii_case(&who))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{Change, LeapGame};
    use crate::overlay::LocalOverlay;
    use crate::safety::{certify_start_mining_live, company_refusals, read_safety_snapshot, snapshot_from_values};
    use ghost_world::safety_filter::SafetyDecision;

    /// A ship at rest in shade, and beside it a member of its tribe and a pilot of another, who could kill it together.
    fn beside_two() -> LeapGame {
        let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
        game.rock = Some(([500_000.0, 0.0, 0.0], 325.0));
        let beside = |(name, y)| (name, [501_505.0, y, 0.0], [0.0; 3]);
        game.players = [("Mate", 2_000.0), ("Pal", -3_000.0)].map(beside).into();
        game.tribe = Some(vec!["Mate"]);
        game
    }

    fn with(overlay: &str) -> SafetyLimits {
        toml::from_str::<LocalOverlay>(overlay).unwrap().tighten_limits(SafetyLimits::default())
    }

    fn profile(name: &str, tier: &str) -> SafetyLimits {
        with(&format!("[[pilot_profiles]]\nname = \"{name}\"\ntier = \"{tier}\"\n"))
    }

    /// Who of those around counts as a danger, and who as a friend.
    async fn sorts(game: &mut LeapGame, limits: &SafetyLimits) -> [Vec<String>; 2] {
        let snap = read_safety_snapshot(game, limits).await.unwrap();
        let near: Vec<_> = snap.nearby_players.iter().map(|ship| &ship.name).collect();
        assert_eq!(near, snap.all_players.iter().map(|ship| &ship.name).collect::<Vec<_>>());
        let leaves = snap.danger.as_ref().is_some_and(|danger| danger.must_leave());
        assert_eq!(leaves, snap.all_players.len() > 1, "two could kill the ship");
        [snap.all_players, snap.friends].map(|ships| ships.into_iter().map(|ship| ship.name).collect())
    }

    #[tokio::test(start_paused = true)]
    async fn members_of_the_tribe_and_whom_the_overlay_names_are_friends() {
        for (limits, others, friends) in [
            (SafetyLimits::default(), vec!["Pal"], vec!["Mate"]),
            (profile("pal", "friend"), vec![], vec!["Mate", "Pal"]),
            // What the overlay says of a member counts first.
            (profile("Mate", "friend"), vec!["Pal"], vec!["Mate"]),
            (profile("Mate", "neutral"), vec!["Mate", "Pal"], vec![]),
            (profile("Mate", "hunter"), vec!["Mate", "Pal"], vec![]),
            (with("avoid_pilots = [\"mate\"]"), vec!["Mate", "Pal"], vec![]),
        ] {
            let sorted = sorts(&mut beside_two(), &limits).await;
            assert_eq!(sorted, [others, friends], "{:?} {:?}", limits.pilot_profiles, limits.avoid_pilots);
        }
        let mut game = beside_two();
        game.tribe = None;
        assert_eq!(sorts(&mut game, &SafetyLimits::default()).await, [vec!["Mate", "Pal"], vec![]], "an NPC tribe");
    }

    #[tokio::test(start_paused = true)]
    async fn a_friend_who_locks_or_hits_the_ship_is_none_until_the_fight_is_over() {
        let locks: Change = |game| game.attackers = vec!["Mate"];
        let hits: Change = |game| game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
        let another_hits: Change = |game| game.tell_of_hit("41 from Pal [TAG] - Cutting Laser - Hits");
        let misses: Change = |game| game.tell_of_hit("Mate [TAG] misses you completely - Cutting Laser");
        let casts: Change = |game| {
            game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
            game.landed_s = game.time_s;
        };
        for (case, attack, later_s, is_friend) in [
            ("a lock", locks, 1.0, false),
            ("a hit", hits, 59.0, false),
            ("a hit long ago", hits, 61.0, true),
            ("a hit before the last cast", casts, 1.0, true),
            ("someone else's hit", another_hits, 1.0, true),
            ("a miss", misses, 1.0, true),
        ] {
            let mut game = beside_two();
            sorts(&mut game, &SafetyLimits::default()).await;
            attack(&mut game);
            game.pass(later_s).await;
            let [others, _] = sorts(&mut game, &SafetyLimits::default()).await;
            assert_eq!(!others.contains(&"Mate".to_owned()), is_friend, "{case}: {others:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_friend_who_locks_the_ship_from_farther_than_any_weapon_reaches_stays_one() {
        for (km, is_friend) in [(99.0, false), (101.0, true)] {
            let mut game = beside_two();
            game.players = vec![("Mate", [501_505.0, km * 1_000.0, 0.0], [0.0; 3])];
            game.attackers = vec!["Mate"];
            let snap = read_safety_snapshot(&mut game, &SafetyLimits::default()).await.unwrap();
            assert_eq!(snap.all_players.is_empty(), is_friend, "{km} km");
            assert_eq!(game.signals.feed.harmless().contains("Mate"), is_friend, "{km} km");
        }
    }

    #[test]
    fn a_ship_that_only_bears_the_name_of_a_friend_is_none() {
        let limits = profile("Pal", "friend");
        let (pilot, namesake) = (json!({"pilot_name": "Pal", "pilot_id": 7}), json!({"name": "Pal"}));
        for (pilot, friends) in [(pilot, 1), (namesake, 0)] {
            let mut ship = json!({"ball_id": "s-1", "npc": false, "distance": 2_000.0});
            ship.as_object_mut().unwrap().extend(pilot.as_object().unwrap().clone());
            let none = json!({});
            let mut snap = snapshot_from_values(&none, &none, &none, &none, &json!({"ships": [ship]}), &limits);
            set_friends_apart(&mut gmind_client::MockClient::new(), &mut snap, &limits);
            assert_eq!((snap.all_players.len(), snap.friends.len()), (1 - friends, friends), "{pilot}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_tribe_is_asked_for_every_ten_minutes_and_only_at_rest() {
        let limits = SafetyLimits::default();
        let mut game = beside_two();
        let mut asked = vec![];
        for (velocity, attackers, later_s) in [
            ([90.0, 0.0, 0.0], vec![], 1.0),
            ([0.0; 3], vec!["Pal"], 1.0),
            ([0.0; 3], vec![], 590.0),
            ([0.0; 3], vec![], 20.0),
            ([0.0; 3], vec![], 0.0),
        ] {
            (game.velocity, game.attackers) = (velocity, attackers);
            read_safety_snapshot(&mut game, &limits).await.unwrap();
            asked.push(game.calls.get("list_tribe_members").copied().unwrap_or_default());
            game.velocity = [0.0; 3];
            game.pass(later_s).await;
        }
        assert_eq!(asked, [0, 0, 1, 1, 2]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_mining_beam_spares_a_friend() {
        let mut game = beside_two();
        let limits = profile("Pal", "friend");
        let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
        assert_eq!((snap.all_players.len(), snap.friends.len()), (0, 2));
        // Mate is on the line to the first, 2 km off.
        for (aim_y, is_free) in [(2_500.0, false), (-1_000.0, true)] {
            let aim = Some([501_505.0, aim_y, 0.0]);
            let verdict = certify_start_mining_live(&mut game, &snap, "ore", aim, &[]).await;
            assert_eq!(matches!(verdict, SafetyDecision::Allow { .. }), is_free, "{verdict:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_in_a_duel_leaves_when_the_others_in_view_could_kill_it() {
        // Two of them could, and one alone could not. Without the charge for a Leap away, distance decides.
        for (others, could_kill) in [(&[][..], false), (&["Pal"], false), (&["Pal", "Third"], true)] {
            for (charge_mj, leaves) in [(250.0, could_kill), (1.0, !others.is_empty())] {
                let mut game = beside_two();
                (game.tribe, game.capacitor_mj, game.attackers) = (None, charge_mj, vec!["Mate"]);
                game.players.truncate(1);
                game.players.extend(others.iter().map(|name| (*name, [501_505.0, -3_000.0, 0.0], [0.0; 3])));
                let limits = SafetyLimits::default();
                let mut snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                let rest = snap.without_opponent("Mate", &limits);
                let why = company_refusals(&rest, &limits).join("; ");
                assert_eq!((!why.is_empty(), why.contains("Mate")), (leaves, false), "{others:?}, {charge_mj} MJ: {why}");
                assert_eq!((snap.aggressors.len(), rest.aggressors.len()), (1, 0));
                snap.strand();
                assert_eq!(snap.without_opponent("Mate", &limits).danger, None);
            }
        }
    }
}
