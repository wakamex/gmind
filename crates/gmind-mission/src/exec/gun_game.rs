//! The shooting part of the test double `LeapGame`: one or two Railguns on its ship, and NPC ships to shoot at.
//!
//! The gun is said to draw 2.61 MW, and is online 2.6 s after it is switched on, and offline 0.2 s after it is switched
//! off. It fires every 4 s, or as often as `Gun::cycle_s` says,
//! and has to be loaded after 4 slugs, which takes 5 s. A slug leaves 0.075 s after the order, as in the game, or as
//! long after it as `Gun::launch_s` says, at 8 km/s on top of the ship's velocity as it leaves, along the last aim that
//! the gun took by then, flies 45 km and hits a ship whose centre it passes within the radius, unless a rock stands in
//! its way. The gun reads active from the start of its cycle until the slug leaves, where that comes later, and takes a
//! new aim (`aim_weapon`) until its cycle is over. The game tells
//! of a hit 0.2 s later, and of a miss nothing. It lists an NPC ship from 4.8 s after the ship comes within 35 km
//! of it, or lands near it, and then at any distance. It gives NPC ships an owner, which is one of its factions,
//! but no speed.

use crate::exec::leap_game::{LeapGame, RAILGUN_ID, pilot_id};
use anyhow::{Result, anyhow};
use ghost_world::shapes::{Vec3, add, dot, norm, scale, sub};
use ghost_world::track::Course;
use gmind_client::GameError;
use serde_json::{Value, json};

pub(crate) const SLUG_MJ: f64 = 30.0;
const ONLINE_S: f64 = 2.6;
const OFFLINE_S: f64 = 0.2;
const CYCLE_S: f64 = 4.0;
/// The game starts the cycle of an order to fire within some 0.35 s, and the weapon looks ready until then.
const STARTS_S: f64 = 0.2;
/// How long after an order to fire a slug leaves, as in the game on average.
const SLUG_LEAVES_S: f64 = 0.075;
/// The time that the gun took to load in the game.
const LOAD_S: f64 = 10.7;
const MAGAZINE: u32 = 4;
pub(crate) const NPC_RADIUS_M: f64 = 25.0;
const NPCS_SHOWN_M: f64 = 35_000.0;
pub(crate) const NPCS_LISTED_S: f64 = 4.8;
/// Unix time at the start.
const EPOCH_S: f64 = 1_800_000_000.0;

pub(crate) struct Npc {
    pub id: &'static str,
    pub kind: &'static str,
    /// Where it is at the start.
    pub from: Vec3,
    pub velocity: Vec3,
    /// The axis about which its way turns, as long as the rate in radians a second.
    pub turns: Vec3,
    /// How far it swings to each side of its course, back and forth every 6.3 s.
    pub swing: Vec3,
    pub hull: f64,
    /// How long the game still lists it after a slug destroyed it, while it flies on, by default not at all. Two Frail
    /// Mycenas took 0.4 and 2.6 s. Its wreck is there from the slug on.
    pub dying_s: f64,
    /// When the game stopped listing it, after a slug destroyed it. A look at it still answers, with where it was then.
    pub removed_s: Option<f64>,
    /// When it locks the ship.
    pub locks_s: f64,
    /// When it first came within the distance at which the game lists it.
    pub seen_s: Option<f64>,
    /// The pilot of a ship that the game lists as a player's.
    pub pilot: Option<&'static str>,
}

impl Npc {
    pub fn new(id: &'static str, kind: &'static str, from: Vec3) -> Self {
        let still = [0.0; 3];
        let (hull, locks_s) = (1_000.0, f64::INFINITY);
        let (dying_s, removed_s) = (0.0, None);
        Self { id, kind, from, velocity: still, turns: still, swing: still, hull, dying_s, removed_s, locks_s, seen_s: None, pilot: None }
    }

    /// Whether the game lists it at `time_s`, as it does until a while after a slug destroyed it.
    fn is_listed(&self, time_s: f64) -> bool {
        self.hull > 0.0 || self.removed_s.is_some_and(|removed_s| time_s < removed_s)
    }

    fn at(&self, time_s: f64) -> Vec3 {
        let course = Course { at_s: 0.0, place: self.from, velocity: self.velocity, turns: self.turns };
        add(course.place_after(time_s), scale(self.swing, time_s.sin()))
    }
}

pub(crate) struct Gun {
    pub id: u64,
    /// When it is online.
    pub online_s: f64,
    /// When it goes offline.
    pub offline_s: f64,
    pub loaded: u32,
    pub spare: u32,
    /// When it can fire again, and how long after an order to fire.
    pub ready_s: f64,
    pub cycle_s: f64,
    /// When it starts the cycle of the last order to fire.
    pub starts_s: f64,
    /// When the slug of the last order to fire leaves.
    pub leaves_s: f64,
    /// How long after an order to fire its slug leaves.
    pub launch_s: f64,
    /// Whether that slug has yet to leave. It leaves from where the ship is then, with the ship's velocity then on top of
    /// its own.
    pub leaving: bool,
    /// Time and direction of each new aim that the gun took after an order to fire.
    pub aims: Vec<(f64, Vec3)>,
    /// Whether the game refuses every new aim.
    pub refuses_aims: bool,
    /// When the slugs that it loads are in.
    pub loaded_s: f64,
    /// When it tells that its last slug has left, which is as the cycle of that order starts.
    pub empty_s: Option<f64>,
    /// Whether the game refuses to load it while it cools down.
    pub no_loads_cooling: bool,
    pub damage: f64,
    /// Orders to fire still to come of which nothing leaves the gun, and those the game refuses.
    pub jams: usize,
    pub refusals: usize,
    /// Time and direction of each slug, and the ship's place.
    pub shots: Vec<(f64, Vec3, Vec3)>,
    /// When each slug left, from where, and its velocity.
    pub flights: Vec<(f64, Vec3, Vec3)>,
    /// What the capacitor held right after each slug.
    pub left_mj: Vec<f64>,
    pub loads: usize,
    /// Time and target of the hits to come.
    pub hits: Vec<(f64, &'static str)>,
    /// Time and text of the game's messages.
    pub told: Vec<(f64, String)>,
    /// Centre and radius of what stops its slugs and no look shows. The rocks of the game stop them too.
    pub walls: Vec<(Vec3, f64)>,
}

impl Default for Gun {
    fn default() -> Self {
        Self {
            id: RAILGUN_ID,
            online_s: f64::INFINITY,
            offline_s: f64::INFINITY,
            loaded: MAGAZINE,
            spare: 46,
            ready_s: 0.0,
            cycle_s: CYCLE_S,
            starts_s: 0.0,
            leaves_s: 0.0,
            launch_s: SLUG_LEAVES_S,
            leaving: false,
            aims: Vec::new(),
            refuses_aims: false,
            loaded_s: 0.0,
            empty_s: None,
            no_loads_cooling: false,
            damage: 142.0,
            jams: 0,
            refusals: 0,
            shots: Vec::new(),
            flights: Vec::new(),
            left_mj: Vec::new(),
            loads: 0,
            hits: Vec::new(),
            told: Vec::new(),
            walls: Vec::new(),
        }
    }
}

impl Gun {
    fn is_online(&self, time_s: f64) -> bool {
        (self.online_s..self.offline_s).contains(&time_s)
    }
}

impl LeapGame {
    /// Notes when each NPC ship comes within the distance at which the game lists it.
    pub(crate) fn see_npcs(&mut self) {
        let (now_s, ship) = (self.time_s, self.position);
        for npc in self.npcs.iter_mut().filter(|npc| npc.seen_s.is_none()) {
            if norm(sub(npc.at(now_s), ship)) - NPC_RADIUS_M <= NPCS_SHOWN_M {
                npc.seen_s = Some(now_s);
            }
        }
    }

    /// Where the NPC or player ship `id` is at `time_s`.
    pub(crate) fn ship_at(&self, id: &str, time_s: f64) -> Option<Vec3> {
        let npc = self.npcs.iter().find(|npc| npc.id == id && npc.hull > 0.0).map(|npc| npc.at(time_s));
        let player = || self.players.iter().find(|ship| ship.0 == id).map(|ship| add(ship.1, scale(ship.2, time_s)));
        npc.or_else(player)
    }

    /// Place and radius of an NPC ship.
    pub(crate) fn npc_ball(&self, id: &str) -> Option<(Vec3, f64)> {
        let npc = self.npcs.iter().find(|npc| npc.id == id)?;
        let at_s = npc.removed_s.map_or(self.time_s, |removed_s| removed_s.min(self.time_s));
        Some((npc.at(at_s), NPC_RADIUS_M))
    }

    pub(crate) fn npcs_listed(&self) -> impl Iterator<Item = Value> {
        let (now_s, landed_s) = (self.time_s, self.landed_s);
        let listed = move |npc: &&Npc| npc.seen_s.is_some_and(|seen_s| now_s >= seen_s.max(landed_s) + NPCS_LISTED_S);
        self.npcs.iter().filter(move |npc| npc.is_listed(now_s) && listed(npc)).map(|npc| {
            let locks = self.time_s >= npc.locks_s;
            let (npc_flag, name, owner_id) = (npc.pilot.is_none(), npc.pilot.unwrap_or(""), npc.pilot.map_or(500_021, |_| 7));
            json!({
                "ball_id": npc.id, "type_name": npc.kind, "name": name, "npc": npc_flag,
                "distance": norm(sub(npc.at(self.time_s), self.position)) - NPC_RADIUS_M,
                "owner_id": owner_id, "owner_name": npc.pilot.unwrap_or("Unknown"), "pilot_id": npc.pilot.map(pilot_id),
                "pilot_name": npc.pilot, "resolved": true, "speed": null, "targeting_me": locks, "attacking_me": locks
            })
        })
    }

    /// Lets the slug of the last order to fire leave once it is due, along the last aim that the gun took.
    fn launch(&mut self, gun: &mut Gun) {
        if self.time_s < gun.leaves_s {
            return;
        }
        if !std::mem::take(&mut gun.leaving) {
            return;
        }
        assert!(!self.leaping(), "a slug left at {:.2} s during a Leap", self.time_s);
        // The game moves the ship by steps, so the slug leaves from where the ship was at its time.
        let (muzzle, velocity) = (sub(self.position, scale(self.velocity, self.time_s - gun.leaves_s)), self.velocity);
        let (leaves_s, aim) = (gun.leaves_s, gun.shots.last().unwrap().1);
        let slug = add(scale(aim, 8_000.0), velocity);
        gun.flights.push((leaves_s, muzzle, slug));
        // A hunter turns while it flies, so that it counts as it flies.
        let hunted = self.fires_at_hunter(muzzle, slug).then(|| self.hunter.as_ref().map(|them| them.name)).flatten();
        let npcs = self.npcs.iter().filter(|npc| npc.hull > 0.0).map(|npc| npc.id);
        let players = self.players.iter().map(|ship| ship.0).filter(|name| Some(*name) != hunted);
        let ships: Vec<&'static str> = npcs.chain(players).collect();
        let rocks = self.others.iter().filter(|other| other.0.starts_with("rock")).map(|other| (other.1, other.2));
        let walls: Vec<(Vec3, f64)> = self.rock.into_iter().chain(rocks).chain(gun.walls.iter().copied()).collect();
        // Whether the slug meets a wall in its first `after_s`.
        let is_stopped = |after_s: f64| {
            walls.iter().any(|(centre, radius)| {
                let nearest_s = (dot(sub(*centre, muzzle), slug) / dot(slug, slug)).clamp(0.0, after_s);
                norm(sub(add(muzzle, scale(slug, nearest_s)), *centre)) <= *radius
            })
        };
        for id in ships {
            let at = |time_s| self.ship_at(id, time_s).unwrap();
            let meets_s = norm(sub(at(leaves_s), muzzle)) / norm(slug);
            let passes_m = |after_s: f64| norm(sub(at(leaves_s + after_s), add(muzzle, scale(slug, after_s))));
            let mut moments = (-1_000..1_000).map(|step| meets_s + f64::from(step) * 1e-3);
            let hit = moments.find(|at| *at > 0.0 && passes_m(*at) <= NPC_RADIUS_M);
            if let Some(after_s) = hit.filter(|after_s| after_s * 8_000.0 <= 45_000.0 && !is_stopped(*after_s)) {
                gun.hits.push((leaves_s + after_s, id));
            }
        }
    }

    /// Lets the slugs arrive. A ship that one destroys leaves a wreck where it was, named after it.
    fn hit_npcs(&mut self, gun: &mut Gun) {
        let now_s = self.time_s;
        gun.hits.retain(|&(at, id)| {
            let to_come = at > now_s;
            if !to_come {
                let npc = self.npcs.iter_mut().find(|npc| npc.id == id);
                let kind = npc.map_or(id, |npc| {
                    let was_whole = npc.hull > 0.0;
                    npc.hull -= gun.damage;
                    if was_whole && npc.hull <= 0.0 {
                        npc.removed_s = Some(at + npc.dying_s);
                        let wreck: &'static str = Box::leak(format!("wreck-of-{}", npc.id).into_boxed_str());
                        self.wrecks.push((wreck, "Wreck", npc.at(at)));
                    }
                    npc.kind
                });
                gun.told.push((at + 0.2, format!("{} to {kind} - Railgun - Hits", gun.damage)));
            }
            to_come
        });
    }

    fn held_up(&self, gun: &Gun) -> Option<&'static str> {
        if !gun.is_online(self.time_s) {
            Some("offline")
        } else if self.time_s < gun.starts_s {
            // An order to fire is under way.
            None
        } else if self.time_s < gun.leaves_s {
            // Its slug has yet to leave.
            Some("active")
        } else if self.time_s < gun.ready_s {
            Some("cooldown")
        } else {
            // It reads empty also while it loads, as in the game.
            (gun.loaded == 0 || self.time_s < gun.loaded_s).then_some("empty")
        }
    }

    /// Lets the slugs of the guns leave in the step of the game in which they are due.
    pub(crate) fn launch_slugs(&mut self) {
        let mut guns = [self.gun.take(), self.second_gun.take()];
        for gun in guns.iter_mut().flatten() {
            self.launch(gun);
        }
        [self.gun, self.second_gun] = guns;
    }

    /// The answer of the game to what a drill asks, when the ship has a gun.
    pub(crate) fn gun_reply(&mut self, command: &str, args: &Value) -> Option<Result<Value>> {
        let mut guns = vec![self.gun.take()?];
        guns.extend(self.second_gun.take());
        for gun in &mut guns {
            self.hit_npcs(gun);
        }
        let reply = self.shoot(&mut guns, command, args);
        let mut guns = guns.into_iter();
        (self.gun, self.second_gun) = (guns.next(), guns.next());
        reply
    }

    fn shoot(&mut self, guns: &mut [Gun], command: &str, args: &Value) -> Option<Result<Value>> {
        let now_s = self.time_s;
        Some(Ok(match command {
            "list_modules" => {
                let mut modules = self.fitted();
                for gun in guns.iter() {
                    // As in the game, it tells what it draws online also while it is off.
                    let is_loaded = gun.loaded > 0 && now_s >= gun.loaded_s;
                    let charge = is_loaded.then(|| json!({"quantity": gun.loaded, "type_id": 98687, "type_name": "Railgun Slug"}));
                    modules.push(json!({
                        "module_id": gun.id, "type_name": "Railgun", "group_name": "Weapon",
                        "online": gun.is_online(now_s), "power_draw": 2.61, "charge": charge
                    }));
                }
                json!({"modules": modules})
            }
            "list_abilities" => {
                let leaps = [
                    json!({"module_id": 102, "name": "Leap", "online": true, "abilities": [
                        {"ability": "activate_effect", "commands": ["activate_module"], "usable": true}
                    ]}),
                    json!({"module_id": 103, "name": "Leap Twin Booster", "online": true, "abilities": []}),
                    json!({"module_id": 104, "name": "Leap Twin Booster", "online": true, "abilities": []}),
                ];
                let guns = guns.iter().map(|gun| {
                    let held_up = self.held_up(gun);
                    let mut fire = json!({
                        "ability": "activate_effect", "commands": ["fire_weapon"], "usable": held_up.is_none()
                    });
                    if let Some(why) = held_up {
                        fire["reason"] = json!(why);
                    }
                    json!({"module_id": gun.id, "name": "Railgun", "online": gun.is_online(now_s),
                        "cooldown": held_up == Some("cooldown"), "abilities": [
                            {"ability": "online", "commands": ["set_module_online"], "usable": true},
                            fire
                        ]})
                });
                json!({"ship_powered": true, "modules": leaps.into_iter().chain(guns).collect::<Vec<_>>()})
            }
            "list_game_messages" => {
                let mut told: Vec<&(f64, String)> = guns.iter().flat_map(|gun| &gun.told).collect();
                told.retain(|(at, _)| *at <= now_s);
                told.sort_by(|a, b| a.0.total_cmp(&b.0));
                let messages = told.iter().map(|(at, text)| {
                    json!({"time": EPOCH_S + at, "kind": "combat", "text": text})
                });
                json!({"messages": messages.collect::<Vec<_>>()})
            }
            _ => {
                let gun = match args["module_id"].as_u64() {
                    Some(id) => guns.iter_mut().find(|gun| gun.id == id)?,
                    None => guns.first_mut()?,
                };
                return self.order(gun, command, args);
            }
        }))
    }

    /// The answer to an order for the gun `gun`.
    fn order(&mut self, gun: &mut Gun, command: &str, args: &Value) -> Option<Result<Value>> {
        let refused = |why: &str| Some(Err(anyhow!(GameError::new(-32000, "game_error", why))));
        let now_s = self.time_s;
        Some(Ok(match command {
            "set_module_online" => {
                let on = args["online"] == true;
                let was = gun.is_online(now_s);
                if on {
                    (gun.online_s, gun.offline_s) = (now_s + ONLINE_S, f64::INFINITY);
                } else {
                    gun.offline_s = gun.offline_s.min(now_s + OFFLINE_S);
                }
                json!({"issued": true, "online": was, "pending": true, "requested": on})
            }
            "list_charges" => {
                let slugs = |quantity: u32| json!({"quantity": quantity, "type_id": 98687, "type_name": "Railgun Slug"});
                json!({
                    "module_id": gun.id,
                    // The slugs that it loads show once they are in.
                    "loaded": (gun.loaded > 0 && now_s >= gun.loaded_s).then(|| slugs(gun.loaded)),
                    "available": (gun.spare > 0).then(|| slugs(gun.spare)).into_iter().collect::<Vec<_>>()
                })
            }
            "load_charge" => {
                assert_eq!(args["type_id"], 98687);
                // Whatever it holds goes back to cargo, which could take back the slug of an order to fire that has
                // yet to leave.
                assert!(now_s >= gun.starts_s, "loaded at {now_s:.2} s, before the last order started its cycle");
                if gun.no_loads_cooling && now_s < gun.ready_s {
                    return refused("The game refused it");
                }
                // What the game does with an order while the gun loads is not known. Here the gun loads anew,
                // which is the worst for a drill that orders it again.
                gun.spare += gun.loaded;
                gun.loaded = gun.spare.min(MAGAZINE);
                gun.spare -= gun.loaded;
                gun.loaded_s = now_s + LOAD_S;
                gun.loads += 1;
                json!({"issued": true, "pending": true})
            }
            "fire_weapon" if gun.refusals > 0 => {
                gun.refusals -= 1;
                return refused("The game refused it");
            }
            "fire_weapon" => {
                if let Some(why) = self.held_up(gun) {
                    panic!("fired at {now_s:.2} s while {why}");
                }
                assert!(now_s >= gun.starts_s, "fired at {now_s:.2} s, before the last order started its cycle");
                let (capacitor_mj, is_leaping) = (self.capacitor_mj, self.leaping());
                assert!(
                    capacitor_mj >= SLUG_MJ && !is_leaping,
                    "fired at {now_s:.2} s with {capacitor_mj:.0} MJ, leaping: {is_leaping}"
                );
                let aim = ["x", "y", "z"].map(|axis| args[axis].as_f64().unwrap());
                assert!((norm(aim) - 1.0).abs() < 1e-6, "{aim:?}");
                (gun.starts_s, gun.ready_s) = (now_s + STARTS_S, now_s + gun.cycle_s);
                if gun.jams > 0 {
                    gun.jams -= 1;
                    return Some(Ok(json!({"issued": true})));
                }
                self.capacitor_mj -= SLUG_MJ;
                gun.left_mj.push(self.capacitor_mj);
                gun.loaded -= 1;
                gun.empty_s = (gun.loaded == 0).then_some(gun.starts_s);
                gun.shots.push((now_s, aim, self.position));
                gun.leaves_s = now_s + gun.launch_s;
                gun.leaving = true;
                json!({"issued": true})
            }
            "aim_weapon" if gun.refuses_aims => return refused("The game refused it"),
            "aim_weapon" => {
                if now_s >= gun.ready_s {
                    return refused("The weapon is not firing");
                }
                let aim = ["x", "y", "z"].map(|axis| args[axis].as_f64().unwrap());
                assert!((norm(aim) - 1.0).abs() < 1e-6, "{aim:?}");
                gun.aims.push((now_s, aim));
                if gun.leaving {
                    gun.shots.last_mut().unwrap().1 = aim;
                }
                json!({"issued": true})
            }
            _ => return None,
        }))
    }
}
