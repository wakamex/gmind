//! Typed mission step definitions with strict unknown-field rejection.
//!
//! In JSON a step is a `{"do": ...}` object. Known optional per-step metadata (`note` and typed
//! risk-override fields) are separated cleanly during deserialization while every unknown field is
//! refused.

use crate::exec::dock::Keep;
use crate::mission::Mission;
use anyhow::{Context, Result, bail};
use schemars::{JsonSchema, schema_for};
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// A spatial target resolved at runtime by object type, category, Assembly name/ship_item_id,
/// or explicit ball ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Target {
    ByType(TypeTarget),
    ByCategory(CategoryTarget),
    ByAssembly(AssemblyTarget),
    ByShipItemId(ShipItemIdTarget),
    ByBallId(String),
}

impl Target {
    pub fn is_hardcoded_id(&self) -> bool {
        matches!(self, Target::ByBallId(_))
    }

    pub fn describe(&self) -> String {
        match self {
            Target::ByType(t) => format!("type \"{}\"", t.type_name),
            Target::ByCategory(c) => format!("category \"{}\"", c.category),
            Target::ByAssembly(a) => match a.ship_item_id {
                Some(id) => format!("assembly \"{}\" (ship_item_id {id})", a.assembly),
                None => format!("assembly \"{}\"", a.assembly),
            },
            Target::ByShipItemId(s) => format!("ship_item_id {}", s.ship_item_id),
            Target::ByBallId(id) => format!("ball_id \"{id}\""),
        }
    }
}

/// Target matching an Assembly / ship by stable name (and optional `ship_item_id`) via
/// `list_ships`, resolving the current session's live `ball_id` safely across server restarts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssemblyTarget {
    pub assembly: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_item_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching an Assembly / ship by persistent `ship_item_id` via `list_ships`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShipItemIdTarget {
    pub ship_item_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching the nearest object with `type_name == type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TypeTarget {
    #[serde(rename = "type")]
    pub type_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// Target matching the nearest object with `category_name == category` (for example `"Asteroid"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoryTarget {
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f64>,
}

/// A fitted ship module resolved by type name (for example `"Emergency Printer"` or `"Leap"`),
/// or by legacy numeric `module_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ModuleTarget {
    ByType(ModuleTypeTarget),
    ByName(String),
    ById(u64),
}

impl ModuleTarget {
    pub fn is_hardcoded_id(&self) -> bool {
        matches!(self, ModuleTarget::ById(_))
    }

    pub fn describe(&self) -> String {
        match self {
            ModuleTarget::ByType(t) => format!("module type \"{}\"", t.type_name),
            ModuleTarget::ByName(name) => format!("module \"{name}\""),
            ModuleTarget::ById(id) => format!("module_id {id}"),
        }
    }
}

/// Explicit object form `{"type": "Emergency Printer"}` for module targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleTypeTarget {
    #[serde(rename = "type")]
    pub type_name: String,
}

/// The other ship of a spar, a drill against one manned ship whose pilot agrees to each slug in messages signed by the keys
/// of gmind comms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Spar {
    /// The peer on the roster of gmind comms who speaks for the other ship.
    pub with: String,
    /// The other ship's pilot, as the game lists the ship.
    pub pilot: String,
    /// The spar ends for good when the target tells of fewer hull points left than these.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub min_hull: f64,
    /// The spar ends for good after a slug that did more damage than this, by the game's message of the hit, or on the
    /// target by the hull points that it took.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub max_slug_damage: f64,
    /// The spar ends for good after this many hits, by default 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_hits: Option<u32>,
}

/// One lookout vantage point and optional beacon directions for a `wreck_round` step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WreckLookout {
    /// What the log calls it when the round leaves it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub point: [f64; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beacons: Vec<[f64; 3]>,
}

/// What a step says about its risk. `gmind run` and the strict lint refuse `parked_ok` and `accept_risk`. The daemon goes
/// by `parked_ok`, and the others are notes for the checks of a pilot's own tools.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RiskOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked_ok: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept_risk: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_external_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub star_distance_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub star_distance_km: Option<f64>,
}

impl RiskOverrides {
    pub fn has_any(&self) -> bool {
        self.parked_ok.is_some() || self.accept_risk == Some(true)
    }
}

/// One typed mission step. Every variant refuses unknown fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    Travel {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        gap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shade: Option<bool>,
    },
    Route {
        point: [f64; 3],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        gap: Option<f64>,
    },
    Shade {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        radius: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0))]
        clearance: Option<f64>,
    },
    Wait {
        #[schemars(range(min = 0.0))]
        seconds: f64,
    },
    Use {
        #[serde(rename = "type")]
        item_type: String,
    },
    Refuel {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        amount: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fuel_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        floor_kg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_kg: Option<f64>,
    },
    Dock {
        target: Target,
        #[serde(default)]
        take: bool,
        #[serde(default)]
        stay: bool,
    },
    Undock {},
    BoardShip {
        target: Target,
    },
    SetAssemblyPower {
        target: Target,
        #[serde(default = "default_true")]
        on: bool,
    },
    SetAssemblyModuleOnline {
        target: Target,
        module: ModuleTarget,
        #[serde(default = "default_true")]
        online: bool,
    },
    Install {
        #[serde(rename = "type")]
        module_type: String,
    },
    InstallExterior {
        #[serde(rename = "type")]
        module_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        facing: Option<String>,
    },
    Uninstall {
        #[serde(rename = "type")]
        module_type: String,
    },
    SetModuleOnline {
        module: ModuleTarget,
        #[serde(default = "default_true")]
        online: bool,
    },
    RenameShip {
        #[schemars(length(min = 1, max = 20))]
        name: String,
    },
    Craft {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module: Option<ModuleTarget>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        module_id: Option<u64>,
        recipe_id: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        runs: Option<u64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        keep: Vec<String>,
        #[serde(default)]
        fit: bool,
    },
    FinishOrders {
        #[serde(default)]
        among_players: bool,
    },
    Cast {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_to: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        along: Vec<String>,
    },
    LaidCast {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        /// The size of a system the pilot has not been to, where the star map only guesses it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        size_ls: Option<f64>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        along: Vec<String>,
    },
    StaticCast { target: Target },
    Jump {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_to: Option<String>,
    },
    ScoutSystem {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expect_system: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
    },
    Backtrack {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        distance: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        log_path: Option<String>,
    },
    CrecheExit {},
    Recharge {
        #[schemars(extend("exclusiveMinimum" = 0))]
        to: f64,
    },
    TakeNearby {
        #[serde(rename = "type")]
        object_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radius: Option<f64>,
    },
    LootNearby {
        #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
        object_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radius: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        /// How much of which goods stays aboard when the ship throws some out to make room, besides what stays anyway and
        /// what the overlay keeps.
        #[serde(default, skip_serializing_if = "Keep::is_empty")]
        keep: Keep,
    },
    Harvest {
        kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        #[schemars(extend("exclusiveMinimum" = 0))]
        stock: f64,
        yields: BTreeMap<String, f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_cuts: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cut_s: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_rock_s: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        search_range_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        require_clear_exit: Option<Vec<Value>>,
    },
    Extract {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        want: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seconds: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        return_to: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_to: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_target_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_away: Option<bool>,
    },
    WreckRound {
        /// Where to look for wrecks, in this order. Without them the round goes to the wreck fields that it knows of.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lookouts: Option<Vec<WreckLookout>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        return_to: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        /// How much of which goods stays aboard when the ship throws some out to make room, besides what stays anyway and
        /// what the overlay keeps.
        #[serde(default, skip_serializing_if = "Keep::is_empty")]
        keep: Keep,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        standoff_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refuel: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fuel_floor_kg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_fd_per_min: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cast_over_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        nearby_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scanner_id: Option<u64>,
        /// Whether the daemon flies the round again each time the system should have new wrecks, until the mission
        /// is taken off its stack.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repeat: Option<bool>,
    },
    KiteDrill {
        /// The guns to fire: by name every online module of that name, or the first of them when none is online, which
        /// the drill switches on; or by `module_id` that one module, of this ship only. Each fires on its own as soon as
        /// it can, while the slugs of the others are on their way, and a spar fires one. The game's message of a hit
        /// names no slug, so the `drill_shot` of a slug that got to its target within 1.5 s of another lists in
        /// `mixed_with` when that one was fired (its `fired_ms`): the hit, damage and kill of the two may be swapped.
        /// Slugs on their way that should destroy a target, by what destroyed one of its kind before, leave it to them:
        /// the next goes to another target, and with none that the drill would still want then, it waits for what they
        /// do. The game lists a ship that a slug destroyed for a while more, and answers a look at it with where it was
        /// once it lists it no longer. A target that the drill's slugs hit and that the game stops listing while it is in
        /// reach counts as destroyed by the last of them: its `drill_shot` says `kill`, or where that is logged already, a
        /// `drill_kill` record names its `fired_ms`. Before a slug leaves, the drill reads the list again when its last
        /// reading is older than a second, and fires at no target that the game no longer lists. A Railgun when unset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weapon: Option<ModuleTarget>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        types: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frail_only: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_ball_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_shots: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_kills: Option<u32>,
        /// The kinds to shoot at, each with the kills still wanted, as `{"Ostler": 3}`. The drill shoots only at
        /// kinds of which kills are still wanted, of those that `types` names when it names any, and ends once none
        /// is. Ships of kinds that `types` does not name, or without it `kills_wanted`, count as company, as players
        /// do, so a mixed crowd calls for all its kinds in `types`.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        kills_wanted: BTreeMap<String, u32>,
        /// Whether the drill loots what its kills left, once no target is in reach and before it ends after its
        /// shots or kills: what lies where no target stands within `hop_trigger_m` or `min_range_m` of it, nor any
        /// other ship but a friend's within `max_range_m` or `abort_other_m`. A target that stands so near a kill is
        /// wanted until it is destroyed or gone, whatever `kills_wanted` says, within `max_kills` and `max_shots`, and
        /// the drill tries the kill again then. It logs each loot as `looted`, with the kill and what it held, each
        /// kill that it leaves as `kill_not_looted`, and in `drill_summary` lists as `left` the kills that it did not
        /// loot in the end, with where and why.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        loot_kills: Option<bool>,
        /// Room in the hold, in m3, that has to be free for each loot, as for `loot_nearby`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        room: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slug_speed_mps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leap_backoff: Option<bool>,
        #[serde(default)]
        offline_after: bool,
        /// The drill ends when any other ship but a friend's is this close.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        abort_other_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        break_on_lock: Option<bool>,
        /// Whether the aim follows the target's lead after each order to fire, from a new look every 0.1 s until the gun
        /// shows its cooldown, as far as each new aim keeps the slug's way as clear of player ships as the shot's own
        /// has to. The slug takes the last new aim before `launch_s`, which for the Railgun comes too early for any.
        /// Off unless set. The `drill_shot` record of each slug tells in `follows` when the game took
        /// each new aim after the order (`aims_s`), how many it refused and why, by how many degrees the aim turned, and
        /// why the turning ended.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        follow_lead: Option<bool>,
        /// Whether every second slug leaves with the other aim than `follow_lead` gives, from the first after it, so
        /// that both kinds of shot see the same target, range and speed. Each `drill_shot` says in `follow_lead` which
        /// aim it had. Off unless set.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alternate_follow_lead: Option<bool>,
        /// How long after each order to fire the drill takes it that the slug leaves the gun, in seconds, which it aims
        /// by: by default 0.075, as the Railgun's slug does on average. Each `drill_shot` says in `launch_s` what it
        /// aimed by.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0))]
        launch_s: Option<f64>,
        /// Another time to aim by, for the third and fourth of every four slugs, so that one drill tries both, each with
        /// the ship leaping across the line to either side where it does. A slug leaves only where its way is clear of
        /// player ships by either time. Unset, every slug aims by `launch_s`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0))]
        alternate_launch_s: Option<f64>,
        /// Whether the drill fires no slug and leaves the gun as it is, online or not, loaded or not. It goes through
        /// each shot as it would armed, in a spar with every message, and counts it a miss when the slug would have come.
        /// Its records say `unarmed`. Off unless set.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unarmed: Option<bool>,
        /// The fastest that the ship may fly for the drill to fire, by default 80 m/s, so that the drill waits after a
        /// Leap until the ship has slowed down. A faster ship's aim takes it to coast, slowing down as after a Leap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        max_ship_mps: Option<f64>,
        /// The speed in m/s to which the drill leaps across the line to its target before each slug, square to that
        /// line and each time to the other side, so that the ship stays where it is. It fires as soon as it has let go,
        /// and makes each Leap as long as the speed across that the one before had at the look to fire by calls for.
        /// It needs a `max_ship_mps` at least as fast, and a spar flies none. Unset, the drill fires from where it is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        cross_mps: Option<f64>,
        /// How the ship moves round its target while it fires, as the lines of a strategy that the duel simulator flies as
        /// well, such as `["when distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s", "otherwise: hold, jump 0.25
        /// s every 1 s"]` or `["otherwise: keep 2 km, circle"]`. Of the lines whose conditions hold, checked once a second,
        /// the first gives the order: to close to, open to or keep a distance, or to hold, and how to dodge meanwhile, by
        /// weaving, by jumping (a short Leap sideways) or by going round in short Leaps. The conditions may ask for the
        /// distance, the ship's hull and battery, and the time since the drill began on its target, and distances may count
        /// from `my reach`, which is `max_range_m`. A drill takes no other condition, no `cast to` or `leave`, no `strafe`,
        /// no dodge on their beat, and no `aim:` or `fire:` line. It flies by four looks a second at the target on a
        /// connection of its own, gives its orders on another, and lets go of its Leap for each slug. Such a drill fires at
        /// any speed unless `max_ship_mps` says otherwise, keeps its own distance, so takes neither `cross_mps`,
        /// `min_range_m` nor `hop_trigger_m`, and is no spar. For each target it logs how the ship moved as a `drill_moved`
        /// decision: the distances and speeds of its looks, how many Leaps it took and for what share of the time, how many
        /// looks each line held for, and how far the ship moved from where it began. Unset, the drill fires from where it
        /// is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        moves: Option<Vec<String>>,
        /// Distance under which the drill leaps back from its target, in place of `min_range_m`. When another ship of
        /// the game that could hit the ship comes this close, the drill leaps up to its reach away to where those in
        /// view could do the least, and shoots on. When that Leap does not engage, the drill breaks off, so that the
        /// ship casts away.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hop_trigger_m: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_range_m: Option<f64>,
        /// Distance of the farthest target, by default 43 km, short of the 45 km that a slug flies. A drill that
        /// leaps back from a close target moves up, while none that it wants is in reach, to one that the game lists
        /// out of reach, within `move_up_m`: to the one that stands farthest from the other ships, up to this distance,
        /// and there to some 4 km inside this distance, or halfway to `hop_trigger_m` or `min_range_m` when that is
        /// farther, where no other ship but a friend's is within this distance or `abort_other_m`. It tries each
        /// target once, and again after each kill. It stops short where the game lists a ship that it did not when the
        /// ship set out, but one of the kinds that it shoots at, and then chooses anew. The log says why it finds no
        /// place to move up to.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_range_m: Option<f64>,
        /// How far away a target may be that the drill moves up to, by default twice `max_range_m`. It moves up only where
        /// it leaps back from a close target, so only with `hop_trigger_m` or `min_range_m`, and with `leap_backoff` not
        /// false.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        move_up_m: Option<f64>,
        /// How long the drill watches for a target while none is in reach, from when it last had one, began or moved
        /// up. By default it waits only until the game has listed the ships around, some 9 s after the ship slowed
        /// down, but NPC ships may come minutes after a landing. In a spar, how long it waits for the first consent,
        /// by default 60 s.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        watch_s: Option<f64>,
        /// A spar in place of NPC ships: the drill asks `spar.with` for one and fires at the ship of `spar.pilot` alone,
        /// each slug only on that peer's consent to it, which names this ship, the slug and their own ship, and holds
        /// until a time of their choosing. It ends for good after `max_shots` or `spar.max_hits`, when what they told
        /// last runs out, when they tell of fewer hull points left than `spar.min_hull` or of a new injury, or stop the
        /// spar, when a player ship that is not a friend's comes into view, or when the ship is in sunlight. It holds
        /// fire for every other player as it does without a spar. The `weave` step is the target's side.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spar: Option<Box<Spar>>,
    },
    /// The target's side of a spar (see `spar` of `kite_drill`): agrees to one slug at a time from the ship of
    /// `spar.pilot` when `spar.with` asks, flies across that ship's line of sight on legs that change sides at moments
    /// that the shooter cannot foresee, and after each slug tells its hull points left and its injuries, and agrees to
    /// the next only while all is well: the spar ends for good after `spar.max_hits`, under `spar.min_hull`, at a new
    /// injury, when another player ship that is not a friend's comes into view, when the ship is in sunlight, or when
    /// anyone else hits it, or that shooter hits it without a consent.
    Weave {
        spar: Spar,
        /// How long each consent holds, by default 60 s. The shooter trusts what it tells no longer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("exclusiveMinimum" = 0))]
        consent_s: Option<f64>,
        /// How long the step waits for the shooter to ask, by default 600 s.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        watch_s: Option<f64>,
        /// How far each leg turns from the way that the ship runs, in degrees, by default 30. With 0 the ship flies
        /// straight across, for a comparison.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0, max = 80))]
        weave_deg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slug_speed_mps: Option<f64>,
    },
    /// Flies short Leaps where the ship is, to measure them: `repeats` bursts of each length of `bursts_s` at each of
    /// `throttles`, each from rest. For each the ship sets the throttle, holds the yaw key to turn its nose to the side
    /// that points back to where the step began, engages the Leap while the nose turns, lets go as long after the game
    /// answered as the burst lasts, and reads its flight input as often as the game allows until 3 s after the release,
    /// when it lets the key go. Each burst goes to the log as a `leap_burst` decision with the times of the orders and readings. No
    /// burst starts while a ship other than a friend's is within `clear_m`.
    LeapBursts {
        /// How long each Leap is held, in seconds, by default 0.25, 0.5 and 1.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bursts_s: Option<Vec<f64>>,
        /// How many bursts of each length at each throttle, by default 3.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 1))]
        repeats: Option<u32>,
        /// The throttle before each Leap, from -0.25 to 1: by default full for the first bursts, and then zero.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        throttles: Option<Vec<f64>>,
        /// How far every ship but a friend's has to be, by default 30 km.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("minimum" = 0))]
        clear_m: Option<f64>,
    },
    /// Route-aware return home from any solar system to configured `[fuel]` home (`home_system_id`
    /// / `home_point`) or explicit overrides: plans gate hops dynamically via `list_known_systems`,
    /// `add_waypoint`+`get_route`, or local `atlas.json`, casts + jumps each gate with auto-refuel,
    /// then casts to `home_point` and settles in verified shade.
    GoHome {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        point: Option<[f64; 3]>,
        #[serde(default = "default_true")]
        refuel: bool,
        #[serde(default = "default_true")]
        shade: bool,
    },
    Call {
        command: String,
        #[serde(default = "default_empty_object")]
        arguments: Value,
        /// Tells other linters that this may drop the shield. ghost-mind does nothing with it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shield_drop_ok: Option<bool>,
    },
}

impl Step {
    /// Whether the ship is inside a structure during the whole step.
    pub(crate) fn is_indoors(&self) -> bool {
        matches!(self, Step::CrecheExit {})
    }

    /// Whether a mission of nothing but such steps leaves the ship to the others.
    pub(crate) fn is_background(&self) -> bool {
        let waits = matches!(self, Step::Wait { .. } | Step::Recharge { .. });
        let uses_up = matches!(self, Step::Refuel { .. } | Step::Use { .. });
        waits || uses_up || matches!(self, Step::Craft { .. } | Step::FinishOrders { .. })
    }

    /// Whether this step comes back until its mission is taken off the daemon's stack.
    pub(crate) fn repeats(&self) -> bool {
        matches!(self, Step::WreckRound { repeat: Some(true), .. })
    }

    /// The rest of a round that has to end early: only its way home, if it has one.
    pub(crate) fn way_home(&self) -> Option<Step> {
        let mut home = self.clone();
        let Step::WreckRound { lookouts, return_to: Some(_), nearby_m, .. } = &mut home else { return None };
        (*lookouts, *nearby_m) = (Some(Vec::new()), Some(0.0));
        Some(home)
    }

    /// Whether this step ends far from where it begins.
    pub(crate) fn goes_far(&self) -> bool {
        self.leaves_system() || matches!(self, Step::Cast { .. } | Step::WreckRound { .. } | Step::Extract { .. })
    }

    /// Whether this step can end in another system.
    pub(crate) fn leaves_system(&self) -> bool {
        self.rights().contains(&Right::LeaveSystem)
    }

    /// What somebody who flies the ship for its owner needs for this step besides leave to fly.
    pub(crate) fn rights(&self) -> &'static [Right] {
        // It names them all, so that whoever adds a step has to decide.
        match self {
            Step::Jump { .. } | Step::LaidCast { .. } | Step::StaticCast { .. } | Step::GoHome { .. } => {
                &[Right::LeaveSystem]
            }
            Step::BoardShip { .. } | Step::SetAssemblyPower { .. } | Step::SetAssemblyModuleOnline { .. } => {
                &[Right::OtherShips]
            }
            Step::LootNearby { .. } | Step::WreckRound { .. } => &[Right::Jettison],
            Step::KiteDrill { spar: Some(_), loot_kills: Some(true), .. } => &[Right::Jettison, Right::Fire, Right::Spar],
            Step::KiteDrill { spar: Some(_), .. } => &[Right::Fire, Right::Spar],
            Step::KiteDrill { loot_kills: Some(true), .. } => &[Right::Jettison, Right::Fire],
            Step::KiteDrill { .. } => &[Right::Fire],
            Step::Weave { .. } => &[Right::Spar],
            Step::Travel { .. } | Step::Route { .. } | Step::Shade { .. } | Step::Wait { .. } | Step::Cast { .. } => &[],
            Step::LeapBursts { .. } => &[],
            Step::Dock { .. } | Step::Undock {} | Step::CrecheExit {} | Step::Backtrack { .. } => &[],
            Step::ScoutSystem { .. } | Step::TakeNearby { .. } | Step::Harvest { .. } | Step::Extract { .. } => &[],
            Step::Use { .. } | Step::Refuel { .. } | Step::Recharge { .. } | Step::SetModuleOnline { .. } => &[],
            Step::Install { .. } | Step::InstallExterior { .. } | Step::Uninstall { .. } | Step::RenameShip { .. } => &[],
            Step::Craft { .. } | Step::FinishOrders { .. } => &[],
            // It can do anything, so the strict lint, which every such mission has to pass, refuses it altogether.
            Step::Call { .. } => &[],
        }
    }

    /// How far the targets of a `kite_drill` may be: its `max_range_m`, or 43 km.
    pub fn drill_reach_m(&self) -> Option<f64> {
        match self {
            Step::KiteDrill { max_range_m, .. } => Some(max_range_m.unwrap_or(crate::exec::combat::DRILL_MAX_RANGE_M)),
            _ => None,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Step::Travel { .. } => "travel",
            Step::Route { .. } => "route",
            Step::Shade { .. } => "shade",
            Step::Wait { .. } => "wait",
            Step::Use { .. } => "use",
            Step::Refuel { .. } => "refuel",
            Step::Dock { .. } => "dock",
            Step::Undock {} => "undock",
            Step::BoardShip { .. } => "board_ship",
            Step::SetAssemblyPower { .. } => "set_assembly_power",
            Step::SetAssemblyModuleOnline { .. } => "set_assembly_module_online",
            Step::Install { .. } => "install",
            Step::InstallExterior { .. } => "install_exterior",
            Step::Uninstall { .. } => "uninstall",
            Step::SetModuleOnline { .. } => "set_module_online",
            Step::RenameShip { .. } => "rename_ship",
            Step::Craft { .. } => "craft",
            Step::FinishOrders { .. } => "finish_orders",
            Step::Cast { .. } => "cast",
            Step::LaidCast { .. } => "laid_cast",
            Step::StaticCast { .. } => "static_cast",
            Step::Jump { .. } => "jump",
            Step::ScoutSystem { .. } => "scout_system",
            Step::Backtrack { .. } => "backtrack",
            Step::CrecheExit {} => "creche_exit",
            Step::Recharge { .. } => "recharge",
            Step::TakeNearby { .. } => "take_nearby",
            Step::LootNearby { .. } => "loot_nearby",
            Step::Harvest { .. } => "harvest",
            Step::Extract { .. } => "extract",
            Step::WreckRound { .. } => "wreck_round",
            Step::KiteDrill { .. } => "kite_drill",
            Step::Weave { .. } => "weave",
            Step::LeapBursts { .. } => "leap_bursts",
            Step::GoHome { .. } => "go_home",
            Step::Call { .. } => "call",
        }
    }
}

/// What a mission does beyond flying the ship within its system and working its modules. Whoever lets somebody else fly
/// the ship grants each of these by its name, or keeps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Right {
    LeaveSystem,
    /// To board another ship, and to switch its power or its modules.
    OtherShips,
    /// To throw goods out of the hold.
    Jettison,
    /// To fire at ships.
    Fire,
    /// To fire at one player's ship, or to let one fire at this ship, one slug at a time as the other side agrees.
    Spar,
}

impl Right {
    pub const ALL: [Self; 5] = [Self::LeaveSystem, Self::OtherShips, Self::Jettison, Self::Fire, Self::Spar];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LeaveSystem => "leave-system",
            Self::OtherShips => "other-ships",
            Self::Jettison => "jettison",
            Self::Fire => "fire",
            Self::Spar => "spar",
        }
    }

    /// All that a mission of these steps needs.
    pub fn needed_by(steps: &[MissionStep]) -> Vec<Self> {
        Self::ALL.into_iter().filter(|right| steps.iter().any(|step| step.step.rights().contains(right))).collect()
    }
}

impl fmt::Display for Right {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Right {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> Result<Self> {
        let right = Self::ALL.into_iter().find(|right| right.as_str() == name);
        right.with_context(|| format!("there is no \"{name}\", only {}", Self::ALL.map(Self::as_str).join(", ")))
    }
}

fn default_true() -> bool {
    true
}

fn default_empty_object() -> Value {
    Value::Object(Map::new())
}

/// One element of a mission JSON array: the typed `Step`, an optional human `note`, and optional
/// typed `RiskOverrides`.
#[derive(Debug, Clone, PartialEq)]
pub struct MissionStep {
    pub step: Step,
    pub note: Option<String>,
    pub risk: RiskOverrides,
}

impl MissionStep {
    pub fn new(step: Step) -> Self {
        Self {
            step,
            note: None,
            risk: RiskOverrides::default(),
        }
    }
}

const RISK_KEYS: &[&str] =
    &["parked_ok", "accept_risk", "expected_external_k", "star_distance_m", "star_distance_km"];

impl<'de> Deserialize<'de> for MissionStep {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct MissionStepVisitor;

        impl<'de> Visitor<'de> for MissionStepVisitor {
            type Value = MissionStep;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a mission step JSON object with a \"do\" field")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut step_map = Map::new();
                let mut risk_map = Map::new();
                let mut note: Option<String> = None;

                while let Some((key, value)) = map.next_entry::<String, Value>()? {
                    if key == "note" {
                        if note.is_some() {
                            return Err(de::Error::duplicate_field("note"));
                        }
                        let parsed: Option<String> =
                            serde_json::from_value(value).map_err(de::Error::custom)?;
                        note = parsed;
                    } else if RISK_KEYS.contains(&key.as_str()) {
                        if risk_map.contains_key(&key) {
                            return Err(de::Error::custom(format!("duplicate field `{key}`")));
                        }
                        risk_map.insert(key, value);
                    } else {
                        if step_map.contains_key(&key) {
                            return Err(de::Error::custom(format!("duplicate field `{key}`")));
                        }
                        step_map.insert(key, value);
                    }
                }

                let risk: RiskOverrides =
                    serde_json::from_value(Value::Object(risk_map)).map_err(de::Error::custom)?;
                let step: Step =
                    serde_json::from_value(Value::Object(step_map)).map_err(de::Error::custom)?;
                Ok(MissionStep { step, note, risk })
            }
        }

        deserializer.deserialize_map(MissionStepVisitor)
    }
}

impl Serialize for MissionStep {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut out = match serde_json::to_value(&self.step).map_err(serde::ser::Error::custom)? {
            Value::Object(map) => map,
            other => {
                return Err(serde::ser::Error::custom(format!(
                    "expected step object, got {other}"
                )));
            }
        };
        if let Some(note) = &self.note {
            out.insert("note".into(), Value::String(note.clone()));
        }
        if let Value::Object(risk_fields) =
            serde_json::to_value(&self.risk).map_err(serde::ser::Error::custom)?
        {
            for (k, v) in risk_fields {
                out.insert(k, v);
            }
        }
        Value::Object(out).serialize(serializer)
    }
}

/// Self-documenting summary for one mission step kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StepDoc {
    pub kind: &'static str,
    pub executable: bool,
    pub fields: &'static str,
    pub summary: &'static str,
}

/// Reference list of all typed mission step kinds accepted by `gmind-mission`.
pub const STEP_DOCS: &[StepDoc] = &[
    StepDoc {
        kind: "travel",
        executable: true,
        fields: "target ({type|category|ball_id}) OR point [x,y,z], gap?, shade?",
        summary: "Fly to a target object, anti-sun shade point behind it (shade: true), or coordinate",
    },
    StepDoc {
        kind: "route",
        executable: true,
        fields: "point [x,y,z], gap?",
        summary: "Fly to a coordinate near or inside a structure, by the way the detour hook plans through it",
    },
    StepDoc {
        kind: "shade",
        executable: true,
        fields: "radius?, clearance?",
        summary: "If sunlit, fly into the nearest shade within `radius` (2,000 km), `clearance` (60 m) behind a body or \
            where the atlas knows one, and on to the next when there is no way or no shade",
    },
    StepDoc {
        kind: "wait",
        executable: true,
        fields: "seconds",
        summary: "Wait for N seconds and look out for danger meanwhile",
    },
    StepDoc {
        kind: "recharge",
        executable: true,
        fields: "to",
        summary: "Wait until capacitor charge reaches `to` MJ while monitoring safety",
    },
    StepDoc {
        kind: "use",
        executable: true,
        fields: "type",
        summary: "Use a consumable item from cargo by type name",
    },
    StepDoc {
        kind: "refuel",
        executable: true,
        fields: "amount?, fuel_type?, floor_kg?, to_kg?",
        summary: "Load fuel from cargo into the ship's fuel bay",
    },
    StepDoc {
        kind: "take_nearby",
        executable: true,
        fields: "type, count?, radius?",
        summary: "Fly within reach of loose objects of `type` and pick them up whole",
    },
    StepDoc {
        kind: "loot_nearby",
        executable: true,
        fields: "type?, radius?, room?, keep?",
        summary: "Fly within reach of the containers and wrecks within `radius`, 30 km by default, and of what dead raiders left there, the nearest first, and loot them",
    },
    StepDoc {
        kind: "dock",
        executable: true,
        fields: "target, take?, stay?",
        summary: "Fly to a station or assembly and dock; take: true empties its hold into the cargo; undocks afterward unless stay: true",
    },
    StepDoc {
        kind: "undock",
        executable: true,
        fields: "(none)",
        summary: "Undock from the current station or assembly",
    },
    StepDoc {
        kind: "board_ship",
        executable: true,
        fields: "target ({assembly} | {ship_item_id} | {type})",
        summary: "Resolve an empty Assembly/ship by name or ship_item_id, approach within boarding range, and board it",
    },
    StepDoc {
        kind: "set_assembly_power",
        executable: true,
        fields: "target ({assembly} | {ship_item_id}), on?",
        summary: "Toggle an Assembly's main power switch via its remote Assembly Panel (build 3871971+)",
    },
    StepDoc {
        kind: "set_assembly_module_online",
        executable: true,
        fields: "target ({assembly} | {ship_item_id}), module, online?",
        summary: "Switch a module on an Assembly online or offline via get_assembly_panel (build 3871971+)",
    },
    StepDoc {
        kind: "install",
        executable: true,
        fields: "type",
        summary: "Fit an interior module from cargo by type name",
    },
    StepDoc {
        kind: "install_exterior",
        executable: true,
        fields: "type, facing?",
        summary: "Fit an exterior module from cargo by type name on an optional hull facing",
    },
    StepDoc {
        kind: "uninstall",
        executable: true,
        fields: "type",
        summary: "Uninstall a fitted module back to cargo by type name",
    },
    StepDoc {
        kind: "set_module_online",
        executable: true,
        fields: "module (type name or {type}), online?",
        summary: "Bring a fitted module online or offline by type name",
    },
    StepDoc {
        kind: "rename_ship",
        executable: true,
        fields: "name",
        summary: "Give the ship another name, of at most 20 characters, which others find in `list_ships`",
    },
    StepDoc {
        kind: "call",
        executable: true,
        fields: "command, arguments?, shield_drop_ok?",
        summary: "Run a raw catalog command (requires --allow-raw-call; rejected by lint --strict)",
    },
    StepDoc {
        kind: "craft",
        executable: true,
        fields: "module (type name or {type}) | module_id, recipe_id, runs?, keep?, fit?",
        summary: "Run an industry job on a module resolved by type, wait, collect output, and with fit put it into the ship. It takes nothing of the materials that keep names",
    },
    StepDoc {
        kind: "finish_orders",
        executable: true,
        fields: "among_players?",
        summary: "Wait for running industry jobs to finish and collect ready outputs",
    },
    StepDoc {
        kind: "cast",
        executable: true,
        fields: "gate_to | point | target_id, refuel?, along?",
        summary: "Quote, certify with ghost-world safety_filter, plot, commit, and land a cast",
    },
    StepDoc {
        kind: "laid_cast",
        executable: true,
        fields: "system | point, size_ls?, along?",
        summary: "Lay 3 Cast Torches from the hold round the ship and cast to another system or a point",
    },
    StepDoc {
        kind: "static_cast",
        executable: true,
        fields: "target",
        summary: "Verify Thermal Salves/shell, initiate static caster, center inside field, and commit",
    },
    StepDoc {
        kind: "jump",
        executable: true,
        fields: "gate_to | target",
        summary: "Jump through a stargate, after a cast to it when `gate_to` names one more than 500 km away",
    },
    StepDoc {
        kind: "scout_system",
        executable: true,
        fields: "expect_system?, refuel?",
        summary: "Survey system map, cast targets, sites, overview, and ships with optional refuel",
    },
    StepDoc {
        kind: "backtrack",
        executable: true,
        fields: "distance?, log_path?",
        summary: "Fly recorded track backwards until a cast direction quotes clear (> 0.95 arrival)",
    },
    StepDoc {
        kind: "creche_exit",
        executable: true,
        fields: "(none)",
        summary: "Merge with the Keeper's Assemblies for a Thruster, a Leap and boosters, fit them, refuel, and fly out of the creche",
    },
    StepDoc {
        kind: "harvest",
        executable: true,
        fields: "kind, stock, yields, target?, max_cuts?, cut_s?, max_rock_s?, search_range_m?, require_clear_exit?",
        summary: "Mine matching asteroids with lens + ghost-world beam-corridor checks until stock or cut limit",
    },
    StepDoc {
        kind: "extract",
        executable: true,
        fields: "want?, seconds?, return_to?, cast_to?, cast_target_id?, cast_away?",
        summary: "Extract Crude Matter from Fault/Rift retrying CannotActivate/TooHot, then cast away",
    },
    StepDoc {
        kind: "wreck_round",
        executable: true,
        fields: "lookouts?, return_to?, room?, keep?, standoff_m?, refuel?, fuel_floor_kg?, min_fd_per_min?, cast_over_m?, nearby_m?, scanner_id?, repeat?",
        summary: "Go through the lookouts, or without them to the known wreck fields with the most wrecks a minute, loot the wrecks there unless raiders could kill the ship, and return, once or for as long as the daemon has it on its stack",
    },
    StepDoc {
        kind: "kite_drill",
        executable: true,
        fields: "weapon?, types?, frail_only?, target_ball_id?, max_shots?, max_kills?, kills_wanted?, loot_kills?, room?, min_range_m?, max_range_m?, move_up_m?, hop_trigger_m?, watch_s?, leap_backoff?, slug_speed_mps?, abort_other_m?, break_on_lock?, follow_lead?, alternate_follow_lead?, launch_s?, alternate_launch_s?, unarmed?, max_ship_mps?, cross_mps?, moves?, offline_after?, spar?",
        summary: "ROE-gated NPC kiting drill with Leap pulses, a move up to a listed target out of reach, lead ballistics, and player-free line checks, or a spar against one player's ship, slug by slug as its pilot agrees over gmind comms",
    },
    StepDoc {
        kind: "weave",
        executable: true,
        fields: "spar, consent_s?, watch_s?, weave_deg?, slug_speed_mps?",
        summary: "The target's side of a spar: agree to one slug at a time from the ship of the pilot who asks over gmind comms, fly across their line of sight on legs that change sides by chance, and tell the hull and injuries after each slug",
    },
    StepDoc {
        kind: "leap_bursts",
        executable: true,
        fields: "bursts_s?, repeats?, throttles?, clear_m?",
        summary: "Short Leaps from rest at each throttle, the nose turning, with the times of the orders and the flight input read as often as the game allows, to measure how short a Leap can be",
    },
    StepDoc {
        kind: "go_home",
        executable: true,
        fields: "system_id? | system_name?, point?, refuel?, shade?",
        summary: "Cast and jump gate by gate to the home of the overlay's [fuel] table or the one named here, then come to rest in shade",
    },
];

/// Returns a JSON Schema (Draft 2020-12) of a mission in JSON, with which an editor can check and complete one. It comes
/// from the types that read the mission, so it has every kind of step and every field that they take.
pub fn mission_json_schema() -> Value {
    let mut schema = json!(schema_for!(Mission));
    schema["title"] = json!("gmind mission");
    schema["description"] = json!("Portable EVE Frontier Ghost Protocol mission");
    schema["properties"]["steps"]["minItems"] = json!(1);
    // `gmind lint` reads a mission that declares nothing, and says what is missing.
    schema["required"] = json!(["allow", "steps"]);
    // What a step of any kind can have besides its own fields.
    let mut common = json!(schema_for!(RiskOverrides))["properties"].take();
    common["note"] = json!({"type": ["string", "null"]});
    for kind in schema["$defs"]["Step"]["oneOf"].as_array_mut().into_iter().flatten() {
        if let Some(doc) = STEP_DOCS.iter().find(|doc| kind["properties"]["do"]["const"] == doc.kind) {
            kind["description"] = json!(doc.summary);
        }
        for (name, field) in common.as_object().into_iter().flatten() {
            kind["properties"][name] = field.clone();
        }
    }
    schema
}

/// Refuses a mission that never ends, where nothing would fly it more than once.
pub(crate) fn refuse_repeating(steps: &[MissionStep]) -> Result<()> {
    match steps.iter().position(|ms| ms.step.repeats()) {
        Some(idx) => bail!(
            "step {idx} ({}) repeats, which only the daemon does: add the mission to the stack that \
             `gmind daemon run --stack` watches",
            steps[idx].step.kind()
        ),
        None => Ok(()),
    }
}

/// Refuses what a step of the `kind` once took, and says what does its work now.
pub(crate) fn refuse_old_field(kind: &str, field: &str) -> Result<()> {
    let now = match (kind, field) {
        ("travel", "expect" | "fallback") => {
            "it looks for nothing on arrival, so name what should be there as its `target`, without which the step fails"
        }
        ("cast", "exit_candidates") => {
            "it goes to the one place that `gate_to`, `point` or `target_id` names, and to a `point` it finds a way round \
             a blocked line by itself"
        }
        (_, "hull_floor" | "max_shell" | "min_salves" | "strain_ok" | "evade_m") => {
            "no step ever went by it. The ship gets away from damage, heat, injuries and other players by itself, and your \
             own limits for all missions stand in `overlay.toml`"
        }
        (_, "no_craft") => {
            "the daemon works the printers beside every step, and pauses them by itself during a Leap and once something \
             has attacked the ship"
        }
        ("harvest", "room") => {
            "it ends by itself when no hold has room for another unit, and gives the reason as `hold_full`"
        }
        ("harvest", "only_wanted") => {
            "it takes aboard only what `yields` names, so list a by-product you want there, with worth 0 if it should \
             not count toward `stock`"
        }
        ("kite_drill", "scan_point" | "search_point" | "search_range_m" | "scan_angle_deg" | "rescan_before_shot") => {
            "it finds its targets among the ships that `list_ships` gives, and scans for none, so bring the ship near \
             them first"
        }
        ("kite_drill", "cruise_backoff") => {
            "it backs off from a close target only with a Leap, as `hop_trigger_m` or `min_range_m` asks, unless \
             `leap_backoff` is false"
        }
        ("wreck_round", "wreck_timeout_s" | "wreck_max_stall_legs" | "cast_check_s") => {
            "it gives up by itself on a wreck that no cast or flight reaches, and names it in `left_out`"
        }
        ("wreck_round", "scanner") => {
            "it scans with the ship's Directional Scanner, or with the module that `scanner_id` names"
        }
        _ => return Ok(()),
    };
    bail!("a {kind} step no longer takes `{field}`: {now}")
}

fn parse_step(item: &Value) -> Result<MissionStep> {
    if let Some(kind) = item["do"].as_str() {
        item.as_object().into_iter().flatten().try_for_each(|(field, _)| refuse_old_field(kind, field))?;
    }
    if let Some(id) = item["target"].as_str().filter(|id| id.parse::<u64>().is_err()) {
        let named = format!(r#"{{"type": {id:?}}} or {{"assembly": {id:?}}}"#);
        bail!("{id:?} is no ball id, which is a number: name the target as {named}");
    }
    Ok(serde_json::from_value(item.clone())?)
}

/// Parses a slice of already-decoded JSON step values, refusing unknown step kinds and unknown
/// fields.
pub fn parse_mission_values(items: &[Value]) -> Result<Vec<MissionStep>> {
    let mut steps = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let step = parse_step(item).with_context(|| format!("invalid mission step at index {idx}"))?;
        steps.push(step);
    }
    Ok(steps)
}

/// Reads the steps of a mission with the same checks as [`parse_mission_values`].
pub(crate) fn deserialize_steps<'de, D: serde::Deserializer<'de>>(source: D) -> Result<Vec<MissionStep>, D::Error> {
    let items = Vec::<Value>::deserialize(source)?;
    parse_mission_values(&items).map_err(|err| serde::de::Error::custom(format!("{err:#}")))
}

/// Parses a bare JSON array of mission steps, refusing unknown step kinds and unknown fields.
pub fn parse_mission_str(input: &str) -> Result<Vec<MissionStep>> {
    let raw: Value = serde_json::from_str(input).context("mission is not valid JSON")?;
    let Some(items) = raw.as_array() else {
        bail!("mission must be a JSON array of step objects");
    };
    parse_mission_values(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_way_home_from_a_round_loots_nothing() {
        let round = |more: &str| {
            let raw = format!(r#"[{{"do": "wreck_round", "refuel": false, "repeat": true, {more}}}]"#);
            parse_mission_str(&raw).unwrap().remove(0).step
        };
        let lookouts = r#""lookouts": [{"point": [4, 5, 6], "beacons": [[7, 8, 9]]}]"#;
        let whole = round(&format!(r#""return_to": [1, 2, 3], {lookouts}"#));
        assert_eq!(whole.way_home(), Some(round(r#""return_to": [1, 2, 3], "nearby_m": 0, "lookouts": []"#)));
        assert_eq!(round(lookouts).way_home(), None);
    }

    #[test]
    fn parses_portable_asteroid_shade_mission() {
        let raw = r#"[
            {"do": "travel", "target": {"category": "Asteroid"}, "shade": true, "note": "Fly to shade behind nearest asteroid"},
            {"do": "wait", "seconds": 30}
        ]"#;
        let steps = parse_mission_str(raw).unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].step.kind(), "travel");
        assert_eq!(
            steps[0].note.as_deref(),
            Some("Fly to shade behind nearest asteroid")
        );
        match &steps[0].step {
            Step::Travel { target, shade, .. } => {
                assert_eq!(*shade, Some(true));
                assert!(matches!(target, Some(Target::ByCategory(c)) if c.category == "Asteroid"));
            }
            other => panic!("expected travel, got {other:?}"),
        }

        // Round-trip serialization stays a bare JSON array of flat objects.
        let encoded = serde_json::to_string(&steps).unwrap();
        let reparsed = parse_mission_str(&encoded).unwrap();
        assert_eq!(reparsed, steps);
    }

    #[test]
    fn a_target_without_a_form_is_the_number_of_a_ball() {
        let read = |target| parse_mission_str(&format!(r#"[{{"do": "travel", "target": {target}}}]"#));
        for target in [r#""9000000000000000001""#, r#"{"type": "Frail Mycena"}"#] {
            read(target).unwrap();
        }
        for target in [r#""Frail Mycena""#, r#""""#, r#""12 13""#, r#""-1""#] {
            let err = format!("{:#}", read(target).unwrap_err());
            assert!(err.contains(&format!(r#"{{"type": {target}}}"#)) && err.contains("at index 0"), "{err}");
        }
    }

    #[test]
    fn a_step_says_what_does_the_work_of_a_field_it_no_longer_takes() {
        let read = |mission: &str| crate::mission::parse_mission_doc_str(mission);
        for (field, value, now) in [("room", "40", "`hold_full`"), ("only_wanted", "false", "`yields`")] {
            let harvest = r#"{"do": "harvest", "kind": "Grist", "stock": 9, "yields": {"Floe": 1}"#;
            let steps = format!(r#"[{{"do": "undock"}}, {harvest}, "{field}": {value}}}]"#);
            let text = format!("harvest Grist stock=9 yields=\"Floe:1\" {field}");
            for mission in [steps.clone(), format!(r#"{{"format": 1, "steps": {steps}}}"#), text] {
                let err = format!("{:#}", read(&mission).unwrap_err());
                let is_told = err.contains(&format!("no longer takes `{field}`")) && err.contains(now);
                assert!(is_told, "{mission}: {err}");
                assert_eq!(err.contains("at index 1"), !mission.starts_with("harvest"), "{err}");
            }
            read(&steps.replace(&format!(r#", "{field}": {value}"#), "")).unwrap();
        }
        read(r#"[{"do": "loot_nearby", "room": 40}]"#).unwrap();
        for (step, field, value, now) in [
            (r#""travel", "point": [1, 2, 3]"#, "expect", r#""Grist""#, "`target`"),
            (r#""travel", "point": [1, 2, 3]"#, "fallback", "[3, 2, 1]", "`target`"),
            (r#""cast", "gate_to": "SYS-B""#, "exit_candidates", "[]", "`gate_to`"),
            (r#""cast", "gate_to": "SYS-B""#, "no_craft", "true", "printers"),
            (r#""undock""#, "hull_floor", "1500", "`overlay.toml`"),
            (r#""undock""#, "max_shell", "20", "`overlay.toml`"),
            (r#""undock""#, "min_salves", "2", "`overlay.toml`"),
            (r#""undock""#, "strain_ok", "10", "`overlay.toml`"),
            (r#""undock""#, "evade_m", "50000", "`overlay.toml`"),
        ] {
            let err = format!("{:#}", read(&format!(r#"[{{"do": {step}, "{field}": {value}}}]"#)).unwrap_err());
            assert!(err.contains(&format!("no longer takes `{field}`")) && err.contains(now), "{err}");
            read(&format!(r#"[{{"do": {step}}}]"#)).unwrap();
        }
    }

    #[test]
    fn a_drill_or_wreck_round_says_what_does_the_work_of_a_field_it_no_longer_takes() {
        let read = |mission: &str| crate::mission::parse_mission_doc_str(mission);
        let drill = r#"{"do": "kite_drill", "types": ["Frail Mycena"], "max_range_m": 35000"#;
        let of_drill = [
            ("scan_point", "[1, 2, 3]", "`list_ships`"),
            ("search_point", "[1, 2, 3]", "`list_ships`"),
            ("search_range_m", "64000", "`list_ships`"),
            ("scan_angle_deg", "15", "`list_ships`"),
            ("rescan_before_shot", "true", "`list_ships`"),
            ("cruise_backoff", "false", "Leap"),
        ];
        let round = r#"{"do": "wreck_round", "lookouts": [{"point": [1, 2, 3]}], "room": 40"#;
        let of_round = [
            ("wreck_timeout_s", "240", "`left_out`"),
            ("wreck_max_stall_legs", "3", "`left_out`"),
            ("cast_check_s", "2", "`left_out`"),
            ("scanner", r#"{"type": "Directional Scanner"}"#, "`scanner_id`"),
        ];
        let steps = [
            (drill, r#"kite_drill types="Frail Mycena""#, &of_drill[..]),
            (round, "wreck_round room=40", &of_round[..]),
        ];
        for (step, text, old) in steps {
            for (field, value, now) in old {
                for mission in [format!(r#"[{step}, "{field}": {value}}}]"#), format!("{text} {field}=1")] {
                    let err = format!("{:#}", read(&mission).unwrap_err());
                    let is_told = err.contains(&format!("no longer takes `{field}`")) && err.contains(now);
                    assert!(is_told, "{mission}: {err}");
                }
            }
            read(&format!("[{step}}}]")).unwrap();
        }
    }

    #[test]
    fn a_step_needs_the_rights_to_what_it_does_beyond_flying() {
        let hull = json!({"assembly": "Barge"});
        let spar = json!({"with": "mate", "pilot": "Mate", "min_hull": 1_000, "max_slug_damage": 600});
        let mut listed = Vec::new();
        for (needed, steps) in [
            (&[][..], json!([
                {"do": "travel", "point": [1, 2, 3]}, {"do": "route", "point": [1, 2, 3]}, {"do": "shade"},
                {"do": "wait", "seconds": 5}, {"do": "recharge", "to": 0.9}, {"do": "use", "type": "Salve"},
                {"do": "refuel"}, {"do": "take_nearby", "type": "Can"}, {"do": "dock", "target": hull}, {"do": "undock"},
                {"do": "install", "type": "Thruster"}, {"do": "install_exterior", "type": "Shell"},
                {"do": "uninstall", "type": "Thruster"}, {"do": "set_module_online", "module": "Thruster"},
                {"do": "rename_ship", "name": "Wren"}, {"do": "craft", "module": "Printer", "recipe_id": 1},
                {"do": "finish_orders"}, {"do": "cast", "point": [1, 2, 3], "along": ["Barge"]}, {"do": "scout_system"},
                {"do": "backtrack"}, {"do": "creche_exit"}, {"do": "extract"}, {"do": "call", "command": "stop"},
                {"do": "harvest", "kind": "Grist", "stock": 1, "yields": {"Floe": 1}}, {"do": "leap_bursts"},
            ])),
            (&[Right::LeaveSystem], json!([
                {"do": "laid_cast", "system": "SYS-B"}, {"do": "static_cast", "target": {"type": "Torch"}},
                {"do": "jump", "gate_to": "SYS-B"}, {"do": "go_home"},
            ])),
            (&[Right::OtherShips], json!([
                {"do": "board_ship", "target": hull}, {"do": "set_assembly_power", "target": hull},
                {"do": "set_assembly_module_online", "target": hull, "module": "Thruster"},
            ])),
            (&[Right::Jettison], json!([{"do": "loot_nearby"}, {"do": "wreck_round"}])),
            (&[Right::Fire], json!([{"do": "kite_drill"}])),
            (&[Right::Jettison, Right::Fire], json!([{"do": "kite_drill", "loot_kills": true}])),
            (&[Right::Fire, Right::Spar], json!([{"do": "kite_drill", "spar": spar}])),
            (&[Right::Jettison, Right::Fire, Right::Spar], json!([{"do": "kite_drill", "spar": spar, "loot_kills": true}])),
            (&[Right::Spar], json!([{"do": "weave", "spar": spar}])),
        ] {
            for step in parse_mission_values(steps.as_array().unwrap()).unwrap() {
                assert_eq!(Right::needed_by(std::slice::from_ref(&step)), needed, "{}", step.step.kind());
                listed.push(step.step.kind());
            }
        }
        assert!(STEP_DOCS.iter().all(|doc| listed.contains(&doc.kind)), "{listed:?}");
        for right in Right::ALL {
            assert_eq!(right.to_string().parse::<Right>().unwrap(), right);
            assert_eq!(serde_json::to_value(right).unwrap(), right.as_str());
        }
        let unknown = "trade".parse::<Right>().unwrap_err().to_string();
        assert!(unknown.contains("only leave-system, other-ships, jettison, fire"), "{unknown}");
    }

    #[test]
    fn the_schema_and_the_list_of_steps_have_every_kind_and_field_that_a_mission_can_have() {
        let schema = mission_json_schema();
        let kinds = schema["$defs"]["Step"]["oneOf"].as_array().unwrap();
        assert_eq!(kinds.len(), STEP_DOCS.len());
        for kind in kinds {
            let name = kind["properties"]["do"]["const"].as_str().unwrap();
            let doc = STEP_DOCS.iter().find(|doc| doc.kind == name).unwrap_or_else(|| panic!("{name} is not listed"));
            assert_eq!(kind["description"], doc.summary);
            let words: Vec<&str> = doc.fields.split(|c: char| !(c.is_alphanumeric() || c == '_')).collect();
            // The reader names every field of a kind when it meets one that it does not know.
            let refusal = serde_json::from_value::<Step>(json!({"do": name, "?": 0})).unwrap_err().to_string();
            let (_, fields) = refusal.split_once("expected").unwrap_or_default();
            let fields: Vec<&str> = fields.split('`').skip(1).step_by(2).collect();
            for field in &fields {
                assert!(words.contains(field), "{name}: the list leaves out {field}");
            }
            let common = RISK_KEYS.iter().chain(&["note", "do"]);
            let mut expected: Vec<&str> = fields.into_iter().chain(common.copied()).collect();
            expected.sort_unstable();
            let in_schema: Vec<&String> = kind["properties"].as_object().unwrap().keys().collect();
            assert_eq!(in_schema, expected, "{name}");
        }
    }

    #[test]
    fn refuses_unknown_fields_and_unknown_steps() {
        let typo_field = r#"[{"do": "wait", "secnds": 10}]"#;
        let err = parse_mission_str(typo_field).unwrap_err();
        assert!(format!("{err:#}").contains("unknown field"));

        let unknown_step = r#"[{"do": "teleport_home"}]"#;
        let err = parse_mission_str(unknown_step).unwrap_err();
        assert!(format!("{err:#}").contains("unknown variant"));

        let typo_target = r#"[{"do": "travel", "target": {"tyep": "Pitch"}}]"#;
        assert!(parse_mission_str(typo_target).is_err());
    }

    #[test]
    fn parses_module_targets_by_type_name() {
        let raw = r#"[
            {"do": "set_module_online", "module": "Emergency Printer", "online": true},
            {"do": "craft", "module": {"type": "Emergency Printer"}, "recipe_id": 68, "runs": 2}
        ]"#;
        let steps = parse_mission_str(raw).unwrap();
        assert_eq!(steps.len(), 2);
        match &steps[0].step {
            Step::SetModuleOnline { module, online } => {
                assert_eq!(*module, ModuleTarget::ByName("Emergency Printer".into()));
                assert!(*online);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}
