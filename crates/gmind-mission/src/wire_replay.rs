//! Offline raw `watch.ndjson` wire-decoder, catalog-schema, and arbiter safety-replay auditor.
//!
//! Streams one or more recorded `watch.ndjson` files line-by-line (O(1) memory) and feeds every
//! real recorded Ghost Protocol poll reply and event into `gmind`'s live decoders
//! (`ghost_world::wire`, `ghost_world::cast`, `snapshot_from_values`, `ContactTracker`,
//! `ghost_world::safety_filter::chain`, and `EscapeMode::tick`) to detect schema mismatches,
//! silent `None` fallbacks, recorded RPC failures, and P0 safety behavioral regressions offline.

use crate::arbiter::{ArbiterWorld, EscapeMode, EscapeTick, ShipCommand, assess_live_duel};
use crate::daemon::{ContactTracker, cast_got_away, is_incoming_combat_hit};
use crate::duel::{
    DuelPolicy, InFightLensTracker, LensModelConfig, WhenAttacked, evaluate_duel_gate, update_lens_from_hits,
};
use crate::exec::harvest::CUT_REACH_M;
use crate::exec::leap::LEAPING_MPS;
use crate::group_fire::{Company, Exposure, leap_out_mps};
use crate::guard::{close_armed_attacker_needs_leap_first, open_range_escape_point, place_aside};
use crate::overlay::LocalOverlay;
use crate::resolve::{parse_vec3, place_told};
use crate::runner::{POINT_GAP_M, RunOptions};
use crate::safety::{
    Fight, SafetyLimits, SafetySnapshot, count_with, hull_base, is_told, judge_company, recall_ships,
    snapshot_from_values,
};
use anyhow::{Context, Result};
use ghost_world::safety_filter::{
    LiveOccluder, RiskEnvelope, SafetyCalibration, WorldState, chain,
};
use ghost_world::shapes::{Sphere, Vec3, add, dot, norm, normalize, scale, sub};
use ghost_world::wire::parse_fitted_modules;
use gmind_client::{CatalogSchema, GhostClient, validate_command_arguments};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

const MAX_SAMPLES_PER_BUCKET: usize = 10;

/// Options controlling an offline wire-replay audit.
#[derive(Debug, Clone, Default)]
pub struct WireReplayConfig {
    /// Optional authoritative `gmind catalog --json` schema to validate recorded and emitted RPCs.
    pub catalog: Option<CatalogSchema>,
    /// Local private pilot overlay used when evaluating `ContactTracker` and `SafetyLimits`.
    pub overlay: LocalOverlay,
    /// Optional self character ID override (auto-populated from `meta/start` or `get_character_sheet`
    /// when omitted).
    pub self_character_id: Option<u64>,
    /// Optional filter on the `src` field (for example `"gmind-daemon"` or `"ghostd"`).
    pub src_filter: Option<String>,
    /// Optional maximum number of non-empty lines to read across all input files.
    pub max_records: Option<usize>,
    /// Optional local `ghost.duel_policy.v1` uncertainty-band duel policy to evaluate during replay.
    pub duel_policy: Option<Arc<DuelPolicy>>,
    /// What the ship does when a player attacks it, as `when_attacked` in the overlay says (default: it leaves).
    pub when_attacked: WhenAttacked,
}

/// One checkpoint along the attacker's Bayesian Cutting Laser lens posterior progression during a fight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LensProgressionPoint {
    pub hit_index: u64,
    pub ts_ms: Option<u64>,
    pub attacker: String,
    pub damage: f64,
    pub mode: String,
    pub fitted_base_hit: Option<f64>,
    pub best_lens: String,
    pub best_prob: f64,
    pub p_upgraded: f64,
    pub posterior_win_p10: Option<f64>,
    pub posterior_lose_p90: Option<f64>,
    pub gate_pass: Option<bool>,
    pub verdict: Option<String>,
}

/// Structured fight-replay validation metrics emitted by `replay_wire_logs` whenever combat hits,
/// `hull_low` events, or a `duel_policy` evaluation occur in the replayed logs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FightReplayValidation {
    pub first_combat_hit_ts_ms: Option<u64>,
    pub first_combat_hit_seq: Option<u64>,
    pub first_response_ts_ms: Option<u64>,
    pub first_response_latency_ms: Option<u64>,
    pub first_response_action: Option<String>,
    pub combat_hits_taken: u64,
    pub cutting_laser_hits_taken: u64,
    pub attackers_seen: Vec<String>,
    pub lens_posterior_progression: Vec<LensProgressionPoint>,
    pub final_gate_verdict: Option<String>,
    pub final_duel_action: Option<String>,
    pub actions_proposed: BTreeMap<String, u64>,
    pub synthetic_vitals_used: bool,
    pub synthetic_fit_from_policy: bool,
}

/// One concise finding sample referencing a specific log line and sequence number.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireSample {
    pub file: String,
    pub line: usize,
    pub seq: Option<u64>,
    pub ts_ms: Option<u64>,
    pub detail: String,
}

/// Aggregated error or violation bucket.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireBucket {
    pub count: u64,
    pub first_seq: Option<u64>,
    pub last_seq: Option<u64>,
    pub samples: Vec<WireSample>,
}

impl WireBucket {
    fn record(&mut self, sample: WireSample) {
        self.count += 1;
        if self.first_seq.is_none() {
            self.first_seq = sample.seq;
        }
        if sample.seq.is_some() {
            self.last_seq = sample.seq;
        }
        if self.samples.len() < MAX_SAMPLES_PER_BUCKET {
            self.samples.push(sample);
        }
    }
}

/// Readings further apart than this belong to separate [`PlayerVisit`]s.
const VISIT_GAP_MS: u64 = 120_000;
/// Leap speed of our ship where the log does not tell its boosters: with two plain ones.
const PLAIN_LEAP_MPS: f64 = 2_000.0;

/// A time during which other players could have hit the ship before it got away, or did attack it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerVisit {
    /// The log it begins in.
    pub file: String,
    pub start_ts_ms: u64,
    pub end_ts_ms: u64,
    /// Whether the ship leaves because of them.
    pub leaves: bool,
    /// The moment with the highest chance of dying.
    pub worst: Exposure,
    /// Whether the log shows no Leap ready to start at that moment. Then a daemon goes by the distance of
    /// the players, and the numbers and the verdict here are for a ship whose Leap is ready.
    pub leap_assumed: bool,
    /// Whether nothing fitted could get the ship away from them at that moment, so that it stays.
    #[serde(default)]
    pub stranded: bool,
    /// The highest chance of losing the ship in a whole fight against one of them, where that alone is a reason to leave.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    /// The first player seen attacking the ship.
    pub attacked_by: Option<String>,
    /// How far a ship that has to leave goes by Leap to be out of everyone's reach. `None` when it leaves the
    /// area instead: someone attacks it, or its charge is too low to get out of their reach. Also when the
    /// log does not tell where they are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aside_m: Option<f64>,
    /// The danger at the safest place from which it could go on cutting the rock it was sent to, or on the way
    /// there. It leaves the rock out when that is too much as well.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beside_rock: Option<Exposure>,
}

/// Full structured report returned by `replay_wire_logs`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireReplayReport {
    pub files_scanned: usize,
    pub lines_read: u64,
    pub records_matched: u64,
    pub invalid_json_lines: u64,
    pub envelope_issues: u64,
    pub seq_regressions: u64,
    pub ticks_evaluated: u64,
    pub catalog_commands_loaded: usize,
    pub detected_self_character_id: Option<u64>,
    pub poll_counts: BTreeMap<String, u64>,
    pub event_counts: BTreeMap<String, u64>,
    pub rpc_errors: BTreeMap<String, WireBucket>,
    pub recorded_catalog_violations: BTreeMap<String, WireBucket>,
    pub emitted_catalog_violations: BTreeMap<String, WireBucket>,
    pub decoder_anomalies: BTreeMap<String, WireBucket>,
    pub escape_ticks_by_contact: BTreeMap<String, u64>,
    pub player_visits: Vec<PlayerVisit>,
    pub escape_commands_proposed: BTreeMap<String, u64>,
    pub behavioral_findings: BTreeMap<String, WireBucket>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fight_validation: Option<FightReplayValidation>,
}

impl WireReplayReport {
    /// Returns true if any catalog violation, decoder anomaly, or behavioral bug was observed.
    pub fn has_findings(&self) -> bool {
        !self.emitted_catalog_violations.is_empty()
            || !self.decoder_anomalies.is_empty()
            || !self.behavioral_findings.is_empty()
    }

    /// Adds what the players around the ship could do to it at `ts_ms` to the visits.
    fn note_players(
        &mut self,
        file: &str,
        ts_ms: u64,
        snap: &SafetySnapshot,
        limits: &SafetyLimits,
        state: &RollingWireState,
        ws: &WorldState,
    ) {
        let leap_assumed = snap.danger.is_none();
        let danger = snap.danger.clone().unwrap_or_else(|| {
            let abilities = state.abilities.as_ref();
            let fitted = abilities.map(|a| parse_fitted_modules(a).estimated_leap_speed_mps);
            let top_mps = fitted.filter(|mps| *mps > 0.0).unwrap_or(PLAIN_LEAP_MPS);
            let hull_left = snap.hull_hp - snap.hull_damage;
            Exposure::new(&snap.all_players, &limits.arms, hull_left, leap_out_mps(top_mps))
        });
        let attacker = snap.aggressors.iter().find(|ship| ship.attacking_me && !ship.npc);
        let loss = snap.stronger.iter().map(|ship| ship.loss).reduce(f64::max);
        if danger.attackers.is_empty() && attacker.is_none() && loss.is_none() {
            return;
        }
        if self.player_visits.last().is_none_or(|v| ts_ms.abs_diff(v.end_ts_ms) > VISIT_GAP_MS) {
            self.player_visits.push(PlayerVisit {
                file: file.to_owned(),
                start_ts_ms: ts_ms,
                end_ts_ms: ts_ms,
                leaves: false,
                worst: danger.clone(),
                leap_assumed,
                stranded: snap.stranded,
                loss,
                attacked_by: None,
                aside_m: None,
                beside_rock: None,
            });
        }
        let visit = self.player_visits.last_mut().expect("one was just added if there was none");
        visit.end_ts_ms = ts_ms;
        let weight = |e: &Exposure| (e.death_chance, e.attackers.len());
        let is_worse = weight(&danger) > weight(&visit.worst);
        if is_worse {
            (visit.worst, visit.leap_assumed) = (danger.clone(), leap_assumed);
            visit.stranded = snap.stranded;
        }
        visit.loss = visit.loss.into_iter().chain(loss).reduce(f64::max);
        visit.leaves = !visit.stranded && visit.worst.must_leave() || visit.loss.is_some();
        if visit.attacked_by.is_none() {
            visit.attacked_by = attacker.map(|ship| ship.label().to_owned());
        }
        let goes_aside = danger.must_leave() && !snap.stranded && attacker.is_none() && loss.is_none();
        if let Some(here) = snap.position.filter(|_| goes_aside && (is_worse || visit.aside_m.is_none())) {
            let mut players = snap.all_players.clone();
            for player in &mut players {
                player.position = state.places.get(&player.ball_id).map(|body| body.center);
            }
            let company = Company::new(here, players.clone(), limits.arms.clone(), &danger);
            let Some(aside) = place_aside(&company, ws, here, open_range_escape_point(ws, here)) else {
                return;
            };
            visit.aside_m = Some(norm(sub(aside, here)));
            // From there it goes on with the rock.
            let company = Company::new(aside, players, limits.arms.clone(), &danger);
            if let Some(rock) = state.rock.as_ref().and_then(|id| state.places.get(id)) {
                let gap_m = CUT_REACH_M - 2.0 * POINT_GAP_M;
                let line = normalize(sub(aside, rock.center)).unwrap_or([0.0, 1.0, 0.0]);
                let near_side = add(rock.center, scale(line, rock.radius + gap_m));
                let place = company.place_beside(rock, near_side, gap_m);
                visit.beside_rock = Some(place.map_or_else(|danger| danger, |at| company.danger_at(at)));
            }
        }
    }
}

#[derive(Default)]
struct RollingWireState {
    ship: Option<Value>,
    temp: Option<Value>,
    shell: Option<Value>,
    vitals: Option<Value>,
    ships: Option<Value>,
    /// The last entry that told what a ship is, by ball id.
    ships_known: HashMap<String, Value>,
    cast_status: Option<Value>,
    dock_status: Option<Value>,
    abilities: Option<Value>,
    modules: Option<Value>,
    stats: Option<Value>,
    turn_radius_m: Option<f64>,
    leap_mps: Option<f64>,
    cargo: Option<Value>,
    landmarks: Option<Value>,
    nearby: Option<Value>,
    /// Where objects and ships were when the game last told the way to them.
    places: HashMap<String, Sphere>,
    /// The rock that a harvest was sent to and is not done with.
    rock: Option<String>,
    solar_system_id: u64,
    ship_item_id: Option<u64>,
    /// Whether the vitals of the ship just boarded are still to come.
    vitals_due: bool,
    self_character_id: Option<u64>,
    baseline_hull: Option<(f64, f64)>,
    fight: Fight,
    got_away: bool,
    /// Attacks and locks of which the game has told: whether it was more than a lock, by whom and when.
    attacks: Vec<(bool, Value, u64)>,
    /// When the game last listed the ships.
    listed_ms: u64,
    pending_under_fire: bool,
    pending_locked: bool,
    under_fire_until_ms: u64,
    cast_cooldown_until_ms: u64,
    hull_max_hp: f64,
    synthetic_fuel_kg: f64,
    synthetic_hull_damage: Option<f64>,
    cumulative_combat_damage: f64,
}

impl RollingWireState {
    /// Takes up the attacks of which the game has told, but for those by ships too far away to do this one any harm. The
    /// next list tells how far away a ship is, so until then an attack waits. Returns whether any was more than a lock.
    fn weigh_attacks(&mut self, snap: &SafetySnapshot, limits: &SafetyLimits) -> bool {
        let harmless = snap.harmless(limits);
        let listed_ms = self.listed_ms;
        let mut is_shot_at = false;
        for (is_shot, by, at_ms) in self.attacks.extract_if(.., |(.., at_ms)| *at_ms <= listed_ms) {
            if by.as_str().is_some_and(|by| harmless.contains(by)) {
                continue;
            }
            if is_shot {
                (is_shot_at, self.pending_under_fire) = (true, true);
                self.under_fire_until_ms = self.under_fire_until_ms.max(at_ms.saturating_add(15_000));
            } else {
                self.pending_locked = true;
            }
        }
        is_shot_at
    }

    fn reset_session(&mut self, override_char: Option<u64>) {
        (self.baseline_hull, self.fight) = (None, Fight::default());
        self.attacks.clear();
        self.pending_under_fire = false;
        self.pending_locked = false;
        self.under_fire_until_ms = 0;
        self.synthetic_hull_damage = None;
        self.cumulative_combat_damage = 0.0;
        if override_char.is_some() {
            self.self_character_id = override_char;
        }
    }

    fn set_system(&mut self, sys: u64) {
        if sys != 0 && self.solar_system_id != sys {
            self.solar_system_id = sys;
            self.landmarks = None;
            self.nearby = None;
            self.places.clear();
        }
    }

    /// Forgets what was read from the ship when the pilot sits in another one.
    fn set_ship(&mut self, ship: &Value) {
        let Some(id) = ship["ship_item_id"].as_u64() else {
            return;
        };
        if self.ship_item_id.replace(id).is_some_and(|last| last != id) {
            (self.baseline_hull, self.fight) = (None, Fight::default());
            (self.dock_status, self.abilities) = (None, None);
            (self.modules, self.cargo) = (None, None);
            (self.stats, self.turn_radius_m, self.leap_mps) = (None, None, None);
            self.vitals_due = self.vitals.take().is_some();
        }
    }
}

fn push_bucket(
    map: &mut BTreeMap<String, WireBucket>,
    key: impl Into<String>,
    file: &str,
    line: usize,
    seq: Option<u64>,
    ts_ms: Option<u64>,
    detail: impl Into<String>,
) {
    map.entry(key.into()).or_default().record(WireSample {
        file: file.to_owned(),
        line,
        seq,
        ts_ms,
        detail: detail.into(),
    });
}

fn validate_rpc_call(
    catalog: Option<&CatalogSchema>,
    command: &str,
    args: &Value,
) -> std::result::Result<(), String> {
    if let Some(cat) = catalog {
        cat.validate_call(command, args)?;
    }
    validate_command_arguments(command, args).map_err(|e| e.to_string())
}

fn ship_command_to_wire_calls(
    cmd: &ShipCommand,
    fitted_leap_id: Option<&Value>,
) -> Vec<(&'static str, Value)> {
    match cmd {
        ShipCommand::Stop => vec![("stop", json!({}))],
        ShipCommand::SetShipPower { powered } => {
            vec![("set_ship_power", json!({"on": *powered}))]
        }
        ShipCommand::SwitchGun { module_ids, online } => {
            module_ids.iter().map(|id| ("set_module_online", json!({"module_id": id, "online": online}))).collect()
        }
        ShipCommand::CastAbort => vec![("cast_abort", json!({}))],
        ShipCommand::CancelDocking => vec![("cancel_docking", json!({}))],
        ShipCommand::UseConsumable { .. } => vec![("use_item", json!({"item_id": 1}))],
        ShipCommand::FlyToPoint {
            point,
            distance,
            go_around,
            activate_leap,
            into_shade: _,
        } => {
            let mut out = vec![(
                "fly_to",
                json!({
                    "ball_id": 0,
                    "x": point[0],
                    "y": point[1],
                    "z": point[2],
                    "distance": distance,
                    "go_around": go_around,
                }),
            )];
            if *activate_leap
                && let Some(mid) = fitted_leap_id
            {
                out.push(("activate_module", json!({"module_id": mid})));
            }
            out
        }
        ShipCommand::DeactivateLeap => fitted_leap_id
            .map(|mid| vec![("deactivate_module", json!({"module_id": mid}))])
            .unwrap_or_default(),
        ShipCommand::EscapeCast => vec![(
            "cast_plot",
            json!({
                "target_id": 0,
                "x": 0.0,
                "y": 0.0,
                "z": 100_000.0,
                "distance": 200_000_000_000.0,
            }),
        )],
        ShipCommand::StartCraft {
            recipe_id, runs, ..
        } => vec![(
            "start_job",
            json!({"module_id": 1, "recipe_id": recipe_id, "runs": runs}),
        )],
        ShipCommand::CollectCraft { .. } => vec![("collect_output", json!({"module_id": 1}))],
        ShipCommand::StopMining => vec![("stop_mining", json!({"module_id": 1}))],
        ShipCommand::RepairHull => {
            ["activate_module", "deactivate_module"].map(|order| (order, json!({"module_id": 1}))).to_vec()
        }
        ShipCommand::StopRepair { module_id } => vec![("deactivate_module", json!({"module_id": module_id}))],
        ShipCommand::EngageTarget {
            target_ball_id,
            weapon_module_id,
        } => vec![
            ("lock_target", json!({"ball_id": target_ball_id})),
            ("select_target", json!({"ball_id": target_ball_id})),
            ("activate_module", json!({"module_id": weapon_module_id})),
        ],
        ShipCommand::ExecuteStep { .. } => Vec::new(),
    }
}

fn command_label(cmd: &ShipCommand) -> &'static str {
    match cmd {
        ShipCommand::Stop => "Stop",
        ShipCommand::SetShipPower { .. } => "SetShipPower",
        ShipCommand::SwitchGun { .. } => "SwitchGun",
        ShipCommand::CastAbort => "CastAbort",
        ShipCommand::CancelDocking => "CancelDocking",
        ShipCommand::UseConsumable { .. } => "UseConsumable",
        ShipCommand::FlyToPoint {
            activate_leap: true,
            ..
        } => "FlyToPoint(leap)",
        ShipCommand::FlyToPoint {
            activate_leap: false,
            ..
        } => "FlyToPoint(sublight)",
        ShipCommand::DeactivateLeap => "DeactivateLeap",
        ShipCommand::EscapeCast => "EscapeCast",
        ShipCommand::StartCraft { .. } => "StartCraft",
        ShipCommand::CollectCraft { .. } => "CollectCraft",
        ShipCommand::StopMining => "StopMining",
        ShipCommand::RepairHull => "RepairHull",
        ShipCommand::StopRepair { .. } => "StopRepair",
        ShipCommand::EngageTarget { .. } => "EngageTarget",
        ShipCommand::ExecuteStep { .. } => "ExecuteStep",
    }
}

fn audit_decoder_reply(
    name: &str,
    result: &Value,
    file: &str,
    line: usize,
    seq: Option<u64>,
    ts_ms: Option<u64>,
    report: &mut WireReplayReport,
) {
    match name {
        "list_modules" => {
            let parsed = ghost_world::wire::parse_fitted_modules(result);
            let raw_mods = result["modules"].as_array();
            if raw_mods.is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_modules_missing_modules_array",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
                );
                return;
            }
            let arr = raw_mods.unwrap();
            let raw_has_online_leap = arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .or_else(|| m["name"].as_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("Leap"))
                    && m["online"].as_bool().unwrap_or(true)
            });
            if raw_has_online_leap && parsed.leap_module_id.is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_modules_leap_not_extracted",
                    file,
                    line,
                    seq,
                    ts_ms,
                    "raw list_modules contained an online Leap module but parse_fitted_modules returned None",
                );
            }
            let raw_has_cast = arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("torchlighter"))
            }) && arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("cast torch"))
            });
            let raw_cast_online = arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("torchlighter"))
                    && m["online"].as_bool().unwrap_or(false)
            }) && arr.iter().any(|m| {
                m["type_name"]
                    .as_str()
                    .is_some_and(|n| n.to_ascii_lowercase().contains("cast torch"))
                    && m["online"].as_bool().unwrap_or(false)
            });
            if raw_has_cast && raw_cast_online && !parsed.has_casting_gear {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_modules_cast_gear_not_detected",
                    file,
                    line,
                    seq,
                    ts_ms,
                    "online Torchlighter + Cast Torch present but has_casting_gear=false",
                );
            }
        }
        "list_abilities" => {
            let parsed = ghost_world::wire::parse_abilities(result);
            if result.get("modules").is_none() && result.get("abilities").is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_abilities_missing_modules_and_abilities",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
                );
            }
            if parsed.ship_powered.is_none() && result.get("ship_powered").is_some() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "list_abilities_non_bool_ship_powered",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("ship_powered={}", result["ship_powered"]),
                );
            }
        }
        "get_cast_status" => {
            let parsed = ghost_world::cast::parse_cast_status(result);
            let Some(st) = parsed else {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_returned_none",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
                return;
            };
            if result.get("plot").is_some_and(|p| p.is_object()) && !st.plotted {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_plot_object_not_marked_plotted",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
            if result
                .get("plot")
                .and_then(|p| p.get("aligned"))
                .and_then(Value::as_bool)
                == Some(true)
                && st.aligned != Some(true)
            {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_nested_aligned_missed",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
            if result.get("arrival").is_some_and(|a| !a.is_null()) && !st.arrival_present {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_cast_status_arrival_missed",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
            if result.get("static").is_some_and(|s| s.is_object()) && !st.plotted && !st.charging {
                // Static cast active: record informational bucket so we verify static_cast handling.
                let inside = result["static"]["inside"].as_bool();
                let ready = result["static"]["ready"].as_bool();
                if inside.is_none() || ready.is_none() {
                    push_bucket(
                        &mut report.decoder_anomalies,
                        "get_cast_status_static_unexpected_shape",
                        file,
                        line,
                        seq,
                        ts_ms,
                        format!("static={}", result["static"]),
                    );
                }
            }
        }
        "get_cast_quote" if ghost_world::cast::parse_cast_quote(result).is_none() => {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_cast_quote_returned_none",
                file,
                line,
                seq,
                ts_ms,
                format!("raw={result}"),
            );
        }
        "get_ship_state" => {
            // Post-jump system loading briefly returns `ball_id: null, position: null`; only flag
            // missing position when the ship ball is already loaded in space.
            let ball_loaded = !result["ball_id"].is_null();
            if ball_loaded
                && parse_vec3(&result["position"]).is_none()
                && result["in_space"].as_bool().unwrap_or(true)
                && !result["berthed"].as_bool().unwrap_or(false)
            {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_ship_state_missing_position_in_space",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
                );
            }
            if result.get("solar_system_id").and_then(Value::as_u64).is_none() {
                push_bucket(
                    &mut report.decoder_anomalies,
                    "get_ship_state_missing_solar_system_id",
                    file,
                    line,
                    seq,
                    ts_ms,
                    format!("raw={result}"),
                );
            }
        }
        "get_temperature"
            if result["internal"].as_f64().is_none() || result["external"].as_f64().is_none() =>
        {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_temperature_missing_internal_or_external",
                file,
                line,
                seq,
                ts_ms,
                format!("raw={result}"),
            );
        }
        "get_vitals"
            if result["hull_damage"].as_f64().is_none()
                || result["capacitor"].as_f64().is_none()
                || result["fuel"].as_f64().is_none() =>
        {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_vitals_missing_core_fields",
                file,
                line,
                seq,
                ts_ms,
                format!("keys={:?}", result.as_object().map(|o| o.keys().collect::<Vec<_>>())),
            );
        }
        "get_shell_status" if result["shell_points"].as_f64().is_none() => {
            push_bucket(
                &mut report.decoder_anomalies,
                "get_shell_status_missing_shell_points",
                file,
                line,
                seq,
                ts_ms,
                format!("raw={result}"),
            );
        }
        _ => {}
    }
}

fn parse_attr_number(raw: &str) -> Option<f64> {
    let token = raw.split_whitespace().next()?.replace(',', "");
    token.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

fn parse_hull_show_info(result: &Value) -> (Option<f64>, Option<f64>) {
    let mut hp = None;
    let mut fuel_cap = None;
    for attr in result["attributes"].as_array().into_iter().flatten() {
        let name = attr["name"].as_str().unwrap_or("");
        let val = attr["value"].as_str().unwrap_or("");
        if (name.eq_ignore_ascii_case("HP") || attr["attribute_id"].as_u64() == Some(9))
            && let Some(v) = parse_attr_number(val)
        {
            hp = Some(v);
        } else if (name.eq_ignore_ascii_case("Fuel Capacity")
            || attr["attribute_id"].as_u64() == Some(5633))
            && let Some(v) = parse_attr_number(val)
        {
            fuel_cap = Some(v);
        }
    }
    (hp, fuel_cap)
}

/// How far the player called `name` was in the last `list_ships` of the log.
fn logged_distance_m(ships_val: Option<&Value>, name: &str) -> Option<f64> {
    let ships = ships_val?.get("ships")?.as_array()?;
    let is_named = |ship: &&Value| ship["pilot_name"].as_str().is_some_and(|pilot| pilot.eq_ignore_ascii_case(name));
    ships.iter().find(is_named)?["distance"].as_f64()
}

fn nearest_logged_player_name(ships_val: Option<&Value>, self_char_id: Option<u64>) -> Option<String> {
    let arr = ships_val?.get("ships")?.as_array()?;
    let mut best: Option<(f64, String)> = None;
    for s in arr {
        if s["npc"].as_bool().unwrap_or(false) {
            continue;
        }
        let pid = s["pilot_id"]
            .as_u64()
            .or_else(|| s["pilot_id"].as_str().and_then(|v| v.parse().ok()));
        if pid.is_none() || (self_char_id.is_some() && pid == self_char_id) {
            continue;
        }
        let dist = s["distance"].as_f64().unwrap_or(f64::INFINITY);
        if dist > 50_000.0 {
            continue;
        }
        let name = s["pilot_name"]
            .as_str()
            .filter(|n| !n.trim().is_empty())
            .or_else(|| s["owner_name"].as_str().filter(|n| !n.trim().is_empty()))
            .or_else(|| s["name"].as_str().filter(|n| !n.trim().is_empty()));
        if let Some(n) = name
            && best.as_ref().is_none_or(|(bd, _)| dist < *bd)
        {
            best = Some((dist, n.to_owned()));
        }
    }
    best.map(|(_, n)| n)
}

struct ReplayWorldBuild {
    ws: ghost_world::safety_filter::WorldState,
    fitted_leap_id: Option<Value>,
    fitted_miner_id: Option<Value>,
    fitted_weapon_id: Option<Value>,
    fitted_weapon_range_m: f64,
    fitted_weapon_aimed: bool,
    has_cast_gear: bool,
    synthetic_fit_from_policy: bool,
}

fn build_replay_world_state(
    state: &RollingWireState,
    snap: &SafetySnapshot,
    overlay: &LocalOverlay,
    duel_policy: Option<&DuelPolicy>,
) -> ReplayWorldBuild {
    let mut ws = snap.to_world_state(&overlay.avoid_zones);

    if snap.position.is_some() {
        // Resolve 3D player positions from recorded `get_direction` replies.
        for tp in &mut ws.nearby_players {
            if let Some(body) = state.places.get(&tp.ball_id) {
                tp.pos = body.center;
            }
        }

        // Stars from recorded `list_landmarks`.
        if let Some(ref landmarks) = state.landmarks {
            let mut suns = Vec::new();
            for lm in landmarks["landmarks"].as_array().into_iter().flatten() {
                let kind = lm["kind"].as_str().unwrap_or("");
                if (kind.eq_ignore_ascii_case("sun") || kind.eq_ignore_ascii_case("star"))
                    && let Some(p) = parse_vec3(&lm["position"])
                {
                    suns.push(p);
                }
            }
            if !suns.is_empty() {
                ws.sun_pos = suns[0];
                ws.suns = suns;
            }
        }

        // Occluders from recorded `list_nearby` + `get_direction`.
        if let Some(ref nearby) = state.nearby {
            let mut candidates: Vec<(f64, String, String, bool)> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|obj| {
                    let category = obj["category_name"].as_str().unwrap_or("");
                    let group = obj["group_name"].as_str().unwrap_or("");
                    let type_name = obj["type_name"].as_str().unwrap_or("");
                    if category.eq_ignore_ascii_case("Ship")
                        || category.eq_ignore_ascii_case("Drone")
                        || group.eq_ignore_ascii_case("Dungeon Decor")
                    {
                        return None;
                    }
                    let is_solid = category.eq_ignore_ascii_case("Asteroid")
                        || category.eq_ignore_ascii_case("Structure")
                        || group.contains("Wreck")
                        || type_name.contains("Wreck");
                    if !is_solid {
                        return None;
                    }
                    let ball_id = obj["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| obj["ball_id"].as_u64().map(|n| n.to_string()))?;
                    let dist = obj["distance"].as_f64().unwrap_or(f64::INFINITY);
                    let despawnable = group.contains("Wreck") || type_name.contains("Wreck");
                    let label = if !type_name.is_empty() {
                        type_name.to_owned()
                    } else {
                        category.to_owned()
                    };
                    Some((dist, ball_id, label, despawnable))
                })
                .collect();
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, ball_id, name, despawnable) in candidates.into_iter().take(6) {
                if let Some(body) = state.places.get(&ball_id) {
                    ws.occluders.push(LiveOccluder {
                        ball_id,
                        name,
                        pos: body.center,
                        radius_m: body.radius.max(20.0),
                        despawnable,
                        is_decor: false,
                        exact_shade_point: None,
                    });
                }
            }
        }
    }

    // Cargo consumables.
    if let Some(ref cargo) = state.cargo {
        let mut salves = 0u64;
        let mut psyche = 0u64;
        for item in cargo["items"].as_array().into_iter().flatten() {
            let name = item["type_name"].as_str().unwrap_or("");
            let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64;
            if name.eq_ignore_ascii_case("Thermal Salve") {
                salves = salves.saturating_add(qty);
            } else if name.to_ascii_lowercase().contains("psyche") {
                psyche = psyche.saturating_add(qty);
            }
        }
        ws.thermal_salves = u32::try_from(salves).unwrap_or(u32::MAX);
        ws.psyche_inoculations = u32::try_from(psyche).unwrap_or(u32::MAX);
    }

    if let Some(ref dock) = state.dock_status {
        ws.docking_mode = dock["docking_mode"].as_bool().unwrap_or(false);
        ws.docked = dock["docked"].as_bool().unwrap_or(false);
    }
    if let Some(ref cast) = state.cast_status {
        ws.cast_plotted =
            ghost_world::cast::parse_cast_status(cast).is_some_and(|st| st.plotted);
    }

    let mut fitted_leap_id = None;
    let mut fitted_miner_id = None;
    let mut fitted_weapon_id = None;
    let mut fitted_weapon_range_m = 0.0;
    let mut fitted_weapon_aimed = false;
    let mut has_cast_gear = false;
    let mut synthetic_fit_from_policy = false;

    if let Some(ref abilities) = state.abilities {
        let parsed = ghost_world::wire::parse_abilities(abilities);
        if let Some(powered) = parsed.ship_powered {
            ws.ship_powered = powered;
        }
        if let Some(has_leap) = parsed.has_online_leap {
            ws.ship_params.has_online_leap = has_leap;
        }
        if fitted_leap_id.is_none() {
            fitted_leap_id = parsed.leap_module_id;
        }
    }
    if let Some(ref mods) = state.modules {
        let parsed = ghost_world::wire::parse_fitted_modules(mods);
        if parsed.has_online_leap {
            ws.ship_params.has_online_leap = true;
        }
        if parsed.online_boosters > 0 {
            ws.ship_params.online_boosters = parsed.online_boosters;
        }
        if parsed.estimated_leap_speed_mps > ws.ship_params.leap_speed_mps {
            ws.ship_params.leap_speed_mps = parsed.estimated_leap_speed_mps;
        }
        if parsed.leap_module_id.is_some() {
            fitted_leap_id = parsed.leap_module_id;
        }
        fitted_miner_id = parsed.laser_module_id;
        let abilities = state.abilities.as_ref();
        if let Some(weapon) = abilities.and_then(|abilities| ghost_world::wire::fight_weapon(mods, abilities)) {
            (fitted_weapon_id, fitted_weapon_range_m, fitted_weapon_aimed) =
                (Some(weapon.module_id), weapon.range_m, weapon.aimed);
        }
        has_cast_gear = parsed.has_casting_gear;
    } else if let Some(policy) = duel_policy {
        // Legacy ghost-guard logs omit `poll/list_modules`: when a `--duel-policy` is supplied,
        // synthesize Leap and weapon fit from the policy's declared `us_*` parameters for replay.
        if policy.us_leap_speed_mps > 0.0 {
            ws.ship_params.has_online_leap = true;
            ws.ship_params.leap_speed_mps = policy.us_leap_speed_mps;
            fitted_leap_id = Some(json!(1));
            synthetic_fit_from_policy = true;
        }
        if policy.us_weapon_range_m > 0.0 {
            fitted_weapon_id = Some(json!(2));
            fitted_weapon_range_m = policy.us_weapon_range_m;
            synthetic_fit_from_policy = true;
        }
    }
    count_with(&mut ws.ship_params, state.stats.as_ref(), state.leap_mps);
    ws.turn_radius_m = state.turn_radius_m.unwrap_or(ws.turn_radius_m);

    ReplayWorldBuild {
        ws,
        fitted_leap_id,
        fitted_miner_id,
        fitted_weapon_id,
        fitted_weapon_range_m,
        fitted_weapon_aimed,
        has_cast_gear,
        synthetic_fit_from_policy,
    }
}

/// Streams one or more `watch.ndjson` logs and audits live wire decoding, Ghost Protocol catalog
/// compliance, recorded RPC errors, and `EscapeMode` P0 safety behavior tick-by-tick.
pub fn replay_wire_logs(
    logs: &[PathBuf],
    config: &WireReplayConfig,
) -> Result<WireReplayReport> {
    let mut report = WireReplayReport {
        catalog_commands_loaded: config.catalog.as_ref().map_or(0, |c| c.commands.len()),
        detected_self_character_id: config.self_character_id,
        ..WireReplayReport::default()
    };

    let cal = SafetyCalibration::default();
    let env = RiskEnvelope::default();
    let base_options = RunOptions {
        overlay: Arc::new(LocalOverlay { when_attacked: config.when_attacked, ..LocalOverlay::default() }),
        ..RunOptions::default()
    };
    let default_lens_model = LensModelConfig::default();

    let mut state = RollingWireState {
        self_character_id: config.self_character_id,
        hull_max_hp: config
            .duel_policy
            .as_ref()
            .filter(|p| p.us_hull_hp > 0.0)
            .map_or(2_100.0, |p| p.us_hull_hp),
        synthetic_fuel_kg: 500.0,
        ..RollingWireState::default()
    };
    let mut contacts = ContactTracker::default();
    let mut lens_tracker = InFightLensTracker::default();
    let mut escape = EscapeMode::default();
    let mut fight_val = FightReplayValidation::default();
    let mut fight_active = config.duel_policy.is_some();
    let mut pre_hit_escape: Option<(u64, String, String)> = None;
    let mut last_prog_lens: Option<String> = None;
    let mut last_prog_gate: Option<bool> = None;
    let mut last_fly_proposal: Option<(Vec3, Vec3, Vec3, u64)> = None;
    let mut recent_fly_ts: VecDeque<u64> = VecDeque::new();
    let mut total_lines_cap_hit = false;

    for path in logs {
        if total_lines_cap_hit {
            break;
        }
        let file_label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("watch.ndjson")
            .to_owned();
        let file = File::open(path)
            .with_context(|| format!("opening watch log {}", path.display()))?;
        let reader = BufReader::with_capacity(256 * 1024, file);
        report.files_scanned += 1;

        let mut prev_seq_by_src: HashMap<String, u64> = HashMap::new();

        for (idx, line_res) in reader.lines().enumerate() {
            let line_no = idx + 1;
            let raw = line_res.with_context(|| format!("reading {}:{}", path.display(), line_no))?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(limit) = config.max_records
                && report.lines_read as usize >= limit
            {
                total_lines_cap_hit = true;
                break;
            }
            report.lines_read += 1;

            let rec: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(_) => {
                    report.invalid_json_lines += 1;
                    continue;
                }
            };

            let src = rec["src"].as_str().unwrap_or("");
            if let Some(ref want_src) = config.src_filter
                && src != want_src
            {
                continue;
            }
            report.records_matched += 1;

            let seq = rec["seq"].as_u64();
            let ts_ms = rec["ts_ms"].as_u64();
            let kind = rec["kind"].as_str().unwrap_or("");
            let name = rec["name"].as_str().unwrap_or("");

            // Legacy fight logs include a leading `meta/hull_show_info` record without seq/ts_ms/src.
            if kind == "meta" && name == "hull_show_info" {
                if let Some(res) = rec.get("result") {
                    let (hp, fuel_cap) = parse_hull_show_info(res);
                    if let Some(h) = hp {
                        state.hull_max_hp = h;
                    }
                    if let Some(fc) = fuel_cap {
                        state.synthetic_fuel_kg = fc;
                    }
                }
                continue;
            }

            if rec.get("v").is_none()
                || seq.is_none()
                || ts_ms.is_none()
                || src.is_empty()
                || kind.is_empty()
                || name.is_empty()
            {
                report.envelope_issues += 1;
            }

            if kind == "meta" && name == "start" {
                prev_seq_by_src.insert(src.to_owned(), seq.unwrap_or(0));
                state.reset_session(config.self_character_id);
                lens_tracker.reset();
                escape = EscapeMode::default();
                last_fly_proposal = None;
                recent_fly_ts.clear();
                if state.self_character_id.is_none() {
                    let cid = rec["payload"]["character_id"].as_u64().or_else(|| {
                        rec["payload"]["character_id"]
                            .as_str()
                            .and_then(|s| s.parse().ok())
                    });
                    if let Some(id) = cid {
                        state.self_character_id = Some(id);
                        report.detected_self_character_id = Some(id);
                    }
                }
                continue;
            }

            if let Some(s) = seq {
                if let Some(&prev) = prev_seq_by_src.get(src)
                    && s <= prev
                {
                    report.seq_regressions += 1;
                }
                prev_seq_by_src.insert(src.to_owned(), s);
            }

            if kind == "event" {
                *report.event_counts.entry(name.to_owned()).or_insert(0) += 1;
                let payload = rec.get("payload").unwrap_or(&Value::Null);
                let ev_ts = ts_ms.unwrap_or(report.ticks_evaluated * 1_000);
                match name {
                    "attacked_by" | "locked_by" => {
                        state.attacks.push((name == "attacked_by", payload["ball_id"].clone(), ev_ts));
                    }
                    "game_message" => {
                        if is_incoming_combat_hit(payload) {
                            state.pending_under_fire = true;
                            state.under_fire_until_ms = ev_ts.saturating_add(15_000);
                            fight_active = true;
                            let hit_ts_ms = rec["game_time"]
                                .as_f64()
                                .filter(|g| g.is_finite() && *g > 0.0)
                                .map(|g| (g * 1_000.0).round() as u64)
                                .unwrap_or(ev_ts);
                            let fallback_name = nearest_logged_player_name(
                                state.ships.as_ref(),
                                state.self_character_id,
                            );
                            if let Some(hit) = lens_tracker.record_combat_message(
                                hit_ts_ms,
                                payload,
                                fallback_name.as_deref(),
                            ) {
                                state.cumulative_combat_damage =
                                    (state.cumulative_combat_damage + hit.damage)
                                        .min(state.hull_max_hp);
                                if fight_val.first_combat_hit_ts_ms.is_none() {
                                    fight_val.first_combat_hit_ts_ms = ts_ms;
                                    fight_val.first_combat_hit_seq = seq;
                                }
                                fight_val.combat_hits_taken += 1;
                                if !fight_val
                                    .attackers_seen
                                    .iter()
                                    .any(|a| a.eq_ignore_ascii_case(&hit.attacker_display))
                                {
                                    fight_val.attackers_seen.push(hit.attacker_display.clone());
                                }
                                if hit.is_cutting_laser {
                                    fight_val.cutting_laser_hits_taken += 1;
                                    let hit_idx = fight_val.cutting_laser_hits_taken;
                                    let hits_slice =
                                        lens_tracker.hits_for(Some(&hit.attacker_display));
                                    let cur_dmg = state
                                        .synthetic_hull_damage
                                        .unwrap_or(state.cumulative_combat_damage);
                                    let hull_frac = ((state.hull_max_hp - cur_dmg).max(0.0)
                                        / state.hull_max_hp.max(1.0))
                                    .clamp(0.0, 1.0);
                                    let range_m = logged_distance_m(state.ships.as_ref(), &hit.attacker_display);
                                    let (upd, p_win, p_lose, g_pass, verdict) =
                                        if let Some(ref pol) = config.duel_policy {
                                            let assessment = evaluate_duel_gate(
                                                Some(pol),
                                                config.when_attacked,
                                                ev_ts,
                                                Some(&hit.attacker_display),
                                                None,
                                                hits_slice,
                                                range_m.unwrap_or(5_000.0),
                                                hull_frac,
                                            );
                                            fight_val.final_gate_verdict =
                                                Some(assessment.verdict.clone());
                                            fight_val.final_duel_action =
                                                Some(assessment.action.as_str().to_owned());
                                            (
                                                assessment.lens_update,
                                                Some(assessment.posterior_win_p10),
                                                Some(assessment.posterior_lose_p90),
                                                Some(assessment.gate_pass),
                                                Some(assessment.verdict),
                                            )
                                        } else {
                                            let u = update_lens_from_hits(
                                                &default_lens_model,
                                                default_lens_model.population_prior(),
                                                hits_slice,
                                            );
                                            (u, None, None, None, None)
                                        };
                                    let best_lbl = upd.best_lens.label().to_owned();
                                    let flipped = last_prog_lens.as_deref()
                                        != Some(best_lbl.as_str())
                                        || last_prog_gate != g_pass;
                                    let milestone = matches!(hit_idx, 1 | 2 | 3 | 5 | 6 | 10)
                                        || hit_idx.is_multiple_of(10);
                                    if flipped || milestone {
                                        last_prog_lens = Some(best_lbl.clone());
                                        last_prog_gate = g_pass;
                                        fight_val.lens_posterior_progression.push(
                                            LensProgressionPoint {
                                                hit_index: hit_idx,
                                                ts_ms,
                                                attacker: hit.attacker_display,
                                                damage: hit.damage,
                                                mode: upd.mode,
                                                fitted_base_hit: upd.fitted_base_hit,
                                                best_lens: best_lbl,
                                                best_prob: upd.best_prob,
                                                p_upgraded: upd.posterior.p_upgraded(),
                                                posterior_win_p10: p_win,
                                                posterior_lose_p90: p_lose,
                                                gate_pass: g_pass,
                                                verdict,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                    "hull_low" | "hull_critical" => {
                        state.pending_under_fire = true;
                        state.under_fire_until_ms = ev_ts.saturating_add(15_000);
                        fight_active = true;
                        if let Some(hmax) = payload["hull_max"].as_f64()
                            && hmax > 0.0
                        {
                            state.hull_max_hp = hmax;
                        }
                        if let Some(hull) = payload["hull"].as_f64() {
                            state.synthetic_hull_damage =
                                Some((state.hull_max_hp - hull).max(0.0));
                        }
                    }
                    "cast_arrived" | "cast_landed" => {
                        if let Some(t) = ts_ms {
                            state.cast_cooldown_until_ms = t.saturating_add(20_000);
                        }
                        if cast_got_away(payload) {
                            (state.baseline_hull, state.got_away) = (None, true);
                            state.attacks.clear();
                            state.pending_under_fire = false;
                            state.pending_locked = false;
                            state.under_fire_until_ms = 0;
                        }
                    }
                    _ => {}
                }
                continue;
            }

            if kind == "decision" {
                match name {
                    "harvest_search" => {
                        state.rock = rec["payload"]["selected_ball_id"].as_str().map(str::to_owned);
                    }
                    "mission_done" | "goal_failed" | "goal_removed" => state.rock = None,
                    _ => {}
                }
            }

            if kind != "poll" {
                continue;
            }

            *report.poll_counts.entry(name.to_owned()).or_insert(0) += 1;

            // Validate recorded outgoing RPC call arguments against catalog / core rules.
            if let Some(args) = rec.get("args")
                && let Err(msg) = validate_rpc_call(config.catalog.as_ref(), name, args)
            {
                push_bucket(
                    &mut report.recorded_catalog_violations,
                    format!("{name}: {msg}"),
                    &file_label,
                    line_no,
                    seq,
                    ts_ms,
                    format!("src={src} args={args}"),
                );
            }

            // Record any failed RPC call recorded in the log.
            let err_val = rec
                .get("error")
                .or_else(|| rec.get("err"))
                .filter(|v| !v.is_null());
            if let Some(ev) = err_val {
                let err_str = ev
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| ev.to_string());
                let short_err = err_str.chars().take(120).collect::<String>();
                push_bucket(
                    &mut report.rpc_errors,
                    format!("{name} | {short_err}"),
                    &file_label,
                    line_no,
                    seq,
                    ts_ms,
                    format!("src={src} args={}", rec.get("args").unwrap_or(&Value::Null)),
                );
                continue;
            }

            let Some(result) = rec.get("result").filter(|v| !v.is_null()) else {
                continue;
            };

            // Audit live decoders on every successful poll reply.
            audit_decoder_reply(name, result, &file_label, line_no, seq, ts_ms, &mut report);

            match name {
                "get_character_sheet" => {
                    if state.self_character_id.is_none()
                        && let Some(cid) = result["character_id"].as_u64().or_else(|| {
                            result["character_id"]
                                .as_str()
                                .and_then(|s| s.parse().ok())
                        })
                    {
                        state.self_character_id = Some(cid);
                        report.detected_self_character_id = Some(cid);
                    }
                }
                "get_temperature" => state.temp = Some(result.clone()),
                "get_shell_status" => state.shell = Some(result.clone()),
                "get_vitals" => {
                    // The first after a cast are also the first to show the last hits before it.
                    if std::mem::take(&mut state.got_away) {
                        state.baseline_hull = None;
                    }
                    state.vitals_due = false;
                    state.vitals = Some(result.clone());
                }
                "list_ships" => {
                    let ships = state.ships.insert(result.clone());
                    recall_ships(ships, &mut state.ships_known);
                    state.listed_ms = ts_ms.unwrap_or_default();
                }
                "get_cast_status" => state.cast_status = Some(result.clone()),
                "get_dock_status" => state.dock_status = Some(result.clone()),
                "list_abilities" => state.abilities = Some(result.clone()),
                "list_modules" => state.modules = Some(result.clone()),
                "get_ship_stats" => state.stats = Some(result.clone()),
                "list_sections" => state.turn_radius_m = ghost_world::wire::parse_root_turn_radius(result),
                "list_cargo" => state.cargo = Some(result.clone()),
                "list_landmarks" => state.landmarks = Some(result.clone()),
                "list_nearby" => state.nearby = Some(result.clone()),
                "get_direction" => {
                    let here = state.ship.as_ref().and_then(|ship| parse_vec3(&ship["position"]));
                    if let Some(bid) = rec["args"]["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| rec["args"]["ball_id"].as_u64().map(|n| n.to_string()))
                        && let Some(body) = here.and_then(|here| place_told(result, here))
                    {
                        state.places.insert(bid, body);
                    }
                }
                "get_ship_state" => {
                    if let Some(sys) = result["solar_system_id"].as_u64() {
                        state.set_system(sys);
                    }
                    state.set_ship(result);
                    let leap_mps = result["max_speed"].as_f64().filter(|mps| *mps >= LEAPING_MPS);
                    state.leap_mps = leap_mps.or(state.leap_mps);
                    // Post-jump system-loading tick (`ball_id: null, position: null`): observe-only.
                    let loading = result["ball_id"].is_null() && parse_vec3(&result["position"]).is_none();
                    if loading || state.vitals_due {
                        continue;
                    }
                    state.ship = Some(result.clone());

                    // Require the 3 core polls (`get_ship_state`, `get_temperature`, `list_ships`).
                    // Legacy `ghost-guard` logs omit `get_shell_status` and `get_vitals`; synthesize
                    // them from `hull_low`, cumulative combat hits, and `meta/hull_show_info`.
                    let (Some(ship), Some(temp), Some(ships)) = (
                        state.ship.as_ref(),
                        state.temp.as_ref(),
                        state.ships.as_ref(),
                    ) else {
                        continue;
                    };
                    let synth_shell;
                    let shell = if let Some(sh) = state.shell.as_ref() {
                        sh
                    } else {
                        synth_shell = json!({
                            "shell_points": 0.0,
                            "shell_points_cap": 100.0,
                            "heat": {"grace": 0.0},
                            "strain": {"grace": 0.0},
                            "corruption": {"grace": 0.0},
                        });
                        &synth_shell
                    };
                    let synth_vitals;
                    let vitals = if let Some(vt) = state.vitals.as_ref() {
                        vt
                    } else {
                        fight_val.synthetic_vitals_used = true;
                        let dmg = state
                            .synthetic_hull_damage
                            .unwrap_or(state.cumulative_combat_damage)
                            .min(state.hull_max_hp);
                        synth_vitals = json!({
                            "hull_hp": state.hull_max_hp,
                            "hull_damage": dmg,
                            "capacitor": 240.0,
                            "capacitor_capacity": 257.2,
                            "fuel": state.synthetic_fuel_kg,
                        });
                        &synth_vitals
                    };

                    let limits = config.overlay.tighten_limits(SafetyLimits {
                        self_character_id: state.self_character_id,
                        duel_policy: config.duel_policy.clone(),
                        ..SafetyLimits::default()
                    });
                    let mut snap = snapshot_from_values(ship, temp, shell, vitals, ships, &limits);
                    let tick_now = ts_ms.unwrap_or(report.ticks_evaluated * 1_000);
                    let abilities = state.abilities.as_ref();
                    if let (Some(abilities), Some(dock)) = (abilities, &state.dock_status) {
                        judge_company(&mut snap, &limits, abilities, dock);
                    }

                    // Verify own-character and unpiloted hull filtering on real live list_ships.
                    if let Some(self_id) = state.self_character_id {
                        let own_ball_ids: Vec<String> = ships["ships"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter(|s| {
                                let pid = s["pilot_id"].as_u64().or_else(|| {
                                    s["pilot_id"].as_str().and_then(|v| v.parse().ok())
                                });
                                let attacking = s["attacking_me"].as_bool().unwrap_or(false)
                                    || s["targeting_me"].as_bool().unwrap_or(false);
                                pid == Some(self_id) && !attacking
                            })
                            .filter_map(|s| {
                                s["ball_id"]
                                    .as_str()
                                    .map(str::to_owned)
                                    .or_else(|| s["ball_id"].as_u64().map(|n| n.to_string()))
                            })
                            .collect();
                        for bid in own_ball_ids {
                            if snap.all_players.iter().any(|p| p.ball_id == bid)
                                || snap.nearby_players.iter().any(|p| p.ball_id == bid)
                            {
                                push_bucket(
                                    &mut report.decoder_anomalies,
                                    "list_ships_own_hull_leaked_into_players",
                                    &file_label,
                                    line_no,
                                    seq,
                                    ts_ms,
                                    format!("own hull ball_id={bid} appeared in nearby/all_players"),
                                );
                            }
                        }
                    }
                    let unpiloted_ids: Vec<String> = ships["ships"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter(|s| {
                            is_told(s)
                                && !s["npc"].as_bool().unwrap_or(false)
                                && s["pilot_id"].is_null()
                                && !s["attacking_me"].as_bool().unwrap_or(false)
                                && !s["targeting_me"].as_bool().unwrap_or(false)
                        })
                        .filter_map(|s| {
                            s["ball_id"]
                                .as_str()
                                .map(str::to_owned)
                                .or_else(|| s["ball_id"].as_u64().map(|n| n.to_string()))
                        })
                        .collect();
                    for bid in unpiloted_ids {
                        if snap.all_players.iter().any(|p| p.ball_id == bid)
                            || snap.nearby_players.iter().any(|p| p.ball_id == bid)
                        {
                            push_bucket(
                                &mut report.decoder_anomalies,
                                "list_ships_unpiloted_hull_leaked",
                                &file_label,
                                line_no,
                                seq,
                                ts_ms,
                                format!("unpiloted ball_id={bid} leaked into players"),
                            );
                        }
                    }

                    let built = build_replay_world_state(
                        &state,
                        &snap,
                        &config.overlay,
                        config.duel_policy.as_deref(),
                    );
                    let mut ws = built.ws;
                    let fitted_leap_id = built.fitted_leap_id;
                    let fitted_miner_id = built.fitted_miner_id;
                    let fitted_weapon_id = built.fitted_weapon_id;
                    let fitted_weapon_range_m = built.fitted_weapon_range_m;
                    let fitted_weapon_aimed = built.fitted_weapon_aimed;
                    let has_cast_gear = built.has_cast_gear;
                    if built.synthetic_fit_from_policy {
                        fight_val.synthetic_fit_from_policy = true;
                    }
                    fight_active |= state.weigh_attacks(&snap, &limits);
                    let struck = state.pending_under_fire || state.pending_locked;
                    let now = Duration::from_millis(tick_now);
                    let may_rest = snap.is_shaded(limits.sunlit_k) || snap.cannot_move();
                    let over = state.fight.is_over(now, struck, &snap, may_rest);
                    let base_hull = hull_base(&mut state.baseline_hull, snap.hull_damage, over);
                    if state.pending_under_fire || tick_now <= state.under_fire_until_ms {
                        ws.threats.under_active_fire = true;
                        ws.threats.attacking_me = true;
                        state.pending_under_fire = false;
                    }
                    if state.pending_locked {
                        ws.threats.targeting_me = true;
                        state.pending_locked = false;
                    }
                    if snap.hull_damage > base_hull + 0.5 {
                        ws.threats.hull_damage_rose = true;
                    }

                    let _ = contacts.evaluate_tick(&snap, &limits, &config.overlay, &mut ws, None);
                    report.note_players(&file_label, tick_now, &snap, &limits, &state, &ws);
                    // For manual Cutting Laser attacks that never set `attacking_me` on `list_ships`,
                    // populate `attacker_pos` / `nearest_player_m` from the nearest player ship so
                    // close-range Leap-clear and open-range vectors orient away from the attacker.
                    if (ws.threats.under_active_fire || ws.threats.attacking_me)
                        && ws.threats.attacker_pos.is_none()
                        && let Some(nearest) = ws
                            .nearby_players
                            .iter()
                            .min_by(|a, b| {
                                norm(sub(a.pos, ws.pos)).total_cmp(&norm(sub(b.pos, ws.pos)))
                            })
                    {
                        let d = norm(sub(nearest.pos, ws.pos));
                        ws.threats.attacker_pos = Some(nearest.pos);
                        if ws.threats.nearest_player_m.is_none_or(|cur| d < cur) {
                            ws.threats.nearest_player_m = Some(d);
                        }
                    }

                    lens_tracker.prune_stale(tick_now);
                    let (policy, rule) = (config.duel_policy.as_deref(), config.when_attacked);
                    let is_judged = policy.is_some() || rule == WhenAttacked::Fight;
                    let active_duel_assessment = is_judged
                        .then(|| assess_live_duel(policy, rule, tick_now, &snap, &ws, &lens_tracker))
                        .flatten();
                    if let Some(ref duel) = active_duel_assessment {
                        fight_active = true;
                        fight_val.final_gate_verdict = Some(duel.verdict.clone());
                        fight_val.final_duel_action = Some(duel.action.as_str().to_owned());
                    }

                    let chain_state = chain(&ws, &env, &cal);
                    report.ticks_evaluated += 1;

                    let world = ArbiterWorld {
                        tick: report.ticks_evaluated,
                        now_ms: tick_now,
                        snap,
                        ws,
                        chain_state,
                        industry: HashMap::new(),
                        fitted_leap_id: fitted_leap_id.clone(),
                        fitted_miner_id,
                        fitted_weapon_id,
                        fitted_weapon_range_m,
                        fitted_weapon_aimed,
                        has_cast_gear,
                        craft_held_reason: None,
                        ship_is_busy: false,
                        active_duel_assessment,
                    };

                    match escape.tick(&world, base_hull, &base_options) {
                        EscapeTick::Nominal => {
                            last_fly_proposal = None;
                            pre_hit_escape = None;
                        }
                        EscapeTick::Resolved { .. } => {
                            last_fly_proposal = None;
                            pre_hit_escape = None;
                        }
                        EscapeTick::Active {
                            proposals,
                            contact_label,
                            reason,
                            ..
                        } => {
                            *report
                                .escape_ticks_by_contact
                                .entry(contact_label.clone())
                                .or_insert(0) += 1;

                            if fight_val.first_combat_hit_ts_ms.is_none()
                                && pre_hit_escape.is_none()
                                && let Some(first_prop) = proposals.first()
                            {
                                pre_hit_escape = Some((
                                    tick_now,
                                    command_label(&first_prop.command).to_owned(),
                                    first_prop.reason.clone(),
                                ));
                            }
                            if fight_active
                                && fight_val.first_response_ts_ms.is_none()
                                && fight_val.first_combat_hit_ts_ms.is_some()
                                && let Some((pre_ts, ref pre_label, ref pre_reason)) =
                                    pre_hit_escape
                            {
                                fight_val.first_response_ts_ms = Some(pre_ts);
                                fight_val.first_response_latency_ms = Some(0);
                                fight_val.first_response_action =
                                    Some(format!("{pre_label}: {pre_reason} (pre-hit)"));
                            }

                            let mut proposed_cast = false;
                            let mut proposed_leap_fly = false;
                            let mut proposed_sublight_fly = false;
                            let mut proposed_engage = false;
                            let here = world.snap.position.unwrap_or(world.ws.pos);

                            for p in &proposals {
                                let label = command_label(&p.command);
                                *report
                                    .escape_commands_proposed
                                    .entry(label.to_owned())
                                    .or_insert(0) += 1;
                                if fight_active {
                                    *fight_val
                                        .actions_proposed
                                        .entry(label.to_owned())
                                        .or_insert(0) += 1;
                                    if fight_val.first_response_ts_ms.is_none()
                                        && let Some(first_hit_ts) = fight_val.first_combat_hit_ts_ms
                                        && tick_now >= first_hit_ts
                                    {
                                        fight_val.first_response_ts_ms = Some(tick_now);
                                        fight_val.first_response_latency_ms =
                                            Some(tick_now.saturating_sub(first_hit_ts));
                                        fight_val.first_response_action = Some(format!(
                                            "{label}: {}",
                                            p.reason
                                        ));
                                    }
                                }

                                for (rpc_cmd, rpc_args) in
                                    ship_command_to_wire_calls(&p.command, fitted_leap_id.as_ref())
                                {
                                    if let Err(msg) = validate_rpc_call(
                                        config.catalog.as_ref(),
                                        rpc_cmd,
                                        &rpc_args,
                                    ) {
                                        push_bucket(
                                            &mut report.emitted_catalog_violations,
                                            format!("{rpc_cmd}: {msg}"),
                                            &file_label,
                                            line_no,
                                            seq,
                                            ts_ms,
                                            format!("args={rpc_args} reason={}", p.reason),
                                        );
                                    }
                                }

                                match &p.command {
                                    ShipCommand::EscapeCast => proposed_cast = true,
                                    ShipCommand::EngageTarget { .. } => proposed_engage = true,
                                    ShipCommand::FlyToPoint {
                                        point,
                                        activate_leap,
                                        ..
                                    } => {
                                        if *activate_leap {
                                            proposed_leap_fly = true;
                                        } else {
                                            proposed_sublight_fly = true;
                                        }
                                        let dir_vec = sub(*point, here);
                                        let dir_len = norm(dir_vec);
                                        if dir_len > 1.0 {
                                            let unit = scale(dir_vec, 1.0 / dir_len);
                                            if let Some((prev_here, prev_target, prev_unit, prev_ts)) =
                                                last_fly_proposal
                                                && tick_now.saturating_sub(prev_ts) < 15_000
                                                && norm(sub(here, prev_here)) < 50_000.0
                                                && norm(sub(here, prev_target)) > 2_000.0
                                            {
                                                let cos_ang = dot(unit, prev_unit).clamp(-1.0, 1.0);
                                                let deg = cos_ang.acos().to_degrees();
                                                if deg > 45.0 {
                                                    push_bucket(
                                                        &mut report.behavioral_findings,
                                                        "escape_direction_flip_gt_45deg",
                                                        &file_label,
                                                        line_no,
                                                        seq,
                                                        ts_ms,
                                                        format!(
                                                            "flipped {deg:.1} deg within {} ms (contact={contact_label})",
                                                            tick_now.saturating_sub(prev_ts)
                                                        ),
                                                    );
                                                }
                                            }
                                            last_fly_proposal =
                                                Some((here, *point, unit, tick_now));
                                        }
                                        if world.snap.speed > 15.0 {
                                            recent_fly_ts.push_back(tick_now);
                                            while recent_fly_ts
                                                .front()
                                                .is_some_and(|&t| tick_now.saturating_sub(t) > 3_000)
                                            {
                                                recent_fly_ts.pop_front();
                                            }
                                            if recent_fly_ts.len() > 2 {
                                                push_bucket(
                                                    &mut report.behavioral_findings,
                                                    "escape_fly_to_spam_while_moving",
                                                    &file_label,
                                                    line_no,
                                                    seq,
                                                    ts_ms,
                                                    format!(
                                                        "{} fly_to proposals in 3s while speed={:.1} m/s",
                                                        recent_fly_ts.len(),
                                                        world.snap.speed
                                                    ),
                                                );
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }

                            // Behavioral invariant 1: under fire with online cast gear + fuel +
                            // safe heat + not on post-cast cooldown should EscapeCast, EXCEPT when
                            // (a) Leap-clearing past 12 km Cutting Laser range first, or leaping on until nobody could
                            //     reach the ship during its cast, or
                            // (b) executing a certified opt-in fight-back engagement / open-range.
                            let is_attacked = !world.snap.aggressors.is_empty();
                            let leaps_first = close_armed_attacker_needs_leap_first(&world.ws, is_attacked);
                            let leap_clear_intended = escape.leaps_on || leaps_first && proposed_leap_fly;
                            let certified_duel_intended = config.when_attacked != WhenAttacked::Leave
                                && world
                                    .active_duel_assessment
                                    .as_ref()
                                    .is_some_and(|d| d.gate_pass)
                                && (proposed_engage || proposed_leap_fly);
                            let cast_expected = !world.snap.aggressors.is_empty()
                                && world.has_cast_gear
                                && world.ws.internal_k < 800.0
                                && world.ws.fuel_kg >= 55.0
                                && tick_now >= state.cast_cooldown_until_ms
                                && !leap_clear_intended
                                && !certified_duel_intended;
                            if cast_expected && !proposed_cast {
                                push_bucket(
                                    &mut report.behavioral_findings,
                                    "combat_no_escape_cast_despite_gear",
                                    &file_label,
                                    line_no,
                                    seq,
                                    ts_ms,
                                    format!(
                                        "aggressors={} temp={:.1}K fuel={:.1}kg contact={contact_label} reason={reason}",
                                        world.snap.aggressors.len(),
                                        world.ws.internal_k,
                                        world.ws.fuel_kg
                                    ),
                                );
                            }

                            // Behavioral invariant 2: under fire without cast, if Leap is fitted
                            // and cap >= 40 MJ, must not crawl sublight on long escape legs.
                            if !world.snap.aggressors.is_empty()
                                && !proposed_cast
                                && proposed_sublight_fly
                                && world.fitted_leap_id.is_some()
                                && world.ws.cap_mj >= 40.0
                            {
                                push_bucket(
                                    &mut report.behavioral_findings,
                                    "combat_sublight_escape_despite_leap",
                                    &file_label,
                                    line_no,
                                    seq,
                                    ts_ms,
                                    format!(
                                        "aggressors={} cap={:.1}/{:.1}MJ contact={contact_label}",
                                        world.snap.aggressors.len(),
                                        world.ws.cap_mj,
                                        world.ws.cap_max_mj
                                    ),
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if fight_active {
        report.fight_validation = Some(fight_val);
    }

    Ok(report)
}

/// One endpoint check produced by `probe_live_wire_schema` (`gmind doctor --probe-live`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireProbeCheck {
    pub endpoint: String,
    pub status: String,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown_keys: Vec<String>,
}

/// Summary report returned by `probe_live_wire_schema` (strictly read-only, zero writer lease).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveWireProbeReport {
    pub ok: bool,
    pub pass_count: usize,
    pub warn_count: usize,
    pub fail_count: usize,
    pub checks: Vec<WireProbeCheck>,
}

fn unknown_object_keys(v: &Value, known: &[&str]) -> Vec<String> {
    let Some(obj) = v.as_object() else {
        return Vec::new();
    };
    let mut extra: Vec<String> = obj
        .keys()
        .filter(|k| !known.iter().any(|allowed| allowed == &k.as_str()))
        .cloned()
        .collect();
    extra.sort();
    extra
}

/// Runs a strictly read-only patch-day wire-schema compatibility probe across the key Ghost
/// Protocol telemetry endpoints (`get_ship_state`, `get_temperature`, `get_vitals`,
/// `get_shell_status`, `list_modules`, `list_abilities`, `list_ships`, `list_cast_targets`,
/// `get_cast_status`, `list_cargo`, `list_industry`) and flags missing required fields or newly
/// added/renamed keys before flying any mission.
pub async fn probe_live_wire_schema(client: &mut impl GhostClient) -> LiveWireProbeReport {
    let mut checks = Vec::new();
    let mut push = |endpoint: &str, status: &str, detail: String, unknown_keys: Vec<String>| {
        checks.push(WireProbeCheck {
            endpoint: endpoint.to_owned(),
            status: status.to_owned(),
            detail,
            unknown_keys,
        });
    };

    // 1. get_ship_state
    match client.call("get_ship_state", json!({})).await {
        Ok(v) => {
            let mut missing = Vec::new();
            if v["in_space"].as_bool().is_none() {
                missing.push("in_space");
            }
            if v["solar_system_id"].as_u64().is_none() {
                missing.push("solar_system_id");
            }
            if v["in_space"] == true && parse_vec3(&v["position"]).is_none() {
                missing.push("position");
            }
            let extra = unknown_object_keys(
                &v,
                &[
                    "ball_id",
                    "berthed",
                    "docked",
                    "fuel",
                    "fuel_capacity",
                    "hull_damage",
                    "hull_hp",
                    "in_space",
                    "position",
                    "ship_id",
                    "ship_name",
                    "ship_type",
                    "solar_system_id",
                    "solar_system_name",
                    "speed",
                    "type_id",
                    "type_name",
                    "velocity",
                ],
            );
            if !missing.is_empty() {
                push(
                    "get_ship_state",
                    "FAIL",
                    format!("missing required field(s): {}", missing.join(", ")),
                    extra,
                );
            } else if !extra.is_empty() {
                push(
                    "get_ship_state",
                    "WARN",
                    format!(
                        "ok (in_space={}, sys={}); new/unrecognized keys: {}",
                        v["in_space"],
                        v["solar_system_id"],
                        extra.join(", ")
                    ),
                    extra,
                );
            } else {
                push(
                    "get_ship_state",
                    "PASS",
                    format!("in_space={}, sys={}", v["in_space"], v["solar_system_id"]),
                    extra,
                );
            }
        }
        Err(err) => push("get_ship_state", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 2. get_temperature
    match client.call("get_temperature", json!({})).await {
        Ok(v) => {
            let ext = v["external"].as_f64();
            let int = v["internal"].as_f64();
            let ov = v["overheat_at"].as_f64();
            if ext.is_none() || int.is_none() || ov.is_none() {
                push(
                    "get_temperature",
                    "FAIL",
                    format!("missing numeric external/internal/overheat_at in {v}"),
                    Vec::new(),
                );
            } else {
                push(
                    "get_temperature",
                    "PASS",
                    format!(
                        "external={:.1} K internal={:.1} K overheat_at={:.1} K",
                        ext.unwrap_or(0.0),
                        int.unwrap_or(0.0),
                        ov.unwrap_or(0.0)
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_temperature", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 3. get_vitals (also catches renamed shell-effect keys like `feralization`)
    match client.call("get_vitals", json!({})).await {
        Ok(v) => {
            let mut missing = Vec::new();
            if v["capacitor"].as_f64().is_none() {
                missing.push("capacitor");
            }
            if v["fuel"].as_f64().is_none() {
                missing.push("fuel");
            }
            if v["hull_damage"].as_f64().is_none() && v["hull_hp"].as_f64().is_none() {
                missing.push("hull_damage/hull_hp");
            }
            let mut unknown_effects = Vec::new();
            for eff in v["effects"].as_array().into_iter().flatten() {
                if let Some(k) = eff["key"].as_str() {
                    let lower = k.to_ascii_lowercase();
                    if !matches!(
                        lower.as_str(),
                        "heat"
                            | "overheat"
                            | "overheating"
                            | "thermal"
                            | "temporal_drift"
                            | "strain"
                            | "feralization"
                            | "corruption"
                    ) {
                        unknown_effects.push(k.to_owned());
                    }
                }
            }
            unknown_effects.sort();
            unknown_effects.dedup();
            if !missing.is_empty() {
                push(
                    "get_vitals",
                    "FAIL",
                    format!("missing required field(s): {}", missing.join(", ")),
                    unknown_effects,
                );
            } else if !unknown_effects.is_empty() {
                push(
                    "get_vitals",
                    "WARN",
                    format!(
                        "unrecognized vitals effect key(s): {}",
                        unknown_effects.join(", ")
                    ),
                    unknown_effects,
                );
            } else {
                push(
                    "get_vitals",
                    "PASS",
                    format!(
                        "cap={:.1}/{:.1} fuel={:.1} effects={}",
                        v["capacitor"].as_f64().unwrap_or(0.0),
                        v["capacitor_capacity"].as_f64().unwrap_or(0.0),
                        v["fuel"].as_f64().unwrap_or(0.0),
                        v["effects"].as_array().map_or(0, Vec::len)
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_vitals", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 4. get_shell_status
    match client.call("get_shell_status", json!({})).await {
        Ok(v) => {
            let pts = v["shell_points"].as_f64().or_else(|| v["points"].as_f64());
            let cap = v["shell_points_cap"]
                .as_f64()
                .or_else(|| v["points_cap"].as_f64())
                .or_else(|| v["cap"].as_f64());
            if pts.is_none() || cap.is_none() {
                push(
                    "get_shell_status",
                    "FAIL",
                    format!("missing shell_points/cap in {v}"),
                    Vec::new(),
                );
            } else {
                push(
                    "get_shell_status",
                    "PASS",
                    format!(
                        "points={:.1}/{:.1}",
                        pts.unwrap_or(0.0),
                        cap.unwrap_or(0.0)
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_shell_status", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 5. list_modules
    match client.call("list_modules", json!({})).await {
        Ok(v) => {
            if v["modules"].as_array().is_none() {
                push(
                    "list_modules",
                    "FAIL",
                    "missing `modules` array".into(),
                    Vec::new(),
                );
            } else {
                let parsed = ghost_world::wire::parse_fitted_modules(&v);
                push(
                    "list_modules",
                    "PASS",
                    format!(
                        "modules={} leap={} boosters={} cast_gear={} beam={}",
                        v["modules"].as_array().map_or(0, Vec::len),
                        parsed.has_online_leap,
                        parsed.online_boosters,
                        parsed.has_casting_gear,
                        parsed.laser_module_id.is_some()
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_modules", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 6. list_abilities
    match client.call("list_abilities", json!({})).await {
        Ok(v) => {
            let parsed = ghost_world::wire::parse_abilities(&v);
            if v["ship_powered"].as_bool().is_none()
                && v["modules"].as_array().is_none()
                && v["abilities"].as_array().is_none()
            {
                push(
                    "list_abilities",
                    "FAIL",
                    "missing ship_powered and modules/abilities arrays".into(),
                    Vec::new(),
                );
            } else {
                push(
                    "list_abilities",
                    "PASS",
                    format!(
                        "ship_powered={:?} leap_id={}",
                        parsed.ship_powered,
                        parsed.leap_module_id.is_some()
                    ),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_abilities", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 7. list_ships
    match client.call("list_ships", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["ships"].as_array() {
                let bad_entries = arr
                    .iter()
                    .filter(|s| {
                        (s["ball_id"].as_u64().is_none() && s["ball_id"].as_str().is_none())
                            || s["distance"].as_f64().is_none()
                    })
                    .count();
                let null_speeds = arr.iter().filter(|s| s["speed"].is_null()).count();
                if bad_entries > 0 {
                    push(
                        "list_ships",
                        "FAIL",
                        format!("{bad_entries}/{} ship entries missing ball_id or distance", arr.len()),
                        Vec::new(),
                    );
                } else {
                    push(
                        "list_ships",
                        "PASS",
                        format!("ships={} (null_speed={null_speeds})", arr.len()),
                        Vec::new(),
                    );
                }
            } else {
                push(
                    "list_ships",
                    "FAIL",
                    "missing `ships` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_ships", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 8. list_cast_targets
    match client.call("list_cast_targets", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["targets"].as_array() {
                let bad_ids = arr
                    .iter()
                    .filter(|t| {
                        t["target_id"].as_u64().is_none()
                            && t["target_id"]
                                .as_str()
                                .and_then(|s| s.parse::<u64>().ok())
                                .is_none()
                    })
                    .count();
                let string_ids = arr.iter().filter(|t| t["target_id"].is_string()).count();
                if bad_ids > 0 {
                    push(
                        "list_cast_targets",
                        "FAIL",
                        format!("{bad_ids}/{} entries have unparseable target_id", arr.len()),
                        Vec::new(),
                    );
                } else {
                    push(
                        "list_cast_targets",
                        "PASS",
                        format!("targets={} (string_ids={string_ids})", arr.len()),
                        Vec::new(),
                    );
                }
            } else {
                push(
                    "list_cast_targets",
                    "FAIL",
                    "missing `targets` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_cast_targets", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 9. get_cast_status
    match client.call("get_cast_status", json!({})).await {
        Ok(v) => {
            if let Some(parsed) = ghost_world::cast::parse_cast_status(&v) {
                push(
                    "get_cast_status",
                    "PASS",
                    format!(
                        "plotted={} charging={} aligned={:?} arrival_present={}",
                        parsed.plotted, parsed.charging, parsed.aligned, parsed.arrival_present
                    ),
                    Vec::new(),
                );
            } else {
                push(
                    "get_cast_status",
                    "FAIL",
                    "expected JSON object reply".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("get_cast_status", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 10. list_cargo
    match client.call("list_cargo", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["items"].as_array() {
                push(
                    "list_cargo",
                    "PASS",
                    format!("items={}", arr.len()),
                    Vec::new(),
                );
            } else {
                push(
                    "list_cargo",
                    "FAIL",
                    "missing `items` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_cargo", "FAIL", format!("{err:#}"), Vec::new()),
    }

    // 11. list_industry
    match client.call("list_industry", json!({})).await {
        Ok(v) => {
            if let Some(arr) = v["modules"].as_array() {
                push(
                    "list_industry",
                    "PASS",
                    format!("modules={}", arr.len()),
                    Vec::new(),
                );
            } else {
                push(
                    "list_industry",
                    "FAIL",
                    "missing `modules` array".into(),
                    Vec::new(),
                );
            }
        }
        Err(err) => push("list_industry", "FAIL", format!("{err:#}"), Vec::new()),
    }

    let pass_count = checks.iter().filter(|c| c.status == "PASS").count();
    let warn_count = checks.iter().filter(|c| c.status == "WARN").count();
    let fail_count = checks.iter().filter(|c| c.status == "FAIL").count();
    LiveWireProbeReport {
        ok: fail_count == 0,
        pass_count,
        warn_count,
        fail_count,
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn wire_replay_catches_catalog_violations_and_verifies_clean_combat_escape() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_wire_replay_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("watch.ndjson");
        let mut f = File::create(&log_path).unwrap();

        let records = vec![
            json!({"v":1,"seq":1,"ts_ms":1000,"src":"gmind-daemon","kind":"meta","name":"start","payload":{"character_id":1000001}}),
            json!({"v":1,"seq":2,"ts_ms":1001,"src":"gmind-daemon","kind":"poll","name":"list_modules","args":{},"result":{"modules":[
                {"module_id":1000000000102u64,"type_name":"Leap","online":true},
                {"module_id":1000000000103u64,"type_name":"Leap Booster","online":true},
                {"module_id":1000000000105u64,"type_name":"Torchlighter","online":true},
                {"module_id":1000000000106u64,"type_name":"Cast Torch","online":true}
            ]}}),
            json!({"v":1,"seq":3,"ts_ms":1002,"src":"gmind-daemon","kind":"poll","name":"list_abilities","args":{},"result":{"ship_powered":true,"modules":[]}}),
            json!({"v":1,"seq":4,"ts_ms":1003,"src":"gmind-daemon","kind":"poll","name":"get_temperature","args":{},"result":{"external":2.7,"internal":350.0,"overheat_at":500.0}}),
            json!({"v":1,"seq":5,"ts_ms":1004,"src":"gmind-daemon","kind":"poll","name":"get_shell_status","args":{},"result":{"shell_points":50.0,"shell_points_cap":100.0}}),
            json!({"v":1,"seq":6,"ts_ms":1005,"src":"gmind-daemon","kind":"poll","name":"get_vitals","args":{},"result":{"capacitor":250.0,"capacitor_capacity":257.0,"fuel":1200.0,"fuel_capacity":1500.0,"hull_damage":100.0,"hull_hp":2000.0}}),
            json!({"v":1,"seq":7,"ts_ms":1006,"src":"gmind-daemon","kind":"poll","name":"list_ships","args":{},"result":{"ships":[
                {"ball_id":"9000000000000000011","name":"Frail Mycena","npc":true,"distance":800.0,"speed":60.0,"attacking_me":true,"targeting_me":true},
                {"ball_id":"9000000000000000020","name":"Own Hull","npc":false,"pilot_id":1000001,"distance":2000.0,"speed":0.0,"attacking_me":false,"targeting_me":false}
            ]}}),
            json!({"v":1,"seq":8,"ts_ms":1007,"src":"gmind-daemon","kind":"poll","name":"get_cast_status","args":{},"result":{"arrival":null,"charging":false,"phase":null,"plot":null}}),
            // Deliberate invalid recorded call to verify recorded_catalog_violations triggers.
            json!({"v":1,"seq":9,"ts_ms":1008,"src":"gmind-daemon","kind":"poll","name":"get_beam_state","args":{},"error":"invalid_params"}),
            json!({"v":1,"seq":10,"ts_ms":1009,"src":"gmind-daemon","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"berthed":false,"position":[10000.0,0.0,0.0],"speed":10.0,"solar_system_id":30000001}}),
        ];
        for r in records {
            writeln!(f, "{r}").unwrap();
        }
        drop(f);

        let report = replay_wire_logs(&[log_path], &WireReplayConfig::default()).unwrap();
        assert_eq!(report.ticks_evaluated, 1);
        assert_eq!(report.detected_self_character_id, Some(1000001));
        assert!(report.decoder_anomalies.is_empty(), "{:?}", report.decoder_anomalies);
        assert!(report.behavioral_findings.is_empty(), "{:?}", report.behavioral_findings);
        assert!(report.emitted_catalog_violations.is_empty());
        assert_eq!(report.recorded_catalog_violations.len(), 1);
        assert_eq!(report.rpc_errors.len(), 1);
        assert_eq!(report.escape_commands_proposed.get("EscapeCast"), Some(&1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn live_wire_probe_passes_on_3871971_shapes_and_flags_patch_day_drift() {
        let mut ok_client = gmind_client::MockClient::new();
        ok_client.set_default(
            "get_ship_state",
            json!({"ball_id":"9000000000000000001","in_space":true,"position":[1000.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}),
        );
        ok_client.set_default(
            "get_temperature",
            json!({"external":2.7,"internal":80.0,"overheat_at":500.0}),
        );
        ok_client.set_default(
            "get_vitals",
            json!({"capacitor":250.0,"capacitor_capacity":257.0,"fuel":1200.0,"hull_damage":0.0,"effects":[{"key":"feralization","name":"Corruption","grace":0.0,"armed":false,"triggered":false}]}),
        );
        ok_client.set_default(
            "get_shell_status",
            json!({"shell_points":10.0,"shell_points_cap":100.0}),
        );
        ok_client.set_default(
            "list_modules",
            json!({"modules":[{"module_id":101,"type_name":"Leap","online":true}]}),
        );
        ok_client.set_default(
            "list_abilities",
            json!({"ship_powered":true,"modules":[]}),
        );
        ok_client.set_default(
            "list_ships",
            json!({"ships":[{"ball_id":"9000000000000000010","distance":1500.0,"speed":null}]}),
        );
        ok_client.set_default(
            "list_cast_targets",
            json!({"targets":[{"kind":"site","name":"D.XVB.M81","target_id":60006246,"distance":1.0e11},{"kind":"site","name":"Cluster","target_id":"9000000000000000074","distance":2.0e11}]}),
        );
        ok_client.set_default(
            "get_cast_status",
            json!({"arrival":null,"charging":false,"phase":null,"plot":null}),
        );
        ok_client.set_default("list_cargo", json!({"items":[]}));
        ok_client.set_default("list_industry", json!({"modules":[]}));

        let report = probe_live_wire_schema(&mut ok_client).await;
        assert!(report.ok, "{report:?}");
        assert_eq!(report.fail_count, 0);
        assert_eq!(report.warn_count, 0);
        assert_eq!(report.pass_count, 11);

        // Simulate patch-day schema drift: renamed effect key + missing external temp + bad modules.
        ok_client.set_default("get_temperature", json!({"internal":80.0}));
        ok_client.set_default(
            "get_vitals",
            json!({"capacitor":250.0,"fuel":1200.0,"hull_damage":0.0,"effects":[{"key":"void_rot","grace":0.2}]}),
        );
        ok_client.set_default("list_modules", json!({"fitted":[]}));
        let drifted = probe_live_wire_schema(&mut ok_client).await;
        assert!(!drifted.ok);
        assert_eq!(drifted.fail_count, 2);
        assert_eq!(drifted.warn_count, 1);
        assert!(drifted
            .checks
            .iter()
            .any(|c| c.endpoint == "get_vitals" && c.unknown_keys == vec!["void_rot"]));
    }

    #[test]
    fn a_replay_lists_each_visit_by_other_players_with_the_verdict_on_its_worst_moment() {
        let poll = |ts_ms: u64, name: &str, result: Value| {
            json!({"v": 1, "seq": ts_ms, "ts_ms": ts_ms, "src": "gmind-daemon", "kind": "poll",
                "name": name, "args": {}, "result": result})
        };
        let look = |ts_ms: u64, around: &[(&str, f64)], attacks: bool| {
            let ship = |(name, distance): &(&str, f64)| {
                let mut ship = json!({"ball_id": name, "pilot_name": name, "npc": false, "distance": distance,
                    "attacking_me": attacks});
                if *name == "Husk" {
                    // A raider. From 600 s on the game no longer tells so.
                    let told = ts_ms < 600_000;
                    (ship["type_name"], ship["npc"]) = (json!(if told { name } else { "" }), json!(told));
                    (ship["pilot_name"], ship["pilot_id"]) = (Value::Null, Value::Null);
                }
                ship
            };
            let ships: Vec<Value> = around.iter().map(ship).collect();
            let at_rest = json!({"ball_id": "self", "in_space": true, "position": [0.0, 0.0, 0.0],
                "speed": 0.0, "solar_system_id": 30_000_001});
            [poll(ts_ms - 1, "list_ships", json!({"ships": ships})), poll(ts_ms, "get_ship_state", at_rest)]
        };
        let leap = json!({"ship_powered": true, "modules": [
            {"module_id": 102, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "usable": true}
            ]},
            {"module_id": 103, "name": "Leap Twin Booster", "online": true, "abilities": []},
            {"module_id": 104, "name": "Leap Twin Booster", "online": true, "abilities": []}
        ]});
        let bare = json!({"ship_powered": true, "modules": [{"module_id": 101, "name": "Thruster"}]});
        let temperature = json!({"external": 2.7, "internal": 80.0, "overheat_at": 500.0});
        let vitals = json!({"capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 1_200.0,
            "hull_damage": 0.0, "hull_hp": 2_100.0});
        let records = [
            vec![poll(1, "get_temperature", temperature), poll(2, "get_vitals", vitals)],
            look(1_000, &[("Early", 3_000.0)], false).to_vec(),
            vec![poll(5_000, "list_abilities", leap)],
            vec![poll(5_001, "get_dock_status", json!({"docked": false, "docking_mode": false}))],
            look(190_000, &[("Too Far", 200_000.0)], false).to_vec(),
            look(200_000, &[("First", 3_000.0)], false).to_vec(),
            look(260_000, &[("Third", 5_000.0), ("First", 3_000.0), ("Second", 4_000.0)], false).to_vec(),
            look(380_000, &[("First", 3_000.0)], false).to_vec(),
            look(500_001, &[("Raider", 3_000.0)], true).to_vec(),
            look(510_000, &[("Raider", 90_000.0)], true).to_vec(),
            look(599_000, &[("Husk", 3_000.0)], true).to_vec(),
            look(600_000, &[("Husk", 3_000.0)], true).to_vec(),
            vec![poll(700_000, "list_abilities", bare)],
            look(710_000, &[("Last", 3_000.0)], false).to_vec(),
        ];
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("visits.ndjson");
        let lines: Vec<String> = records.concat().iter().map(Value::to_string).collect();
        std::fs::write(&log, lines.join("\n")).unwrap();

        let report = replay_wire_logs(&[log], &WireReplayConfig::default()).unwrap();
        let told: Vec<_> = report
            .player_visits
            .iter()
            .map(|v| {
                let names: Vec<&str> = v.worst.attackers.iter().map(|a| a.name.as_str()).collect();
                assert_eq!((v.file.as_str(), v.stranded), ("visits.ndjson", names == ["Last"]));
                assert_eq!(v.leap_assumed, matches!(names[..], ["Early"] | ["Last"]));
                (v.start_ts_ms, v.end_ts_ms, v.leaves, names.join(" "), v.attacked_by.as_deref())
            })
            .collect();
        // The slower Leap that is assumed for the first one gets the ship away later.
        assert_eq!(told, [
            (1_000, 1_000, true, "Early".into(), None),
            (200_000, 380_000, true, "First Second Third".into(), None),
            (500_001, 510_000, false, "Raider".into(), Some("Raider")),
            (710_000, 710_000, false, "Last".into(), None),
        ]);
        let chances = report.player_visits.iter().map(|v| v.worst.death_chance);
        let chances: Vec<f64> = chances.collect();
        assert!(chances[1] > 0.5 && (0.01..0.1).contains(&chances[2]), "{chances:?}");
    }

    #[test]
    fn a_replay_tells_where_a_ship_goes_that_has_to_leave() {
        let leap = json!({"ship_powered": true, "modules": [
            {"module_id": 102, "name": "Leap", "online": true, "abilities": [
                {"ability": "activate_effect", "usable": true}
            ]},
            {"module_id": 103, "name": "Leap Twin Booster", "online": true, "abilities": []},
            {"module_id": 104, "name": "Leap Twin Booster", "online": true, "abilities": []}
        ]});
        let names = ["First", "Second", "Third"];
        let around = |attacks: bool| {
            let ship = |name| json!({"ball_id": name, "pilot_name": name, "npc": false, "distance": 14_000.0,
                "attacking_me": attacks});
            poll("list_ships", json!({"ships": names.map(ship)}))
        };
        let way = |id: &str, x: f64, left_m: f64, radius_m: f64| {
            let way = json!({"direction": [x, 0.0, 0.0], "centre_distance": left_m, "distance": left_m - radius_m});
            ("poll", "get_direction", json!({"args": {"ball_id": id}, "result": way}))
        };
        let search = |rock: &str| ("decision", "harvest_search", json!({"payload": {"selected_ball_id": rock}}));
        // The players are on one side of the ship, 14 km away. One rock is on that side, the other is not.
        let told = |rock: &str, records: Vec<Record>, attacks: bool| {
            let start = alone_in_shade().into_iter().chain([
                hull_damage(0.0),
                poll("list_abilities", leap.clone()),
                poll("get_dock_status", json!({"docked": false, "docking_mode": false})),
                look_from(1),
                way("near them", 1.0, 5_000.0, 500.0),
                way("behind us", -1.0, 5_000.0, 500.0),
                search(rock),
                around(attacks),
                look_from(1),
            ]);
            let players = names.map(|name| way(name, 1.0, 14_000.0, 0.0));
            let mut report = replayed(start.chain(records).chain(players).chain([look_from(1)]), 1..);
            assert_eq!((report.player_visits.len(), report.player_visits[0].leaves), (1, true));
            report.player_visits.remove(0)
        };
        let visit = told("behind us", vec![], false);
        assert!((50_000.0..300_000.0).contains(&visit.aside_m.unwrap()), "{visit:?}");
        let danger = visit.beside_rock.unwrap();
        assert!(!danger.must_leave() && (danger.attackers[0].distance_m - 21_900.0).abs() < 1.0, "{danger:?}");
        let danger = told("near them", vec![], false).beside_rock.unwrap();
        assert!(danger.must_leave() && (danger.attackers[0].distance_m - 11_900.0).abs() < 1.0, "{danger:?}");
        // It has nothing to go on with after the mission, and leaves the area when they attack.
        let done = ("decision", "mission_done", json!({"payload": {}}));
        assert_eq!(told("behind us", vec![done], false).beside_rock, None);
        assert_eq!(told("behind us", vec![], true).aside_m, None);
    }

    type Record = (&'static str, &'static str, Value);

    fn poll(name: &'static str, result: Value) -> Record {
        ("poll", name, json!({"result": result}))
    }

    fn event(name: &'static str, payload: Value) -> Record {
        ("event", name, json!({"payload": payload}))
    }

    fn hull_damage(damage: f64) -> Record {
        poll("get_vitals", json!({"capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 1_200.0,
            "hull_damage": damage, "hull_hp": 2_100.0}))
    }

    #[test]
    fn a_replay_counts_with_how_fast_each_ship_turns() {
        let turns_by = |state: &RollingWireState| {
            let none = json!({});
            let snap = snapshot_from_values(&none, &none, &none, &none, &none, &SafetyLimits::default());
            build_replay_world_state(state, &snap, &LocalOverlay::default(), None).ws.turn_radius_m
        };
        let mut state = RollingWireState { turn_radius_m: Some(26.65), ..Default::default() };
        for (ship_item_id, radius_m) in [(1, 26.65), (1, 26.65), (2, 8.03)] {
            state.set_ship(&json!({"ship_item_id": ship_item_id}));
            assert_eq!(turns_by(&state), radius_m, "ship {ship_item_id}");
        }
    }

    /// A ship that rests alone in shade, as the first records of a log tell it.
    fn alone_in_shade() -> [Record; 2] {
        let cold = json!({"external": 2.7, "internal": 80.0, "overheat_at": 500.0});
        [poll("get_temperature", cold), poll("list_ships", json!({"ships": []}))]
    }

    fn look_from(ship_item_id: u64) -> Record {
        poll("get_ship_state", json!({"ball_id": "self", "ship_item_id": ship_item_id, "in_space": true,
            "position": [0.0, 0.0, 0.0], "speed": 0.0, "solar_system_id": 30_000_001}))
    }

    /// The report on a log with these records, one at each of these seconds.
    fn replayed(
        records: impl IntoIterator<Item = Record>,
        times: impl IntoIterator<Item = u64>,
    ) -> WireReplayReport {
        replayed_by(&WireReplayConfig::default(), records, times)
    }

    fn replayed_by(
        config: &WireReplayConfig,
        records: impl IntoIterator<Item = Record>,
        times: impl IntoIterator<Item = u64>,
    ) -> WireReplayReport {
        let lines = records.into_iter().zip(times).map(|((kind, name, mut record), at)| {
            record["v"] = json!(1);
            (record["seq"], record["ts_ms"]) = (json!(at), json!(at * 1_000));
            (record["kind"], record["name"]) = (json!(kind), json!(name));
            if record["args"].is_null() {
                record["args"] = json!({});
            }
            record.to_string()
        });
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("records.ndjson");
        std::fs::write(&log, lines.collect::<Vec<_>>().join("\n")).unwrap();
        replay_wire_logs(&[log], config).unwrap()
    }

    #[test]
    fn a_replay_tells_when_the_ship_would_leave_a_stronger_one_on_sight() {
        let ships = json!({"Hammer": {"loss_as_flown": 0.4}, "Feather": {"loss_as_flown": 0.02}});
        let ships = serde_json::from_value(ships).unwrap();
        let policy = Arc::new(DuelPolicy { ships, ..DuelPolicy::clone(&test_duel_policy()) });
        let config = WireReplayConfig { duel_policy: Some(policy), ..WireReplayConfig::default() };
        let gear = ["Torchlighter", "Cast Torch"].map(|name| json!({"name": name, "online": true}));
        for (name, loss) in [("Hammer", Some(0.4)), ("Feather", None)] {
            let ship = json!({"ball_id": "s-1", "npc": false, "name": name, "pilot_name": "Smith", "pilot_id": 7,
                "type_name": "Assembly", "distance": 900_000.0});
            let ships = poll("list_ships", json!({"ships": [ship]}));
            let records = alone_in_shade().into_iter().chain([
                hull_damage(0.0),
                poll("list_modules", json!({"modules": gear})),
                poll("list_abilities", json!({"ship_powered": true, "modules": gear})),
                poll("get_dock_status", json!({"docked": false, "docking_mode": false})),
                look_from(1),
                ships,
                look_from(1),
            ]);
            let report = replayed_by(&config, records, 1..);
            let visits: Vec<_> = report.player_visits.iter().map(|visit| (visit.loss, visit.leaves)).collect();
            assert_eq!(visits, loss.map(|loss| (Some(loss), true)).into_iter().collect::<Vec<_>>(), "{name}");
            let left = report.escape_commands_proposed.contains_key("EscapeCast");
            assert_eq!(left, loss.is_some(), "{name}: {:?}", report.escape_commands_proposed);
        }
    }

    #[test]
    fn a_replay_does_not_take_the_damage_of_another_ship_for_a_hit() {
        let (worn, sound) = (|| look_from(1), || look_from(2));
        let records = alone_in_shade().into_iter().chain([
            hull_damage(65.3),
            worn(),
            sound(),
            hull_damage(0.0),
            sound(),
            worn(),
            hull_damage(65.3),
            worn(),
            worn(),
            hull_damage(90.0),
            worn(),
        ]);
        let report = replayed(records, 1..);
        assert_eq!(report.ticks_evaluated, 5);
        assert_eq!(report.escape_ticks_by_contact, BTreeMap::from([("Hit".to_owned(), 1)]));
    }

    #[test]
    fn a_replay_sees_an_attack_until_the_cast_away_from_it_arrives_or_it_is_long_over() {
        for (outcome, attacked_ticks) in [("arrived", 1), ("broke", 4)] {
            let look = || look_from(1);
            let hit = json!({"kind": "combat", "text": "30 from Frail Mycena - Penetrates"});
            let records = alone_in_shade().into_iter().chain([
                hull_damage(0.0),
                look(),
                event("game_message", hit.clone()),
                hull_damage(16.1),
                look(),
                event("locked_by", json!({})),
                event("game_message", hit),
                event("cast_arrived", json!({"outcome": outcome})),
                look(),
                hull_damage(65.3),
                look(),
                look(),
                // More than 60 s after the last hit.
                look(),
            ]);
            let report = replayed(records, (1..15).chain([80]));
            assert_eq!(report.ticks_evaluated, 6);
            let attacked = BTreeMap::from([("Hit".to_owned(), attacked_ticks)]);
            assert_eq!(report.escape_ticks_by_contact, attacked, "{outcome}");
        }
    }

    #[test]
    fn a_replay_weighs_an_attack_by_how_far_away_the_next_list_shows_the_attacker() {
        // A lock alone counts at one look, as in the daemon.
        for (told, from_near) in [("attacked_by", 2), ("locked_by", 1)] {
            for (km, attacked_ticks) in [(178.5, 0), (99.0, from_near)] {
                let look = || look_from(1);
                let ship = json!({"ball_id": "s-1", "type_name": "", "npc": false, "distance": km * 1_000.0});
                let records = alone_in_shade().into_iter().chain([
                    look(),
                    event(told, json!({"ball_id": "s-1"})),
                    look(),
                    poll("list_ships", json!({"ships": [ship]})),
                    look(),
                    look(),
                ]);
                let report = replayed(records, 1..);
                assert_eq!(report.ticks_evaluated, 4);
                let ticks: u64 = report.escape_ticks_by_contact.values().sum();
                assert_eq!(ticks, attacked_ticks, "{told} from {km} km: {:?}", report.escape_ticks_by_contact);
            }
        }
    }

    fn test_duel_policy() -> Arc<DuelPolicy> {
        let raw = json!({
            "schema": "ghost.duel_policy.v1",
            "generated_utc": "unix:0",
            "valid_until_utc": "unix:1800",
            "us_pilot": "TestPilot",
            "us_hull_hp": 2100.0,
            "us_weapon_range_m": 45000.0,
            "us_leap_speed_mps": 2078.0,
            "lens_model": {
                "m_lens_reference_dps": 46.6,
                "m_lens_reference_hit": 24.5,
                "lens_dps_ratio": {
                    "m-lens": 1.0,
                    "radiantium": 1.768421,
                    "luminalis": 2.084211,
                    "gravionite": 2.4,
                    "eclipsite": 2.768421
                },
                "prior": {
                    "m-lens": 0.85,
                    "radiantium": 0.05,
                    "luminalis": 0.05,
                    "gravionite": 0.03,
                    "eclipsite": 0.02
                }
            },
            "default_unknown": {
                "win_p10": 0.15,
                "lose_p90": 0.75,
                "retreat_hp_frac": 0.40
            },
            "pilots": {
                "Raider Alpha": {
                    "win_p10": 0.94,
                    "lose_p90": 0.02,
                    "lens_prior": {
                        "m-lens": 0.90,
                        "radiantium": 0.04,
                        "luminalis": 0.03,
                        "gravionite": 0.02,
                        "eclipsite": 0.01
                    },
                    "by_lens": {
                        "m-lens": { "win_p10": 0.96, "lose_p90": 0.01, "gate_pass": true },
                        "radiantium": { "win_p10": 0.70, "lose_p90": 0.20, "gate_pass": false },
                        "luminalis": { "win_p10": 0.55, "lose_p90": 0.32, "gate_pass": false },
                        "gravionite": { "win_p10": 0.35, "lose_p90": 0.50, "gate_pass": false },
                        "eclipsite": { "win_p10": 0.15, "lose_p90": 0.75, "gate_pass": false }
                    },
                    "recommended_fight_min_m": 15000.0,
                    "recommended_fight_max_m": 42000.0,
                    "retreat_hp_frac": 0.40,
                    "range_policy": [
                        { "max_range_m": 15000.0, "action": "open_range", "lose_p90": 0.02, "leave_lose_p90": 0.30 },
                        { "max_range_m": 42000.0, "action": "hold_fire", "lose_p90": 0.01, "leave_lose_p90": 0.05 }
                    ]
                },
                "Raider Heavy": {
                    "win_p10": 0.20,
                    "lose_p90": 0.65,
                    "retreat_hp_frac": 0.40,
                    "range_policy": [
                        { "max_range_m": 15000.0, "action": "escape", "lose_p90": 0.65, "leave_lose_p90": 0.30 }
                    ]
                }
            }
        });
        Arc::new(DuelPolicy::from_json_str(&raw.to_string()).unwrap())
    }

    #[test]
    fn wire_replay_evaluates_legacy_fight_logs_without_shell_or_vitals_and_attributes_some_object() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_legacy_fight_replay_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("legacy-fight.ndjson");
        let mut f = File::create(&log_path).unwrap();

        // Mirrors legacy ghost-guard fight logs: meta/hull_show_info, get_temperature, list_ships
        // (with attacking_me=false), event/game_message ("Some object" + bracketed "[Assembly]"),
        // event/hull_low, and NO get_shell_status / get_vitals / list_modules.
        let records = [
            json!({"kind":"meta","name":"hull_show_info","type_id":95968,"result":{"attributes":[{"attribute_id":9,"name":"HP","value":"2,100 HP"},{"attribute_id":5633,"name":"Fuel Capacity","value":"1,498.4 units"}]}}),
            json!({"v":1,"seq":10,"ts_ms":10_000,"src":"ghost-guard","kind":"poll","name":"get_temperature","args":{},"result":{"external":2.7,"internal":80.0,"overheat_at":500.0}}),
            json!({"v":1,"seq":11,"ts_ms":10_100,"src":"ghost-guard","kind":"poll","name":"list_ships","args":{},"result":{"ships":[{"ball_id":"9000000000000000099","name":"Assembly #AA-0001","npc":false,"pilot_id":2000001,"pilot_name":"Raider Heavy","distance":3_400.0,"attacking_me":false,"targeting_me":false}]}}),
            json!({"v":1,"seq":12,"ts_ms":10_200,"src":"ghost-guard","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"position":[1000.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}}),
            json!({"v":1,"seq":13,"ts_ms":10_500,"src":"ghost-guard","kind":"event","name":"game_message","payload":{"kind":"combat","text":"33 from Some object - Cutting Laser - Hits"}}),
            json!({"v":1,"seq":14,"ts_ms":11_100,"src":"ghost-guard","kind":"event","name":"game_message","payload":{"kind":"combat","text":"35 from Some object - Cutting Laser - Hits"}}),
            json!({"v":1,"seq":15,"ts_ms":11_200,"src":"ghost-guard","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"position":[1000.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}}),
            json!({"v":1,"seq":16,"ts_ms":12_000,"src":"ghost-guard","kind":"event","name":"hull_low","payload":{"hull":1240.0,"hull_max":2100.0}}),
            json!({"v":1,"seq":17,"ts_ms":12_200,"src":"ghost-guard","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"position":[1000.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}}),
        ];
        for r in records {
            writeln!(f, "{r}").unwrap();
        }
        drop(f);

        let report = replay_wire_logs(
            &[log_path],
            &WireReplayConfig {
                duel_policy: Some(test_duel_policy()),
                when_attacked: WhenAttacked::Defend,
                ..WireReplayConfig::default()
            },
        )
        .unwrap();
        assert_eq!(report.ticks_evaluated, 3, "legacy logs without shell/vitals must evaluate ticks");
        assert_eq!(report.envelope_issues, 0, "meta/hull_show_info must not count as envelope issue");
        assert!(report.behavioral_findings.is_empty(), "{:?}", report.behavioral_findings);
        let fv = report.fight_validation.expect("fight_validation must be populated");
        assert!(fv.synthetic_vitals_used);
        assert!(fv.synthetic_fit_from_policy);
        assert_eq!(fv.combat_hits_taken, 2);
        assert_eq!(fv.cutting_laser_hits_taken, 2);
        assert_eq!(fv.first_combat_hit_ts_ms, Some(10_500));
        // FCU 15 km pre-hit guard: Raider Heavy at 3.4 km at ts=10_200 triggers Leap escape
        // BEFORE hit #1 lands at ts=10_500 -> 0 ms post-hit response latency.
        assert_eq!(fv.first_response_latency_ms, Some(0));
        assert!(fv.attackers_seen.iter().any(|a| a == "Raider Heavy"), "{:?}", fv.attackers_seen);
        assert_eq!(fv.final_gate_verdict.as_deref(), Some("escape"));
        assert!(
            fv.actions_proposed.contains_key("FlyToPoint(leap)"),
            "heavy attacker must trigger Leap escape: {:?}",
            fv.actions_proposed
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wire_replay_defence_opens_range_engages_and_flips_to_escape_on_eclipsite_hit() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_duel_eclipsite_flip_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("duel-flip.ndjson");
        let mut f = File::create(&log_path).unwrap();

        let records = [
            json!({"v":1,"seq":1,"ts_ms":1000,"src":"gmind-daemon","kind":"meta","name":"start","payload":{"character_id":1000001}}),
            json!({"v":1,"seq":2,"ts_ms":1001,"src":"gmind-daemon","kind":"poll","name":"list_modules","args":{},"result":{"modules":[
                {"module_id":101,"type_name":"Leap","online":true},
                {"module_id":102,"type_name":"Leap Booster","online":true},
                {"module_id":103,"type_name":"Leap Booster","online":true},
                {"module_id":104,"type_name":"Railgun","online":true},
                {"module_id":105,"type_name":"Torchlighter","online":true},
                {"module_id":106,"type_name":"Cast Torch","online":true}
            ]}}),
            json!({"v":1,"seq":3,"ts_ms":1002,"src":"gmind-daemon","kind":"poll","name":"list_abilities","args":{},"result":{"ship_powered":true,"modules":[
                {"module_id":104,"abilities":[{"ability":"activate_effect","commands":["activate_module"],"usable":true}]}
            ]}}),
            json!({"v":1,"seq":4,"ts_ms":1003,"src":"gmind-daemon","kind":"poll","name":"get_temperature","args":{},"result":{"external":2.7,"internal":120.0,"overheat_at":500.0}}),
            json!({"v":1,"seq":5,"ts_ms":1004,"src":"gmind-daemon","kind":"poll","name":"get_shell_status","args":{},"result":{"shell_points":5.0,"shell_points_cap":100.0}}),
            json!({"v":1,"seq":6,"ts_ms":1005,"src":"gmind-daemon","kind":"poll","name":"get_vitals","args":{},"result":{"capacitor":250.0,"capacitor_capacity":257.0,"fuel":1200.0,"hull_damage":0.0,"hull_hp":2100.0}}),
            // Phase 1: Raider Alpha at 5 km (inside 15 km fight_min) with M-Lens hit -> must Leap-open range (NOT sit inside 12 km or trigger invariant 1)!
            json!({"v":1,"seq":7,"ts_ms":1006,"src":"gmind-daemon","kind":"poll","name":"list_ships","args":{},"result":{"ships":[{"ball_id":"9000000000000000055","pilot_id":3000001,"pilot_name":"Raider Alpha","npc":false,"distance":5_000.0,"attacking_me":true,"targeting_me":true}]}}),
            json!({"v":1,"seq":8,"ts_ms":1007,"src":"gmind-daemon","kind":"event","name":"game_message","payload":{"kind":"combat","text":"26 from Raider Alpha [Assembly] - Cutting Laser - Hits"}}),
            json!({"v":1,"seq":9,"ts_ms":1008,"src":"gmind-daemon","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"position":[0.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}}),
            // Phase 2: Opened range to 22 km -> gate still passes with M-Lens -> must EngageTarget (Railgun)!
            json!({"v":1,"seq":10,"ts_ms":4000,"src":"gmind-daemon","kind":"poll","name":"list_ships","args":{},"result":{"ships":[{"ball_id":"9000000000000000055","pilot_id":3000001,"pilot_name":"Raider Alpha","npc":false,"distance":22_000.0,"attacking_me":true,"targeting_me":true}]}}),
            json!({"v":1,"seq":11,"ts_ms":4100,"src":"gmind-daemon","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"position":[17000.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}}),
            // Phase 3: Surprise Eclipsite hits (85 HP, 90 HP) -> posterior flips gate_pass to false -> escape by Leap!
            json!({"v":1,"seq":12,"ts_ms":5000,"src":"gmind-daemon","kind":"event","name":"game_message","payload":{"kind":"combat","text":"85 from Raider Alpha [Assembly] - Cutting Laser - Hits"}}),
            json!({"v":1,"seq":13,"ts_ms":5600,"src":"gmind-daemon","kind":"event","name":"game_message","payload":{"kind":"combat","text":"90 from Raider Alpha [Assembly] - Cutting Laser - Hits"}}),
            json!({"v":1,"seq":14,"ts_ms":5800,"src":"gmind-daemon","kind":"poll","name":"get_ship_state","args":{},"result":{"ball_id":"9000000000000000001","in_space":true,"position":[17000.0,0.0,0.0],"speed":0.0,"solar_system_id":30000001}}),
        ];
        for r in records {
            writeln!(f, "{r}").unwrap();
        }
        drop(f);

        // When the ship leaves when attacked (the default): never emits EngageTarget, always escapes!
        let esc_only = replay_wire_logs(
            std::slice::from_ref(&log_path),
            &WireReplayConfig {
                duel_policy: Some(test_duel_policy()),
                when_attacked: WhenAttacked::Leave,
                ..WireReplayConfig::default()
            },
        )
        .unwrap();
        assert!(!esc_only.escape_commands_proposed.contains_key("EngageTarget"));
        assert!(esc_only.behavioral_findings.is_empty(), "{:?}", esc_only.behavioral_findings);

        // The same when it defends itself, once the policy's end has come: 4 s, between the first hit and
        // the look from 22 km.
        let past = DuelPolicy {
            valid_until_utc: Some("unix:4".into()),
            ..DuelPolicy::clone(&test_duel_policy())
        };
        let refused = replay_wire_logs(
            std::slice::from_ref(&log_path),
            &WireReplayConfig {
                duel_policy: Some(Arc::new(past)),
                when_attacked: WhenAttacked::Defend,
                ..WireReplayConfig::default()
            },
        )
        .unwrap();
        assert!(!refused.escape_commands_proposed.contains_key("EngageTarget"));
        let gates = refused.fight_validation.unwrap().lens_posterior_progression;
        assert_eq!(gates.first().and_then(|g| g.gate_pass), Some(true), "{gates:?}");
        assert_eq!(gates.last().and_then(|g| g.gate_pass), Some(false), "{gates:?}");

        // The same with a weapon that the pilot aims, which the daemon fires as well.
        let aimed_path = dir.join("duel-aimed.ndjson");
        let aimed = std::fs::read_to_string(&log_path).unwrap().replace("activate_module", "fire_weapon");
        std::fs::write(&aimed_path, aimed).unwrap();
        let aimed = replay_wire_logs(
            &[aimed_path],
            &WireReplayConfig {
                duel_policy: Some(test_duel_policy()),
                when_attacked: WhenAttacked::Defend,
                ..WireReplayConfig::default()
            },
        )
        .unwrap();
        assert!(aimed.escape_commands_proposed.contains_key("EngageTarget"), "{:?}", aimed.escape_commands_proposed);

        // When it defends itself: opens range inside 15 km (FlyToPoint(leap)), engages at 22 km (EngageTarget), then
        // flips to the escape when Eclipsite hits arrive. That Leaps on, as the attacker could reach it during a cast.
        let duel_rep = replay_wire_logs(
            &[log_path],
            &WireReplayConfig {
                duel_policy: Some(test_duel_policy()),
                when_attacked: WhenAttacked::Defend,
                ..WireReplayConfig::default()
            },
        )
        .unwrap();
        assert!(duel_rep.emitted_catalog_violations.is_empty(), "{:?}", duel_rep.emitted_catalog_violations);
        assert!(duel_rep.behavioral_findings.is_empty(), "{:?}", duel_rep.behavioral_findings);
        assert_eq!(duel_rep.escape_commands_proposed.get("FlyToPoint(leap)"), Some(&2));
        assert_eq!(duel_rep.escape_commands_proposed.get("EngageTarget"), Some(&1));
        assert_eq!(duel_rep.escape_commands_proposed.get("EscapeCast"), None);
        let fv = duel_rep.fight_validation.unwrap();
        assert_eq!(fv.final_gate_verdict.as_deref(), Some("escape"));
        assert!(
            fv.lens_posterior_progression.iter().any(|p| p.gate_pass == Some(true))
                && fv.lens_posterior_progression.iter().any(|p| p.gate_pass == Some(false)),
            "progression must record the gate flip from pass -> escape: {:?}",
            fv.lens_posterior_progression
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
