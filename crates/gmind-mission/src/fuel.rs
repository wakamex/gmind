//! Bingo fuel gating, production headroom accounting, and pre-emptive Emergency Printer fuel
//! synthesis (`r300` Field Fuel -> D-Fuel and `r73` Oxidiser from Electrolysis carriers).
//!
//! All personal home coordinates, system IDs, and return-home mission paths stay in local
//! `overlay.toml` under `[fuel]` so the public crate remains completely generic.

use crate::mission::{Mission, parse_mission_doc_file};
use anyhow::{Context, Result};
use ghost_world::shapes::{Vec3, norm, sub};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

/// Emergency Printer recipe ID for Field Fuel (outputs D-Fuel).
pub const RECIPE_FIELD_FUEL_ID: u64 = 300;
/// Emergency Printer recipe ID for Oxidiser (from any Electrolysis carrier).
pub const RECIPE_OXIDISER_ID: u64 = 73;

/// Combustible carrier mass (kg) consumed per `r300` Field Fuel run (single material per input).
pub const FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN: f64 = 100.0;
/// Oxidiser units consumed per `r300` Field Fuel run.
pub const FIELD_FUEL_OXIDISER_PER_RUN: f64 = 9.0;
/// D-Fuel mass (kg) produced per `r300` Field Fuel run.
pub const FIELD_FUEL_OUTPUT_KG_PER_RUN: f64 = 188.58;
/// Maximum runs per `r300` job enforced by the game (`max_runs = 5`).
pub const FIELD_FUEL_MAX_RUNS_PER_JOB: u32 = 5;

/// Electrolysis carrier mass (kg) consumed per `r73` Oxidiser run (single material per input).
pub const OXIDISER_ELECTROLYSIS_KG_PER_RUN: f64 = 1_125.0;
/// Oxidiser units produced per `r73` Oxidiser run.
pub const OXIDISER_OUTPUT_UNITS_PER_RUN: f64 = 100.0;
/// Background cap on runs per `r73` job so pre-emptive prints stay bounded.
pub const OXIDISER_MAX_RUNS_PER_JOB: u32 = 5;

/// Smallest fuel stack (kg) worth passing to `refuel`. The game loads whole kilograms from the stack
/// it is given, so each load can leave a remainder that never goes in on its own.
pub const MIN_LOADABLE_FUEL_STACK_KG: f64 = 1.0;

/// Default per-cast D-Fuel fallback estimate (kg) when no live cast quote is available.
pub const DEFAULT_PER_CAST_FUEL_KG: f64 = 170.0;
/// Default one-escape-cast reserve (kg) held above the trip-home estimate.
pub const DEFAULT_ESCAPE_CAST_RESERVE_KG: f64 = 200.0;
/// Fuel aboard (kg), with what can be made of the hold, below which `reserve_low` is told by default.
pub const DEFAULT_RESERVE_KG: f64 = 2_000.0;
/// Default return casts to reach home when already in `home_system_id` (1 cast to hideout).
pub const DEFAULT_HOME_RETURN_CASTS_IN_HOME: u32 = 1;
/// Default return casts to reach home from an away solar system when not otherwise known.
pub const DEFAULT_HOME_RETURN_CASTS_AWAY: u32 = 4;
/// Multiplier on trip-home estimate below which pre-emptive D-Fuel/Oxidiser printing starts.
pub const PREEMPTIVE_PRINT_TRIGGER_FACTOR: f64 = 1.5;
/// Distance (m) within `home_point` in `home_system_id` considered already at home (0 return casts).
pub const HOME_ARRIVAL_RADIUS_M: f64 = 50_000.0;
/// Cadence for periodic `decision/fuel_headroom` telemetry records in the daemon.
pub const FUEL_HEADROOM_LOG_INTERVAL: Duration = Duration::from_secs(180);

/// Qualifying Combustible input materials for `r300` Field Fuel (`type_id`, `type_name`).
const COMBUSTIBLE_TYPES: &[(u64, &str)] = &[(96697, "Organics"), (96709, "Light Volatiles")];

/// Materials every stack of which qualifies as `r73` Oxidiser input (`type_id`, `type_name`).
/// Salts are left out: the game accepts some stacks and refuses others depending on the ore they
/// were refined from, which `list_cargo` does not show.
const ELECTROLYSIS_TYPES: &[(u64, &str)] = &[
    (96701, "Carbon Dioxide"),
    (96717, "Water"),
    (97997, "Magnetite"),
];

/// Local pilot fuel-safety policy configured in `[fuel]` of `overlay.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuelPolicy {
    /// Home solar system ID (for distinguishing local vs away return-cast counts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_system_id: Option<u64>,
    /// Optional home solar system name (helps `go_home` / `list_known_systems` route lookup).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_system_name: Option<String>,
    /// Optional home coordinate (for example hideout shade point) in `home_system_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_point: Option<Vec3>,
    /// Optional home action queued automatically when bingo fuel refuses an outbound cast:
    /// either `"route"` (built-in route-aware `go_home` from any solar system to `home_system_id`
    /// and `home_point`) or a local mission file path (`.json` / `.gmind`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_mission: Option<String>,
    /// Estimated casts needed to return home from an away solar system (default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_casts_from_away: Option<u32>,
    /// Estimated casts needed to return home within `home_system_id` (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_casts_in_home: Option<u32>,
    /// One emergency escape-cast fuel reserve (kg, default 200 kg).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escape_reserve_kg: Option<f64>,
    /// So much fuel (kg, default 2,000 kg) the ship should have in its tank and its hold, with what can be made of the
    /// hold. `reserve_low` tells once when it has less.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_kg: Option<f64>,
    /// Fallback per-cast fuel estimate (kg, default 170 kg) used when a live quote is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_cast_fuel_kg: Option<f64>,
    /// Enable background pre-emptive `r300` D-Fuel / `r73` Oxidiser printing on Emergency Printer
    /// when ready fuel falls below 1.5x trip-home estimate (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_print_fuel: Option<bool>,
    /// Enforce bingo fuel refusal before committing outbound casts (defaults to `true` whenever
    /// `home_system_id`, `home_point`, or `home_mission` is configured; `false` otherwise unless
    /// explicitly set to `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bingo_enforce: Option<bool>,
}

impl FuelPolicy {
    pub fn effective_per_cast_kg(&self) -> f64 {
        self.per_cast_fuel_kg
            .filter(|v| v.is_finite() && *v > 10.0)
            .unwrap_or(DEFAULT_PER_CAST_FUEL_KG)
    }

    pub fn effective_escape_reserve_kg(&self) -> f64 {
        self.escape_reserve_kg
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_ESCAPE_CAST_RESERVE_KG)
    }

    pub fn effective_reserve_kg(&self) -> f64 {
        self.reserve_kg.unwrap_or(DEFAULT_RESERVE_KG)
    }

    pub fn effective_auto_print(&self) -> bool {
        self.auto_print_fuel.unwrap_or(true)
    }

    /// True when `home_mission = "route"` is configured to run the built-in route-aware `go_home`.
    pub fn uses_route_home(&self) -> bool {
        self.home_mission
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("route"))
    }

    /// The mission of the file that the policy names for the way home. Fails when nothing may fly it, so whoever takes up
    /// the policy asks for it at once and not only when the fuel runs short.
    pub fn load_home_mission(&self) -> Result<Option<Mission>> {
        let Some(path) = self.home_mission.as_deref().filter(|_| !self.uses_route_home()) else { return Ok(None) };
        let mission = parse_mission_doc_file(Path::new(path), &BTreeMap::new());
        let mission = mission.and_then(|mission| mission.check_allow().map(|()| mission));
        mission.map(Some).with_context(|| format!("the home mission {path}"))
    }

    /// True when bingo-fuel enforcement is active (explicitly enabled, or any home setting is
    /// configured and `bingo_enforce` is not explicitly `false`).
    pub fn bingo_enforced(&self) -> bool {
        match self.bingo_enforce {
            Some(v) => v,
            None => {
                self.home_system_id.is_some()
                    || self.home_point.is_some()
                    || self.home_mission.is_some()
            }
        }
    }

    /// True when `pos` in `solar_system_id` is already within `HOME_ARRIVAL_RADIUS_M` of `home_point`.
    pub fn is_at_home_point(&self, solar_system_id: u64, pos: Option<Vec3>) -> bool {
        let Some(hp) = self.home_point else {
            return false;
        };
        if let Some(hsys) = self.home_system_id
            && solar_system_id != 0
            && solar_system_id != hsys
        {
            return false;
        }
        pos.is_some_and(|p| norm(sub(p, hp)) <= HOME_ARRIVAL_RADIUS_M)
    }

    /// Estimates remaining cast legs needed to reach home from `(solar_system_id, pos)`.
    /// When `leaving_via_gate` is true from `home_system_id`, uses `return_casts_from_away`
    /// because the cast is taking the ship out toward another system.
    pub fn estimate_return_casts(
        &self,
        solar_system_id: u64,
        pos: Option<Vec3>,
        leaving_via_gate: bool,
    ) -> u32 {
        let in_home_casts = self
            .return_casts_in_home
            .unwrap_or(DEFAULT_HOME_RETURN_CASTS_IN_HOME);
        let away_casts = self
            .return_casts_from_away
            .unwrap_or(DEFAULT_HOME_RETURN_CASTS_AWAY);
        if let Some(hsys) = self.home_system_id {
            if solar_system_id == hsys {
                if leaving_via_gate {
                    return away_casts;
                }
                if self.is_at_home_point(solar_system_id, pos) {
                    return 0;
                }
                return in_home_casts;
            }
            if solar_system_id != 0 {
                return away_casts;
            }
        } else if self.is_at_home_point(solar_system_id, pos) {
            return 0;
        }
        if leaving_via_gate {
            away_casts
        } else {
            in_home_casts.max(2)
        }
    }
}

/// Recommended background Emergency Printer job when ready fuel is below the pre-emptive trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PreemptivePrintAction {
    /// Start `r300` Field Fuel (`runs` capped at 5).
    StartFieldFuel { runs: u32 },
    /// Start `r73` Oxidiser (`runs` capped at 5) because Oxidiser is the limiter for `r300`.
    StartOxidiser { runs: u32 },
}

impl PreemptivePrintAction {
    pub fn recipe_id(self) -> u64 {
        match self {
            Self::StartFieldFuel { .. } => RECIPE_FIELD_FUEL_ID,
            Self::StartOxidiser { .. } => RECIPE_OXIDISER_ID,
        }
    }

    pub fn runs(self) -> u32 {
        match self {
            Self::StartFieldFuel { runs } | Self::StartOxidiser { runs } => runs,
        }
    }
}

/// Full fuel & production headroom accounting computed from live fuel bays and `list_cargo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FuelHeadroom {
    pub bay_fuel_kg: f64,
    pub cargo_dfuel_kg: f64,
    pub ready_fuel_kg: f64,
    pub oxidiser_units: f64,
    pub combustible_kg: f64,
    pub electrolysis_kg: f64,
    pub combustible_by_type: BTreeMap<String, f64>,
    pub electrolysis_by_type: BTreeMap<String, f64>,
    pub direct_r300_runs: u32,
    pub producible_oxidiser_runs: u32,
    pub total_r300_runs: u32,
    pub producible_direct_dfuel_kg: f64,
    pub producible_dfuel_kg: f64,
    pub total_fuel_kg: f64,
    pub per_cast_kg: f64,
    pub return_casts: u32,
    pub trip_home_kg: f64,
    pub escape_reserve_kg: f64,
    pub bingo_floor_kg: f64,
    pub preemptive_trigger_kg: f64,
    pub ready_casts: f64,
    pub producible_casts: f64,
    pub total_casts: f64,
    pub casts_above_bingo: f64,
    pub below_bingo: bool,
    pub below_preemptive_threshold: bool,
    pub recommended_print: Option<PreemptivePrintAction>,
}

fn match_named_type(
    item: &Value,
    table: &[(u64, &'static str)],
) -> Option<&'static str> {
    let tid = item["type_id"].as_u64();
    let tname = item["type_name"].as_str().unwrap_or("");
    for &(id, canonical) in table {
        if tid == Some(id) || tname.eq_ignore_ascii_case(canonical) {
            return Some(canonical);
        }
    }
    None
}

fn is_fuel_cargo_item(item: &Value) -> bool {
    if item["is_fuel"].as_bool() == Some(true) {
        return true;
    }
    if matches!(item["type_id"].as_u64(), Some(98666 | 98667)) {
        return true;
    }
    item["type_name"]
        .as_str()
        .is_some_and(|n| n.to_ascii_lowercase().contains("fuel"))
}

fn is_oxidiser_item(item: &Value) -> bool {
    item["type_id"].as_u64() == Some(98215)
        || item["type_name"]
            .as_str()
            .is_some_and(|n| n.eq_ignore_ascii_case("Oxidiser"))
}

/// Computes ready + producible D-Fuel headroom from live fuel bay mass (`bay_fuel_kg`) and
/// `list_cargo` JSON, strictly enforcing single-material-per-input rules for `r300` (100 kg
/// Combustible + 9 Oxidiser -> 188.58 kg D-Fuel) and `r73` (1,125 kg Electrolysis -> 100 Oxidiser).
pub fn compute_fuel_headroom(
    bay_fuel_kg: f64,
    cargo: Option<&Value>,
    per_cast_kg: f64,
    return_casts: u32,
    escape_reserve_kg: f64,
) -> FuelHeadroom {
    let bay_fuel_kg = bay_fuel_kg.max(0.0);
    let per_cast_kg = per_cast_kg.max(10.0);
    let escape_reserve_kg = escape_reserve_kg.max(0.0);

    let mut cargo_dfuel_kg = 0.0;
    let mut oxidiser_units = 0.0;
    let mut combustible_by_type: BTreeMap<String, f64> = BTreeMap::new();
    let mut electrolysis_by_type: BTreeMap<String, f64> = BTreeMap::new();

    if let Some(cargo_val) = cargo {
        for item in cargo_val["items"].as_array().into_iter().flatten() {
            let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0);
            if qty <= 0.0 {
                continue;
            }
            if is_fuel_cargo_item(item) {
                cargo_dfuel_kg += qty;
            } else if is_oxidiser_item(item) {
                oxidiser_units += qty;
            } else if let Some(cname) = match_named_type(item, COMBUSTIBLE_TYPES) {
                *combustible_by_type.entry(cname.to_owned()).or_insert(0.0) += qty;
            } else if let Some(ename) = match_named_type(item, ELECTROLYSIS_TYPES) {
                *electrolysis_by_type.entry(ename.to_owned()).or_insert(0.0) += qty;
            }
        }
    }

    let combustible_kg: f64 = combustible_by_type.values().sum();
    let electrolysis_kg: f64 = electrolysis_by_type.values().sum();

    // One material per input: sum integer runs available per distinct material type, and track the
    // largest single-job run count (capped at 5) from any one material type.
    let mut combustible_total_runs = 0u32;
    let mut combustible_max_job_runs = 0u32;
    for &qty in combustible_by_type.values() {
        let runs = (qty / FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN).floor().max(0.0) as u32;
        combustible_total_runs = combustible_total_runs.saturating_add(runs);
        combustible_max_job_runs = combustible_max_job_runs.max(runs);
    }

    let mut electrolysis_total_runs = 0u32;
    let mut electrolysis_max_job_runs = 0u32;
    for &qty in electrolysis_by_type.values() {
        let runs = (qty / OXIDISER_ELECTROLYSIS_KG_PER_RUN).floor().max(0.0) as u32;
        electrolysis_total_runs = electrolysis_total_runs.saturating_add(runs);
        electrolysis_max_job_runs = electrolysis_max_job_runs.max(runs);
    }

    let oxidiser_direct_runs = (oxidiser_units / FIELD_FUEL_OXIDISER_PER_RUN)
        .floor()
        .max(0.0) as u32;
    let direct_r300_runs = oxidiser_direct_runs.min(combustible_total_runs);
    let producible_direct_dfuel_kg = f64::from(direct_r300_runs) * FIELD_FUEL_OUTPUT_KG_PER_RUN;

    let producible_ox_units =
        f64::from(electrolysis_total_runs) * OXIDISER_OUTPUT_UNITS_PER_RUN;
    let total_oxidiser_runs = ((oxidiser_units + producible_ox_units)
        / FIELD_FUEL_OXIDISER_PER_RUN)
        .floor()
        .max(0.0) as u32;
    let total_r300_runs = total_oxidiser_runs.min(combustible_total_runs);
    let producible_dfuel_kg = f64::from(total_r300_runs) * FIELD_FUEL_OUTPUT_KG_PER_RUN;

    let ready_fuel_kg = bay_fuel_kg + cargo_dfuel_kg;
    let total_fuel_kg = ready_fuel_kg + producible_dfuel_kg;

    let trip_home_kg = f64::from(return_casts) * per_cast_kg;
    let bingo_floor_kg = trip_home_kg + escape_reserve_kg;
    let preemptive_trigger_kg = (PREEMPTIVE_PRINT_TRIGGER_FACTOR * trip_home_kg)
        .max(bingo_floor_kg);

    let ready_casts = ready_fuel_kg / per_cast_kg;
    let producible_casts = producible_dfuel_kg / per_cast_kg;
    let total_casts = total_fuel_kg / per_cast_kg;
    let casts_above_bingo = ((total_fuel_kg - bingo_floor_kg) / per_cast_kg).max(0.0);
    let below_bingo = total_fuel_kg < bingo_floor_kg;
    let below_preemptive_threshold = ready_fuel_kg < preemptive_trigger_kg;

    let recommended_print = if below_preemptive_threshold {
        let deficit_kg = (preemptive_trigger_kg - ready_fuel_kg).max(FIELD_FUEL_OUTPUT_KG_PER_RUN);
        let desired_r300 = (deficit_kg / FIELD_FUEL_OUTPUT_KG_PER_RUN)
            .ceil()
            .clamp(1.0, f64::from(FIELD_FUEL_MAX_RUNS_PER_JOB)) as u32;
        if oxidiser_direct_runs >= 1 && combustible_max_job_runs >= 1 {
            let runs = desired_r300
                .min(oxidiser_direct_runs)
                .min(combustible_max_job_runs)
                .min(FIELD_FUEL_MAX_RUNS_PER_JOB);
            Some(PreemptivePrintAction::StartFieldFuel { runs })
        } else if oxidiser_direct_runs == 0
            && combustible_max_job_runs >= 1
            && electrolysis_max_job_runs >= 1
        {
            // One r73 run yields 100 Oxidiser (enough for 11 r300 runs) while capping at <= 5 runs.
            let runs = 1u32
                .min(electrolysis_max_job_runs)
                .min(OXIDISER_MAX_RUNS_PER_JOB);
            Some(PreemptivePrintAction::StartOxidiser { runs })
        } else {
            None
        }
    } else {
        None
    };

    FuelHeadroom {
        bay_fuel_kg,
        cargo_dfuel_kg,
        ready_fuel_kg,
        oxidiser_units,
        combustible_kg,
        electrolysis_kg,
        combustible_by_type,
        electrolysis_by_type,
        direct_r300_runs,
        producible_oxidiser_runs: electrolysis_total_runs,
        total_r300_runs,
        producible_direct_dfuel_kg,
        producible_dfuel_kg,
        total_fuel_kg,
        per_cast_kg,
        return_casts,
        trip_home_kg,
        escape_reserve_kg,
        bingo_floor_kg,
        preemptive_trigger_kg,
        ready_casts,
        producible_casts,
        total_casts,
        casts_above_bingo,
        below_bingo,
        below_preemptive_threshold,
        recommended_print,
    }
}

/// How the reason begins why a cast is refused that would leave too little fuel for the way home.
pub const BINGO_FUEL: &str = "bingo_fuel:";

/// Checks whether committing an outbound cast costing `this_cast_kg` violates bingo fuel.
/// Returns `Ok(())` if safe, or `Err(reason)` that begins with [`BINGO_FUEL`] if committing the
/// cast would leave `total_fuel_kg - this_cast_kg < bingo_floor_kg`.
pub fn check_bingo_fuel_for_cast(
    headroom: &FuelHeadroom,
    this_cast_kg: f64,
    destination_label: &str,
) -> Result<(), String> {
    let post_cast_total = (headroom.total_fuel_kg - this_cast_kg.max(0.0)).max(0.0);
    if post_cast_total < headroom.bingo_floor_kg {
        return Err(format!(
            "{BINGO_FUEL} cast to {destination_label} needs {this_cast_kg:.0} kg, leaving {post_cast_total:.0} kg total (bays {:.0} + cargo {:.0} + producible {:.0} kg) below bingo floor {:.0} kg ({} return cast(s) = {:.0} kg + {:.0} kg escape reserve)",
            headroom.bay_fuel_kg,
            headroom.cargo_dfuel_kg,
            headroom.producible_dfuel_kg,
            headroom.bingo_floor_kg,
            headroom.return_casts,
            headroom.trip_home_kg,
            headroom.escape_reserve_kg,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mission::declared;
    use serde_json::json;

    #[test]
    fn a_home_mission_that_nothing_may_fly_is_refused_when_the_policy_is_taken_up() {
        let path = std::env::temp_dir().join(format!("gmind-home-{}.json", std::process::id()));
        let policy = |way: &str| FuelPolicy { home_mission: Some(way.into()), ..FuelPolicy::default() };
        for no_file in [FuelPolicy::default(), policy("route")] {
            assert_eq!(no_file.load_home_mission().unwrap(), None);
        }
        let bare = r#"[{"do": "go_home"}]"#;
        let read = |text: &str| {
            std::fs::write(&path, text).unwrap();
            policy(&path.display().to_string()).load_home_mission()
        };
        let why = format!("{:#}", read(bare).unwrap_err());
        assert!(why.contains("the home mission") && why.contains("allow actions go_home"), "{why}");
        assert_eq!(read(&declared(bare)).unwrap().unwrap().steps.len(), 1);
        std::fs::remove_file(&path).unwrap();
        assert!(policy(&path.display().to_string()).load_home_mission().is_err(), "there is no file");
    }

    #[test]
    fn headroom_enforces_single_material_per_input_and_plans_r300_and_r73() {
        // Two Combustible stacks below 100 kg each (80 kg Organics + 80 kg Light Volatiles) CANNOT
        // combine into one r300 run (one material per input -> 0 runs!).
        let mixed_small = json!({
            "items": [
                {"type_name": "Oxidiser", "quantity": 50.0},
                {"type_name": "Organics", "quantity": 80.0},
                {"type_name": "Light Volatiles", "quantity": 80.0}
            ]
        });
        let hr0 = compute_fuel_headroom(300.0, Some(&mixed_small), 170.0, 4, 200.0);
        assert_eq!(hr0.direct_r300_runs, 0);
        assert_eq!(hr0.total_r300_runs, 0);
        assert!(hr0.recommended_print.is_none());
        assert!(hr0.below_bingo, "300 kg < 4*170+200=880 kg must be below bingo");

        // With 600 kg Organics + 45 Oxidiser -> 5 runs of r300 = 942.9 kg producible D-Fuel.
        // Ready fuel = 400 kg < 1.5 * 680 = 1020 kg -> recommends StartFieldFuel { runs: 4 } (capped <= 5).
        let direct_cargo = json!({
            "items": [
                {"type_name": "D-Fuel", "quantity": 100.0, "is_fuel": true},
                {"type_name": "Oxidiser", "quantity": 45.0},
                {"type_name": "Organics", "quantity": 600.0}
            ]
        });
        let hr1 = compute_fuel_headroom(300.0, Some(&direct_cargo), 170.0, 4, 200.0);
        assert_eq!(hr1.ready_fuel_kg, 400.0);
        assert_eq!(hr1.direct_r300_runs, 5);
        assert!((hr1.producible_dfuel_kg - 5.0 * FIELD_FUEL_OUTPUT_KG_PER_RUN).abs() < 1e-6);
        assert!(!hr1.below_bingo, "400 + 942.9 = 1342.9 >= 880 kg");
        assert!(hr1.below_preemptive_threshold);
        assert_eq!(
            hr1.recommended_print,
            Some(PreemptivePrintAction::StartFieldFuel { runs: 4 })
        );

        // When Oxidiser is 0 (limiter) but 1,200 kg Water (Electrolysis) + 500 kg Organics are aboard:
        // recommends r73 Oxidiser first, and counts 5 producible r300 runs via Electrolysis -> Oxidiser!
        let ox_limited = json!({
            "items": [
                {"type_name": "Organics", "quantity": 500.0},
                {"type_name": "Water", "quantity": 1200.0},
                {"type_name": "Magnetite", "quantity": 900.0}
            ]
        });
        let hr2 = compute_fuel_headroom(350.0, Some(&ox_limited), 170.0, 4, 200.0);
        assert_eq!(hr2.direct_r300_runs, 0);
        assert_eq!(hr2.producible_oxidiser_runs, 1, "Magnetite 900 < 1125 so only Water yields 1 r73 run");
        assert_eq!(hr2.total_r300_runs, 5);
        assert_eq!(
            hr2.recommended_print,
            Some(PreemptivePrintAction::StartOxidiser { runs: 1 })
        );
    }

    #[test]
    fn salts_never_count_toward_oxidiser_or_producible_fuel() {
        // Enough Salts for two r73 runs by mass, while Water and Carbon Dioxide are each short of
        // one 1,125 kg run.
        let cargo = json!({
            "items": [
                {"type_name": "Organics", "quantity": 5_000.0},
                {"type_name": "Salts", "type_id": 97999, "quantity": 3_000.0},
                {"type_name": "Water", "quantity": 900.0},
                {"type_name": "Carbon Dioxide", "quantity": 900.0}
            ]
        });
        let hr = compute_fuel_headroom(800.0, Some(&cargo), 170.0, 4, 200.0);
        assert_eq!(hr.electrolysis_kg, 1_800.0);
        assert!(!hr.electrolysis_by_type.contains_key("Salts"));
        assert_eq!(hr.producible_oxidiser_runs, 0);
        assert_eq!(hr.producible_dfuel_kg, 0.0);
        assert!(hr.below_bingo, "800 kg ready and nothing producible is under the 880 kg floor");
        assert!(hr.below_preemptive_threshold);
        assert_eq!(hr.recommended_print, None);
    }

    #[test]
    fn bingo_fuel_check_refuses_cast_that_drops_below_trip_home_plus_escape_reserve() {
        let cargo = json!({"items": [{"type_name": "D-Fuel", "quantity": 200.0, "is_fuel": true}]});
        // Ready = 750 kg, trip home = 4 * 170 = 680 kg, escape = 200 kg -> bingo floor = 880 kg.
        let hr = compute_fuel_headroom(550.0, Some(&cargo), 170.0, 4, 200.0);
        let err = check_bingo_fuel_for_cast(&hr, 170.0, "site-12").unwrap_err();
        assert!(err.starts_with(BINGO_FUEL), "{err}");
        assert!(err.contains("880 kg"), "{err}");

        // With 1,200 kg total, a 170 kg cast leaves 1,030 kg >= 880 kg -> allowed!
        let cargo_ok = json!({"items": [{"type_name": "D-Fuel", "quantity": 650.0, "is_fuel": true}]});
        let hr_ok = compute_fuel_headroom(550.0, Some(&cargo_ok), 170.0, 4, 200.0);
        assert!(check_bingo_fuel_for_cast(&hr_ok, 170.0, "site-12").is_ok());
    }

    #[test]
    fn fuel_policy_return_casts_distinguishes_home_point_home_system_and_away_system() {
        let pol = FuelPolicy {
            home_system_id: Some(30_000_001),
            home_point: Some([10_000.0, 0.0, 0.0]),
            home_mission: Some("home.json".into()),
            return_casts_from_away: Some(4),
            return_casts_in_home: Some(1),
            ..FuelPolicy::default()
        };
        assert!(pol.bingo_enforced());
        assert_eq!(pol.estimate_return_casts(30_000_001, Some([12_000.0, 0.0, 0.0]), false), 0);
        assert_eq!(pol.estimate_return_casts(30_000_001, Some([500_000.0, 0.0, 0.0]), false), 1);
        assert_eq!(pol.estimate_return_casts(30_000_001, Some([500_000.0, 0.0, 0.0]), true), 4);
        assert_eq!(pol.estimate_return_casts(30_000_002, Some([0.0, 0.0, 0.0]), false), 4);
    }
}
