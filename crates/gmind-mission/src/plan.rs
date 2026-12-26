//! A flight in two steps, after the model of Terraform's saved plans: `gmind plan` shows what missions will do and saves it,
//! and `gmind run` flies exactly that.
//!
//! [`build_plan`] checks the missions and the ship, finds the target of every step, and freezes the result under a SHA-256
//! hash. [`apply_plan`] flies it, when nobody has changed the plan or the overlay and the ship is where it was.

use crate::arbiter::StackWatch;
use crate::exec::jump::{Gate, casts_to_gate};
use crate::exec::shade;
use crate::mission::{PermissionBlock, Requirements};
use crate::overlay::LocalOverlay;
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, norm, resolve_mining_module, resolve_module,
    resolve_stargate, resolve_target, sub,
};
use crate::runner::{RunOptions, RunReport, check_steps, fly_or_preview, look_before};
use crate::safety::{SafetySnapshot, ensure_certified};
use crate::stack::{MergedStep, ResourceConflict, StackedMission, StackedMissionSummary, merge_mission_stack, needs_of, vet};
use crate::step::{MissionStep, Step, Target};
use anyhow::{Context, Result, bail, ensure};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

/// How far (m) the ship may be from where a plan was made, for the plan to fly.
pub const MAX_APPLY_DRIFT_M: f64 = 5_000.0;

/// The format of a saved [`ExecutionPlan`].
const PLAN_FORMAT: u32 = 2;

/// Missions as `gmind plan` has shown them, each step with the target it has found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub format: u32,
    pub plan_sha256: String,
    pub missions: Vec<StackedMissionSummary>,
    /// What the steps need.
    pub allow: PermissionBlock,
    pub conflicts: Vec<ResourceConflict>,
    pub planned_at_epoch_s: u64,
    pub solar_system_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_ball_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ship_position: Option<[f64; 3]>,
    pub baseline_hull_damage: f64,
    pub overlay_sha256: String,
    pub required_salves: u64,
    /// In the order in which the missions come to them.
    pub steps: Vec<MergedStep>,
}

impl ExecutionPlan {
    /// Reads what `gmind plan --out` has saved. None when the text is something else, such as a mission.
    pub fn parse(text: &str) -> Result<Option<Self>> {
        let saved: Value = serde_json::from_str(text).unwrap_or_default();
        if saved["plan_sha256"].is_null() {
            return Ok(None);
        }
        ensure!(saved["format"] == PLAN_FORMAT, "another version of gmind has saved this plan; re-run `gmind plan`");
        Ok(Some(serde_json::from_value(saved)?))
    }

    /// Computes the expected SHA-256 of the plan body (excluding the `plan_sha256` field itself).
    pub fn compute_hash(&self) -> Result<String> {
        let mut copy = self.clone();
        copy.plan_sha256.clear();
        let bytes = serde_json::to_vec(&copy)?;
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        Ok(format!("{:x}", hasher.finalize()))
    }

    pub fn verify_hash(&self) -> Result<()> {
        let expected = self.compute_hash()?;
        if self.plan_sha256 != expected {
            bail!(
                "plan integrity check failed (expected {expected}, file has {}); re-run `gmind plan`",
                self.plan_sha256
            );
        }
        Ok(())
    }
}

/// Finds out read-only what every step of `missions` will do from here, by what the game shows and the overlay in `options`
/// allows, without claiming a writer lease or moving the ship.
pub async fn build_plan(
    client: &mut impl GhostClient,
    missions: &[StackedMission],
    options: &RunOptions,
) -> Result<ExecutionPlan> {
    vet(missions, true, options)?;
    let allow = needs_of(missions);
    let (missions, mut steps, conflicts) = merge_mission_stack(missions)?;
    let snap = look(client, &steps, options).await?;
    check_all_requirements(client, &missions).await?;
    for planned in &mut steps {
        let (mission, step) = (planned.mission_id.clone(), planned.mission_step_index + 1);
        let which = || format!("planning step {step} of \"{mission}\"");
        resolve_step(client, planned, &snap, options).await.with_context(which)?;
    }

    // Rejects missions that end sunlit with no cover, exceed the free hold capacity, or need more Thermal Salves than
    // are aboard.
    let declared_salves = missions.iter().filter_map(|mission| mission.requires.min_salves).max().unwrap_or(0);
    let required_salves = check_pre_apply_safety(client, &steps, &snap, &options.limits, declared_salves).await?;

    let mut plan = ExecutionPlan {
        format: PLAN_FORMAT,
        plan_sha256: String::new(),
        missions,
        allow,
        conflicts,
        planned_at_epoch_s: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |now| now.as_secs()),
        solar_system_id: snap.solar_system_id,
        ship_ball_id: snap.ship_ball_id,
        ship_position: snap.position,
        baseline_hull_damage: snap.hull_damage,
        overlay_sha256: options.overlay.sha256()?,
        required_salves,
        steps,
    };
    plan.plan_sha256 = plan.compute_hash()?;
    Ok(plan)
}

/// Looks at the ship, and refuses a flight that would begin in danger or where the pilot's overlay wants none.
async fn look(client: &mut impl GhostClient, steps: &[MergedStep], options: &RunOptions) -> Result<SafetySnapshot> {
    let snap = look_before(client, steps, options).await?;
    let refusals = options.overlay.check_snapshot(&snap);
    ensure!(refusals.is_empty(), "flight refused by local overlay: {}", refusals.join("; "));
    Ok(snap)
}

/// Checks that the ship can cast there now, and tells what the game quotes for the cast.
async fn plan_cast(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    overlay: &LocalOverlay,
    quote_args: Value,
    dest_pos: Option<[f64; 3]>,
    label: &str,
) -> Result<Value> {
    let quote = client.call("get_cast_quote", quote_args).await?;
    let spread = quote["landing_spread"].as_f64().unwrap_or(0.0);
    let arrival = quote["arrival"].as_f64().unwrap_or(0.0);
    let dest_k = quote["external_k"].as_f64().unwrap_or(snap.external_k);
    if quote["castable"] == false || arrival < 0.95 {
        bail!("cast quote not acceptable for {label}: castable={}, arrival={arrival:.2}", quote["castable"]);
    }
    let salves = count_salves_in_cargo(client).await.unwrap_or(0);
    ensure_certified("cast", snap.certify_cast(dest_pos, spread, dest_k, salves, &overlay.avoid_zones))?;
    Ok(json!({
        "action": "cast",
        "destination": label,
        "arrival": arrival,
        "landing_spread_m": spread,
        "external_k": dest_k,
    }))
}

async fn count_salves_in_cargo(client: &mut impl GhostClient) -> Result<u32> {
    let cargo = client.call("list_cargo", json!({})).await?;
    Ok(u32::try_from(count_salves_from_value(&cargo)).unwrap_or(u32::MAX))
}

fn count_salves_from_value(cargo: &Value) -> u64 {
    cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("Thermal Salve"))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64)
        .sum()
}

fn cargo_qty_and_unit_vol(cargo: &Value, item_name: &str) -> (f64, f64) {
    let mut qty = 0.0f64;
    let mut unit_vol: Option<f64> = None;
    for item in cargo["items"].as_array().into_iter().flatten() {
        if item["type_name"]
            .as_str()
            .is_some_and(|n| n.eq_ignore_ascii_case(item_name))
        {
            qty += item["quantity"].as_f64().unwrap_or(0.0).max(0.0);
            if unit_vol.is_none() {
                unit_vol = item["volume"]
                    .as_f64()
                    .or_else(|| item["unit_volume"].as_f64())
                    .filter(|&v| v > 0.0);
            }
        }
    }
    (qty, unit_vol.unwrap_or(0.1))
}

/// Enforces pre-apply safety and resource checks on a planned mission:
/// 1. Rejects missions that end sunlit with no certified shade or dock cover.
/// 2. Rejects cargo-collecting/crafting missions that exceed available hold capacity.
/// 3. Rejects missions requiring more Thermal Salves than currently aboard.
pub(crate) async fn check_pre_apply_safety(
    client: &mut impl GhostClient,
    steps: &[MergedStep],
    snap: &SafetySnapshot,
    limits: &crate::safety::SafetyLimits,
    declared_min_salves: u64,
) -> Result<u64> {
    let mut covered = snap.is_shaded(limits.sunlit_k);
    let mut cursor_pos = snap.position;
    let mut estimated_salves = 0u64;
    let mut touches_cargo = false;

    for (idx, ps) in steps.iter().enumerate() {
        let action = ps.detail["action"].as_str().unwrap_or("");
        match &ps.step {
            Step::Shade { .. } | Step::WreckRound { .. } => {
                if matches!(ps.step, Step::WreckRound { .. }) {
                    estimated_salves = estimated_salves.saturating_add(1);
                    touches_cargo = true;
                }
                covered = true;
            }
            Step::Dock { stay, .. } => {
                covered = *stay;
            }
            Step::Travel { shade, .. } => {
                let dest_shaded = *shade == Some(true) || action == "fly_to_shade";
                if let (Some(from), Some(to)) = (cursor_pos, ps.destination) {
                    let dist_m = norm(sub(to, from));
                    // Long sunlit legs (> 45 s at Leap cruise, ~67 km) require Thermal Salves.
                    if (!covered || !dest_shaded) && dist_m > 60_000.0 {
                        let leg_s = dist_m / 1_500.0;
                        let need = ((leg_s / 55.0).ceil() as u64).max(1);
                        estimated_salves = estimated_salves.saturating_add(need);
                    }
                    cursor_pos = Some(to);
                }
                covered = dest_shaded;
            }
            Step::Route { point, .. } => {
                let dest_shaded = action == "fly_to_shade";
                if let Some(from) = cursor_pos {
                    let dist_m = norm(sub(*point, from));
                    if (!covered || !dest_shaded) && dist_m > 60_000.0 {
                        let leg_s = dist_m / 1_500.0;
                        let need = ((leg_s / 55.0).ceil() as u64).max(1);
                        estimated_salves = estimated_salves.saturating_add(need);
                    }
                }
                cursor_pos = Some(*point);
                covered = dest_shaded;
            }
            Step::Cast { .. } => {
                let dest_k = ps.detail["external_k"].as_f64();
                let dest_shaded = dest_k.is_some_and(|k| k < limits.sunlit_k);
                if dest_k.is_some_and(|k| k >= limits.sunlit_k) {
                    estimated_salves = estimated_salves.saturating_add(1);
                }
                if let Some(to) = ps.destination {
                    cursor_pos = Some(to);
                }
                covered = dest_shaded;
            }
            Step::Harvest { .. } => {
                touches_cargo = true;
                if !covered {
                    estimated_salves = estimated_salves.saturating_add(1);
                }
                covered = false;
            }
            Step::Extract { cast_away, .. } => {
                touches_cargo = true;
                estimated_salves = estimated_salves.saturating_add(1);
                covered = *cast_away != Some(false);
            }
            Step::Craft { .. } | Step::TakeNearby { .. } | Step::LootNearby { .. } => {
                touches_cargo = true;
            }
            Step::Use { item_type } if item_type.eq_ignore_ascii_case("Thermal Salve") => {
                estimated_salves = estimated_salves.saturating_add(1);
            }
            Step::Jump { gate_to, .. } => {
                let lands_sunlit = ps.detail["cast"]["external_k"].as_f64().is_some_and(|k| k >= limits.sunlit_k);
                let before = steps[..idx].iter().map(|ps| &ps.step);
                if lands_sunlit && casts_to_gate(gate_to.as_deref(), true, before) {
                    estimated_salves = estimated_salves.saturating_add(1);
                }
                covered = false;
            }
            Step::LaidCast { .. } | Step::ScoutSystem { .. } | Step::KiteDrill { .. } => {
                covered = false;
            }
            _ => {}
        }
    }

    if !covered {
        bail!(
            "plan refused: mission ends sunlit with no certified shade or dock cover; add a shade step or travel with shade=true"
        );
    }

    let required_salves = declared_min_salves.max(estimated_salves);
    if required_salves > 0 || touches_cargo {
        if let Ok(cargo) = client.call("list_cargo", json!({})).await {
            let salves_aboard = count_salves_from_value(&cargo);
            if required_salves > 0 && salves_aboard < required_salves {
                bail!(
                    "plan refused: mission requires at least {required_salves} Thermal Salve(s), only {salves_aboard} aboard"
                );
            }

            if touches_cargo
                && let Some(containers) = cargo["containers"].as_array()
                && !containers.is_empty()
            {
                let max_free_m3 = containers
                    .iter()
                    .filter_map(|c| c["free"].as_f64())
                    .fold(0.0f64, f64::max);
                let mut needed_m3 = 0.0f64;
                for ps in steps {
                    match &ps.step {
                        Step::Harvest { kind, stock, .. } => {
                            let (have, uvol) = cargo_qty_and_unit_vol(&cargo, kind);
                            needed_m3 += (*stock - have).max(0.0) * uvol;
                        }
                        Step::Extract { want, .. } => {
                            if let Some(target_qty) = want {
                                let (have, uvol) = cargo_qty_and_unit_vol(&cargo, "Crude Matter");
                                needed_m3 += (*target_qty - have).max(0.0) * uvol;
                            } else {
                                needed_m3 += 1.0;
                            }
                        }
                        Step::TakeNearby { .. } | Step::LootNearby { .. } => {
                            needed_m3 += 1.0;
                        }
                        Step::Craft { runs, .. } => {
                            needed_m3 += runs.unwrap_or(1) as f64 * 0.1;
                        }
                        _ => {}
                    }
                }
                if max_free_m3 <= 0.01 || needed_m3 > max_free_m3 {
                    bail!(
                        "plan refused: mission cargo demand ({needed_m3:.1} m3) exceeds available hold capacity ({max_free_m3:.1} m3 free)"
                    );
                }
            }
        } else if required_salves > 0 {
            bail!(
                "plan refused: cannot verify {required_salves} required Thermal Salve(s) (list_cargo unavailable)"
            );
        }
    }

    Ok(required_salves)
}

/// How an error begins that tells of something the ship lacks.
pub(crate) const UNMET: &str = "mission requirement not met";

/// What the ship lacks of what a mission requires, by what the game tells of its modules, its hold and its fuel.
pub(crate) fn what_is_lacking(requires: &Requirements, modules: &Value, cargo: &Value, fuel_kg: f64) -> Option<String> {
    let is_fitted = |want: &String| {
        let names = |module: &Value| ["type_name", "group_name", "name"].map(|key| module[key].clone());
        let mut fitted = modules["modules"].as_array().into_iter().flatten().flat_map(names);
        fitted.any(|name| name.as_str().is_some_and(|name| name.eq_ignore_ascii_case(want)))
    };
    let (min_fuel, min_salves) = (requires.min_fuel.unwrap_or(0.0), requires.min_salves.unwrap_or(0));
    let salves = count_salves_from_value(cargo);
    if let Some(module) = requires.modules.iter().find(|want| !is_fitted(want)) {
        Some(format!("missing module \"{module}\""))
    } else if fuel_kg < min_fuel {
        Some(format!("fuel {fuel_kg:.1} is below required {min_fuel:.1}"))
    } else {
        (salves < min_salves).then(|| format!("{salves} Thermal Salve(s) in cargo, mission requires >= {min_salves}"))
    }
}

/// Fails with [`UNMET`] when the ship lacks something that a mission requires.
pub(crate) async fn check_requirements(client: &mut impl GhostClient, requires: &Requirements) -> Result<()> {
    let mut ask = async |command: &str, is_needed: bool| match is_needed {
        true => client.call(command, json!({})).await,
        false => Ok(Value::Null),
    };
    let modules = ask("list_modules", !requires.modules.is_empty()).await?;
    let cargo = ask("list_cargo", requires.min_salves.is_some()).await?;
    let vitals = ask("get_vitals", requires.min_fuel.is_some()).await?;
    match what_is_lacking(requires, &modules, &cargo, vitals["fuel"].as_f64().unwrap_or(0.0)) {
        Some(what) => bail!("{UNMET}: {what}"),
        None => Ok(()),
    }
}

/// Fails when the ship lacks something now that one of these missions requires.
pub(crate) async fn check_all_requirements(
    client: &mut impl GhostClient,
    missions: &[StackedMissionSummary],
) -> Result<()> {
    for mission in missions {
        let whose = || format!("mission \"{}\"", mission.id);
        check_requirements(client, &mission.requires).await.with_context(whose)?;
    }
    Ok(())
}

/// Puts into a step what it finds from here: the object that it goes to, the place where it ends, and what else there is to
/// tell of it.
async fn resolve_step(
    client: &mut impl GhostClient,
    planned: &mut MergedStep,
    snap: &SafetySnapshot,
    options: &RunOptions,
) -> Result<()> {
    let overlay = &options.overlay;
    let step = &planned.step;
    let (concrete, dest, detail) = match step {
        Step::Travel {
            target: Some(target),
            gap,
            shade,
            ..
        } => {
            let resolved = resolve_target(client, target).await?;
            let concrete = Step::Travel {
                target: Some(Target::ByBallId(resolved.ball_id.clone())),
                point: None,
                gap: *gap,
                shade: *shade,
            };
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                if let Some(reason) = overlay.check_destination(snap.solar_system_id, geom.shade_point)
                {
                    bail!("destination blocked by local overlay: {reason}");
                }
                let detail = json!({
                    "action": "fly_to_shade",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                });
                (concrete, Some(geom.shade_point), detail)
            } else {
                let detail = json!({
                    "action": "fly_to_object",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "distance_m": resolved.distance_m.round(),
                });
                (concrete, None, detail)
            }
        }
        Step::Travel {
            point: Some(p),
            gap,
            ..
        }
        | Step::Route { point: p, gap } => {
            if let Some(reason) = overlay.check_destination(snap.solar_system_id, *p) {
                bail!("destination blocked by local overlay: {reason}");
            }
            (
                step.clone(),
                Some(*p),
                json!({"action": "fly_to_point", "point": p, "gap_m": gap.unwrap_or(50.0)}),
            )
        }
        Step::Shade { radius, .. } => {
            // The step looks for shade from where the ship is by then. This tells what it would find from here.
            (step.clone(), None, shade::preview(client, snap, *radius, options).await)
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            ..
        } => {
            let (quote_args, dest_pos, label) = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                let tid = gate
                    .target_id
                    .with_context(|| format!("Stargate to \"{g}\" has no cast target_id"))?;
                (json!({"target_id": tid}), None, format!("gate_to:{g}"))
            } else if let Some(p) = point {
                if let Some(reason) = overlay.check_destination(snap.solar_system_id, *p) {
                    bail!("cast destination blocked by local overlay: {reason}");
                }
                let here = snap.position.unwrap_or([0.0; 3]);
                let dist = norm(sub(*p, here));
                (
                    json!({"target_id": 0, "x": p[0], "y": p[1], "z": p[2], "distance": dist}),
                    Some(*p),
                    "point".to_owned(),
                )
            } else if let Some(tid) = target_id {
                (json!({"target_id": tid}), None, format!("target_id:{tid}"))
            } else {
                bail!("cast requires gate_to, point, or target_id");
            };
            let mut detail = plan_cast(client, snap, overlay, quote_args, dest_pos, &label).await?;
            detail["refuel"] = json!(refuel);
            (step.clone(), dest_pos, detail)
        }
        Step::Jump { gate_to, target } => {
            ensure_certified(
                "jump",
                crate::safety::certify_jump_live(client, snap, &overlay.avoid_zones).await,
            )?;
            let gate = Gate::find(client, gate_to.as_deref(), target.as_ref()).await?;
            let mut detail = json!({"action": "jump", "gate_ball_id": gate.ball_id, "label": gate.label});
            if let Some(target_id) = gate.target_id.filter(|_| gate.is_far()) {
                let to_gate = json!({"target_id": target_id});
                detail["cast"] = plan_cast(client, snap, overlay, to_gate, None, &gate.label).await?;
            }
            (step.clone(), None, detail)
        }
        Step::Harvest {
            kind,
            target,
            stock,
            ..
        } => {
            let miner = resolve_mining_module(client).await?;
            let rock = match target {
                Some(t) => resolve_target(client, t).await?,
                None => {
                    resolve_target(
                        client,
                        &crate::step::Target::ByType(crate::step::TypeTarget {
                            type_name: kind.clone(),
                            max_distance: None,
                        }),
                    )
                    .await?
                }
            };
            ensure_certified(
                "harvest",
                crate::safety::certify_start_mining_live(
                    client,
                    snap,
                    &rock.ball_id,
                    None,
                    &overlay.avoid_zones,
                )
                .await,
            )?;
            (
                step.clone(),
                None,
                json!({
                    "action": "harvest",
                    "module": miner.type_name,
                    "rock_ball_id": rock.ball_id,
                    "rock_type": rock.type_name,
                    "stock": stock,
                }),
            )
        }
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            keep,
            fit,
        } => {
            let mtarget = match (module, module_id) {
                (Some(m), _) => m.clone(),
                (None, Some(id)) => crate::step::ModuleTarget::ById(*id),
                (None, None) => bail!("craft requires module or module_id"),
            };
            let resolved = resolve_module(client, &mtarget).await?;
            (
                step.clone(),
                None,
                json!({
                    "action": "craft",
                    "module": resolved.type_name,
                    "module_id": resolved.module_id,
                    "recipe_id": recipe_id,
                    "runs": runs,
                    "keep": keep,
                    "fit": fit,
                }),
            )
        }
        other => (other.clone(), None, json!({"action": other.kind()})),
    };

    (planned.step, planned.destination, planned.detail) = (concrete, dest, detail);
    Ok(())
}

/// Flies a plan exactly as it was shown, once its hash and the overlay in `options` are right and the ship is where it was.
/// The caller claims the writer lease, as for [`run_missions`](crate::runner::run_missions).
pub async fn apply_plan(
    client: &mut impl GhostClient,
    plan: &ExecutionPlan,
    options: &RunOptions,
) -> Result<RunReport> {
    plan.verify_hash()?;
    let steps: Vec<_> = plan.steps.iter().map(|planned| MissionStep::new(planned.step.clone())).collect();
    plan.allow.cover(&steps)?;
    check_steps(&steps, options)?;

    let overlay = &options.overlay;
    if overlay.sha256()? != plan.overlay_sha256 {
        bail!("local overlay changed since plan was created; re-run `gmind plan` before flying it");
    }
    let snap = look(client, &plan.steps, options).await?;
    if snap.solar_system_id != plan.solar_system_id {
        bail!(
            "ship changed solar system ({} -> {}) since plan was created; re-run `gmind plan`",
            plan.solar_system_id,
            snap.solar_system_id
        );
    }
    if snap.ship_ball_id != plan.ship_ball_id {
        bail!("active ship changed since plan was created; re-run `gmind plan`");
    }
    if let (Some(was), Some(now)) = (plan.ship_position, snap.position) {
        let drift = norm(sub(now, was));
        if drift > MAX_APPLY_DRIFT_M {
            bail!(
                "ship moved {:.0} m since plan was created (limit {:.0} m); re-run `gmind plan`",
                drift,
                MAX_APPLY_DRIFT_M
            );
        }
    }
    if snap.hull_damage > plan.baseline_hull_damage + 0.5 {
        bail!("hull damage increased since plan was created; re-run `gmind plan`");
    }

    // Re-check every planned destination against the local overlay before moving.
    for ps in &plan.steps {
        if let Some(dest) = ps.destination
            && let Some(reason) = overlay.check_destination(snap.solar_system_id, dest)
        {
            bail!("flight refused at step {}: {reason}", ps.index);
        }
    }

    // Re-run pre-apply sunlit-end, hold-capacity, and Thermal Salve checks against live cargo/space.
    check_pre_apply_safety(client, &plan.steps, &snap, &options.limits, plan.required_salves).await?;

    fly_or_preview(client, snap, plan.missions.clone(), &plan.steps, StackWatch::default(), options).await
}

/// Per-step difference between two concrete `ExecutionPlan`s.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StepPlanDiff {
    pub index: usize,
    pub change: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination_delta_m: Option<f64>,
}

/// Structured diff between an old and a new `ExecutionPlan` (`gmind plan --diff OLD.plan.json`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanDiff {
    pub identical_plan: bool,
    pub mission_changed: bool,
    pub overlay_changed: bool,
    pub scopes_added: Vec<String>,
    pub scopes_removed: Vec<String>,
    pub actions_added: Vec<String>,
    pub actions_removed: Vec<String>,
    pub step_diffs: Vec<StepPlanDiff>,
}

/// Compares two resolved `ExecutionPlan`s, surfacing scope changes, overlay changes, and concrete
/// resolved destination or target deltas before applying.
pub fn diff_plans(old: &ExecutionPlan, new: &ExecutionPlan) -> PlanDiff {
    use std::collections::BTreeSet;
    let old_scopes: BTreeSet<&str> = old.allow.scopes.iter().map(String::as_str).collect();
    let new_scopes: BTreeSet<&str> = new.allow.scopes.iter().map(String::as_str).collect();
    let old_actions: BTreeSet<&str> = old.allow.actions.iter().map(String::as_str).collect();
    let new_actions: BTreeSet<&str> = new.allow.actions.iter().map(String::as_str).collect();

    let scopes_added: Vec<String> = new_scopes
        .difference(&old_scopes)
        .map(|s| (*s).to_owned())
        .collect();
    let scopes_removed: Vec<String> = old_scopes
        .difference(&new_scopes)
        .map(|s| (*s).to_owned())
        .collect();
    let actions_added: Vec<String> = new_actions
        .difference(&old_actions)
        .map(|s| (*s).to_owned())
        .collect();
    let actions_removed: Vec<String> = old_actions
        .difference(&new_actions)
        .map(|s| (*s).to_owned())
        .collect();

    let mut step_diffs = Vec::new();
    let max_len = old.steps.len().max(new.steps.len());
    for i in 0..max_len {
        match (old.steps.get(i), new.steps.get(i)) {
            (Some(a), Some(b)) => {
                let delta_m = match (a.destination, b.destination) {
                    (Some(pa), Some(pb)) => {
                        let d = norm(sub(pb, pa));
                        (d > 1.0).then_some(d)
                    }
                    _ => None,
                };
                if a.step != b.step || delta_m.is_some() {
                    let mut msg = format!(
                        "~ step {}: {} ({}) -> {} ({})",
                        i + 1,
                        a.step.kind(),
                        a.detail,
                        b.step.kind(),
                        b.detail
                    );
                    if let Some(d) = delta_m {
                        msg.push_str(&format!(" [destination shifted {:.0} m]", d));
                    }
                    step_diffs.push(StepPlanDiff {
                        index: i,
                        change: msg,
                        destination_delta_m: delta_m,
                    });
                }
            }
            (None, Some(b)) => step_diffs.push(StepPlanDiff {
                index: i,
                change: format!("+ step {}: {} ({})", i + 1, b.step.kind(), b.detail),
                destination_delta_m: None,
            }),
            (Some(a), None) => step_diffs.push(StepPlanDiff {
                index: i,
                change: format!("- step {}: {} ({})", i + 1, a.step.kind(), a.detail),
                destination_delta_m: None,
            }),
            (None, None) => {}
        }
    }

    let missions = |plan: &ExecutionPlan| {
        let missions = plan.missions.iter().map(|m| (m.id.clone(), m.priority, m.mission_sha256.clone()));
        missions.collect::<Vec<_>>()
    };
    PlanDiff {
        identical_plan: old.plan_sha256 == new.plan_sha256,
        mission_changed: missions(old) != missions(new),
        overlay_changed: old.overlay_sha256 != new.overlay_sha256,
        scopes_added,
        scopes_removed,
        actions_added,
        actions_removed,
        step_diffs,
    }
}

/// Renders a `PlanDiff` into concise plain text for `gmind plan --diff`.
pub fn format_plan_diff(diff: &PlanDiff) -> String {
    let mut out = String::new();
    if diff.identical_plan {
        out.push_str("Plan diff: identical (no changes).\n");
        return out;
    }
    out.push_str(&format!(
        "Plan diff (mission_changed={}, overlay_changed={}):\n",
        diff.mission_changed, diff.overlay_changed
    ));
    if !diff.scopes_added.is_empty() {
        out.push_str(&format!(
            "  ATTENTION - scopes added: {}\n",
            diff.scopes_added.join(", ")
        ));
    }
    if !diff.scopes_removed.is_empty() {
        out.push_str(&format!(
            "  Scopes removed: {}\n",
            diff.scopes_removed.join(", ")
        ));
    }
    if !diff.actions_added.is_empty() {
        out.push_str(&format!(
            "  ATTENTION - actions added: {}\n",
            diff.actions_added.join(", ")
        ));
    }
    if !diff.actions_removed.is_empty() {
        out.push_str(&format!(
            "  Actions removed: {}\n",
            diff.actions_removed.join(", ")
        ));
    }
    if diff.step_diffs.is_empty() {
        out.push_str("  Steps: unchanged (metadata or ship timestamp changed).\n");
    } else {
        for sd in &diff.step_diffs {
            out.push_str(&format!("  {}\n", sd.change));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::mission::parse_mission_doc_str;
    use crate::overlay::{AvoidZone, LocalOverlay};
    use crate::resolve::add;
    use crate::safety::read_safety_snapshot;
    use gmind_client::MockClient;
    use std::time::Duration;

    /// A mission that flies alone.
    fn alone(mission: &str) -> [StackedMission; 1] {
        [StackedMission { id: "only".into(), priority: 1, source: None, mission: parse_mission_doc_str(mission).unwrap() }]
    }

    fn seed_space(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Tribe Scout",
                "type_name": "Reflex",
                "solar_system_id": 30000001,
                "position": [10_000.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 520.0, "internal": 150.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    }

    #[tokio::test]
    async fn a_mission_requires_what_the_ship_has_fitted_and_aboard() {
        let mut client = MockClient::new();
        let printer = json!({"module_id": 7, "type_name": "Field Printer", "group_name": "Printers", "name": "Printer 1"});
        client.set_default("list_modules", json!({"modules": [printer]}));
        let salves = |count: f64| json!({"type_name": "Thermal Salve", "quantity": count});
        client.set_default("list_cargo", json!({"items": [salves(4.0), salves(1.0)]}));
        client.set_default("get_vitals", json!({"fuel": 300.0}));
        for (requires, lacks) in [
            (json!({"modules": ["field printer", "PRINTERS", "Printer 1"], "min_salves": 5, "min_fuel": 300}), None),
            (json!({"modules": ["Field Printer", "Leap"]}), Some("missing module \"Leap\"")),
            (json!({"min_salves": 6}), Some("5 Thermal Salve(s) in cargo, mission requires >= 6")),
            (json!({"min_fuel": 300.5}), Some("fuel 300.0 is below required 300.5")),
        ] {
            let requires: Requirements = serde_json::from_value(requires).unwrap();
            let told = check_requirements(&mut client, &requires).await.map_err(|error| error.to_string());
            assert_eq!(told, lacks.map_or(Ok(()), |what| Err(format!("{UNMET}: {what}"))));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_plan_checks_the_cast_that_a_jump_to_a_far_gate_takes() {
        let gate = [500_000.0, 0.0, 0.0];
        let (_, jump, _) = merge_mission_stack(&alone(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#)).unwrap();
        for (away_m, reach_m, why) in [(400_000.0, 1.0e9, None), (2.0e9, 1.7e16, None), (2.0e9, 1.0e9, Some("arrival=0.82"))] {
            let mut game = LeapGame::new(add(gate, [0.0, 0.0, away_m]), gate, 0.0);
            (game.gate, game.reach_m) = (Some((gate, 18_200.0)), reach_m);
            let options = RunOptions::default();
            let snap = read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            let mut jump = jump[0].clone();
            let found = resolve_step(&mut game, &mut jump, &snap, &options).await.map_err(|error| format!("{error:#}"));
            match why {
                None => assert_eq!((found, jump.detail["cast"].is_null()), (Ok(()), away_m < 500_000.0)),
                Some(why) => assert!(found.unwrap_err().contains(why)),
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_plan_counts_one_salve_for_a_landing_in_the_sun_at_a_gate() {
        let gate = [500_000.0, 0.0, 0.0];
        let to_gate = json!({"do": "cast", "gate_to": "SYS-B"});
        let through = json!({"do": "jump", "gate_to": "SYS-B"});
        let by_ball = json!({"do": "jump", "target": "7001"});
        for (steps, landing_k, salves) in [
            (json!([through]), 480.0, 1),
            (json!([to_gate, through]), 480.0, 1),
            (json!([to_gate, by_ball]), 480.0, 1),
            (json!([through]), 80.0, 0),
        ] {
            let mut game = LeapGame::new(add(gate, [0.0, 0.0, 2.0e9]), gate, 0.0);
            (game.gate, game.landing_k) = (Some((gate, 18_200.0)), Some(landing_k));
            game.mock.set_default("list_cargo", json!({"items": [{"type_name": "Thermal Salve", "quantity": 9}]}));
            let options = RunOptions::default();
            let snap = read_safety_snapshot(&mut game, &options.limits).await.unwrap();
            let (_, mut planned, _) = merge_mission_stack(&alone(&steps.to_string())).unwrap();
            for step in &mut planned {
                resolve_step(&mut game, step, &snap, &options).await.unwrap();
            }
            planned.push(MergedStep { step: Step::Shade { radius: None, clearance: None }, ..planned[0].clone() });
            let needed = check_pre_apply_safety(&mut game, &planned, &snap, &options.limits, 0).await.unwrap();
            assert_eq!(needed, salves, "{steps} at {landing_k} K");
        }
    }

    #[tokio::test]
    async fn plan_blocks_destination_in_local_avoid_zone() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let mission = alone(
            "mission \"Safe Shade\"\nallow scopes observe, nav, ship\n---\ntravel category:Asteroid shade\n",
        );
        let overlay = LocalOverlay {
            avoid_zones: vec![AvoidZone {
                name: "Spy Trap".into(),
                solar_system_id: Some(30000001),
                position: [12_200.0, 0.0, 0.0],
                radius_m: 1_000.0,
            }],
            ..LocalOverlay::default()
        };
        let err = build_plan(&mut client, &mission, &RunOptions::by(overlay))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("Spy Trap"));
        // The ship has more injuries than this pilot wants.
        let careful = LocalOverlay { max_shell_injuries: Some(1.0), ..LocalOverlay::default() };
        let err = build_plan(&mut client, &mission, &RunOptions::by(careful)).await.unwrap_err();
        assert!(format!("{err:#}").contains("refused by safety preflight"), "{err:#}");
        let elsewhere = LocalOverlay { avoid_systems: vec![30000001], ..LocalOverlay::default() };
        let err = build_plan(&mut client, &mission, &RunOptions::by(elsewhere)).await.unwrap_err();
        assert!(format!("{err:#}").contains("flight refused by local overlay"), "{err:#}");
    }

    #[tokio::test]
    async fn a_plan_needs_what_every_mission_requires_and_finds() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let salves = json!({"items": [{"type_name": "Thermal Salve", "quantity": 3.0}], "containers": [{"free": 500.0}]});
        client.set_default("list_cargo", salves);
        client.set_default("list_modules", json!({"modules": []}));
        let mission = |id: &str, requires: &str, step: &str| {
            let text = format!("mission \"{id}\"\nallow scopes observe, nav, ship\n{requires}\n---\n{step}\n");
            let mission = parse_mission_doc_str(&text).unwrap();
            StackedMission { id: id.into(), priority: 1, source: None, mission }
        };
        let shade = "travel category:Asteroid shade";
        let options = RunOptions::default();
        let both = [mission("one", "require salves >= 1", shade), mission("two", "require salves >= 3", shade)];
        assert_eq!(build_plan(&mut client, &both, &options).await.unwrap().required_salves, 3);
        for (other, refusal) in [
            (mission("two", "require module \"Refinery\"", shade), "mission \"two\": mission requirement not met"),
            (mission("two", "", &format!("{shade}\ntravel type:Stargate shade")), "planning step 2 of \"two\": "),
        ] {
            let error = build_plan(&mut client, &[mission("one", "", shade), other], &options).await.unwrap_err();
            assert!(format!("{error:#}").starts_with(refusal), "{error:#}");
        }
    }

    #[tokio::test]
    async fn plan_then_apply_executes_exact_resolved_point_and_detects_tampering_or_drift() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let mission = alone(
            "mission \"Safe Shade\"\nallow scopes observe, nav, ship\n---\ntravel category:Asteroid shade\n",
        );
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };

        let plan = build_plan(&mut client, &mission, &opts)
            .await
            .unwrap();
        assert_eq!(plan.steps[0].destination, Some([12_200.0, 0.0, 0.0]));

        // Tampering with the saved plan fails hash verification.
        let mut tampered = plan.clone();
        tampered.steps[0].destination = Some([99_999.0, 0.0, 0.0]);
        let why = format!("{:#}", apply_plan(&mut client, &tampered, &opts).await.unwrap_err());
        assert!(why.contains("integrity check failed"), "{why}");

        // Its steps may not need more than it allows, also when the hash is right.
        let mut narrow = plan.clone();
        narrow.allow.scopes = vec!["observe".into()];
        narrow.plan_sha256 = narrow.compute_hash().unwrap();
        let why = format!("{:#}", apply_plan(&mut client, &narrow, &opts).await.unwrap_err());
        assert!(why.contains("scope \"nav\""), "{why}");

        // Applying cleanly flies to the exact frozen coordinates.
        let report = apply_plan(&mut client, &plan, &opts)
            .await
            .unwrap();
        assert_eq!(report.steps.len(), 1);
        let fly = client
            .history()
            .iter()
            .find(|c| c.command == "fly_to")
            .unwrap();
        assert_eq!(fly.arguments["x"], json!(12_200.0));
    }

    #[tokio::test]
    async fn a_plan_keeps_each_way_and_names_the_object_in_whose_shade_a_travel_ends() {
        let mut client = MockClient::new();
        seed_space(&mut client);
        let steps = "travel point 20000 0 0\nroute 20000 0 0\nshade clearance=400\ntravel category:Asteroid shade";
        let mission = format!("mission \"Ways\"\nallow scopes observe, nav, ship\n---\n{steps}\n");
        let mission = alone(&mission);
        let opts = RunOptions::default();
        let plan = build_plan(&mut client, &mission, &opts).await.unwrap();
        let ways: Vec<_> = plan.steps.iter().map(|planned| match &planned.step {
            Step::Travel { target: Some(Target::ByBallId(id)), gap, shade: Some(true), .. } => {
                format!("shade of {id} at {gap:?}")
            }
            Step::Travel { point: Some(_), .. } => "travel".into(),
            other => other.kind().into(),
        }).collect();
        assert_eq!(ways, ["travel", "route", "shade", "shade of ast-1 at None"]);
        // What a shade step finds depends on where the ship is by then, so the plan only shows it.
        assert_eq!((&plan.steps[2].destination, &plan.steps[2].detail["behind"]), (&None, &json!("ast-1")));
    }

    #[tokio::test]
    async fn pre_apply_rejects_sunlit_end_hold_overflow_and_insufficient_salves() {
        // 1. Sunlit end with no cover is rejected by build_plan.
        let mut client = MockClient::new();
        seed_space(&mut client);
        let sunlit_mission = alone(
            "mission \"Unsafe Sunlit\"\nallow scopes observe, nav, ship\n---\nroute 20000 0 0\n",
        );
        let err = build_plan(&mut client, &sunlit_mission, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("ends sunlit"), "{err:#}");

        // 2. Mission exceeding hold capacity is rejected by build_plan.
        let mut client2 = MockClient::new();
        seed_space(&mut client2);
        client2.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client2.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 11, "type_name": "Cutting Laser"}]}),
        );
        client2.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 5.0}],
                "containers": [{"free": 2.0}]
            }),
        );
        let harvest_mission = alone(
            "mission \"Overfull\"\nallow scopes observe, nav, cargo, ship, industry\n---\nharvest Silicate stock=500 yields=\"Silica:1\"\nshade\n",
        );
        let err2 = build_plan(&mut client2, &harvest_mission, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err2:#}").contains("hold capacity"), "{err2:#}");

        // 3. Mission requiring more Thermal Salves than aboard is rejected by both build_plan and apply_plan.
        let mut client3 = MockClient::new();
        seed_space(&mut client3);
        client3.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 1.0}],
                "containers": [{"free": 500.0}]
            }),
        );
        let long_sun_mission = alone(
            "mission \"Long Sunlit Leg\"\nrequire salves >= 3\nallow scopes observe, nav, ship\n---\ntravel category:Asteroid shade\n",
        );
        let err3 = build_plan(&mut client3, &long_sun_mission, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err3:#}").contains("Thermal Salve"), "{err3:#}");

        // Plan succeeds with 3 salves aboard, then apply_plan rejects if cargo drops to 1 salve before apply.
        client3.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 3.0}],
                "containers": [{"free": 500.0}]
            }),
        );
        let plan = build_plan(&mut client3, &long_sun_mission, &RunOptions::default())
            .await
            .unwrap();
        assert_eq!(plan.required_salves, 3);
        client3.set_default(
            "list_cargo",
            json!({
                "items": [{"type_name": "Thermal Salve", "quantity": 1.0}],
                "containers": [{"free": 500.0}]
            }),
        );
        let err4 = apply_plan(&mut client3, &plan, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err4:#}").contains("Thermal Salve"), "{err4:#}");
    }
}
