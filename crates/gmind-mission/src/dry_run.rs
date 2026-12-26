//! What a dry run tells of each step, without an order to the ship.

use crate::exec::jump::{Gate, casts_to_gate};
use crate::exec::pickup::{lootable_within, matching_loot_targets};
use crate::exec::shade;
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, resolve_mining_module, resolve_module, resolve_stargate,
    resolve_target,
};
use crate::runner::{OBJECT_GAP_M, POINT_GAP_M, RunOptions, StepOutcome};
use crate::safety::read_safety_snapshot;
use crate::stack::MergedStep;
use crate::step::{ModuleTarget, Step, Target, TypeTarget};
use anyhow::{Result, bail};
use gmind_client::GhostClient;
use serde_json::{Value, json};

/// Tells what each step would do. The game shows what is around the ship now, so a step whose target will be somewhere else
/// is told as `unseen`.
pub(crate) async fn preview(
    client: &mut impl GhostClient,
    steps: &[MergedStep],
    options: &RunOptions,
) -> Result<Vec<StepOutcome>> {
    let mut outcomes = Vec::with_capacity(steps.len());
    for (idx, MergedStep { mission_id, step, .. }) in steps.iter().enumerate() {
        let before = || steps[..idx].iter().map(|merged| &merged.step);
        let is_unseen = match step {
            // The game shows the gates of the whole system.
            Step::Cast { gate_to: Some(_), .. } | Step::Jump { gate_to: Some(_), .. } => before().any(Step::leaves_system),
            _ => has_target_nearby(step) && before().any(Step::goes_far),
        };
        let mut detail = match is_unseen {
            true => json!({"action": step.kind(), "unseen": true}),
            false => plan_step_dry_run(client, step, options).await?,
        };
        match step {
            Step::Cast { .. } => detail["casts"] = json!(1),
            Step::Jump { gate_to, .. } => {
                let casts = casts_to_gate(gate_to.as_deref(), detail["casts"] == 1, before());
                detail["casts"] = json!(u8::from(casts));
            }
            _ => {}
        }
        let (mission, step, status) = (mission_id.clone(), step.kind().into(), "dry_run".into());
        outcomes.push(StepOutcome { mission, index: idx, step, status, detail });
    }
    Ok(outcomes)
}

/// Whether the target of a step is something that the game shows only near the ship.
fn has_target_nearby(step: &Step) -> bool {
    matches!(
        step,
        Step::Travel { target: Some(_), .. }
            | Step::Shade { .. }
            | Step::Harvest { .. }
            | Step::TakeNearby { .. }
            | Step::LootNearby { .. }
            | Step::Dock { .. }
            | Step::BoardShip { .. }
            | Step::SetAssemblyPower { .. }
            | Step::SetAssemblyModuleOnline { .. }
            | Step::StaticCast { .. }
            | Step::Jump { .. }
    )
}

async fn plan_step_dry_run(client: &mut impl GhostClient, step: &Step, options: &RunOptions) -> Result<Value> {
    let detail = match step {
        Step::Travel {
            target: Some(target),
            gap,
            shade,
            ..
        } => {
            let resolved = resolve_target(client, target).await?;
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                json!({
                    "action": "fly_to_shade",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "target_category": resolved.category_name,
                    "target_distance_m": resolved.distance_m.round(),
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                })
            } else {
                json!({
                    "action": "fly_to_object",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "distance_m": resolved.distance_m.round(),
                    "gap_m": gap.unwrap_or(OBJECT_GAP_M),
                })
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            ..
        }
        | Step::Route { point, gap } => json!({
            "action": "fly_to_point",
            "point": point,
            "gap_m": gap.unwrap_or(POINT_GAP_M),
        }),
        Step::Recharge { to } => {
            let vitals = client.call("get_vitals", json!({})).await?;
            let current = vitals["capacitor"].as_f64().unwrap_or(0.0);
            json!({"action": "recharge", "current_mj": current, "target_mj": to})
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let limit = count.unwrap_or(1);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let found: Vec<String> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|o| {
                    o["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                })
                .filter_map(|o| {
                    o["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                })
                .take(limit)
                .collect();
            json!({"action": "take_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::LootNearby {
            object_type,
            radius,
            ..
        } => {
            let lootable = lootable_within(client, radius.unwrap_or(30_000.0)).await?;
            let found = matching_loot_targets(&lootable, object_type.as_deref());
            let found: Vec<String> = found.into_iter().map(|(ball_id, _)| ball_id).collect();
            json!({"action": "loot_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::Shade { radius, .. } => {
            let snap = read_safety_snapshot(client, &options.limits).await?;
            shade::preview(client, &snap, *radius, options).await
        }
        Step::Wait { seconds } => json!({"action": "wait", "seconds": seconds}),
        Step::Use { item_type } => json!({"action": "use_item", "type": item_type}),
        Step::Refuel { amount, fuel_type, .. } => {
            json!({"action": "refuel", "amount": amount, "fuel_type": fuel_type})
        }
        Step::SetModuleOnline { module, online } => {
            let resolved = resolve_module(client, module).await?;
            json!({
                "action": "set_module_online",
                "module_id": resolved.module_id,
                "type_name": resolved.type_name,
                "online": online,
            })
        }
        Step::Dock { target, take, stay } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "dock",
                "target_ball_id": resolved.ball_id,
                "target_type": resolved.type_name,
                "take": take,
                "stay": stay,
            })
        }
        Step::Undock {} => json!({"action": "undock"}),
        Step::BoardShip { target } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "board_ship",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
            })
        }
        Step::SetAssemblyPower { target, on } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "set_assembly_power",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
                "on": on,
            })
        }
        Step::SetAssemblyModuleOnline {
            target,
            module,
            online,
        } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "set_assembly_module_online",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
                "module": module.describe(),
                "online": online,
            })
        }
        Step::RenameShip { name } => json!({"action": "rename_ship", "name": name}),
        Step::Install { module_type } => json!({"action": "install_module", "type": module_type}),
        Step::InstallExterior {
            module_type,
            facing,
        } => json!({"action": "install_exterior_module", "type": module_type, "facing": facing}),
        Step::Uninstall { module_type } => {
            json!({"action": "uninstall_module", "type": module_type})
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            along,
        } => {
            let dest = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                json!({"gate_to": g, "target_id": gate.target_id, "distance_m": gate.distance_m})
            } else if let Some(p) = point {
                json!({"point": p})
            } else {
                json!({"target_id": target_id})
            };
            json!({"action": "cast", "destination": dest, "refuel": refuel, "along": along})
        }
        Step::LaidCast { system, point, size_ls, along } => {
            json!({"action": "laid_cast", "system": system, "point": point, "size_ls": size_ls, "along": along})
        }
        Step::Jump { gate_to, target } => {
            let gate = Gate::find(client, gate_to.as_deref(), target.as_ref()).await?;
            let dest = json!({"gate_to": gate_to, "ball_id": gate.ball_id, "distance_m": gate.distance_m});
            json!({"action": "jump", "destination": dest, "casts": u8::from(gate.takes_cast()?)})
        }
        Step::Harvest {
            kind,
            target,
            stock,
            max_cuts,
            ..
        } => {
            let miner = resolve_mining_module(client).await?;
            let rock = match target {
                Some(t) => resolve_target(client, t).await?,
                None => {
                    resolve_target(
                        client,
                        &Target::ByType(TypeTarget {
                            type_name: kind.clone(),
                            max_distance: None,
                        }),
                    )
                    .await?
                }
            };
            json!({
                "action": "harvest",
                "module": miner.type_name,
                "rock_ball_id": rock.ball_id,
                "stock": stock,
                "max_cuts": max_cuts,
            })
        }
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            fit,
            ..
        } => {
            let mtarget = match (module, module_id) {
                (Some(m), _) => m.clone(),
                (None, Some(id)) => ModuleTarget::ById(*id),
                (None, None) => bail!("craft requires module or module_id"),
            };
            let resolved = resolve_module(client, &mtarget).await?;
            json!({
                "action": "craft",
                "module": resolved.type_name,
                "module_id": resolved.module_id,
                "recipe_id": recipe_id,
                "runs": runs,
                "fit": fit,
            })
        }
        Step::FinishOrders { among_players } => {
            json!({"action": "finish_orders", "among_players": among_players})
        }
        Step::StaticCast { target } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "static_cast",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.type_name,
            })
        }
        Step::ScoutSystem {
            expect_system,
            refuel,
        } => {
            json!({"action": "scout_system", "expect_system": expect_system, "refuel": refuel})
        }
        Step::Backtrack { distance, log_path } => {
            json!({"action": "backtrack", "distance": distance, "log_path": log_path})
        }
        Step::GoHome {
            system_id,
            system_name,
            point,
            refuel,
            shade,
        } => {
            json!({
                "action": "go_home",
                "system_id": system_id.or(options.overlay.fuel.home_system_id),
                "system_name": system_name.as_deref().or(options.overlay.fuel.home_system_name.as_deref()),
                "point": point.or(options.overlay.fuel.home_point),
                "refuel": refuel,
                "shade": shade,
            })
        }
        Step::CrecheExit {} => {
            json!({"action": "creche_exit"})
        }
        Step::Extract {
            want,
            seconds,
            return_to,
            cast_to,
            cast_target_id,
            cast_away,
        } => {
            json!({
                "action": "extract",
                "want": want,
                "seconds": seconds,
                "return_to": return_to,
                "cast_to": cast_to,
                "cast_target_id": cast_target_id,
                "cast_away": cast_away,
            })
        }
        Step::WreckRound {
            lookouts,
            return_to,
            room,
            repeat,
            ..
        } => {
            json!({
                "action": "wreck_round",
                "lookouts": lookouts.as_ref().map(Vec::len),
                "return_to": return_to,
                "room": room,
                "repeat": repeat,
            })
        }
        Step::KiteDrill {
            weapon,
            types,
            max_shots,
            offline_after,
            follow_lead,
            alternate_follow_lead,
            launch_s,
            alternate_launch_s,
            unarmed,
            max_ship_mps,
            cross_mps,
            moves,
            spar,
            ..
        } => {
            json!({
                "action": "kite_drill",
                "weapon": weapon.as_ref().map_or_else(|| json!("Railgun"), |weapon| json!(weapon)),
                "types": types,
                "max_shots": max_shots.unwrap_or(5),
                "offline_after": offline_after,
                "follow_lead": *follow_lead == Some(true),
                "alternate_follow_lead": *alternate_follow_lead == Some(true),
                "launch_s": launch_s.unwrap_or(crate::exec::combat::LAUNCH_S),
                "alternate_launch_s": alternate_launch_s,
                "unarmed": *unarmed == Some(true),
                // A drill that moves fires at any speed unless the step says otherwise.
                "max_ship_mps": max_ship_mps.or(moves.is_none().then_some(crate::exec::combat::CRUISE_MPS)),
                "cross_mps": cross_mps,
                "moves": moves,
                "spar_with": spar.as_ref().map(|spar| &spar.with),
            })
        }
        Step::Weave { spar, weave_deg, .. } => {
            json!({"action": "weave", "spar_with": spar.with, "weave_deg": weave_deg.unwrap_or(30.0)})
        }
        Step::LeapBursts { bursts_s, repeats, throttles, clear_m } => json!({
            "action": "leap_bursts",
            "bursts_s": bursts_s.clone().unwrap_or_else(|| vec![0.25, 0.5, 1.0]),
            "repeats": repeats.unwrap_or(3),
            "throttles": throttles.clone().unwrap_or_else(|| vec![1.0, 0.0]),
            "clear_m": clear_m.unwrap_or(30_000.0),
        }),
        Step::Travel {
            target: None,
            point: None,
            ..
        } => {
            bail!("travel requires either target or point")
        }
        Step::Call {
            command, arguments, ..
        } => {
            json!({"action": "call", "command": command, "arguments": arguments})
        }
    };

    Ok(detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::resolve::add;
    use crate::runner::run_mission;
    use crate::runner::tests::seed_safe_space;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[tokio::test(start_paused = true)]
    async fn a_dry_run_counts_the_casts_on_a_way_through_gates() {
        let gate = [500_000.0, 0.0, 0.0];
        let [to_b, to_c] = ["SYS-B", "SYS-C"].map(|system| json!({"do": "jump", "gate_to": system}));
        let [at_b, at_c] = ["SYS-B", "SYS-C"].map(|system| json!({"do": "cast", "gate_to": system}));
        let by_id = json!({"do": "cast", "target_id": 9});
        let by_ball = json!({"do": "jump", "target": "7001"});
        let to_point = json!({"do": "cast", "point": [9.0e9, 0.0, 0.0]});
        let harvest = json!({"do": "harvest", "kind": "Silicate", "yields": {"Silicate": 1}, "stock": 9});
        const FAR_M: f64 = 2.0e9;
        // The number of casts of each step, and a question mark where it looks for what only shows once the ship is there.
        for (away_m, way, expected) in [
            (400_000.0, vec![&to_b, &to_c, &harvest, &at_b], "0 1? ? 1?"),
            (FAR_M, vec![&to_b, &to_c, &to_point], "1 1? 1"),
            // The cast before a jump has brought the ship to the gate.
            (FAR_M, vec![&at_b, &to_b, &at_c, &to_c, &to_point], "1 0 1? 0? 1"),
            (FAR_M, vec![&by_id, &to_b], "1 0"),
            (FAR_M, vec![&at_b, &by_ball], "1 0?"),
            // It leaves the gate before it jumps.
            (400_000.0, vec![&to_point, &harvest, &to_b], "1 ? 1"),
        ] {
            let mut game = LeapGame::new(add(gate, [0.0, 0.0, away_m]), gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            let steps = parse_mission_str(&json!(way).to_string()).unwrap();
            let options = RunOptions { dry_run: true, ..RunOptions::default() };
            let told = run_mission(&mut game, &steps, &options).await.unwrap().steps;
            let casts = |step: &StepOutcome| step.detail["casts"].as_u64().map(|casts| casts.to_string()).unwrap_or_default();
            let unseen = |step: &StepOutcome| if step.detail["unseen"] == true { "?" } else { "" };
            let told: Vec<_> = told.iter().map(|step| casts(step) + unseen(step)).collect();
            assert_eq!(told.join(" "), expected);
            assert_eq!((game.casts.len(), game.flown_from.len(), game.jump_stage()), (0, 0, 0));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_dry_run_looks_for_no_target_where_the_ship_is_not_yet() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let harvest = json!({"do": "harvest", "kind": "Silicate", "yields": {"Silicate": 1}, "stock": 9});
        let options = RunOptions { dry_run: true, ..RunOptions::default() };
        let to_point = json!({"do": "cast", "point": [9.0e9, 0.0, 0.0], "along": ["Friend"]});
        for (steps, unseen) in [
            (json!([to_point, harvest, {"do": "wait", "seconds": 5}]), Some([false, true, false])),
            // Here is no such rock.
            (json!([harvest]), None),
        ] {
            let steps = parse_mission_str(&steps.to_string()).unwrap();
            let told = run_mission(&mut game, &steps, &options).await;
            match unseen {
                Some(unseen) => {
                    let told: Vec<_> = told.unwrap().steps.into_iter().map(|step| step.detail).collect();
                    assert_eq!(told.iter().map(|step| step["unseen"] == true).collect::<Vec<_>>(), unseen);
                    assert_eq!(told[0]["along"], json!(["Friend"]));
                }
                None => assert!(told.is_err()),
            }
        }
    }

    #[tokio::test]
    async fn dry_run_plans_asteroid_shade_without_mutating() {
        let mut client = MockClient::new();
        client.set_holds_lease(false);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        let steps = parse_mission_str(
            r#"[
                {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 10},
                {"do": "shade"}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();

        assert!(report.dry_run);
        assert_eq!(report.steps.len(), 3);
        assert_eq!(report.steps[0].detail["action"], "fly_to_shade");
        assert_eq!(report.steps[0].detail["target_ball_id"], "ast-1");
        assert_eq!(report.steps[2].detail["behind"], "ast-1");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }
}
