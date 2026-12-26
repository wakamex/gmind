//! Flights that the game guides, watched until they end or something comes up.

use crate::exec::ExecContext;
use crate::exec::dock::{docked, undock};
use crate::exec::escape::{break_off, check_stop_or_combat_signal};
use crate::exec::leap::coast_tau_s;
use crate::exec::nav::{NoWay, ensure_arrived, order_flight, travel_near};
use crate::exec::pace::{Patience, SOON, arrival_due};
use crate::exec::shell::look_after;
use crate::resolve::{norm, object_ball_id, sub};
use crate::runner::RunOptions;
use crate::safety::{SafetySnapshot, SafetyVerdict, evaluate_inflight, read_safety_snapshot};
use anyhow::{Context, Result, bail};
use gmind_client::GhostClient;
use serde_json::json;

pub(crate) async fn fly_point_guarded(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    wait_for_flight_unsuppressed(client, options).await;
    let flight = json!({
        "ball_id": 0,
        "x": point[0],
        "y": point[1],
        "z": point[2],
        "distance": gap_m,
        "go_around": true,
    });
    order_flight(client, flight).await.context("fly_to point failed")?;
    let to = Destination::Point(point);
    monitor_guided_flight(client, to, gap_m, baseline_hull_damage, options).await
}

/// Waits until the game gives the ship back (`suppressed`), which it does 6 s after a landing. Until
/// then it takes `fly_to` but ends the flight at once, and it refuses scans. Undocks a docked ship.
pub(crate) async fn wait_for_flight_unsuppressed(
    client: &mut impl GhostClient,
    options: &RunOptions,
) {
    let mut patience = Patience::new(15, options.poll_interval);
    let look = SOON.min(options.poll_interval);
    let mut first = true;
    while let Ok(flight) = client.call("get_flight_input", json!({})).await
        && flight["suppressed"].as_bool() == Some(true)
    {
        if std::mem::take(&mut first) && docked(client).await {
            let _ = undock(client, options).await;
        } else if !patience.wait(client, &[], look).await {
            break;
        }
    }
}

/// Flies to `gap_m` from an object, most of a long way by Leap, and returns once the ship is there.
pub(crate) async fn fly_object_guarded(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    Box::pin(travel_near(client, ball_id, gap_m, &mut ctx)).await?;
    steer_to_object(client, ball_id, gap_m, baseline_hull_damage, options).await
}

/// How far inside the reach of a drill a travel before it ends on the engines, so that a feral that moves off at 40 m/s, as
/// a Frail Mycena did, stays in reach for 12 s while the drill takes its first looks.
const INSIDE_REACH_M: f64 = 500.0;

/// Flies to `gap_m` from an object as [`fly_object_guarded`] does, before a `kite_drill` whose targets may be `reach_m`
/// away. Where the object is a ship that the game lists, the flight is over as soon as no Leap drives our ship and the
/// object is within that reach, and on the engines it goes only that near, unless `gap_m` is farther.
pub(crate) async fn fly_into_drill_reach(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    reach_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    Box::pin(travel_near(client, ball_id, gap_m, &mut ctx)).await?;
    let in_m = (reach_m - INSIDE_REACH_M).max(gap_m);
    let listed_m = listed_distance_m(client, ball_id).await;
    if let Some(distance_m) = listed_m.filter(|distance_m| *distance_m <= in_m) {
        let record = json!({"target_ball_id": ball_id, "distance_m": distance_m.round(), "reach_m": reach_m});
        options.log_decision("travel_in_drill_reach", record);
        return read_safety_snapshot(client, &options.limits).await;
    }
    let to_m = if listed_m.is_some() { in_m } else { gap_m };
    let arrival = steer_to_object(client, ball_id, to_m, baseline_hull_damage, options).await?;
    ensure_arrived(client).await?;
    Ok(arrival)
}

/// How far away the game lists the ship `ball_id`, where it lists such a ship.
async fn listed_distance_m(client: &mut impl GhostClient, ball_id: &str) -> Option<f64> {
    let ships = client.call("list_ships", json!({})).await.ok()?;
    let ship = ships["ships"].as_array()?.iter().find(|ship| object_ball_id(ship).as_deref() == Some(ball_id))?;
    ship["distance"].as_f64()
}

/// Lets the game steer the ship to `gap_m` from an object, and returns once its flight is over.
pub(crate) async fn steer_to_object(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    wait_for_flight_unsuppressed(client, options).await;
    for attempt in 0..3 {
        let flight = json!({"ball_id": ball_id, "distance": gap_m, "go_around": true});
        order_flight(client, flight).await.context("fly_to target failed")?;
        let to = Destination::Object(ball_id);
        let snap = monitor_guided_flight(client, to, gap_m, baseline_hull_damage, options).await?;
        let suppressed_abort = client
            .call("get_flight_input", json!({}))
            .await
            .ok()
            .is_some_and(|f| {
                f["suppressed"].as_bool() == Some(true)
                    || f["guided"]["last_end"]
                        .as_str()
                        .is_some_and(|s| s.contains("the game took the ship"))
            });
        if !suppressed_abort || attempt == 2 {
            return Ok(snap);
        }
        wait_for_flight_unsuppressed(client, options).await;
    }
    unreachable!("the third attempt returns")
}

#[derive(Clone, Copy)]
pub(crate) enum Destination<'a> {
    Point([f64; 3]),
    Object(&'a str),
}

/// A guided flight this close to its end is over. The last metres take the game several seconds more.
const ARRIVED_M: f64 = 5.0;

pub(crate) async fn monitor_guided_flight(
    client: &mut impl GhostClient,
    to: Destination<'_>,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls, poll);
    let tau_s = coast_tau_s(client).await;
    let mut wait = SOON.min(poll);
    loop {
        if let Some((is_stop, reason)) = check_stop_or_combat_signal(options, &options.limits) {
            let _ = client.call("stop", json!({})).await;
            if is_stop {
                bail!("guided flight stopped cleanly: {reason}");
            }
            return Err(break_off(client, "aborted flight for combat signal", &[reason]).await);
        }
        if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
            let _ = client.call("stop", json!({})).await;
            return Err(NoWay("guided flight did not finish before safety poll timeout".into()).into());
        }
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
        {
            return Err(break_off(client, "aborted flight for safety", &reasons).await);
        }
        look_after(client, &snap, options).await;
        let flight = client.call("get_flight_input", json!({})).await?;
        if flight["guided"]["flight"].is_null() {
            return Ok(snap);
        }
        let distance_m = match to {
            Destination::Point(point) => snap.position.map(|pos| norm(sub(point, pos))),
            Destination::Object(ball_id) => client
                .call("get_direction", json!({"ball_id": ball_id}))
                .await
                .ok()
                .and_then(|direction| direction["distance"].as_f64()),
        };
        wait = match distance_m {
            Some(distance_m) if distance_m <= gap_m + ARRIVED_M => return Ok(snap),
            Some(distance_m) => {
                arrival_due(distance_m - gap_m, ARRIVED_M, snap.speed, tau_s, poll)
            }
            None => poll,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{run_mission, run_steps};
    use crate::runner::tests::seed_safe_space;
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;
    use std::time::Duration;

    #[tokio::test]
    async fn refuses_flight_when_player_is_within_25km() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "other-1", "npc": false, "pilot_name": "NearbyPilot", "distance": 12_000.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "shade"}]"#).unwrap();
        let err = run_mission(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("NearbyPilot"));
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn aborts_and_stops_when_ship_is_targeted_mid_flight() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // The looks before the flight are clear; the first one in flight reports an attacker.
        client.push_reply("list_ships", json!({"ships": []}));
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 18_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "travel", "point": [5000.0, 0.0, 0.0]}]"#).unwrap();
        let err = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("aborted flight for safety"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }
}
