//! Tests of the daemon's loop. Most of them run whole sessions against a simulated game.

use super::*;
use crate::arbiter::tests::{prints, temp_dir};
use crate::daemon::{
    DAEMON_LEASE_RENEW_S, DEFAULT_DEADMAN_TIMEOUT_S, PluginHook, write_park_request, write_stop_request,
};
use crate::exec::gun_game::{Gun, Npc};
use crate::exec::hunter_game::GameHunter;
use ghost_world::hunter::HunterShip;
use crate::exec::leap::ACROSS_THE_NOSE;
use crate::exec::leap_game::{
    Change, Changes, Corruption, LeapGame, PRINTER_ID, Refiner, RepairUnit, SECOND_RAILGUN_ID, SYS_A, SYS_B, heard,
    listen,
};
use crate::mission::{Mission, declared};
use crate::overlay::LocalOverlay;
use crate::plan::{ExecutionPlan, apply_plan, build_plan};
use crate::runner::{RunReport, run_mission, run_missions};
use crate::stack::{StackedMission, load_stacked_missions_from_file, merge_mission_stack};
use crate::step::parse_mission_str;
use crate::telemetry::LoggingClient;
use ghost_world::atlas::WreckField;
use ghost_world::shapes::{add, dot, normalize, scale};
use gmind_client::{GameError, MockClient};
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;

/// A session that has just begun, aboard a ship at rest in shade.
async fn begin<'a>(game: &'a mut LeapGame, config: &'a DaemonConfig, overlay: &LocalOverlay) -> Session<'a, LeapGame> {
    let (options, signals) = (RunOptions::by(overlay.clone()), Arc::clone(&game.signals));
    let stack = StackWatch::new(config.stack_file.clone());
    Session::begin(game, Some(config), stack, &options, 0, signals, LeaseHeartbeat::new()).await
}

fn in_folder(tag: &str) -> (PathBuf, DaemonConfig) {
    let dir = std::env::temp_dir().join(format!("gmind_session_{tag}_{}_{}", std::process::id(), now_ms()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut config = DaemonConfig::with_defaults(dir.join("stack.toml")).unwrap();
    (config.control_file, config.status_file) = (dir.join("control.json"), dir.join("status.json"));
    (config.atlas_path, config.overlay_path) = (None, None);
    (dir, config)
}

#[tokio::test(start_paused = true)]
async fn no_order_goes_by_a_look_from_before_the_lease_was_claimed_anew() {
    let (dir, config) = in_folder("reclaimed");
    let mut game = LeapGame::new([172.0e9, 0.0, 0.0], [0.0; 3], 0.0);
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    assert!(session.observe().await.unwrap().is_some());
    session.heartbeat.mark_reclaimed();
    assert!(session.observe().await.unwrap().is_none());
    assert!(session.observe().await.unwrap().is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_modules_are_looked_up_again_when_the_ship_has_its_power_back() {
    let (dir, config) = in_folder("power");
    let mut game = LeapGame::new([172.0e9, 0.0, 0.0], [0.0; 3], 0.0);
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    // The game tells of the power every few ticks.
    for (powered, looks) in [(true, 1), (false, 1), (true, 2), (true, 2)] {
        session.client.mock.set_default("list_abilities", json!({"ship_powered": powered, "modules": []}));
        for _ in 0..6 {
            session.observe().await.unwrap();
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        assert_eq!((session.was_powered, session.client.calls["list_modules"]), (powered, looks));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_ship_gets_the_name_that_the_overlay_wants() {
    let (dir, config) = in_folder("name");
    for (wanted, renames) in [(None, 0), (Some(" "), 0), (Some("Example"), 1)] {
        let mut game = LeapGame::new([172.0e9, 0.0, 0.0], [0.0; 3], 0.0);
        let overlay = LocalOverlay { preferred_ship_name: wanted.map(str::to_owned), ..LocalOverlay::default() };
        for _ in 0..2 {
            begin(&mut game, &config, &overlay).await;
            assert_eq!(game.names.len(), renames, "{wanted:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_wait_for_the_next_tick_ends_with_an_event_or_with_the_leap() {
    let (signals, options) = (EventSignals::new(), RunOptions::default());
    let mut client = MockClient::new();
    client.set_default("get_ship_state", json!({"position": [1.0e6, 0.0, 0.0], "speed": 0.0}));
    client.set_default("get_flight_input", json!({"forward": [-1.0, 0.0, 0.0]}));
    let tick = Duration::from_secs(1);
    let looks = |client: &MockClient| {
        client.history().iter().filter(|call| call.command == "get_flight_input").count()
    };

    let started = Instant::now();
    let leg = LeapLeg::toward(&mut client, json!(1), [0.0; 3], 0.0, &RunOptions::default()).await;
    let leap = LeapUnderWay { goal_id: "flight".into(), leg, coasts: false, due: started + tick / 2 };
    let leap = leap.look(&mut client, &options).await;
    assert_eq!(looks(&client), 0, "it looked before the look was due");

    signals.ingest(&json!({"event": "came_to_rest", "payload": {}}), None);
    let no_fight = || None::<(&FightTrack, &mut MockClient)>;
    let no_helm = || None::<(&mut Helm, &mut MockClient)>;
    let leap = wait_for_tick(started + tick, leap, no_fight(), no_helm(), &signals, &mut client, &options).await;
    assert!(leap.is_some() && started.elapsed().is_zero(), "the event did not end the wait");

    // The game refuses the Leap at the first look.
    client.push_error("activate_module", GameError::new(-32000, "client", "no capacitor"));
    let leap = wait_for_tick(started + tick, leap, no_fight(), no_helm(), &signals, &mut client, &options).await;
    assert!(leap.is_none());
    assert_eq!((looks(&client), started.elapsed()), (1, tick / 2), "the next tick is late");

    let leap = wait_for_tick(started + tick, None, no_fight(), no_helm(), &signals, &mut client, &options).await;
    assert!(leap.is_none());
    assert_eq!(started.elapsed(), tick);
}

#[tokio::test]
async fn arbiter_daemon_runs_foreground_travel_and_background_craft_concurrently_and_preempts_on_pipe1_hit()
{
    let dir = temp_dir("concurrent");
    let stack_path = dir.join("stack.toml");
    let travel_path = dir.join("travel.json");
    let craft_path = dir.join("craft.json");
    let travel = r#"[{"do": "travel", "point": [50000.0, 0.0, 0.0], "gap": 50.0}]"#;
    let craft = r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 1}]"#;
    std::fs::write(&travel_path, declared(travel)).unwrap();
    std::fs::write(&craft_path, declared(craft)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![
                crate::stack::StackFileEntry {
                    id: "fg-travel".into(),
                    priority: 2,
                    path: travel_path.display().to_string(),
                    params: BTreeMap::new(),
                },
                crate::stack::StackFileEntry {
                    id: "bg-craft".into(),
                    priority: 1,
                    path: craft_path.display().to_string(),
                    params: BTreeMap::new(),
                },
            ],
        },
    )
    .unwrap();

    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "get_shell_status",
        json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
    );
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default(
        "list_landmarks",
        json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
    );
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
    );
    client.set_default("get_collision_shapes", json!({"shapes": []}));
    client.push_reply(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
    );
    client.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
    );
    client.set_default("fly_to", json!({"ok": true}));
    client.set_default("start_job", json!({"ok": true}));
    client.set_default("collect_output", json!({"ok": true}));
    client.set_default("stop", json!({"ok": true}));

    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let signals = EventSignals::new();
    let heartbeat = LeaseHeartbeat::new();
    // Tick 1: both bg-craft (`start_job`) AND fg-travel (`fly_to`) fire on the SAME tick!
    // Tick 2: simulate Pipe 1 `industry_job_ready` -> collects craft while continuing travel!
    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        Arc::clone(&signals),
        Arc::clone(&heartbeat),
    )
    .await
    .unwrap();
    assert_eq!(rep.ticks, 2);
    assert!(
        client.history().iter().any(|c| c.command == "fly_to"),
        "foreground travel must run"
    );
    assert!(
        client.history().iter().any(|c| c.command == "start_job"),
        "background craft must run concurrently on free Printer slot"
    );

    // Now inject a Pipe 1 manual Cutting Laser hit -> P0 Safety Shield preempts immediately!
    signals.ingest(
        &json!({"event": "game_message", "payload": {"kind": "combat", "text": "95 hits from RaiderLaser"}}),
        None,
    );
    let cfg2 = DaemonConfig { max_ticks: 1, ..cfg };
    let rep2 = run_arbiter_daemon_session(
        &mut client,
        &cfg2,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        signals,
        heartbeat,
    )
    .await
    .unwrap();
    assert_eq!(rep2.guard_escapes, 1, "Pipe 1 combat hit must trigger P0 safety escape");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_swap_waits_for_safe_boundary_then_persists_state_and_exits() {
    let dir = temp_dir("swap");
    let ctrl_path = dir.join("daemon.control.json");
    let status_path = dir.join("daemon.status.json");
    let state_path = dir.join("daemon_state.json");
    crate::daemon::write_swap_request(&ctrl_path, "upgrade to v0.2.0").unwrap();

    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    // Tick 1: hot sunlit + hostile raider -> P0 escape active -> swap MUST WAIT!
    // Tick 2: safe shaded + no threats -> chain closes -> swap saves state and exits cleanly!
    client.push_reply(
        "get_temperature",
        json!({"external": 650.0, "internal": 460.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    client.push_reply(
        "list_ships",
        json!({"ships": [{"ball_id": "r-1", "npc": true, "name": "Raider", "distance": 5_000.0, "attacking_me": true}]}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
    );
    client.set_default("get_collision_shapes", json!({"shapes": []}));
    client.set_default("fly_to", json!({"ok": true}));
    client.set_default("stop", json!({"ok": true}));

    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: ctrl_path.clone(),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 10,
    };
    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();

    assert!(rep.stopped_cleanly);
    assert!(rep.ticks >= 2, "swap must defer past tick 1 active escape");
    assert!(
        rep.stop_reason.as_deref().is_some_and(|r| r.starts_with("swap:")),
        "{:?}",
        rep.stop_reason
    );
    assert!(!ctrl_path.exists(), "swap control file must be cleared on handoff");
    assert!(state_path.exists(), "daemon_state.json must be flushed before swap exit");
    let st = crate::daemon::read_daemon_status(&status_path).unwrap().unwrap();
    assert_eq!(st.state, "ready_for_swap");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_emits_mode_transitions_craft_decisions_beam_overview_and_reloads_overlay() {
    let dir = temp_dir("watch_parity");
    let log_path = dir.join("watch.ndjson");
    let overlay_path = dir.join("overlay.toml");
    let stack_path = dir.join("stack.toml");
    let craft_path = dir.join("craft.json");
    std::fs::write(&overlay_path, "avoid_pilots = []\n").unwrap();
    let craft = r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 1, "keep": ["Platinoids"]}]"#;
    std::fs::write(&craft_path, declared(craft)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                id: "salves".into(),
                priority: 2,
                path: craft_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    raw.set_default("get_beam_state", json!({"firing": false}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default(
        "list_modules",
        json!({"modules": [{"module_id": 55, "type_name": "Cutting Laser"}]}),
    );
    let stacks = crate::exec::craft::tests::stock_up(&mut raw, 77);
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.push_reply(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
    );
    raw.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
    );
    raw.set_default("start_job", json!({"ok": true}));
    raw.set_default("collect_output", json!({"ok": true}));

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: Some(overlay_path),
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 32,
    };
    let signals = EventSignals::new();
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        signals,
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(logged);
    drop(sink);

    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"args\":{\"module_id\":55},\"kind\":\"poll\",\"name\":\"get_beam_state\""), "{body}");
    let job = format!("\"args\":{{\"item_ids\":{stacks},\"module_id\":11,\"recipe_id\":77,\"runs\":1}},\"kind\":\"poll\",\"name\":\"start_job\"");
    assert!(body.contains(&job), "{body}");
    assert!(body.contains("\"args\":{\"module_id\":11},\"kind\":\"poll\",\"name\":\"collect_output\""), "{body}");
    assert!(body.contains("\"name\":\"list_overview\""), "{body}");
    assert!(body.contains("\"from\":\"Rest\",\"to\":\"Mission\""), "{body}");
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"craft_started\""), "{body}");
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"crafted\""), "{body}");

    let state_path = dir.join("daemon_state.json");
    assert!(state_path.exists(), "daemon_state.json must be saved");
    let persisted = ArbiterState::load(&state_path).unwrap();
    assert!(
        persisted.active_jobs.is_empty(),
        "CollectCraft must clear active_jobs in daemon_state.json, found {:?}",
        persisted.active_jobs
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn emergency_park_preempts_missions_flies_to_nearest_shade_and_holds() {
    let dir = temp_dir("park_now");
    let ctrl_path = dir.join("daemon.control.json");
    let status_path = dir.join("daemon.status.json");
    let stack_path = dir.join("stack.toml");
    let travel_path = dir.join("travel.json");
    std::fs::write(&travel_path, declared(r#"[{"do": "travel", "point": [90000.0, 0.0, 0.0]}]"#)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                id: "far-trip".into(),
                priority: 1,
                path: travel_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();
    crate::daemon::write_park_request(&ctrl_path, "alarm triggered").unwrap();

    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 20.0}),
    );
    // Tick 1: sunlit -> park flies to nearest shade behind ast-1.
    // Tick 2: shaded and moving -> park issues Stop and transitions to parked_in_shade.
    client.push_reply(
        "get_temperature",
        json!({"external": 480.0, "internal": 200.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("get_cast_status", json!({"plotted": false}));
    client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    client.set_default("list_modules", json!({"modules": []}));
    client.set_default("list_cargo", json!({"items": []}));
    client.set_default("list_overview", json!({"objects": []}));
    client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
    );
    client.set_default("get_collision_shapes", json!({"shapes": []}));
    client.set_default("fly_to", json!({"ok": true}));
    client.set_default("stop", json!({"ok": true}));

    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: ctrl_path.clone(),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();

    let fly_calls: Vec<_> = client.history().iter().filter(|c| c.command == "fly_to").collect();
    assert!(!fly_calls.is_empty(), "park while sunlit must fly to nearest certified shade");
    assert!(
        fly_calls.iter().all(|c| c.arguments["x"].as_f64().unwrap_or(0.0) < 50_000.0),
        "park must preempt the 90 km mission destination: {fly_calls:?}"
    );
    assert!(client.history().iter().any(|c| c.command == "stop"), "park in shade must stop");
    let persisted = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(persisted.goals.is_empty(), "park must clear active mission goals");
    assert!(ctrl_path.exists(), "park control file must remain active until cleared");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn idle_arbiter_refuels_from_cargo_restores_power_and_alarms_on_low_fuel_reserve() {
    let dir = temp_dir("fuel_guard");
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();

    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    // Tick 1: bays dry (0 kg) + ship unpowered; after refuel bays are 200 kg so tick 2 restores power,
    // while total fuel (200 + 100 = 300 kg < 500 kg reserve) emits decision/fuel_low.
    raw.push_reply(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 0.0}),
    );
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 200.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": false, "abilities": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0}]}),
    );
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default("refuel", json!({"loads": 1, "pending": false}));
    raw.set_default("set_ship_power", json!({"ok": true}));

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    let inner = logged.into_inner();
    drop(sink);

    assert!(inner.history().iter().any(|c| c.command == "refuel" && c.arguments == json!({"item_id": 5001})));
    assert!(inner.history().iter().any(|c| c.command == "set_ship_power" && c.arguments == json!({"on": true})));
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"fuel_guard\""), "{body}");
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"fuel_low\""), "{body}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_drops_failing_goal_with_goal_failed_and_reconciles_stack_removals() {
    let dir = temp_dir("fail_reconcile");
    let log_path = dir.join("watch.ndjson");
    let status_path = dir.join("daemon.status.json");
    let stack_path = dir.join("stack.toml");
    let bad_cast = dir.join("bad_cast.json");
    let keep_travel = dir.join("keep_travel.json");
    std::fs::write(&bad_cast, declared(r#"[{"do": "cast", "point": [100000.0, 0.0, 0.0]}]"#)).unwrap();
    std::fs::write(&keep_travel, declared(r#"[{"do": "travel", "point": [90000.0, 0.0, 0.0]}]"#)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![
                crate::stack::StackFileEntry {
                    id: "bad-cast".into(),
                    priority: 1,
                    path: bad_cast.display().to_string(),
                    params: BTreeMap::new(),
                },
                crate::stack::StackFileEntry {
                    id: "long-route".into(),
                    priority: 2,
                    path: keep_travel.display().to_string(),
                    params: BTreeMap::new(),
                },
            ],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default("list_cargo", json!({"items": []}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default("fly_to", json!({"ok": true}));
    // Force invalid_params on get_cast_quote so bad-cast drops immediately on attempt 1!
    raw.push_error(
        "get_cast_quote",
        gmind_client::GameError::new(-32602, "invalid_params", "bad cast param"),
    );

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path.clone(),
        control_file: dir.join("daemon.control.json"),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _ = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();

    let state_after_fail = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(
        !state_after_fail.goals.iter().any(|g| g.id == "bad-cast"),
        "fatal invalid_params must drop failing goal immediately"
    );
    assert!(
        state_after_fail.goals.iter().any(|g| g.id == "long-route"),
        "other valid goals stay active"
    );
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"kind\":\"decision\",\"name\":\"goal_failed\""), "{body}");
    let removals = || {
        let removed = decisions(&log_path).into_iter().filter(|r| r["name"] == "goal_removed");
        removed.map(|r| r["payload"].clone()).collect::<Vec<_>>()
    };
    assert_eq!(removals(), [json!(null); 0], "a failed goal is not a removed one");

    // Now empty stack.toml (missions = []) -> declarative reconciliation must remove long-route!
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![],
        },
    )
    .unwrap();
    let _ = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    let state_after_empty = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(
        state_after_empty.goals.is_empty(),
        "emptying stack.toml must remove active goals from daemon_state.json"
    );
    sink.flush();
    let reason = "removed from stack manifest";
    assert_eq!(removals(), [json!({"goal_id": "long-route", "reason": reason})]);

    drop(logged);
    drop(sink);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn arbiter_preemptively_prints_field_fuel_and_logs_fuel_headroom() {
    let dir = temp_dir("preemptive_fuel");
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();

    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 350.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default(
        "list_cargo",
        json!({"items": [
            {"type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0},
            {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
            {"type_name": "Organics", "type_id": 96697, "quantity": 600.0}
        ]}),
    );
    raw.push_reply(
        "list_industry",
        json!({"modules": [{"module_id": 88, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
    );
    raw.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 88, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
    );
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default("start_job", json!({"ok": true}));
    raw.set_default("collect_output", json!({"ok": true}));

    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(30_000_001);
    overlay.fuel.return_casts_from_away = Some(4);
    overlay.fuel.per_cast_fuel_kg = Some(170.0);
    overlay.fuel.escape_reserve_kg = Some(200.0);

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let signals = EventSignals::new();
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::by(overlay)
        },
        0,
        signals,
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    let inner = logged.into_inner();
    drop(sink);

    assert!(
        inner.history().iter().any(|c| c.command == "start_job"
            && c.arguments["module_id"] == json!(88)
            && c.arguments["recipe_id"] == json!(RECIPE_FIELD_FUEL_ID)
            && c.arguments["runs"].as_u64().is_some_and(|r| (1..=5).contains(&r))),
        "expected pre-emptive r300 Field Fuel print on Emergency Printer: {:?}",
        inner.history()
    );
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"name\":\"fuel_headroom\""), "{body}");
    assert!(body.contains("\"name\":\"fuel_print\""), "{body}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bingo_fuel_refuses_outbound_cast_and_auto_queues_configured_home_mission() {
    let dir = temp_dir("bingo_home");
    let log_path = dir.join("watch.ndjson");
    let stack_path = dir.join("stack.toml");
    let survey_path = dir.join("survey.json");
    let home_path = dir.join("home.json");
    std::fs::write(&survey_path, declared(r#"[{"do": "cast", "target_id": 600001}]"#)).unwrap();
    std::fs::write(&home_path, declared(r#"[{"do": "wait", "seconds": 1}]"#)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                id: "survey-1".into(),
                priority: 2,
                path: survey_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    // Away system with 700 kg fuel (0 cargo): 4 return casts * 170 + 200 escape = 880 kg floor.
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 700.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default("list_cargo", json!({"items": []}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
    );
    raw.set_default("cast_plot", json!({"ok": true}));

    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(30_000_001);
    overlay.fuel.home_mission = Some(home_path.display().to_string());
    overlay.fuel.return_casts_from_away = Some(4);
    overlay.fuel.escape_reserve_kg = Some(200.0);

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::by(overlay)
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    let inner = logged.into_inner();
    drop(sink);

    // Cast MUST NOT have been plotted (refused at bingo_fuel before cast_plot!).
    assert!(
        !inner.history().iter().any(|c| c.command == "cast_plot"),
        "bingo fuel must refuse outbound cast before cast_plot"
    );
    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"name\":\"bingo_fuel\""), "{body}");
    assert!(body.contains("\"name\":\"bingo_home_queued\""), "{body}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn escape_resolved_drop_foreground_emits_goal_failed_and_logs_sunlit_harvest_search() {
    let dir = temp_dir("escape_drop_goal_failed");
    let log_path = dir.join("watch.ndjson");
    let status_path = dir.join("daemon.status.json");
    let stack_path = dir.join("stack.toml");
    let harvest_path = dir.join("harvest.json");
    let harvest = r#"[{"do": "harvest", "kind": "Ingot", "stock": 100.0, "yields": {"Tetrataenite": 1.0}}]"#;
    std::fs::write(&harvest_path, declared(harvest)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                id: "survey-hot-site".into(),
                priority: 1,
                path: harvest_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    // Tick 1: extreme 1,100 K sunlight + internal 470 K (Inflight heat escape, drops foreground).
    // Tick 2: shaded (2.7 K) + cool (120 K) -> EscapeTick::Resolved { drop_foreground: true }.
    raw.push_reply(
        "get_temperature",
        json!({"external": 1100.0, "internal": 470.0, "overheat_at": 500.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 800.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    let salve = json!({"items": [{"item_id": 7, "type_name": "Thermal Salve", "quantity": 1}]});
    raw.set_default("list_cargo", salve);
    raw.set_default("use_item", json!({"used": true}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 6_000.0}]}),
    );
    raw.set_default(
        "list_signatures",
        json!({"signatures": [{"scan_id": "-1000000000000000099", "title": "Belt", "distance": 260_000.0}]}),
    );
    raw.set_default("stop", json!({"ok": true}));

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: status_path.clone(),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 2,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            auto_resume: false,
            log: Some(sink.clone()),
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(logged);
    drop(sink);

    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"name\":\"harvest_search\""), "sunlit heat escape must still log harvest_search: {body}");
    assert!(body.contains("\"Grist\":1"), "{body}");
    assert!(body.contains("\"name\":\"goal_failed\""), "displaced foreground goal must emit goal_failed: {body}");
    assert!(body.contains("\"goal_id\":\"survey-hot-site\""), "{body}");
    assert!(body.contains("displaced by escape"), "{body}");

    let st = crate::daemon::read_daemon_status(&status_path).unwrap().unwrap();
    assert_eq!(st.last_event.as_deref(), Some("goal_failed: survey-hot-site"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bingo_fuel_with_home_mission_route_queues_go_home_automatically() {
    let dir = temp_dir("bingo_home_route");
    let log_path = dir.join("watch.ndjson");
    let stack_path = dir.join("stack.toml");
    let survey_path = dir.join("survey.json");
    std::fs::write(&survey_path, declared(r#"[{"do": "cast", "target_id": 600001}]"#)).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                id: "survey-away".into(),
                priority: 2,
                path: survey_path.display().to_string(),
                params: BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let mut raw = MockClient::new();
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_003, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 700.0}),
    );
    raw.set_default("list_ships", json!({"ships": []}));
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default("list_cargo", json!({"items": []}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    raw.set_default("list_nearby", json!({"objects": []}));
    raw.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
    );
    raw.set_default("cast_plot", json!({"ok": true}));

    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(30_000_001);
    overlay.fuel.home_system_name = Some("SYS-HOME".into());
    overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
    overlay.fuel.home_mission = Some("route".into());
    overlay.fuel.return_casts_from_away = Some(4);
    overlay.fuel.escape_reserve_kg = Some(200.0);

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = DaemonConfig {
        stack_file: stack_path,
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 1,
    };
    let _rep = run_arbiter_daemon_session(
        &mut logged,
        &cfg,
        &RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::by(overlay)
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    sink.flush();
    drop(logged);
    drop(sink);

    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"name\":\"bingo_fuel\""), "{body}");
    assert!(body.contains("\"name\":\"bingo_home_queued\""), "{body}");
    assert!(body.contains("\"mode\":\"route\""), "{body}");

    let st = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
    assert!(
        st.goals.iter().any(|g| g.id == "bingo-home"
            && matches!(&g.goal, GoalKind::DelegatedStep { step, .. } if matches!(step.as_ref(), Step::GoHome { .. }))),
        "expected bingo-home GoHome goal in daemon_state.json: {:?}",
        st.goals
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_session_claims_the_lease_to_act_and_ends_without_acting_once_it_is_lost() {
    let dir = temp_dir("lease_gone");
    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 100.0}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "quantity": 100.0}]}),
    );
    client.set_default("refuel", json!({"loads": 1, "pending": false}));
    let cfg = DaemonConfig {
        stack_file: dir.join("missing.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: None,
        overlay_path: None,
        duel_policy_path: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::ZERO,
        max_ticks: 1,
    };
    let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
    let refuels = |c: &MockClient| c.history().iter().filter(|r| r.command == "refuel").count();

    // A ship this low on fuel is refuelled at once.
    client.set_holds_lease(false);
    run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    let sent = refuels(&client);
    assert!(sent > 0 && client.holds_lease());

    // Nothing would renew it any more.
    let heartbeat = LeaseHeartbeat::new();
    heartbeat.mark_lost();
    let err = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        heartbeat,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("writer lease"), "{err:#}");
    assert_eq!(refuels(&client), sent);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Scripted printer that holds one job at a time, finished once somebody has looked `looks` times.
struct PrinterGame {
    mock: MockClient,
    name: &'static str,
    job: Option<u64>,
    looks: u32,
    started: Vec<u64>,
    collected: Vec<u64>,
    /// Each claim of the writer lease, and each time it was given back.
    leases: Vec<bool>,
}

impl GhostClient for PrinterGame {
    type Beside = MockClient;

    async fn beside(&self) -> Result<MockClient> {
        self.mock.beside().await
    }

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        match command {
            "list_industry" => {
                let state = if self.looks == 0 { "ready" } else { "running" };
                self.looks = self.looks.saturating_sub(1);
                Ok(json!({"modules": [{
                    "job": self.job.map(|recipe| json!({"recipe_id": recipe, "state": state})),
                    "kind": "printer",
                    "module_id": 11,
                    "name": self.name,
                    "online": true
                }]}))
            }
            "start_job" => {
                assert!(self.mock.holds_lease(), "another program could act now");
                anyhow::ensure!(self.job.is_none(), "the printer still holds a job");
                let recipe = arguments["recipe_id"].as_u64().unwrap();
                self.job = Some(recipe);
                self.started.push(recipe);
                Ok(json!({"started": true}))
            }
            "collect_output" => {
                anyhow::ensure!(self.looks == 0, "the job is not finished");
                self.collected.extend(self.job.take());
                Ok(json!({"collected": true}))
            }
            _ => self.mock.call(command, arguments).await,
        }
    }

    fn kept(&mut self) -> Option<&mut gmind_client::Kept> {
        None
    }

    fn since_landing(&self) -> Option<Duration> {
        None
    }

    fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
        None
    }

    fn set_harmless(&self, _ships: HashSet<String>) {}

    fn is_in_front(&self) -> Option<bool> {
        None
    }

    fn holds_lease(&self) -> bool {
        self.mock.holds_lease()
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        self.leases.push(true);
        self.mock.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.leases.push(false);
        self.mock.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.mock.wait_event(names, timeout).await
    }
}

impl PrinterGame {
    /// A ship at rest in the shade whose printer holds a job of recipe `job`.
    fn holding(name: &'static str, job: u64) -> Self {
        let mut mock = MockClient::new();
        mock.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        mock.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        mock.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        mock.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 900.0}),
        );
        mock.set_default("list_ships", json!({"ships": []}));
        let module = json!({"module_id": 11, "type_name": name, "group_name": "Manufacturing", "online": true});
        mock.set_default("list_modules", json!({"modules": [module]}));
        let (job, looks) = (Some(job), 0);
        Self { mock, name, job, looks, started: Vec::new(), collected: Vec::new(), leases: Vec::new() }
    }

    /// Runs the daemon for `max_ticks` on the stack file in `dir`, and returns how many missions it finished.
    async fn run_daemon(&mut self, dir: &Path, sink: &crate::telemetry::LogSink, max_ticks: u64) -> u64 {
        let cfg = DaemonConfig {
            stack_file: dir.join("stack.toml"),
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
                hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks,
        };
        let options = RunOptions {
            poll_interval: Duration::ZERO,
            log: Some(sink.clone()),
            ..RunOptions::default()
        };
        let session = run_arbiter_daemon_session(
            self,
            &cfg,
            &options,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        );
        session.await.unwrap().stack_runs
    }
}

#[tokio::test]
async fn the_fuel_mission_empties_the_printer_and_prints_two_batches() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../missions/print-fuel.gmind");
    for name in ["Emergency Printer", "Printer"] {
        // The printer is done with the last job, or still at it.
        for looks in [0, 3] {
            let params = BTreeMap::from([("printer".to_owned(), name.to_owned())]);
            let mission = crate::mission::parse_mission_doc_file(&file, &params).unwrap();
            let mut game = PrinterGame { looks, ..PrinterGame::holding(name, 315) };
            game.try_claim("test", 30).await.unwrap();
            let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
            run_mission(&mut game, &mission.steps, &options).await.unwrap();
            assert_eq!((game.collected, game.started), (vec![315, 300, 300], vec![300, 300]), "{name}, {looks}");

            let dir = temp_dir(&format!("fuel_{looks}_{}", name.len()));
            let entry = crate::stack::StackFileEntry {
                id: "fuel".into(),
                priority: 2,
                path: file.display().to_string(),
                params,
            };
            let stack = crate::stack::StackFile { format: 1, missions: vec![entry] };
            crate::stack::save_stack_file(&dir.join("stack.toml"), &stack).unwrap();
            let sink = crate::telemetry::LogSink::spawn(dir.join("watch.ndjson"), "gmind-daemon").unwrap();
            let mut game = PrinterGame { looks, ..PrinterGame::holding(name, 315) };
            let done = game.run_daemon(&dir, &sink, 200).await;
            assert_eq!((game.collected, game.started), (vec![315, 300, 300], vec![300, 300]), "{name}, {looks}");
            assert_eq!(done, 1, "{name}, {looks}");
            sink.flush();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[tokio::test]
async fn craft_goal_counts_only_the_batches_it_started_across_a_restart() {
    // What an earlier mission left in the printer: another recipe, or one of the same kind.
    for (leftover, machine) in [(315, r#""module_id": 11"#), (300, r#""module": "Emergency Printer""#)] {
        let dir = temp_dir(&format!("craft_leftover_{leftover}"));
        let log_path = dir.join("watch.ndjson");
        let stack_path = dir.join("stack.toml");
        let craft_path = dir.join("fuel.json");
        let step = format!(r#"{{"do": "craft", {machine}, "recipe_id": 300, "runs": 5}}"#);
        std::fs::write(&craft_path, declared(&format!("[{step}, {step}]"))).unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    id: "fuel".into(),
                    priority: 2,
                    path: craft_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        // The first session ends while the goal's first batch is still in the printer.
        let mut game = PrinterGame::holding("Emergency Printer", leftover);
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let mut goals_done = 0;
        for max_ticks in [5, 80] {
            goals_done += game.run_daemon(&dir, &sink, max_ticks).await;
        }
        sink.flush();

        assert_eq!(game.collected, [leftover, 300, 300], "leftover {leftover}");
        assert_eq!((game.started, goals_done), (vec![300, 300], 1), "leftover {leftover}");
        let log = std::fs::read_to_string(&log_path).unwrap();
        let records = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap());
        let crafted: Vec<Value> = records
            .filter(|r| r["name"] == "crafted")
            .map(|r| r["payload"]["recipe_id"].clone())
            .collect();
        assert_eq!(crafted, [leftover, 300, 300], "leftover {leftover}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The game takes five runs in a job.
#[tokio::test(start_paused = true)]
async fn a_craft_goes_on_with_the_runs_that_one_job_does_not_take() {
    let craft = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 12}]).to_string();
    let flight = json!([flight_for(90.0)]).to_string();
    // The daemon starts again while the first job, or the last one, is in the printer.
    for (tag, missions, sessions) in [
        ("alone", vec![("prints", craft.as_str())], vec![80]),
        ("beside_a_flight", vec![("flight", &flight), ("prints", &craft)], vec![110]),
        ("restarted_at_the_first", vec![("prints", &craft)], vec![5, 80]),
        ("restarted_at_the_last", vec![("prints", &craft)], vec![32, 40]),
    ] {
        let (mut game, _) = game_at_rest();
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().most_runs) = (Some(10.0), Some(5));
        let dir = temp_dir(&format!("runs_{tag}"));
        put_all_on_stack(&dir, &missions);
        let mut logs = Vec::new();
        for ticks in sessions {
            let (state, log) = Box::pin(watch_session(&mut game, &dir, ticks, None)).await.unwrap();
            logs.push((state.goals.len(), log));
        }
        let printer = game.printer.borrow();
        assert_eq!((&printer.runs[..], printer.collected.len()), (&[5, 5, 2][..], 3), "{tag}: {printer:?}");
        let (goals_left, log) = logs.last().unwrap();
        assert_eq!((*goals_left, told(log, "goal_error").len()), (0, 0), "{tag}: {log:#?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// What a job has made is aboard also when the answer that says so was lost, or when somebody else has taken it out.
#[tokio::test(start_paused = true)]
async fn a_job_that_is_gone_from_its_machine_is_not_made_again() {
    /// Its name, the missions, the ticks of a session, which answers are lost, and what happens between two sessions.
    type Case<'a> = (&'a str, Vec<(&'a str, &'a str)>, u64, fn(usize) -> bool, Change);
    let craft = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 12}]).to_string();
    let flight = r#"[{"do": "wait", "seconds": 90, "parked_ok": 12}]"#;
    let (alone, beside_a_flight) = (vec![("prints", craft.as_str())], vec![("flight", flight), ("prints", &craft)]);
    let by_hand = |game: &mut LeapGame| _ = game.reply("collect_output", &json!({"module_id": PRINTER_ID})).unwrap();
    // The game takes five runs in a job, so there are three. An answer that is lost takes only its own connection along.
    let cases: [Case; 6] = [
        ("the_first", alone.clone(), 80, |before| before == 0, |_| ()),
        ("the_last", alone.clone(), 80, |before| before == 2, |_| ()),
        ("each", alone.clone(), 80, |_| true, |_| ()),
        ("the_first_beside_a_flight", beside_a_flight.clone(), 80, |before| before == 0, |_| ()),
        ("each_beside_a_flight", beside_a_flight, 80, |_| true, |_| ()),
        ("by_hand_while_the_daemon_is_away", alone, 5, |_| false, by_hand),
    ];
    for (tag, missions, ticks, loses, meanwhile) in cases {
        let (mut game, _) = game_at_rest();
        let dir = temp_dir(&format!("gone_{tag}"));
        put_all_on_stack(&dir, &missions);
        let (job_s, made) = (10.0, game.printer.clone());
        (made.borrow_mut().job_s, made.borrow_mut().most_runs) = (Some(job_s), Some(5));
        made.borrow_mut().loses = Some(loses);
        let (mut goals_left, mut sessions) = (missions.len(), 0);
        while goals_left > 0 {
            sessions += 1;
            assert!(sessions < 20, "{tag}: {:?}", made.borrow());
            if let Ok((state, _)) = Box::pin(watch_session(&mut game, &dir, ticks, None)).await {
                goals_left = state.goals.len();
            }
            game.pass(job_s).await;
            meanwhile(&mut game);
        }
        assert_eq!((&made.borrow().runs[..], made.borrow().collected.len()), (&[5, 5, 2][..], 3), "{tag}");
        let log = decisions(&dir.join("watch.ndjson"));
        let _ = std::fs::remove_dir_all(&dir);
        let told = ["crafted", "mission_done", "goal_failed"].map(|name| named(&log, name).len());
        assert_eq!(told, [3, missions.len(), 0], "{tag}: {log:#?}");
    }
}

/// Ticks the daemon once a second against `game`, with `mission` (if any) on its stack, and
/// returns the state it saved and the decisions it logged.
async fn watch_game(
    game: &mut LeapGame,
    tag: &str,
    max_ticks: u64,
    mission: Option<&str>,
) -> (ArbiterState, Vec<Value>) {
    watch_game_with(game, tag, max_ticks, mission, None).await
}

async fn watch_game_with(
    game: &mut LeapGame,
    tag: &str,
    max_ticks: u64,
    mission: Option<&str>,
    overlay_path: Option<std::path::PathBuf>,
) -> (ArbiterState, Vec<Value>) {
    let dir = temp_dir(tag);
    if let Some(steps) = mission {
        put_on_stack(&dir, steps);
    }
    let watched = Box::pin(watch_session(game, &dir, max_ticks, overlay_path)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    watched
}

fn put_on_stack(dir: &Path, mission: &str) {
    put_all_on_stack(dir, &[("flight", mission)]);
}

/// Puts missions on the stack by name, the most urgent one first.
fn put_all_on_stack<M: AsRef<str>>(dir: &Path, missions: &[(&str, M)]) {
    let entry = |(priority, (id, mission)): (u32, &(&str, M))| {
        let path = dir.join(format!("{id}.json"));
        std::fs::write(&path, declared(mission.as_ref())).unwrap();
        let (id, path) = (id.to_string(), path.display().to_string());
        crate::stack::StackFileEntry { id, priority, path, params: BTreeMap::new() }
    };
    let stack = crate::stack::StackFile { format: 1, missions: (1..).zip(missions).map(entry).collect() };
    crate::stack::save_stack_file(&dir.join("stack.toml"), &stack).unwrap();
}

/// One session of the daemon that keeps its files in `dir`, with all decisions logged there so far. A file `hook` in
/// it names a hook.
async fn watch_session(
    game: &mut LeapGame,
    dir: &Path,
    max_ticks: u64,
    overlay_path: Option<std::path::PathBuf>,
) -> Result<(ArbiterState, Vec<Value>)> {
    let known = overlay_path.as_deref().map(|path| load_overlay_from(path).unwrap());
    Box::pin(watch_session_from(game, dir, max_ticks, overlay_path, known.unwrap_or_default())).await
}

async fn watch_session_from(
    game: &mut LeapGame,
    dir: &Path,
    max_ticks: u64,
    overlay_path: Option<std::path::PathBuf>,
    overlay: LocalOverlay,
) -> Result<(ArbiterState, Vec<Value>)> {
    let cfg = DaemonConfig {
        stack_file: dir.join("stack.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path,
        duel_policy_path: None,
        hooks: std::fs::read_to_string(dir.join("hook")).iter().map(|hook| PluginHook::parse_spec(hook).unwrap()).collect(),
        detour_hook: None,
        render_off: !game.drawing.is_empty(),
        tick_interval: Duration::from_secs(1),
        max_ticks,
    };
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let signals = Arc::clone(&game.signals);
    game.mock.set_holds_lease(false);
    let heartbeat = LeaseHeartbeat::new();
    let watched = Arc::clone(&heartbeat);
    // Like the task that renews the lease, and gives it up for a silent owner loop.
    let silence = tokio::spawn(async move {
        while watched.is_alive(Duration::from_secs(DEFAULT_DEADMAN_TIMEOUT_S)) {
            tokio::time::sleep(Duration::from_secs(DAEMON_LEASE_RENEW_S)).await;
        }
    });
    let options = RunOptions {
        allow_raw_call: true,
        log: Some(sink.clone()),
        instance_id: std::fs::read_to_string(dir.join("client")).ok(),
        ..RunOptions::by(overlay)
    };
    let (looked_dead, ended) = game
        .share(async |link| {
            let mut client = LoggingClient::new(link, sink.clone());
            // Boxed, because the futures of a debug build overflow a small stack.
            let session = Box::pin(run_arbiter_daemon_session(
                &mut client,
                &cfg,
                &options,
                0,
                signals,
                heartbeat,
            ));
            tokio::select! {
                ended = session => (false, ended.map(|_| ())),
                _ = silence => (true, Ok(())),
            }
        })
        .await;
    assert!(!looked_dead, "the owner loop looked dead");
    sink.flush();
    ended.map(|()| {
        let state = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        (state, decisions(&log_path))
    })
}

fn decisions(log_path: &Path) -> Vec<Value> {
    let log = std::fs::read_to_string(log_path).unwrap();
    let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
    records.filter(|record| record["kind"] == "decision").collect()
}

#[tokio::test(start_paused = true)]
async fn a_step_added_during_a_flight_goes_right_after_it_and_the_mission_then_goes_on() {
    let dir = temp_dir("by_hand");
    let entry = |id: &str, priority: u32, points: &[Vec3]| {
        let path = dir.join(format!("{id}.json"));
        let flights = points.iter().map(|point| json!({"do": "travel", "point": point, "gap": 100}));
        std::fs::write(&path, declared(&flights.collect::<Value>().to_string())).unwrap();
        let (id, path) = (id.to_owned(), path.display().to_string());
        crate::stack::StackFileEntry { id, priority, path, params: BTreeMap::new() }
    };
    let stack = |missions| crate::stack::StackFile { format: 1, missions };
    let (home, far, side) = ([500_000.0, 0.0, 0.0], [503_000.0, 0.0, 0.0], [500_000.0, 0.0, 2_000.0]);
    let (flight, by_hand) = (entry("flight", 2, &[far, home]), entry("by-hand", 1, &[side]));
    let stack_path = dir.join("stack.toml");
    crate::stack::save_stack_file(&stack_path, &stack(vec![flight.clone()])).unwrap();
    let mut game = LeapGame::new(home, far, 0.0);
    let both = stack(vec![by_hand, flight]);
    game.then = Some((10.0, Box::new(move || crate::stack::save_stack_file(&stack_path, &both).unwrap())));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
    let done: Vec<Value> = named(&log, "mission_done").iter().map(|what| what["goal_id"].clone()).collect();
    assert_eq!((&done[..], game.flown_from.len()), (&[json!("by-hand"), json!("flight")][..], 3));
    let ends = game.flown_from.iter().skip(1).map(|flight| flight.1).chain([game.position]);
    for (end, goal) in ends.zip([far, side, home]) {
        assert!(norm(sub(end, goal)) <= 160.0, "ended at {end:?}, not at {goal:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Hot in sunlight with no cast drive, and a 6 km rock 60 km off that casts the only shade.
fn game_with_far_shade() -> (LeapGame, Vec3) {
    let rock = [500_000.0, 0.0, 60_000.0];
    // (the way to the shade behind it passes beside the rock)
    let mut game = LeapGame::new([513_000.0, 0.0, 0.0], rock, 102.0);
    game.rock = Some((rock, 6_000.0));
    (game, add(rock, scale(normalize(rock).unwrap(), 7_200.0)))
}

#[tokio::test(start_paused = true)]
async fn daemon_escape_turns_leaps_and_lets_go_in_the_shade_it_chose() {
    let (mut game, shade) = game_with_far_shade();
    // Someone has plotted a cast by hand.
    game.call("cast_plot", json!({"x": 9e9, "y": 0.0, "z": 0.0})).await.unwrap();
    watch_game(&mut game, "escape_leap", 90, None).await;
    assert_eq!((game.aborts, game.calls["get_cast_status"]), (1, 2));
    assert_eq!((game.engaged.len(), game.refused_flights), (1, 0));
    assert!(!game.leaping(), "the Leap was never let go");
    let left = norm(sub(shade, game.position));
    assert!(left < 5_000.0, "ended {left:.0} m from the shade");
}

#[tokio::test(start_paused = true)]
async fn one_leap_takes_a_ship_into_a_narrow_shade_from_any_speed() {
    // Such small things float around a station. Their shades are 350 m wide.
    let fields = [
        [[530_000.0, 0.0, 25_000.0], [500_000.0, 0.0, -45_000.0], [470_000.0, 0.0, 30_000.0]],
        [[500_000.0, 0.0, 40_000.0], [495_000.0, 0.0, -45_000.0], [460_000.0, 0.0, 30_000.0]],
        [[505_000.0, 20_000.0, 40_000.0], [495_000.0, 0.0, -45_000.0], [490_000.0, 30_000.0, 30_000.0]],
        [[505_000.0, 20_000.0, 14_000.0], [495_000.0, 0.0, -55_000.0], [490_000.0, 30_000.0, 50_000.0]],
        [[499_000.0, 0.0, 3_300.0], [500_000.0, 5_000.0, -4_000.0], [502_000.0, -8_000.0, 0.0]],
    ];
    for velocity in [[0.0; 3], [0.0, 0.0, 4_000.0], [-2_000.0, 1_000.0, 0.0]] {
        for rocks in fields {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [560_000.0, 0.0, 0.0], 40.0);
            (game.mass_kg, game.leap_mps, game.order_s) = (2.5e6, 6_996.0, 0.12);
            (game.across_drag, game.velocity, game.sun_k) = (ACROSS_THE_NOSE, velocity, 666.0);
            game.rock = Some((rocks[0], 175.0));
            game.others = vec![("rock-2", rocks[1], 175.0), ("rock-3", rocks[2], 175.0)];
            let (_, log) = watch_game(&mut game, "narrow_shade", 45, None).await;
            let case = format!("at {velocity:?} among {rocks:?}");
            for look in named(&log, "psf_snapshot") {
                assert_eq!(look["state"]["ship_params"]["mass_kg"], game.mass_kg, "{case}");
            }
            assert!(game.shaded(), "{case}: comes to {:?}", game.position);
            assert_eq!(game.engaged.len(), 1, "{case}: {:?}", game.flown_from);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_batch_counts_for_the_mission_that_started_it() {
    let dir = temp_dir("whose_batch");
    // The one names the printer by its id, the other by its type.
    let entry = |id: &str, priority: u32, batches: usize, printer: Value| {
        let path = dir.join(format!("{id}.json"));
        let mut print = json!({"do": "craft", "recipe_id": 300, "runs": 5});
        print.as_object_mut().unwrap().extend(printer.as_object().unwrap().clone());
        std::fs::write(&path, declared(&json!(vec![print; batches]).to_string())).unwrap();
        let (id, path) = (id.to_owned(), path.display().to_string());
        crate::stack::StackFileEntry { id, priority, path, params: BTreeMap::new() }
    };
    let stack = |missions| crate::stack::StackFile { format: 1, missions };
    let stack_path = dir.join("stack.toml");
    let prints = entry("prints", 2, 2, json!({"module": "Printer"}));
    crate::stack::save_stack_file(&stack_path, &stack(vec![prints.clone()])).unwrap();
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    // The more urgent mission is there by the time the first batch is done, and so collects it.
    let both = stack(vec![entry("urgent", 1, 1, json!({"module_id": PRINTER_ID})), prints]);
    game.then = Some((5.0, Box::new(move || crate::stack::save_stack_file(&stack_path, &both).unwrap())));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let done: Vec<Value> = named(&log, "mission_done").iter().map(|what| what["goal_id"].clone()).collect();
    let printer = game.printer.borrow();
    assert_eq!(done, ["urgent", "prints"], "{:?}", printer.started);
    assert_eq!((printer.started.len(), printer.collected.len()), (3, 3), "{:?}", printer.started);
    let _ = std::fs::remove_dir_all(&dir);
}

/// One session of the daemon with a mission that flies and one that prints.
async fn watch_flight_and_prints(
    game: &mut LeapGame,
    tag: &str,
    max_ticks: u64,
    [flight, prints]: [&str; 2],
) -> (ArbiterState, Vec<Value>) {
    let dir = temp_dir(tag);
    put_all_on_stack(&dir, &[("flight", flight), ("prints", prints)]);
    let watched = Box::pin(watch_session(game, &dir, max_ticks, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    watched
}

#[tokio::test(start_paused = true)]
async fn the_printer_goes_on_while_a_step_has_the_ship() {
    let mut flight = flight_for(90.0);
    flight["parked_ok"] = json!(12);
    // While the ship is the daemon's and has no charge for a Leap, it starts no job with a neighbour this near.
    let neighbour = ("Neighbour", [501_505.0, 15_000.0, 0.0], [0.0; 3]);
    for (has_no_link, players) in [(false, vec![]), (false, vec![neighbour]), (true, vec![])] {
        let (mut game, _) = game_at_rest();
        (game.players, game.capacitor_mj) = (players, 0.0);
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().has_no_link) = (Some(10.0), has_no_link);
        let (state, log) = watch_flight_and_prints(&mut game, "print_beside", 100, [&json!([flight]).to_string(), &prints(5)]).await;
        let printer = game.printer.borrow();
        // A job takes 1 s to start and 2.5 s to collect. Without a connection for it, all of them wait for the step.
        let expected = if has_no_link { 88.0..165.0 } else { 0.0..70.0 };
        assert!(expected.contains(&printer.started[0]) && expected.contains(&printer.collected[4]), "{printer:?}");
        assert_eq!((state.goals.len(), printer.collected.len()), (0, 5), "{printer:?}");
        let done: Vec<Value> = named(&log, "mission_done").iter().map(|done| done["goal_id"].clone()).collect();
        assert_eq!(done, if has_no_link { ["flight", "prints"] } else { ["prints", "flight"] });
    }
}

/// A refuelling never goes on beside a step, and nothing does where the game takes no second connection.
#[tokio::test(start_paused = true)]
async fn what_cannot_go_on_beside_a_step_goes_before_the_next_one() {
    let flight = json!([40.0, 7.0, 40.0].map(flight_for)).to_string();
    let refuel = r#"[{"do": "refuel", "to_kg": 900.0}]"#;
    for (tag, other, has_no_link) in [("refuel_first", refuel, false), ("print_between", &prints(1), true)] {
        let (mut game, _) = game_at_rest();
        (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().has_no_link) = (Some(5.0), has_no_link);
        let (state, log) = watch_flight_and_prints(&mut game, tag, 150, [&flight, other]).await;
        let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
        assert_eq!((state.goals.len(), &done[..]), (0, &["prints".to_owned(), "flight".to_owned()][..]), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn fuel_below_the_reserve_is_told_once_until_there_was_enough_again() {
    let (mut game, _) = game_at_rest();
    let has: [Change; 4] = [
        |game| game.fuel_kg = 810.0,
        |game| game.fuel_kg = 790.0,
        |game| (game.fuel_kg, game.hold_kg) = (780.0, 100.0),
        |game| game.hold_kg = 0.0,
    ];
    game.later = [10.0, 80.0, 150.0, 220.0].into_iter().zip(has).collect();
    let dir = temp_dir("reserve_low");
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "[fuel]\nreserve_kg = 800.0\n").unwrap();
    let told = dir.join("told");
    std::fs::write(dir.join("hook"), format!("reserve_low=tee -a {}", told.display())).unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 300, Some(overlay))).await.unwrap();
    let told = std::fs::read_to_string(told).unwrap_or_default().matches(r#""event":"reserve_low""#).count();
    let _ = std::fs::remove_dir_all(&dir);
    let has_kg: Vec<_> = named(&log, "reserve_low").iter().map(|low| low["total_fuel_kg"].as_f64()).collect();
    assert_eq!((has_kg, named(&log, "fuel_low").len()), (vec![Some(790.0), Some(780.0)], 0));
    // (a Windows machine may have a `tee` or none)
    assert!(told == 2 || cfg!(windows) && told == 0, "the hook is told {told} times");
}

/// The client would hold back the order that ends the Leap until the game has refuelled the ship.
#[tokio::test(start_paused = true)]
async fn the_daemon_does_not_refuel_during_a_leap_of_its_own() {
    let (mut game, _) = game_with_far_shade();
    (game.sunny_k, game.ship.internal_k, game.hold_kg) = (350.0, 300.0, 300.0);
    // The fuel gets short while the ship leaps into shade.
    game.later = vec![(5.0, |game| game.fuel_kg = 100.0)];
    let dir = temp_dir("refuel_later");
    write_park_request(&dir.join("daemon.control.json"), "test").unwrap();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let refuelled_s = told(&log, "arbiter").into_iter().find(|(goal, _)| goal == "P1:fuel_guard").unwrap().1;
    let [(engaged_s, _)] = game.engaged[..] else { panic!("{:?}", game.engaged) };
    let released_s = game.released[0].0;
    assert!(engaged_s < 5.0 && 5.0 < released_s && released_s < refuelled_s, "{released_s} s, {refuelled_s} s");
}

#[tokio::test(start_paused = true)]
async fn a_ship_parks_by_leap_from_a_few_km_beside_its_shade() {
    let (mut game, _) = game_at_rest();
    // Its way across the shade is some 10 km long.
    (game.position[1], game.sunny_k) = (2_500.0, 200.0);
    let dir = temp_dir("parks_by_leap");
    write_park_request(&dir.join("daemon.control.json"), "test").unwrap();
    Box::pin(watch_session(&mut game, &dir, 45, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((game.engaged.len(), game.shaded()), (1, true), "at {:?}", game.position);
}

/// One session of the daemon in which the stack changes from `before` to `after` at `at_s`.
async fn watch_change(
    game: &mut LeapGame,
    tag: &str,
    at_s: f64,
    before: Vec<(&'static str, String)>,
    after: Vec<(&'static str, String)>,
) -> (ArbiterState, Vec<Value>) {
    let dir = temp_dir(tag);
    put_all_on_stack(&dir, &before);
    let same_dir = dir.clone();
    game.then = Some((at_s, Box::new(move || put_all_on_stack(&same_dir, &after))));
    let watched = Box::pin(watch_session(game, &dir, 250, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    watched
}

#[tokio::test(start_paused = true)]
async fn a_new_order_of_the_stack_counts_for_the_missions_under_way() {
    let (mut game, there) = game_at_rest();
    let flight = json!([{"do": "wait", "seconds": 20}, {"do": "travel", "point": there, "gap": 100.0}]).to_string();
    let [first, second] = ["first", "second"].map(|id| (id, flight.clone()));
    let (before, after) = (vec![first.clone(), second.clone()], vec![second, first]);
    let (state, log) = watch_change(&mut game, "new_order", 5.0, before, after).await;
    let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!((done, state.goals.len()), (vec!["second".into(), "first".into()], 0));
}

/// The spans in which the daemon was in the mode of an escape, in seconds since the first record.
fn escapes(log: &[Value]) -> Vec<std::ops::Range<f64>> {
    let mut spans: Vec<std::ops::Range<f64>> = Vec::new();
    for mode in log.iter().filter(|record| record["name"] == "mode") {
        let at_s = (mode["ts_ms"].as_f64().unwrap() - log[0]["ts_ms"].as_f64().unwrap()) / 1e3;
        if mode["payload"]["to"] == "Escape" {
            spans.push(at_s..f64::INFINITY);
        } else if let Some(span) = spans.last_mut() {
            span.end = span.end.min(at_s);
        }
    }
    spans
}

/// The goals that a record of this name was written for, and when.
fn told(log: &[Value], name: &str) -> Vec<(String, f64)> {
    let since_start_s = |record: &Value| (record["ts_ms"].as_f64().unwrap() - log[0]["ts_ms"].as_f64().unwrap()) / 1e3;
    let records = log.iter().filter(|record| record["name"] == name);
    records.map(|r| (r["payload"]["goal_id"].as_str().unwrap().to_owned(), since_start_s(r))).collect()
}

#[tokio::test(start_paused = true)]
async fn prints_that_come_or_go_while_a_step_has_the_ship_count_at_once() {
    let flight = || ("flight", json!([flight_for(90.0)]).to_string());
    let jobs = |jobs| ("prints", prints(jobs));
    for (tag, before, after, orders) in [
        ("print_comes", vec![flight()], vec![flight(), jobs(2)], (2, 2)),
        ("more_come", vec![flight(), jobs(1)], vec![flight(), ("more", prints(1))], (2, 2)),
        // The job in the printer at that time is left there.
        ("print_goes", vec![flight(), jobs(20)], vec![flight()], (2, 1)),
        ("flight_goes", vec![flight(), jobs(5)], vec![jobs(5)], (5, 5)),
    ] {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        let (state, log) = watch_change(&mut game, tag, 20.0, before, after).await;
        let printer = game.printer.borrow();
        assert_eq!((printer.started.len(), printer.collected.len()), orders, "{tag}: {printer:?}");
        assert!(state.goals.is_empty(), "{tag}: {:?}", state.goals);
        let (done, removed) = (told(&log, "mission_done"), told(&log, "goal_removed"));
        let is_at = |what: &[(String, f64)], expected: &[(&str, std::ops::Range<f64>)]| {
            what.len() == expected.len()
                && what.iter().zip(expected).all(|((id, at), (goal, when))| id == goal && when.contains(at))
        };
        let (is_done, is_removed) = match tag {
            "print_comes" => (is_at(&done, &[("prints", 40.0..55.0), ("flight", 88.0..95.0)]), removed.is_empty()),
            "more_come" => {
                let expected = [("prints", 10.0..18.0), ("more", 30.0..40.0), ("flight", 88.0..95.0)];
                (is_at(&done, &expected), removed.is_empty())
            }
            "print_goes" => (is_at(&done, &[("flight", 88.0..95.0)]), is_at(&removed, &[("prints", 19.0..23.0)])),
            _ => (is_at(&done, &[("prints", 65.0..75.0)]), is_at(&removed, &[("flight", 19.0..25.0)])),
        };
        assert!(is_done && is_removed, "{tag}: done {done:?}, removed {removed:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_replaced_during_its_step_begins_with_its_first_step_after_that() {
    let (mut game, there) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(5.0);
    let flight = |step: Value| ("flight", json!([step]).to_string());
    let before = vec![flight(flight_for(30.0))];
    let after = vec![flight(json!({"do": "travel", "point": there, "gap": 100.0})), ("prints", prints(1))];
    let (_, log) = watch_change(&mut game, "replaced", 10.0, before, after).await;
    assert!(game.flown_from.get(1).is_some_and(|(at_s, _)| *at_s > 28.0), "{:?}", game.flown_from);
    assert!(norm(sub(game.position, there)) <= 160.0, "ended at {:?}", game.position);
    let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!(done, ["prints", "flight"]);
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_takes_the_place_of_a_failing_one_has_all_its_attempts() {
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(5.0);
    for _ in 0..20 {
        game.mock.push_error("set_module_online", GameError::new(-32000, "game_error", "module busy"));
    }
    let switch = |online: bool| {
        ("flight", json!([{"do": "set_module_online", "module": "Leap", "online": online}]).to_string())
    };
    let after = vec![switch(true), ("prints", prints(1))];
    let (_, log) = watch_change(&mut game, "replaced_failing", 3.0, vec![switch(false)], after).await;
    let changed_s = told(&log, "goal_removed")[0].1;
    let (before, after): (Vec<_>, Vec<_>) =
        told(&log, "goal_error").into_iter().partition(|(_, at_s)| *at_s < changed_s);
    assert!((1..5).contains(&before.len()) && after.len() == 5, "before {before:?}, after {after:?}");
}

#[tokio::test(start_paused = true)]
async fn an_order_that_waits_for_the_end_of_a_leap_goes_with_its_mission() {
    let (gate, far) = ([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0]);
    let jump = || ("flight", r#"[{"do": "jump", "gate_to": "SYS-B"}]"#.to_string());
    let print = |id: &'static str| (id, prints(20));
    let mut drop_at_s = f64::INFINITY;
    for is_dropped in [false, true] {
        let mut game = LeapGame::new(far, gate, 90.0);
        game.gate = Some((gate, 18_200.0));
        // The first job is collected as the Leap begins, so the order for the second has to wait.
        game.printer.borrow_mut().job_s = Some(0.2);
        let all = vec![jump(), print("prints"), print("others")];
        let (_, log) = watch_change(&mut game, "drop_in_leap", drop_at_s, all, vec![jump(), print("others")]).await;
        let (from_s, to_s) = (game.engaged[0].0, game.released[0].0);
        let mut started = told(&log, "craft_started");
        started.retain(|(goal, at_s)| goal == "prints" && *at_s > from_s);
        assert_eq!(started.is_empty(), is_dropped, "{started:?}, Leap from {from_s} to {to_s} s");
        drop_at_s = (from_s + to_s) / 2.0;
    }
}

#[cfg(unix)]
#[tokio::test(start_paused = true)]
async fn the_hooks_are_told_of_each_finished_mission_once() {
    let dir = temp_dir("hook");
    let told = dir.join("told");
    std::fs::write(dir.join("hook"), format!("stack_complete=tee -a {}", told.display())).unwrap();
    put_all_on_stack(&dir, &[("flight", json!([flight_for(40.0)]).to_string()), ("prints", prints(1))]);
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    Box::pin(watch_session(&mut game, &dir, 50, None)).await.unwrap();
    let told = std::fs::read_to_string(&told).unwrap();
    let goals: Vec<_> = told.split("\"goal_id\":\"").skip(1).map(|rest| rest.split('"').next().unwrap()).collect();
    assert_eq!(goals, ["prints", "flight"], "{told}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_print_to_be_fitted_is_collected_between_two_steps() {
    let flight = json!([flight_for(30.0), flight_for(7.0)]).to_string();
    for (fit, collected_s, fitted) in [(false, 15.0..25.0, vec![]), (true, 28.0..40.0, vec![json!(7)])] {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(7.0);
        // This one is another's, so it is collected at once and stays in the hold.
        game.call("start_job", json!({"module_id": PRINTER_ID, "recipe_id": 1})).await.unwrap();
        for (command, reply) in [
            ("list_cargo", json!({"items": [{"item_id": 7, "type_name": "Railgun", "quantity": 1}]})),
            ("show_info", json!({"attributes": []})),
            ("list_fit_spots", json!({"spots": [{"section_id": 1, "level": 0, "rotation": 0, "x": 2, "y": 3}]})),
            ("install_module", json!({"installed": true})),
        ] {
            game.mock.set_default(command, reply);
        }
        let print = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "fit": fit}]).to_string();
        let (state, _) = watch_flight_and_prints(&mut game, "print_to_fit", 100, [&flight, &print]).await;
        assert!(state.goals.is_empty(), "{:?}", state.goals);
        let printer = game.printer.borrow();
        assert!(printer.collected[0] < 15.0 && collected_s.contains(&printer.collected[1]), "{printer:?}");
        let calls = game.mock.history().iter().filter(|call| call.command == "install_module");
        assert_eq!(calls.map(|call| call.arguments["item_id"].clone()).collect::<Vec<_>>(), fitted);
    }
}

#[tokio::test(start_paused = true)]
async fn no_order_to_a_printer_goes_out_during_a_leap_of_a_step_or_once_the_ship_is_attacked() {
    let (gate, far) = ([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0]);
    let jump = r#"[{"do": "jump", "gate_to": "SYS-B"}]"#;
    let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    for (tag, flight, hits, orders) in
        [("jump", jump, vec![], 13), ("cast", cast, vec![], 17), ("hit", cast, vec![(6.0, 5.0)], 3)]
    {
        let mut game = LeapGame::new(far, gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.printer.borrow_mut().job_s = Some(2.0);
        game.raiders = vec![("Raider", [605_000.0, 0.0, 0.0], [0.0; 3])];
        game.hits = hits.clone();
        watch_flight_and_prints(&mut game, tag, 30, [flight, &prints(20)]).await;
        let quiet = match (game.engaged.first(), hits.first()) {
            (Some((engaged_s, _)), _) => *engaged_s..game.released[0].0,
            (_, Some((hit_s, _))) => *hit_s..game.landed_s,
            _ => 0.0..0.0,
        };
        let printer = game.printer.borrow();
        let sent: Vec<f64> = printer.started.iter().chain(&printer.collected).copied().collect();
        assert!(!sent.iter().any(|at| quiet.contains(at)), "{tag}: {sent:?}, but quiet in {quiet:?}");
        let ends_s = game.jumped_s.unwrap_or(game.landed_s);
        assert_eq!(sent.iter().filter(|at| **at < ends_s).count(), orders, "{tag}: {sent:?} until {ends_s}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_order_the_game_refuses_beside_a_step_is_tried_again_and_ends_its_mission_only_between_steps() {
    let [there, back] = [40.0, 7.0].map(flight_for);
    let flight = json!([there, back, there, back, there]).to_string();
    type Lacks = fn(usize) -> bool;
    let cases: [(Lacks, [usize; 3], &[u64]); 3] = [
        // Two orders beside the first step, one after it and one beside the second.
        (|before| before < 4, [3, 0, 2], &[1]),
        // (the ship is elsewhere after each step, so the same failure counts anew)
        (|_| true, [10, 1, 1], &[1, 2, 3, 4, 5]),
        // The fourth starts a job, so the count of failed attempts starts over.
        (|before| before < 6 && before != 3, [3, 0, 2], &[1, 1]),
    ];
    for (lacks, ends, attempts) in cases {
        let (mut game, _) = game_at_rest();
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().lacks) = (Some(10.0), Some(lacks));
        let (_, log) = watch_flight_and_prints(&mut game, "print_later", 30, [&flight, &prints(2)]).await;
        let names = ["craft_refused", "goal_failed", "mission_done"];
        let printer = game.printer.borrow();
        assert_eq!(names.map(|name| named(&log, name).len()), ends, "{printer:?}");
        assert_eq!(printer.collected.len(), if ends[1] == 0 { 2 } else { 0 }, "{printer:?}");
        let errors = named(&log, "goal_error");
        assert_eq!(errors.iter().filter_map(|error| error["attempt"].as_u64()).collect::<Vec<_>>(), attempts);
    }
}

#[tokio::test(start_paused = true)]
async fn the_printer_goes_on_beside_the_next_step_after_an_attack() {
    let cast = json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false});
    let flight = json!([cast, {"do": "travel", "point": [82e9, 0.0, 4_100.0]}]).to_string();
    let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    (game.printer.borrow_mut().job_s, game.hits) = (Some(10.0), vec![(6.0, 5.0)]);
    let (_, log) = watch_flight_and_prints(&mut game, "print_after_hit", 30, [&flight, &prints(4)]).await;
    let done: Vec<Value> = named(&log, "mission_done").iter().map(|done| done["goal_id"].clone()).collect();
    assert_eq!(done, ["prints", "flight"], "{:?} landed at {} s", game.printer.borrow(), game.landed_s);
}

#[tokio::test(start_paused = true)]
async fn an_order_to_the_printer_that_is_out_when_a_step_ends_counts_once() {
    for way_m in (0..32).map(|n| f64::from(n) * 30.0) {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        let flight = json!([{"do": "travel", "point": [501_505.0 + way_m, 0.0, 0.0]}]).to_string();
        let (state, log) = watch_flight_and_prints(&mut game, "print_ends", 40, [&flight, &prints(2)]).await;
        let printer = game.printer.borrow();
        let refused = ["craft_refused", "goal_error"].map(|name| named(&log, name).len());
        assert_eq!((printer.started.len(), printer.collected.len(), refused), (2, 2, [0, 0]), "{way_m} m: {printer:?}");
        assert_eq!((state.goals.len(), named(&log, "crafted").len()), (0, 2), "{way_m} m");
    }
}

#[tokio::test(start_paused = true)]
async fn a_craft_waits_for_a_job_that_somebody_else_starts_after_the_last_look() {
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let by_hand: Change = |game| {
        _ = game.reply("start_job", &json!({"module_id": PRINTER_ID, "recipe_id": 1, "runs": 1})).unwrap().unwrap();
    };
    game.later = vec![(3.5, by_hand)];
    let mission = json!([{"do": "wait", "seconds": 5}, {"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300}]);
    let (_, log) = watch_game(&mut game, "by_hand", 60, Some(&mission.to_string())).await;
    let printer = game.printer.borrow();
    assert_eq!((printer.runs.len(), printer.collected.len()), (2, 2), "{printer:?}");
    assert_eq!(["goal_error", "mission_done"].map(|name| named(&log, name).len()), [1, 1]);
}

#[tokio::test(start_paused = true)]
async fn a_job_that_a_raw_call_starts_is_waited_for() {
    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let job = json!({"module_id": PRINTER_ID, "recipe_id": 1, "runs": 1});
    let own = json!([{"do": "call", "command": "start_job", "arguments": job}]).to_string();
    let (_, log) = watch_flight_and_prints(&mut game, "print_itself", 60, [&own, &prints(2)]).await;
    let printer = game.printer.borrow();
    assert_eq!((printer.collected.len(), named(&log, "goal_error")), (3, vec![]), "{printer:?}");
    assert_eq!((&printer.runs[..], named(&log, "mission_done").len()), (&[1, 5, 5][..], 2));
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_waits_for_the_ship_prints_first_but_flies_only_after_the_other() {
    let (mut game, there) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let first = json!([flight_for(60.0)]).to_string();
    let mut steps: Vec<Value> = serde_json::from_str(&prints(1)).unwrap();
    steps.extend([json!({"do": "travel", "point": there, "gap": 100.0}), steps[0].clone()]);
    let (_, log) = watch_flight_and_prints(&mut game, "print_then_fly", 140, [&first, &json!(steps).to_string()]).await;
    let printer = game.printer.borrow();
    let (printed_s, flies_s) = (printer.collected[0], game.flown_from[1].0);
    assert!(printed_s < 15.0 && 58.0 < flies_s && flies_s < printer.started[1], "{printer:?}, flies at {flies_s} s");
    assert_eq!(named(&log, "mission_done").len(), 2);
}

#[tokio::test(start_paused = true)]
async fn a_salve_that_a_mission_uses_is_in_the_log() {
    let (mut game, _) = game_at_rest();
    let salve = json!({"items": [{"item_id": 5002, "type_name": "Thermal Salve", "quantity": 1.0}]});
    game.mock.set_default("list_cargo", salve);
    game.mock.set_default("use_item", json!({}));
    let mission = r#"[{"do": "use", "type": "Thermal Salve"}]"#;
    let (state, log) = watch_game(&mut game, "salve", 5, Some(mission)).await;
    assert_eq!(named(&log, "salve"), [json!({"goal_id": "flight", "type": "Thermal Salve"})]);
    assert_eq!((state.goals.len(), named(&log, "mission_done").len()), (0, 1));
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_waits_in_the_middle_of_its_way_keeps_the_ship() {
    let (mut game, there) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(10.0);
    let here = game.position;
    let side = [here[0] + 3_000.0, here[1], here[2]];
    let to = |point: Vec3| json!({"do": "travel", "point": point, "gap": 100.0});
    let first = json!([to(there), {"do": "wait", "seconds": 60}, to(here)]).to_string();
    let second = json!([to(side)]).to_string();
    let dir = temp_dir("keeps_the_ship");
    put_all_on_stack(&dir, &[("first", &first), ("second", &second), ("prints", &prints(3))]);
    Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let ends: Vec<Vec3> = game.flown_from.iter().skip(1).map(|flight| flight.1).chain([game.position]).collect();
    assert_eq!(ends.len(), 3, "{:?}", game.flown_from);
    for (end, goal) in ends.iter().zip([there, here, side]) {
        assert!(norm(sub(*end, goal)) <= 160.0, "ended at {end:?}, not at {goal:?}");
    }
    let (printer, sets_off_s) = (game.printer.borrow(), game.flown_from[1].0);
    assert!(printer.collected.len() == 3 && printer.collected[2] < sets_off_s, "{printer:?}, sets off at {sets_off_s} s");
}

#[tokio::test(start_paused = true)]
async fn the_emergency_printer_is_left_alone_beside_a_step_while_fuel_runs_short() {
    let dir = temp_dir("fuel_first");
    let overlay = dir.join("overlay.toml");
    let policy = "home_system_id = 30000009\nreturn_casts_from_away = 4\nper_cast_fuel_kg = 170.0\n";
    std::fs::write(&overlay, format!("[fuel]\n{policy}")).unwrap();
    let (mut game, _) = game_at_rest();
    (game.printer.borrow_mut().job_s, game.printer.borrow_mut().is_for_emergencies) = (Some(10.0), true);
    game.fuel_kg = 350.0;
    game.mock.set_default("list_cargo", json!({"items": [
        {"type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0},
        {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
        {"type_name": "Organics", "type_id": 96697, "quantity": 600.0},
    ]}));
    put_all_on_stack(&dir, &[("flight", json!([flight_for(60.0)]).to_string()), ("prints", prints(4))]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(overlay))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    for name in ["craft_started", "crafted"] {
        let goals: Vec<Value> = named(&log, name).iter().map(|job| job["goal_id"].clone()).collect();
        assert_eq!(goals[..2], ["P1:fuel_print", "prints"], "{name}");
    }
    let printer = game.printer.borrow();
    assert!(printer.started[0] < 5.0 && printer.started[1] > 58.0, "{printer:?}");
    assert_eq!(named(&log, "goal_error"), Vec::<Value>::new());
}

#[tokio::test(start_paused = true)]
async fn an_escape_waits_for_no_printer_and_no_refuelling_unless_the_ship_cannot_move() {
    let prints = || ("prints", prints(30));
    let refuel = ("fuel", r#"[{"do": "refuel", "to_kg": 5000.0}]"#.to_owned());
    for (cruise_mps, goes_on) in [(777.0, false), (0.0, true)] {
        let mut game = game_in_sunlight(cruise_mps);
        game.printer.borrow_mut().job_s = Some(2.0);
        game.mock.set_default("refuel", json!({"loads": 1, "pending": false}));
        game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0, 1_000.0, 0.0])];
        game.hits = vec![(12.0, 26.0), (15.0, 26.0)];
        let (_, log) = watch_change(&mut game, "flee", 14.0, vec![prints()], vec![prints(), refuel.clone()]).await;
        let (escape, orders) = (escapes(&log)[0].clone(), told(&log, "arbiter"));
        let is_ordered = |goal: &str| orders.iter().any(|order| order.0 == goal && escape.contains(&order.1));
        assert_eq!([is_ordered("prints"), is_ordered("fuel")], [goes_on; 2], "in {escape:?}: {orders:?}");
        assert!(orders.iter().any(|order| order.0 == "prints" && order.1 >= escape.end), "after {escape:?}: {orders:?}");
    }
}

/// With many stacks in the hold the game takes long to answer an order that changes it. When the ship is hit meanwhile, it
/// flies as soon as the client lets it.
#[tokio::test(start_paused = true)]
async fn the_ship_gets_away_while_the_game_still_works_on_an_order() {
    let (flight, prints) = (json!([flight_for(300.0)]).to_string(), prints(2));
    let refuel = r#"[{"do": "refuel", "to_kg": 900.0}]"#.to_owned();
    // When the ship is hit, how soon it flies if the client lets it, and when the order is answered.
    let cases = [
        ("starts", vec![("prints", prints.clone())], 3.0, 1.2, 11.2),
        ("collects", vec![("prints", prints.clone())], 15.0, 1.2, 23.8),
        ("refuels", vec![("fuel", refuel)], 3.0, 1.2, 13.2),
        ("starts_beside_a_flight", vec![("flight", flight), ("prints", prints)], 3.0, 2.5, 11.2),
    ];
    let both = cases.iter().flat_map(|case| [(case, false), (case, true)]);
    for ((tag, missions, hit_s, soon_s, answered_s), holds_back) in both {
        let (tag, hit_s) = (format!("{tag}_{holds_back}"), *hit_s);
        let mut game = game_in_sunlight(777.0);
        (game.hold_slow_s, game.fuel_kg, game.hold_kg) = (10.0, 500.0, 700.0);
        (game.holds_back, game.printer.borrow_mut().job_s) = (holds_back, Some(5.0));
        game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0, 1_000.0, 0.0])];
        game.hits = vec![(hit_s, 26.0), (hit_s + 3.0, 26.0)];
        let dir = temp_dir(&tag);
        put_all_on_stack(&dir, missions);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let flown_s = game.flown_from.iter().map(|flight| flight.0).find(|at_s| *at_s > hit_s).unwrap();
        let flies_s = if holds_back { *answered_s..answered_s + 0.5 } else { hit_s..hit_s + soon_s };
        assert!(flies_s.contains(&flown_s), "{tag}: hit at {hit_s} s, away at {flown_s} s");
        // The answer counts when it comes, and the escape costs no attempt.
        let printer = game.printer.borrow();
        let refuels = tag.starts_with("refuels");
        let jobs = if refuels { 0 } else { 2 };
        assert_eq!((printer.started.len(), printer.collected.len()), (jobs, jobs), "{tag}: {printer:?}");
        assert_eq!(state.goals.len(), 0, "{tag}: {log:#?}");
        // An escape gives up a flight.
        for name in ["goal_error", "goal_failed"] {
            let goals: Vec<String> = told(&log, name).into_iter().map(|(goal, _)| goal).collect();
            assert_eq!(goals, vec!["flight"; missions.len() - 1], "{tag}: {name}");
        }
        assert!(!refuels || game.fuel_kg > 900.0 && game.calls["refuel"] == 2, "{} kg", game.fuel_kg);
    }
}

/// Raiders who could kill the ship are beside it from this time on, for 100 s.
fn strong_raiders_come(at_s: f64) -> Vec<(f64, Change)> {
    vec![
        (at_s, |game| game.raiders = vec![("Shambler", game.position, [0.0; 3]); 12]),
        (at_s + 100.0, |game| game.raiders.clear()),
    ]
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_takes_or_loots_gets_away_from_raiders_who_could_destroy_it() {
    for (step, does) in [
        (json!({"do": "take_nearby", "type": "Silicate Ore", "count": 12}), "takes"),
        (json!({"do": "loot_nearby"}), "loots"),
    ] {
        let steps = json!([step]).to_string();
        let begin = || {
            let mut game = game_beside_a_rock();
            game.fit_cast_gear();
            let beside = |m: f64| add(game.position, [0.0, 0.0, m]);
            let wrecks = ["a", "b", "c", "d", "e", "f", "g"].into_iter().zip(2..);
            game.wrecks = wrecks.map(|(id, n)| (id, "Wreck", beside(800.0 * f64::from(n)))).collect();
            game.loose = (0..20).map(|n| (format!("piece-{n}"), 3.0, beside(800.0))).collect();
            game
        };
        // From three it would get away once they attack, so it goes on beside them and does not ask where they are. With
        // eight around it only what is within reach already is safe to take.
        let mut asked = vec![];
        for (raiders, refused) in [(0, 0), (3, 0), (8, if does == "loots" { 5 } else { 0 })] {
            let mut game = begin();
            game.raiders = vec![("Shambler", game.position, [0.0; 3]); raiders];
            let (_, log) = watch_game(&mut game, &format!("{does}_beside_{raiders}"), 60, Some(&steps)).await;
            assert_eq!((escapes(&log).len(), named(&log, "mission_done").len()), (0, 1), "{does}: {log:#?}");
            assert_eq!(named(&log, "place_refused").len(), refused, "{does} beside {raiders}");
            asked.push(game.calls["get_direction"]);
        }
        assert!(asked[1] < asked[0] + 8, "{does}: {asked:?}");
        // Without an attack, before it begins and while it is at it.
        for at_s in [0.0, 12.0] {
            let mut game = begin();
            game.later = strong_raiders_come(at_s);
            let begins = game.position;
            let (_, log) = watch_game(&mut game, &format!("{does}_{at_s}"), 60, Some(&steps)).await;
            let away = escapes(&log);
            assert!(away.first().is_some_and(|away| (at_s..at_s + 4.0).contains(&away.start)), "{does}: {away:?}");
            // A Leap is enough, because they have not attacked and could not kill the ship from there. It does not pass
            // near them again on its way into shade.
            let far_m = norm(sub(game.position, begins));
            assert!(game.casts.is_empty() && far_m > 30_000.0, "{does} from {at_s} s on: {far_m:.0} m away");
        }
    }
}

/// A step does not leave the ship alone either while it waits for such an answer.
#[tokio::test(start_paused = true)]
async fn the_ship_gets_away_while_a_step_waits_for_an_order_on_the_hold() {
    let fill: fn(&mut LeapGame) = |game| (game.room_m3, game.junk) = (Some(60.0), vec![1, 2, 3]);
    let burn: fn(&mut LeapGame) = |game| (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
    // The order that is out when the ship is hit, and when it is answered.
    let cases = [
        ("loot", json!({"do": "loot_nearby"}), None, 3.0, 13.2),
        ("jettison", json!({"do": "loot_nearby", "room": 60}), Some(fill), 3.0, 13.2),
        ("refuel", json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": true}), Some(burn), 3.0, 13.2),
        ("refuel", json!({"do": "wreck_round", "lookouts": []}), Some(burn), 3.0, 13.2),
        ("stack_all", json!({"do": "wreck_round", "lookouts": [], "refuel": false}), Some(fill), 33.0, 40.0),
    ];
    let both = cases.iter().flat_map(|case| [(case, false), (case, true)]);
    for ((order, step, prepare, hit_s, answered_s), holds_back) in both {
        let tag = format!("{order}_{holds_back}");
        let mut game = game_in_sunlight(777.0);
        (game.hold_slow_s, game.holds_back, game.sunny_k) = (10.0, holds_back, 200.0);
        game.wrecks = vec![("wreck", "Wreck", [501_505.0, 1_000.0, 0.0])];
        game.later = strong_raiders_come(hit_s - 0.5);
        game.hits = vec![(*hit_s, 26.0), (hit_s + 3.0, 26.0)];
        if let Some(prepare) = prepare {
            prepare(&mut game);
        }
        let (_, log) = watch_game(&mut game, &tag, 60, Some(&json!([step]).to_string())).await;
        let flown_s = game.flown_from.iter().map(|flight| flight.0).find(|at_s| at_s > hit_s).unwrap();
        let flies_s = if holds_back { *answered_s..answered_s + 0.8 } else { *hit_s..hit_s + 0.8 };
        assert!(flies_s.contains(&flown_s), "{tag}: hit at {hit_s} s, away at {flown_s} s");
        let errors = named(&log, "goal_error");
        assert!(errors[0]["error"].as_str().unwrap().starts_with("aborted while "), "{tag}: {errors:?}");
        assert_eq!((errors.len(), game.calls[*order]), (1, 1), "{tag}");
    }
}

/// Fills the hold with so many stacks.
fn put_aboard(game: &mut LeapGame, stacks: usize) {
    let stack = |id| json!({"item_id": id, "type_name": "Silicate Ore", "quantity": 1.0, "volume": 1.0});
    game.mock.set_default("list_cargo", json!({"items": (0..stacks).map(stack).collect::<Vec<_>>()}));
}

/// The game's client can hold back an order to fly for as long as such an order takes, and somebody near could use that.
#[tokio::test(start_paused = true)]
async fn an_order_that_takes_long_waits_for_a_player_who_could_kill_the_ship_meanwhile() {
    // How far the neighbour is, the stacks in the hold, and whether a collect waits until the neighbour has gone.
    for (km, stacks, waits) in [(10.0, 900, true), (10.0, 5, false), (25.0, 900, false)] {
        for flight in ["[]".to_owned(), json!([flight_for(100.0)]).to_string()] {
            let tag = format!("neighbour_{km}_{stacks}_{waits}");
            let (mut game, _) = game_at_rest();
            put_aboard(&mut game, stacks);
            game.printer.borrow_mut().job_s = Some(5.0);
            game.players = vec![("Neighbour", [501_505.0, km * 1_000.0, 0.0], [0.0; 3])];
            game.later = vec![(40.0, |game| game.players.clear())];
            let (_, log) = watch_flight_and_prints(&mut game, &tag, 120, [&flight, &prints(1)]).await;
            let (printer, held) = (game.printer.borrow(), named(&log, "held"));
            assert!(printer.started[0] < 3.0, "{tag}: {printer:?}");
            assert_eq!(printer.collected[0] > 40.0, waits, "{tag}: {printer:?}");
            let told = held.iter().any(|held| held["goals"][0].as_str().is_some_and(|why| why.contains("Neighbour")));
            assert_eq!(told, waits, "{tag}: {held:?}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_refuelling_waits_for_somebody_very_near_unless_the_ship_cannot_move() {
    for (cruise_mps, km, waits) in [(777.0, 3.0, true), (777.0, 15.0, false), (0.0, 3.0, false)] {
        let (mut game, _) = game_at_rest();
        (game.cruise_mps, game.fuel_kg, game.hold_kg) = (cruise_mps, 500.0, 700.0);
        game.players = vec![("Neighbour", [501_505.0, km * 1_000.0, 0.0], [0.0; 3])];
        game.later = vec![(40.0, |game| game.players.clear())];
        let (_, log) = watch_game(&mut game, "refuel_beside", 60, Some(r#"[{"do": "refuel", "to_kg": 900.0}]"#)).await;
        let done_s = told(&log, "mission_done").first().map(|done| done.1);
        assert_eq!(done_s.unwrap() > 40.0, waits, "{km} km: {:?}", named(&log, "held"));
    }
}

/// A connection of its own knows the ships that the first one has seen.
#[tokio::test(start_paused = true)]
async fn a_refuelling_takes_no_raider_for_a_player_whose_details_the_game_has_stopped_to_tell() {
    let dir = temp_dir("untold_raider");
    // This ship keeps its distance from everybody else.
    std::fs::write(dir.join("overlay.toml"), "min_player_clearance_m = 60000.0\n").unwrap();
    put_on_stack(&dir, r#"[{"do": "wait", "seconds": 10}, {"do": "refuel", "to_kg": 900.0}]"#);
    let (mut game, _) = game_at_rest();
    (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
    game.npcs = vec![Npc::new("npc-1", "Frail Mycena", [501_505.0, 4_000.0, 0.0])];
    game.later = vec![(8.0, |game| game.untold = Some("npc-1"))];
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(dir.join("overlay.toml")))).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((named(&log, "goal_error"), named(&log, "mission_done").len()), (vec![], 1));
}

/// What a machine does now shows only in the answer to its last order, so that is waited for at the end of a session. A
/// refuelling is not, and nothing keeps a session that has lost the game from the next one.
#[tokio::test(start_paused = true)]
async fn a_session_waits_for_the_answer_of_a_machine_when_it_ends() {
    type Ask = fn(&Path, &str) -> Result<()>;
    let (stop, swap): (Ask, Ask) = (write_stop_request, crate::daemon::write_swap_request);
    let refuel = r#"[{"do": "refuel", "to_kg": 900.0}]"#;
    // What ends the session, and how many seconds after its begin. The answer comes after 61 to 63 s, and a client that hears
    // nothing gives up after 45 s.
    let cases: [(&str, &str, Option<Ask>, std::ops::Range<f64>); 5] = [
        ("stop", &prints(1), Some(stop), 61.0..62.5),
        ("swap", &prints(1), Some(swap), 61.0..62.5),
        ("stop_refuelling", refuel, Some(stop), 10.0..11.5),
        ("swap_refuelling", refuel, Some(swap), 10.0..11.5),
        ("lost", &prints(1), None, 55.0..57.0),
    ];
    for (tag, mission, ask, ends_s) in cases {
        let (mut game, _) = game_at_rest();
        (game.hold_slow_s, game.fuel_kg, game.hold_kg) = (60.0, 500.0, 700.0);
        // (a client that holds back all other orders would also hold back the stop at the end)
        game.holds_back = false;
        let made = game.printer.clone();
        made.borrow_mut().job_s = Some(0.0);
        let dir = temp_dir(&format!("last_order_{tag}"));
        put_on_stack(&dir, mission);
        match ask {
            Some(ask) => {
                let control = dir.join("daemon.control.json");
                game.then = Some((10.0, Box::new(move || ask(&control, "test").unwrap())));
            }
            None => game.mute_s = 10.0,
        }
        let began = Instant::now();
        let ended = Box::pin(watch_session(&mut game, &dir, 200, None)).await;
        assert_eq!(ended.is_ok(), ask.is_some(), "{tag}");
        let took_s = began.elapsed().as_secs_f64();
        assert!(ends_s.contains(&took_s), "{tag}: ended after {took_s} s");
        let let_go_s = game.leases.iter().find(|(_, held)| !held).map_or(took_s, |(at_s, _)| *at_s);
        assert!(let_go_s >= ends_s.start, "{tag}: gave the lease back at {let_go_s} s");
        // The next session goes on from there, and starts a job again only if it was not told of it.
        (game.mute_s, game.hold_slow_s) = (f64::INFINITY, 0.0);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 30, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let jobs = match tag {
            "stop" | "swap" => 1,
            "lost" => 2,
            _ => 0,
        };
        assert_eq!((state.goals.len(), made.borrow().started.len()), (0, jobs), "{tag}: {log:#?}");
        assert_eq!(made.borrow().collected.len(), jobs, "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_answer_to_an_order_of_a_mission_that_is_gone_changes_nothing() {
    for lacks in [None, Some((|_| true) as fn(usize) -> bool)] {
        let (mut game, _) = game_at_rest();
        game.hold_slow_s = 10.0;
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().lacks) = (Some(5.0), lacks);
        let (state, log) = watch_change(&mut game, "gone_meanwhile", 5.0, vec![("prints", prints(2))], vec![]).await;
        assert_eq!((state.goals.len(), told(&log, "goal_error").len() + told(&log, "mission_done").len()), (0, 0));
        assert!(game.printer.borrow().started.len() <= 1, "{:?}", game.printer.borrow());
        // Nobody else may give the ship an order before the answer, which comes after 11 s.
        let [(_, true), (let_go_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
        assert!((11.0..13.0).contains(&let_go_s), "gave the lease back at {let_go_s} s");
    }
}

/// An order that is refused at once gets its next try with the next tick, and one that takes longer than a tick is followed
/// by the next order at once.
#[tokio::test(start_paused = true)]
async fn the_next_order_follows_an_answer_that_took_long_at_once() {
    let (mut game, _) = game_at_rest();
    game.hold_slow_s = -0.9;
    let always: fn(usize) -> bool = |_| true;
    (game.printer.borrow_mut().job_s, game.printer.borrow_mut().lacks) = (Some(5.0), Some(always));
    let (_, log) = watch_game(&mut game, "refused_at_once", 10, Some(&prints(1))).await;
    let [(_, first_s), (_, second_s)] = told(&log, "goal_error")[..] else { panic!("{log:#?}") };
    assert!((0.9..1.2).contains(&(second_s - first_s)), "tried at {first_s} and {second_s} s");

    let (mut game, _) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(2.0);
    let (_, log) = watch_game(&mut game, "at_once", 60, Some(&prints(4))).await;
    let orders: Vec<f64> = told(&log, "arbiter").into_iter().map(|(_, at_s)| at_s).collect();
    assert_eq!(orders.len(), 8);
    // Each second one collects a job, which takes 2.5 s.
    for order in orders[1..7].chunks(2) {
        let [collect_s, start_s] = order else { panic!("{orders:?}") };
        assert!((2.5..2.8).contains(&(start_s - collect_s)), "collects at {collect_s} s, and starts the next at {start_s} s");
    }
}

#[tokio::test(start_paused = true)]
async fn the_printer_goes_on_while_the_ship_cools_down_in_shade() {
    let (mut game, _) = game_with_far_shade();
    game.printer.borrow_mut().job_s = Some(2.0);
    game.ship.internal_k = 480.0;
    let (_, log) = watch_game(&mut game, "print_and_cool", 120, Some(&prints(5))).await;
    let escape = escapes(&log).remove(0);
    let (in_shade_s, printer) = (game.released[0].0, game.printer.borrow());
    assert_eq!((escape.end, printer.collected.len()), (f64::INFINITY, 5), "{printer:?}");
    assert!(printer.started[0] > in_shade_s, "in shade at {in_shade_s} s: {printer:?}");
}

#[tokio::test(start_paused = true)]
async fn the_ship_is_looked_at_between_two_orders_to_machines() {
    let dir = temp_dir("two_machines");
    let (mut game, _) = game_at_rest();
    let done = |id: u64, name: &str| json!({"module_id": id, "name": name, "job": {"recipe_id": 300, "state": "ready"}});
    game.mock.set_default("list_industry", json!({"modules": [done(1, "Printer"), done(2, "Refinery")]}));
    game.mock.set_default("collect_output", json!({}));
    let made_by = |id: u64| json!([{"do": "craft", "module_id": id, "recipe_id": 300}]).to_string();
    put_all_on_stack(&dir, &[("one", &made_by(1)), ("two", &made_by(2))]);
    Box::pin(watch_session(&mut game, &dir, 8, None)).await.unwrap();
    let log = std::fs::read_to_string(dir.join("watch.ndjson")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let told: Vec<Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let calls = told.iter().filter(|record| record["kind"] == "poll").map(|record| record["name"].as_str().unwrap());
    let calls: Vec<&str> = calls.filter(|name| ["get_ship_state", "collect_output"].contains(name)).collect();
    assert!(calls.iter().filter(|name| **name == "collect_output").count() > 1, "{calls:?}");
    assert!(!calls.windows(2).any(|two| two == ["collect_output"; 2]), "{calls:?}");
}

#[tokio::test(start_paused = true)]
async fn no_order_to_a_printer_goes_out_while_the_daemon_flies_a_leap() {
    let (in_the_sun, shade) = game_with_far_shade();
    let far = [501_505.0, 60_000.0, 0.0];
    let travel = json!([{"do": "travel", "point": far, "gap": 100.0}]).to_string();
    let games = [("escapes", in_the_sun, "[]", shade), ("travels", game_in_sunlight(777.0), &travel, far)];
    for (tag, mut game, flight, there) in games {
        game.printer.borrow_mut().job_s = Some(2.0);
        watch_flight_and_prints(&mut game, tag, 120, [flight, &prints(10)]).await;
        let (turns_s, engaged_s, released_s) = (game.flown_from[0].0, game.engaged[0].0, game.released[0].0);
        let printer = game.printer.borrow();
        let mut orders = printer.started.iter().chain(&printer.collected);
        assert!(orders.all(|at_s| !(turns_s..released_s).contains(at_s)), "{orders:?} between {turns_s} and {released_s} s");
        assert!(engaged_s - turns_s < 4.0, "turns at {turns_s} s, Leap at {engaged_s} s");
        assert_eq!(printer.collected.len(), 10, "the printer goes on after the Leap");
        assert!(norm(sub(there, game.position)) < 5_000.0, "ended at {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_finds_the_shade_of_what_it_first_saw_at_the_speed_of_a_leap() {
    for speed_mps in [500.0, 2_000.0, 6_000.0] {
        let mut game = LeapGame::with_small_rock();
        (game.velocity, game.reply_gap_s) = ([0.0, 0.0, speed_mps], 0.02);
        // It comes to rest beside the rock, whose outline the game may tell.
        game.position = [499_000.0, 0.0, 2_000.0 - 3.7 * speed_mps];
        game.rock_hull = game.rock_hull.filter(|_| speed_mps > 1_000.0);
        let (_, log) = watch_game(&mut game, "seen_fast", 120, None).await;
        assert!(game.shaded(), "{speed_mps} m/s: {:?} {:?}", game.position, game.flown_from);
        assert_eq!(named(&log, "no_shade").len(), 0, "{speed_mps} m/s");
        // Not for every correction of the place.
        let orders = named(&log, "arbiter");
        assert!(orders.len() <= 3, "{speed_mps} m/s: {orders:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_flight_into_a_small_shade_is_not_given_up_before_the_ship_stands() {
    for start_m in 0..8 {
        let mut game = LeapGame::with_small_rock();
        game.arrives_mps = 27.0;
        game.position[2] = 10.0 * f64::from(start_m);
        let (_, log) = watch_game(&mut game, "small_shade", 90, None).await;
        assert!(game.shaded(), "{start_m}: {:?}", game.position);
        assert_eq!(named(&log, "no_shade").len(), 0, "{start_m}: {:?}", game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_goes_on_to_the_next_shade_when_it_finds_no_way_to_one() {
    let mut game = LeapGame::with_small_rock();
    // So near the ship goes there by sublight.
    game.rock = Some(([500_000.0, 0.0, 500.0], 60.0));
    game.wall = |from, to| (from[2] < 250.0) != (to[2] < 250.0);
    game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
    let (_, log) = watch_game(&mut game, "blocked_shade", 200, None).await;
    assert_eq!(named(&log, "no_shade").len(), 1, "{:?}", game.flown_from);
    assert!(game.shaded(), "{:?} {:?}", game.position, game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn an_escape_ends_in_the_sun_only_when_there_is_no_shade_away_from_those_it_left() {
    let beside = |name, y: f64| (name, [503_000.0, y, 0.0], [0.0; 3]);
    // The shade of a large rock reaches far beyond those beside it.
    for (tag, radius_m, hits) in [
        ("no_shade_at_all", 1.0, vec![]),
        ("hit_without_shade", 1.0, vec![(1.0, 16.0)]),
        ("shade_beside_them", 1_000.0, vec![]),
    ] {
        let mut game = LeapGame::new([501_100.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.rock, game.sunny_k) = (Some(([500_000.0, 0.0, 0.0], radius_m)), 300.0);
        game.players = vec![beside("First", 0.0), beside("Second", 500.0), beside("Third", 1_000.0)];
        game.hits = hits;
        let (_, log) = watch_game(&mut game, tag, 150, None).await;
        let modes = named(&log, "mode");
        let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
        assert_eq!(modes, ["Rest", "Escape", "Rest"], "{tag}: {:?}", game.flown_from);
        assert_eq!(game.shaded(), radius_m > 1.0, "{tag}: {:?}", game.position);
        assert!(norm(sub(game.position, [503_000.0, 0.0, 0.0])) > 25_000.0, "{tag}: {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_flies_straight_to_the_shade_of_the_outline_a_body_has() {
    // The outline is beside the centre, or too thin for a ship, which then goes to the next body.
    for (tag, outline) in [("beside", ([0.0, 300.0, 0.0], 60.0)), ("thin", ([0.0, 30.0, 0.0], 5.0))] {
        let mut game = LeapGame::with_small_rock();
        game.rock_hull = Some(outline);
        game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
        let (_, log) = watch_game(&mut game, tag, 200, None).await;
        assert!(game.shaded(), "{tag}: {:?}", game.position);
        assert_eq!((game.engaged.len(), named(&log, "no_shade").len()), (1, 0), "{tag}: {:?}", game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_goes_on_from_a_place_that_is_in_the_sun_after_all() {
    // Another rock, or a place where the ship once rested in the cold.
    let (centre, cold) = ([500_000.0, 0.0, -6_000.0], [500_148.0, 0.0, -6_000.0]);
    for (tag, id) in [("next_rock", "rock-2"), ("last_cold_place", "hidden")] {
        let mut game = LeapGame::with_deceptive_rock();
        game.others = vec![(id, centre, 60.0)];
        let dir = temp_dir(tag);
        if id == "hidden" {
            let mut atlas = Atlas::default();
            let shade = json!({"point": cold, "external_k": 2.7, "verified_ms": 1});
            let shade = serde_json::from_value(shade).unwrap();
            atlas.system_mut(game.system_id()).record_verified_shade(shade);
            atlas.save(&dir.join("atlas.json")).unwrap();
        }
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
        let tried = named(&log, "no_shade");
        assert!(game.shaded(), "{tag}: {:?} {tried:?}", game.position);
        assert_eq!(tried.len(), 1, "{tag}: {tried:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn in_shade_the_ship_knows_how_hot_the_sun_outside_is_even_after_a_restart() {
    let dir = temp_dir("sunlight");
    let mut game = LeapGame::with_small_rock();
    for start in ["in the sun", "in shade"] {
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let states = named(&log, "psf_snapshot");
        let state = &states.last().unwrap()["state"];
        assert_eq!(state["external_k"], 2.7, "started {start}");
        let sunlit_k = state["sunlit_external_k"].as_f64().unwrap();
        assert!((sunlit_k - game.sun_k).abs() < 1.0, "started {start}: {sunlit_k}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_shade_goal_goes_on_from_a_place_that_is_in_the_sun_after_all() {
    for (tag, mut game, tried) in [("small", LeapGame::with_small_rock(), 0), ("next", LeapGame::with_deceptive_rock(), 1)] {
        game.sunny_k = 200.0;
        if tried > 0 {
            game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
        }
        let (_, log) = watch_game(&mut game, tag, 200, Some(r#"[{"do": "shade"}]"#)).await;
        assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", named(&log, "arbiter"));
        assert!(game.shaded(), "{tag}: {:?}", game.position);
        assert_eq!(named(&log, "no_shade").len(), tried, "{tag}: {:?}", game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_found_no_shade_casts_away_when_the_next_one_is_far() {
    // It has more injuries than a goal may cast with.
    for (tag, next_m, casts) in [("near", 3_000.0, 0), ("far", -200_000.0, 1)] {
        let mut game = LeapGame::with_deceptive_rock();
        game.fit_cast_gear();
        game.mock.set_default("get_shell_status", json!({"shell_points": 65.0, "shell_points_cap": 100.0}));
        game.others = vec![("rock-2", [500_000.0, 0.0, next_m], 60.0)];
        let (_, log) = watch_game(&mut game, tag, 150, None).await;
        assert_eq!(named(&log, "no_shade").len(), 1, "{tag}");
        assert_eq!(game.casts.len(), casts, "{tag}: {:?}", named(&log, "arbiter"));
        assert!(game.shaded(), "{tag}: {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_from_company_ends_in_shade_unless_a_goal_flies_on() {
    // The ship leaves the shade of one rock, and is in the sun when they are out of reach.
    let (rock, other) = ([500_000.0, 0.0, 68_000.0], [500_000.0, 0.0, 0.0]);
    let beside = |name, y: f64| (name, [503_000.0, y, 0.0], [0.0; 3]);
    let goal = r#"[{"do": "travel", "point": [500000.0, 100000.0, 0.0]}]"#;
    for (tag, mission, ends) in [
        ("no_goal", None, (vec!["Rest", "Escape", "Rest"], true)),
        ("goal", Some(goal), (vec!["Rest", "Escape", "Mission", "Rest"], false)),
        // This one has flown its round before they come, and the next is not due yet.
        ("next_round", Some(ROUNDS), (vec!["Rest", "Mission", "Rest", "Rest", "Escape", "Rest"], true)),
    ] {
        let mut game = LeapGame::new([501_100.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.rock, game.others) = (Some((rock, 1_000.0)), vec![("rock-2", other, 1_000.0)]);
        game.sunny_k = 300.0;
        let dir = temp_dir(tag);
        mission.inspect(|steps| put_on_stack(&dir, steps));
        if tag == "next_round" {
            Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
        }
        game.players = vec![beside("First", 0.0), beside("Second", 500.0), beside("Third", 1_000.0)];
        // It leaves in a direction of its own each time, and the longest way back into shade takes 130 s.
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 150, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let modes = named(&log, "mode");
        let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
        assert_eq!((modes, game.shaded()), ends, "{tag}: {:?} {:?}", game.position, game.flown_from);
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_of_a_ship_that_cannot_move_ends_when_the_fight_is_over() {
    let mut game = LeapGame::new([501_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    (game.rock, game.sunny_k) = (Some(([500_000.0, 0.0, 1_500.0], 1_000.0)), 300.0);
    (game.cruise_mps, game.leap_mps, game.hits) = (0.0, 0.0, vec![(5.0, 16.0)]);
    let (_, log) = watch_game(&mut game, "held", 90, None).await;
    let modes = named(&log, "mode");
    let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
    assert_eq!(modes, ["Rest", "Escape", "Rest"], "{:?} {:?}", game.position, game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn the_atlas_forgets_a_shade_that_is_gone() {
    let mut game = LeapGame::with_small_rock();
    (game.rock, game.others) = (Some(([9e8, 0.0, 0.0], 60.0)), Vec::new());
    let dir = temp_dir("shade_gone");
    let path = dir.join("atlas.json");
    let mut atlas = Atlas::default();
    for z in [2_000.0, 1e8] {
        let shade = json!({"point": [500_000.0, 0.0, z], "external_k": 2.7, "verified_ms": 1});
        atlas.system_mut(game.system_id()).record_verified_shade(serde_json::from_value(shade).unwrap());
    }
    atlas.save(&path).unwrap();
    Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let left = &Atlas::load(&path).unwrap().systems[&game.system_id()].shades;
    assert_eq!(left.iter().map(|shade| shade.point[2]).collect::<Vec<_>>(), [1e8]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_atlas_keeps_no_shade_that_the_ship_only_flew_through() {
    for (speed_mps, kept) in [(0.0, 1), (400.0, 0)] {
        let mut game = LeapGame::new([510_000.0, 0.0, -400.0], [0.0; 3], 0.0);
        (game.rock, game.velocity) = (Some(([500_000.0, 0.0, 0.0], 1_000.0)), [0.0, 0.0, speed_mps]);
        (game.sunny_k, game.sun_k) = (200.0, 250.0);
        let dir = temp_dir("flown_through");
        Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        let atlas = Atlas::load(&dir.join("atlas.json")).unwrap_or_default();
        let shades = atlas.systems.values().map(|system| system.shades.len()).sum::<usize>();
        assert_eq!(shades, kept, "{speed_mps} m/s: {:?}", game.position);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn daemon_escape_after_a_landing_starts_the_moment_the_game_gives_the_ship_back() {
    for hold_s in [6.13, 17.41] {
        let (mut game, _) = game_with_far_shade();
        (game.landed_s, game.hold_s) = (0.0, hold_s);
        watch_game(&mut game, "escape_after_landing", 26, None).await;
        assert_eq!(game.too_early, 1, "the escape did not begin while the game had the ship");
        let (flown_s, engaged_s) = (game.flown_from[0].0, game.engaged[0].0);
        assert!(flown_s - hold_s < 0.7, "free at {hold_s} s, off at {flown_s:.2} s");
        // The nose is 102 degrees off the line to the shade, and comes to rest on it after 3 s.
        assert!(engaged_s - flown_s < 3.7, "off at {flown_s:.2} s, Leap at {engaged_s:.2} s");
    }
}

#[tokio::test(start_paused = true)]
async fn an_escape_cast_that_arrives_ends_the_contact_it_answered() {
    // Hit by raiders the game does not list, a second time while the cast charges. The last hit
    // finds the ship long after its landing.
    let before = [(10.0, 16.1), (20.0, 49.2)];
    for (tag, after, casts) in [("escape_cast", None, 1), ("escape_again", Some((120.0, 30.0)), 2)] {
        let mut game = LeapGame::new([4.0e9, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_cast_gear();
        // The client lost the server during an earlier cast.
        game.phase = Some("formation");
        game.hits = before.into_iter().chain(after).collect();
        let (_, log) = watch_game(&mut game, tag, 240, None).await;
        assert!(game.time_s > 200.0, "{tag}: watched for only {:.0} s", game.time_s);
        let landed_s = game.landed_s - after.map_or(0.0, |hit| hit.0);
        assert!((10.0..60.0).contains(&landed_s), "{tag}: landed {landed_s:.1} s after the hit");
        assert_eq!(game.casts.len(), casts, "{tag}: {:?}", named(&log, "arbiter"));
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_with_nothing_to_get_away_with_goes_on_among_strangers() {
    let place = |z: f64| [4.0e9, 0.0, z];
    let route = json!([{"do": "travel", "point": place(2_000.0), "gap": 100.0}]).to_string();
    for (tag, attackers, done) in [("strangers", vec![], 1), ("robber", vec!["Robber"], 0)] {
        let mut game = LeapGame::new(place(0.0), place(2_000.0), 0.0);
        game.strip();
        game.players = vec![("Robber", place(1_000.0), [0.0; 3])];
        game.attackers = attackers;
        let (_, log) = watch_game(&mut game, tag, 60, Some(&route)).await;
        assert_eq!(named(&log, "mission_done").len(), done, "{tag}: {log:#?}");
    }
}

/// Raiders who hit the ship less often from farther away are left by Leap before the cast, unless the ship would live
/// through that as well. The cast begins as soon as the Leap is let go of. The list of ships does not tell of their first
/// shot who fired it.
#[tokio::test(start_paused = true)]
async fn a_ship_leaps_away_from_raiders_before_it_casts_when_it_would_hardly_live_through_the_cast() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let place = add(HERE, [0.0, 2_000.0, 0.0]);
    for (tag, raiders, hull_damage, leaps) in [
        ("few", vec![("Shambler", place, [0.0; 3]); 2], 0.0, 0),
        ("pack", vec![("Shambler", place, [0.0; 3]); 5], 0.0, 1),
        // These would still be likely to destroy it from where the Leap is let go of, but by then it is fastest to cast.
        ("far_guns", vec![("Wright", place, [0.0; 3]); 4], 600.0, 1),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        (game.raiders, game.ship.hull_damage) = (raiders, hull_damage);
        game.hits = vec![(5.0, 41.0)];
        let (_, log) = watch_game(&mut game, tag, 90, Some(r#"[{"do": "wait", "seconds": 60}]"#)).await;
        assert_eq!((game.engaged.len(), game.casts.len()), (leaps, 1), "{tag}: {:?}", named(&log, "arbiter"));
        let Some((released_s, at)) = game.released.first() else { continue };
        let (flown, from_them) = (sub(*at, HERE), sub(HERE, place));
        let ahead = dot(flown, from_them) / norm(flown) / norm(from_them);
        assert!(norm(flown) > 20_000.0 && ahead > 0.7, "{tag}: {:.0} m away, {ahead:.2} straight", norm(flown));
        let cast_s = game.set_out_s - released_s;
        assert!((0.0..8.0).contains(&cast_s), "{tag}: cast {cast_s:.1} s after the release");
    }
}

/// Raiders do not follow a ship. Where the sun hardly heats it, a cast that charges for a few seconds is enough, but
/// right after a landing the game does not tell yet how strong the sun is.
#[tokio::test(start_paused = true)]
async fn a_ship_casts_only_a_short_way_from_raiders_where_it_may_stay_in_the_light() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let raider = |game: &mut LeapGame| game.raiders = vec![("Shambler", add(HERE, [0.0, 2_000.0, 0.0]), [0.0; 3])];
    let player = |game: &mut LeapGame| {
        game.players = vec![("Stranger", add(HERE, [0.0, 18_000.0, 0.0]), [0.0; 3])];
        game.later = vec![(5.0, |game| game.tell_of_hit("9 from Stranger [TAG] - Cutting Laser - Hits"))];
    };
    // Who hits it, the light outside, whether something is ahead of it, and how straight ahead it casts if not far away.
    type Case<'a> = (&'a str, &'a dyn Fn(&mut LeapGame), f64, bool, Option<f64>);
    let cases: [Case; 5] = [
        ("raider", &raider, 100.0, false, Some(1.0)),
        ("raider_behind_a_rock", &raider, 100.0, true, Some(0.0)),
        ("raider_in_a_hot_sun", &raider, 480.0, false, None),
        ("raider_after_a_landing", &raider, 295.0, false, None),
        ("player", &player, 100.0, false, None),
    ];
    for (tag, comes, sun_k, is_blocked, straight) in cases {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        // The only rock is too far away for its shade.
        game.rock = Some((add(HERE, [0.0, 0.0, 1.0e9]), 500.0));
        (game.sun_k, game.sunny_k) = (sun_k, sun_k.min(120.0));
        game.hits = vec![(5.0, 41.0)];
        comes(&mut game);
        let nose = game.nose;
        game.snag = is_blocked.then(|| (add(HERE, scale(nose, 3_000.0)), 1_000.0));
        let (_, log) = watch_game(&mut game, tag, 90, Some(r#"[{"do": "wait", "seconds": 60}]"#)).await;
        let leaps = usize::from(tag == "player");
        assert_eq!((game.casts.len(), game.engaged.len()), (1, leaps), "{tag}: {:?}", named(&log, "arbiter"));
        let way = sub(game.casts[0], HERE);
        let Some(straight) = straight else {
            assert!(norm(way) > 1.0e10, "{tag}: {:.0} km", norm(way) / 1_000.0);
            continue;
        };
        assert!((norm(way) - 2_500_000.0).abs() < 1.0, "{tag}: {:.0} km", norm(way) / 1_000.0);
        assert!((dot(way, nose) / norm(way) - straight).abs() < 1e-6, "{tag}: {way:?} for {nose:?}");
        // It stays there.
        assert!(norm(sub(game.position, game.casts[0])) < 1.0, "{tag}: {:?}", game.flown_from);
    }
}

/// Raiders lock a ship again some seconds after its landing and shoot from thousands of kilometers away. Neither the list
/// of ships nor the events tell that they hit nothing from there.
#[tokio::test(start_paused = true)]
async fn raiders_who_shoot_end_a_mission_only_when_they_hit_or_could_kill_the_ship() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    // The list of ships names an attacker only after its first shot.
    let first_shot: Change = |game| game.tell_of_attack("Shambler");
    let listed: Change = |game| game.attackers = vec!["Shambler"];
    let pack: Change = |game| game.raiders = vec![("Shambler", add(game.position, [0.0, 5_000.0, 0.0]), [0.0; 3]); 12];
    let hit: Change = |game| {
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Some object - Hits");
    };
    // The game leaves out what some ships are, and so they could be players'.
    let (told, untold) = (None, Some("Shambler"));
    for (tag, details, many, km, shots, leaves) in [
        ("far_shots", told, 8, 2_567.0, vec![(5.0, listed), (5.0, first_shot), (25.0, first_shot)], None),
        ("near_shots", told, 1, 30.0, vec![(5.0, listed), (5.0, first_shot), (25.0, first_shot)], None),
        ("near_hit", told, 1, 30.0, vec![(5.0, listed), (5.0, first_shot), (8.0, hit)], Some(8.0..10.0)),
        ("pack_shots", told, 0, 0.0, vec![(5.0, pack), (5.0, listed), (5.0, first_shot)], Some(5.0..7.0)),
        ("pack_first_shot", told, 0, 0.0, vec![(5.0, pack), (5.0, first_shot)], Some(5.0..7.0)),
        ("untold_far_shots", untold, 1, 178.5, vec![(5.0, listed), (5.0, first_shot), (25.0, first_shot)], None),
        ("untold_far_hit", untold, 1, 178.5, vec![(5.0, listed), (5.0, first_shot), (8.0, hit)], Some(8.0..10.0)),
        ("untold_near_shots", untold, 1, 90.0, vec![(5.0, listed), (5.0, first_shot)], Some(5.0..7.0)),
        ("untold_near_first_shot", untold, 1, 90.0, vec![(5.0, first_shot)], Some(5.0..7.0)),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        game.raiders = vec![("Shambler", add(HERE, [0.0, km * 1_000.0, 0.0]), [0.0; 3]); many];
        (game.later, game.untold) = (shots, details);
        let flight = json!([{"do": "travel", "point": add(HERE, [3_000.0, 0.0, 0.0]), "gap": 100}]).to_string();
        let (_, log) = watch_game(&mut game, tag, 90, Some(&flight)).await;
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        let (errors, failed) = (named(&log, "goal_error"), named(&log, "goal_failed"));
        let done = named(&log, "mission_done").len();
        let Some(due_s) = leaves else {
            assert!(left_s.is_empty() && game.casts.is_empty(), "{tag}: left at {left_s:?}");
            assert!(errors.is_empty() && done == 1, "{tag}: {errors:?}");
            continue;
        };
        assert!(left_s.len() == 1 && due_s.contains(&left_s[0]), "{tag}: left at {left_s:?}, not in {due_s:?}");
        // From those who do not go on attacking a Leap is enough.
        let is_gone = game.casts.len() == 1 || game.attackers.is_empty() && !game.engaged.is_empty();
        assert!(is_gone && done == 0, "{tag}: {failed:?} {:?}", named(&log, "arbiter"));
    }
}

/// Until the next look the game's word of its first shot is all that gmind knows of a ship that has just come into view.
#[tokio::test(start_paused = true)]
async fn a_shot_by_a_ship_that_no_look_has_shown_yet_counts_by_what_the_next_one_tells_of_it() {
    fn comes(game: &mut LeapGame, km: f64) {
        game.raiders = vec![("Shambler", add(game.position, [0.0, km * 1_000.0, 0.0]), [0.0; 3])];
        game.tell_of_attack("Shambler");
    }
    let (far, near): (Change, Change) = (|game| comes(game, 178.5), |game| comes(game, 90.0));
    let wait = json!([{"do": "wait", "seconds": 15}]);
    let flight = json!([{"do": "travel", "point": [597_000.0, 0.0, 0.0], "gap": 100}]);
    for (what, steps) in [("waits", &wait), ("flies", &flight)] {
        for (from, change, stays) in [("far", far, true), ("near", near, false)] {
            for at_s in [2.0, 5.3, 8.1] {
                let tag = format!("comes_{from}_{what}_{at_s}");
                let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
                game.fit_cast_gear();
                // Its shot could be a player's, since the game does not tell what the ship is.
                (game.later, game.untold) = (vec![(at_s, change)], Some("Shambler"));
                let (_, log) = watch_game(&mut game, &tag, 40, Some(&steps.to_string())).await;
                let (left_s, errors) = (escapes(&log), named(&log, "goal_error"));
                assert_eq!(left_s.is_empty() && errors.is_empty(), stays, "{tag}: left at {left_s:?}, {errors:?}");
            }
        }
    }
}

/// A ship in a wide shadow with a gun, not fully charged, and a raider 14 km away that attacks it from 5 s on and hits it
/// three times.
fn game_beside_a_raider() -> LeapGame {
    let ship = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(ship, [0.0; 3], 0.0);
    game.rock = Some(([410_000.0, 0.0, 0.0], 60_000.0));
    (game.gun, game.capacitor_mj) = (Some(Gun::default()), 100.0);
    game.npcs = vec![Npc::new("npc-1", "Frail Mycena", add(ship, [0.0, 14_000.0, 0.0]))];
    (game.npcs[0].locks_s, game.hits) = (5.0, vec![(8.0, 40.0), (20.0, 40.0), (40.0, 40.0)]);
    game
}

/// A ship at rest in that shadow, 2.4 km from an Armilla. That hits it every 4 s while it is near, and brings Corruption.
fn game_beside_an_armilla() -> LeapGame {
    let mut game = game_beside_a_raider();
    (game.gun, game.npcs, game.hits, game.capacitor_mj) = (None, vec![], vec![], 250.0);
    game.raiders = vec![("Armilla", add(game.position, [0.0, 2_400.0, 0.0]), [0.0; 3])];
    (game.attackers, game.corruption) = (vec!["Armilla"], Some(Corruption::default()));
    game
}

#[tokio::test(start_paused = true)]
async fn a_ship_leaps_away_at_the_first_sign_of_corruption_and_stays_there_while_it_drains() {
    let mut game = game_beside_an_armilla();
    game.fit_cast_gear();
    let begins = game.position;
    let (_, log) = watch_game(&mut game, "corruption", 120, None).await;
    let (flights, far_m) = ((game.engaged.len(), game.casts.len()), norm(sub(game.position, begins)));
    assert_eq!((escapes(&log).len(), flights), (1, (1, 1)), "{:?}", named(&log, "arbiter"));
    assert!(game.engaged[0].0 < 10.0 && far_m > 45_000.0, "off at {:.1} s, {far_m:.0} m away", game.engaged[0].0);
    let shell = game.corruption.as_ref().unwrap();
    assert_eq!((shell.risen, shell.points), (0.0, 0.0));

    // Those who brought it go on attacking from where a cast has left them.
    let mut game = game_beside_an_armilla();
    game.raiders = vec![("Mycena", add(begins, [0.0, 2_505_000.0, 0.0]), [0.0; 3])];
    (game.attackers, game.corruption.as_mut().unwrap().risen) = (vec!["Mycena"], 0.34);
    let (_, log) = watch_game(&mut game, "corruption_drains", 40, None).await;
    assert_eq!((escapes(&log).len(), game.flown_from.len()), (0, 0), "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_pilot_whose_ship_cannot_get_away_takes_one_inoculation_after_the_other() {
    let mut game = game_beside_an_armilla();
    game.cruise_mps = 0.0;
    game.corruption.as_mut().unwrap().inoculations = 2;
    watch_game(&mut game, "corruption_stays", 130, None).await;
    // Corruption is full after 44 s, and each of them keeps it off until 32 s after its use.
    let shell = game.corruption.as_ref().unwrap();
    let used_s = &shell.inoculated_s;
    assert!(used_s.len() == 2 && (44.0..46.5).contains(&used_s[0]), "{used_s:?}");
    assert!((32.0..33.6).contains(&(used_s[1] - used_s[0])), "{used_s:?}");
    assert!(shell.points <= 30.0, "{} points", shell.points);
}

/// A step looks after the pilot's shell by itself.
#[tokio::test(start_paused = true)]
async fn a_pilot_takes_an_inoculation_during_a_step_and_the_step_goes_on() {
    let (far, loot) = (json!({"do": "travel", "point": [561_505.0, 0.0, 0.0]}), json!({"do": "loot_nearby"}));
    for (tag, step, from_s) in [("in_flight", flight_for(40.0), 10.0), ("in_a_leap", far, 10.0), ("looting", loot, 3.0)] {
        let (mut game, _) = game_at_rest();
        game.wrecks = vec![("wreck", "Wreck", add(game.position, [0.0, 1_000.0, 0.0]))];
        (game.hold_slow_s, game.holds_back) = (10.0, false);
        game.later = vec![(from_s, |game| {
            let takes_s = Some(game.time_s + 1.0);
            game.corruption = Some(Corruption { risen: 0.3, takes_s, inoculations: 2, ..Corruption::default() });
        })];
        let (_, log) = watch_game(&mut game, tag, 60, Some(&json!([step]).to_string())).await;
        let found = [named(&log, "inoculation").len(), named(&log, "mission_done").len(), escapes(&log).len()];
        assert_eq!(found, [1, 1, 0], "{tag}: {:?}", named(&log, "goal_failed"));
        let shell = game.corruption.as_ref().unwrap();
        let is_soon = shell.inoculated_s[0] < from_s + 3.5;
        assert!(is_soon && shell.points <= 10.0, "{tag}: {:?}, {} points", shell.inoculated_s, shell.points);
    }
}

/// A mission's cast is committed 3 s after the start, and one that gets the ship away from raiders 9 s after it. Both charge
/// for 14 s and form for 19 s.
#[tokio::test(start_paused = true)]
async fn a_player_who_attacks_during_any_cast_is_left_by_leap_while_the_game_still_stops_the_cast() {
    const HERE: Vec3 = [600_000.0, 0.0, 0.0];
    let to = [82e9, 0.0, 0.0];
    let flight = json!([{"do": "cast", "point": to, "refuel": false}, {"do": "travel", "point": add(to, [0.0, 0.0, 4_100.0])}]);
    let shoots: fn(&mut LeapGame) = |game| {
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Stranger [TAG] - Cutting Laser - Hits");
    };
    let flees: fn(&mut LeapGame) = |game| {
        game.raiders = vec![("Frail Mycena", add(HERE, [0.0, -20_000.0, 0.0]), [0.0; 3])];
        game.hits = vec![(5.0, 41.0)];
    };
    for (tag, prepare, mission, hit_s, leaps) in [
        ("cast_charges", (|_| ()) as fn(&mut LeapGame), &flight, 9.0, true),
        ("cast_forms", |_| (), &flight, 20.0, false),
        ("escape_charges", flees, &json!([{"do": "wait", "seconds": 60}]), 14.0, true),
        ("escape_forms", flees, &json!([{"do": "wait", "seconds": 60}]), 28.0, false),
    ] {
        let mut game = LeapGame::new(HERE, [500_000.0, 0.0, 0.0], 0.0);
        game.fit_cast_gear();
        prepare(&mut game);
        game.later = vec![(7.0, |game| game.players = vec![("Stranger", add(HERE, [0.0, 8_000.0, 0.0]), [0.0; 3])]), (hit_s, shoots)];
        watch_game(&mut game, tag, 90, Some(&mission.to_string())).await;
        let off_s: Vec<f64> = game.engaged.iter().map(|leap| leap.0 - hit_s).collect();
        assert_eq!((game.aborts, game.casts.len()), (usize::from(leaps), 1 + usize::from(leaps)), "{tag}");
        assert!(off_s.len() == usize::from(leaps) && off_s.iter().all(|off_s| *off_s < 7.0), "{tag}: {off_s:?}");
        assert!(game.unread_s < 2.5, "{tag}: {:.1} s without a look", game.unread_s);
    }
}

#[tokio::test(start_paused = true)]
async fn from_its_drill_on_a_mission_leaves_raiders_only_when_they_could_kill_the_ship() {
    // Through the shadow. The raider hits the ship twice while it charges up for the first Leap.
    let fly = |x: f64| json!({"do": "travel", "point": [x, 0.0, 0.0], "gap": 100});
    let (wait, drill) = (json!({"do": "wait", "seconds": 20}), json!({"do": "kite_drill", "max_shots": 2}));
    let ends_with_a_lock = json!({"do": "kite_drill", "max_shots": 2, "break_on_lock": true});
    let add_stranger = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
    };
    let add_lock = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -90_000.0, 0.0], [0.0; 3])];
        game.later = vec![(8.0, |game| game.attackers = vec!["Stranger"])];
    };
    // The list of ships tells of no lock that is gone again.
    let add_brief_lock = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -90_000.0, 0.0], [0.0; 3])];
        let lock: Change =
            |game| game.signals.ingest(&json!({"event": "locked_by", "payload": {"ball_id": "Stranger"}}), None);
        game.later = vec![(6.0, lock)];
    };
    let add_far_lock = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
        game.later = vec![(8.0, |game| game.attackers = vec!["Stranger"])];
    };
    // Hits that leave no mark on the hull. The game cannot always name who it was.
    let add_laser_hit = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
        game.later = vec![(6.0, |game| game.tell_of_hit("9 from Stranger [TAG] - Cutting Laser - Hits"))];
    };
    let add_unnamed_hit = |game: &mut LeapGame| {
        game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])];
        game.later = vec![(6.0, |game| game.tell_of_hit("9 from Some object - Grazes"))];
    };
    let unnamed_hit_alone = |game: &mut LeapGame| {
        game.later = vec![(6.0, |game| game.tell_of_hit("9 from Some object - Grazes"))];
    };
    // They could kill the ship from up to 32 km away, but do not attack it.
    let add_strong_raiders = |game: &mut LeapGame| {
        game.raiders = vec![("Wright", [500_000.0, 10_000.0, 0.0], [0.0; 3]); 6];
    };
    // These do, also once a Leap has brought it farther away.
    let add_strong_attackers = |game: &mut LeapGame| {
        game.raiders = vec![("Wright", [500_000.0, 10_000.0, 0.0], [0.0; 3]); 6];
        (game.attackers, game.npcs, game.hits) = (vec!["Wright"], vec![], vec![]);
    };
    // It could not kill the ship, but its hits bring Corruption.
    let add_armilla = |game: &mut LeapGame| {
        game.raiders = vec![("Armilla", [500_000.0, 2_400.0, 0.0], [0.0; 3])];
        game.corruption = Some(Corruption::default());
    };
    // From the middle of the drill until the flight after it the game lists the raider without details.
    let lose_its_details = |game: &mut LeapGame| {
        game.later = vec![(6.0, |game| game.untold = Some("npc-1")), (30.0, |game| game.untold = None)];
    };
    let alone = json!({"do": "kite_drill", "max_shots": 2, "abort_other_m": 60_000});
    let as_it_is = |_: &mut LeapGame| {};
    for (tag, first, beside, leaves) in [
        ("raider", &drill, as_it_is as fn(&mut LeapGame), None),
        ("raider_without_details", &alone, lose_its_details, None),
        ("raider_and_player", &drill, add_stranger, None),
        ("raider_and_player_who_locks", &drill, add_lock, Some(8.0..10.0)),
        ("raider_and_player_who_locks_briefly", &drill, add_brief_lock, Some(6.0..8.0)),
        ("raider_and_player_who_locks_from_afar", &drill, add_far_lock, None),
        ("raider_and_player_who_hits", &drill, add_laser_hit, Some(6.0..8.0)),
        ("raider_and_player_and_unnamed_hit", &drill, add_unnamed_hit, Some(6.0..8.0)),
        ("unnamed_hit", &drill, unnamed_hit_alone, None),
        ("strong_raiders", &drill, add_strong_raiders, Some(5.0..7.0)),
        ("strong_attackers", &drill, add_strong_attackers, Some(0.0..2.0)),
        ("armilla", &drill, add_armilla, Some(0.0..2.0)),
        ("raider_who_ends_the_drill", &ends_with_a_lock, as_it_is, Some(5.0..7.0)),
        // It has locked the ship since 5 s, and hits it at 8 s.
        ("raider_without_drill", &wait, as_it_is, Some(8.0..10.0)),
    ] {
        let mut game = game_beside_a_raider();
        beside(&mut game);
        let mission = json!([first, fly(600_000.0), fly(503_000.0)]).to_string();
        let ticks = if leaves.is_some() { 30 } else { 160 };
        let (_, log) = watch_game(&mut game, tag, ticks, Some(&mission)).await;
        let done = named(&log, "mission_done").len();
        assert_eq!(done, usize::from(leaves.is_none()), "{tag}: {:?}", named(&log, "goal_failed"));
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        let Some(due_s) = leaves else {
            let (errors, summary) = (named(&log, "goal_error"), named(&log, "drill_summary"));
            assert!(errors.is_empty() && summary[0]["shots_fired"] == 2, "{tag}: {errors:?} {summary:?}");
            // The raider still attacks the ship when the mission is over, but hits it no more.
            assert!(left_s.is_empty(), "{tag}: left at {left_s:?}");
            continue;
        };
        assert!(left_s.len() == 1 && due_s.contains(&left_s[0]), "{tag}: left at {left_s:?}, not in {due_s:?}");
        // It gets away from someone who attacks it, not only from who might.
        let orders = named(&log, "arbiter");
        let escape = orders.iter().find(|order| order["goal_id"] == "P0:safety").unwrap();
        assert!(escape["reason"].as_str().unwrap().contains("Hit"), "{tag}: {escape}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_hit_is_a_reason_to_leave_once_the_player_shows_up_who_may_have_fired_it() {
    let mut game = game_beside_a_raider();
    game.later = vec![
        (55.0, |game| game.npcs.clear()),
        (60.0, |game| game.tell_of_hit("9 from Stranger [TAG] - Cutting Laser - Hits")),
        (70.0, |game| game.players = vec![("Stranger", [500_000.0, -200_000.0, 0.0], [0.0; 3])]),
    ];
    let mission = json!([{"do": "kite_drill", "max_shots": 2}, {"do": "wait", "seconds": 100}]).to_string();
    let (_, log) = watch_game(&mut game, "shows_up_later", 80, Some(&mission)).await;
    let left_s = escapes(&log)[0].start;
    assert!((70.0..72.0).contains(&left_s), "left after {left_s} s");
}

#[tokio::test(start_paused = true)]
async fn a_fight_ends_without_a_cast_when_nobody_hits_the_resting_ship_any_more() {
    // Without cast gear, in the light of a weak sun. Two hits 30 s apart belong to one fight.
    for (tag, more, escapes) in [("one_fight", None, 1), ("two_fights", Some((160.0, 16.0)), 2)] {
        let mut game = LeapGame::new([4.0e9, 0.0, 0.0], [0.0; 3], 0.0);
        game.rock = Some(([4.0e9, 0.0, 9.0e9], 1_000.0));
        (game.sun_k, game.sunny_k) = (40.0, 120.0);
        game.hits = [(10.0, 16.0), (40.0, 16.0)].into_iter().chain(more).collect();
        let (_, log) = watch_game(&mut game, tag, 300, None).await;
        let modes: Vec<_> = named(&log, "mode").iter().map(|m| m["to"].clone()).collect();
        let expected = ["Rest"].into_iter().chain([["Escape", "Rest"]; 2].concat());
        let expected: Vec<_> = expected.take(1 + 2 * escapes).collect();
        assert_eq!(modes, expected, "{tag}");
        // It stays where its Leap has taken it, out of reach of whoever hit it.
        assert_eq!(game.engaged.len(), escapes, "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_lands_beside_a_group_is_off_the_moment_the_game_gives_it_back() {
    let hold_s = 17.41;
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    (game.landed_s, game.hold_s) = (0.0, hold_s);
    // Right before its nose.
    let place = |km: f64| [500_000.0 - km * 1_000.0, 0.0, 0.0];
    game.players = [("First", 3.0), ("Second", 4.0), ("Third", 5.0)]
        .map(|(name, km)| (name, place(km), [0.0; 3]))
        .into();
    let (_, log) = watch_game(&mut game, "landing_beside_a_group", 26, None).await;
    let verdict = &named(&log, "group_fire")[0];
    assert_eq!(verdict["verdict"], "leave");
    assert!(verdict["held_s"].as_f64().unwrap() > 6.0, "{verdict}");
    let (flown_s, engaged_s) = (game.flown_from[0].0, game.engaged[0].0);
    assert!(flown_s - hold_s < 0.7, "free at {hold_s} s, off at {flown_s:.2} s");
    // The way out is drawn from 14 to 34 degrees off the line away from them. The Leap may start 60
    // degrees off it, so the ship turns by up to 106 degrees first, which takes it 2.6 s.
    assert!(engaged_s - flown_s < 3.1, "off at {flown_s:.2} s, Leap at {engaged_s:.2} s");
}

#[tokio::test(start_paused = true)]
async fn a_ship_the_sun_would_kill_stays_in_shade_beside_a_group_until_it_has_cooled_down_or_is_hit() {
    for (tag, injuries, hits, in_shade, leaves_s) in [
        ("few_injuries", 2.0, vec![], true, 0.0..1.5),
        ("cools_down", 97.0, vec![], true, 10.0..12.0),
        ("is_hit", 97.0, vec![(5.0, 26.0)], true, 5.0..6.5),
        ("in_the_sun", 97.0, vec![], false, 0.0..1.5),
    ] {
        let (mut game, _) = if in_shade { game_at_rest() } else { (game_in_sunlight(77.7), [0.0; 3]) };
        game.players = [("First", 3_000.0), ("Second", 4_000.0), ("Third", 5_000.0)]
            .map(|(name, y)| (name, add(game.position, [0.0, y, 0.0]), [0.0; 3]))
            .into();
        game.hits = hits;
        game.ship.internal_k = 300.0;
        let shell = |heat| json!({"shell_points": injuries, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
        for _ in 0..10 {
            game.mock.push_reply("get_shell_status", shell(0.95));
        }
        game.mock.set_default("get_shell_status", shell(0.0));
        let (_, log) = watch_game(&mut game, tag, 30, None).await;
        assert_eq!(named(&log, "group_fire")[0]["verdict"], "leave");
        let flown_s = game.flown_from[0].0;
        assert!(leaves_s.contains(&flown_s), "{tag}: off at {flown_s:.1} s");
    }
}

#[tokio::test(start_paused = true)]
async fn what_is_known_of_one_ship_does_not_hold_for_another_but_a_hit_on_it_counts() {
    // The last case is that of a pilot who has died and wakes up in a new ship somewhere else.
    for (hit, elsewhere) in [(false, false), (true, false), (false, true)] {
        let mut game = LeapGame::with_two_ships().await;
        game.boards_s = vec![2.5, 12.5];
        if hit {
            game.hits = vec![(16.0, 30.0)];
        }
        if elsewhere {
            game.other_ship.as_mut().unwrap().solar_system_id += 1;
        }
        let tag = format!("two_ships_{hit}_{elsewhere}");
        let (_, log) = watch_game(&mut game, &tag, 20, None).await;
        assert_eq!((game.ship.item_id, game.boards_s.len()), (1, 0));
        let modes = named(&log, "mode");
        assert_eq!(modes.iter().any(|mode| mode["to"] == "Escape"), hit, "{modes:?}");
        for never in ["repair", "gate_jump"] {
            assert_eq!(named(&log, never), Vec::<Value>::new(), "{never}");
        }
        assert_eq!(named(&log, "fuel_headroom").len(), 3, "once for each ship boarded");
        assert!(!game.calls.contains_key("refuel"), "both ships have fuel");
        // The batch of reads that first shows the other ship can still ask for it.
        assert!(game.strange_modules <= 1, "{} reads of a beam that is not there", game.strange_modules);
    }
}

#[tokio::test(start_paused = true)]
async fn a_group_in_the_creche_does_not_stop_the_way_out_though_the_ship_has_a_leap() {
    for (step, begun) in [(r#"{"do": "creche_exit"}"#, true), (r#"{"do": "shade"}"#, false)] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let beside = |z: f64| [500_000.0, 0.0, z];
        game.players = [("First", 3_000.0), ("Second", 4_000.0), ("Third", 5_000.0)]
            .map(|(name, z)| (name, beside(z), [0.0; 3]))
            .into();
        let tag = format!("indoors_{begun}");
        let (_, log) = watch_game(&mut game, &tag, 2, Some(&format!("[{step}]"))).await;
        let modes: Vec<_> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
        assert_eq!(modes.contains(&json!("Escape")), !begun, "{step}: {modes:?}");
        assert_eq!(game.calls.contains_key("set_ship_power"), begun, "{step}");
        let verdicts = named(&log, "group_fire");
        assert_eq!(verdicts.last().unwrap()["verdict"], if begun { "stranded" } else { "leave" });
    }
}

#[tokio::test(start_paused = true)]
async fn the_hold_after_a_landing_is_no_reason_to_leave_a_single_stranger() {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.landed_s = 0.0;
    game.players = vec![("Stranger", [500_000.0, 3_000.0, 0.0], [0.0; 3])];
    let (_, log) = watch_game(&mut game, "landing_beside_a_stranger", 12, None).await;
    let verdicts = named(&log, "group_fire");
    assert!(verdicts.iter().all(|verdict| verdict["verdict"] == "stay"), "{verdicts:?}");
    assert!(verdicts[0]["held_s"].as_f64().unwrap() > 6.0, "{verdicts:?}");
}

fn named(log: &[Value], name: &str) -> Vec<Value> {
    log.iter().filter(|r| r["name"] == name).map(|r| r["payload"].clone()).collect()
}

/// A ship at rest in the shade of a rock, and a point 1.5 km further into that shade.
fn game_at_rest() -> (LeapGame, Vec3) {
    let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
    game.rock = Some(([500_000.0, 0.0, 0.0], 325.0));
    (game, [503_005.0, 0.0, 0.0])
}

/// A flight from there that has the ship for some `seconds`, and is too short for a Leap.
fn flight_for(seconds: f64) -> Value {
    json!({"do": "travel", "point": [501_505.0 + 77.7 * (seconds - 7.0), 0.0, 0.0]})
}

/// A ship at rest in sunlight that does not heat it too much.
fn game_in_sunlight(cruise_mps: f64) -> LeapGame {
    let (mut game, _) = game_at_rest();
    game.rock = Some(([500_000.0, 0.0, 60_000.0], 325.0));
    (game.sunny_k, game.cruise_mps) = (300.0, cruise_mps);
    game
}

/// Fills the hold with fuel and leaves so little in the bays that the daemon refuels at once.
fn run_low_on_fuel(game: &mut LeapGame) {
    game.fuel_kg = 100.0;
    let fuel = json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "quantity": 100.0}]});
    game.mock.set_default("list_cargo", fuel);
    // That fills the bays, so not all of it goes in.
    game.mock.set_default("refuel", json!({"loads": 1, "pending": false, "amount": 60.0, "requested": 100.0}));
}

/// Runs the daemon with `steps` put on its stack after 10 s.
async fn watch_mission_at_10_s(game: &mut LeapGame, tag: &str, steps: Value) -> Vec<Value> {
    let dir = temp_dir(tag);
    let stack = dir.clone();
    game.then = Some((10.0, Box::new(move || put_on_stack(&stack, &steps.to_string()))));
    let (_, log) = Box::pin(watch_session(game, &dir, 90, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    log
}

#[tokio::test(start_paused = true)]
async fn the_writer_lease_is_held_just_while_the_ship_is_under_way() {
    let (_, there) = game_at_rest();
    let raw = json!([{"do": "call", "command": "fly_to", "arguments": {
        "x": there[0], "y": there[1], "z": there[2], "distance": 100
    }}]);
    // The game would end the flight that a mission leaves behind together with the lease.
    for (tag, steps) in [("leased", json!([{"do": "travel", "point": there, "gap": 100}])), ("leased_raw", raw)] {
        let (mut game, _) = game_at_rest();
        let log = watch_mission_at_10_s(&mut game, tag, steps).await;
        assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
        let [(from_s, true), (until_s, false)] = game.leases[..] else { panic!("{tag}: {:?}", game.leases) };
        assert!((10.0..12.0).contains(&from_s), "{tag}: held from {from_s} s on");
        assert!((30.0..45.0).contains(&until_s), "{tag}: held until {until_s} s");
        let left_m = norm(sub(there, game.position));
        assert!(left_m < 160.0, "{tag}: ended {left_m:.0} m short");
    }
    // It is still under way when the test ends.
    let wait = json!({"do": "wait", "seconds": 600});
    let (mut game, _) = game_at_rest();
    watch_mission_at_10_s(&mut game, "leased_wait", json!([{"do": "travel", "point": there, "gap": 100}, wait])).await;
    assert!(matches!(game.leases[..], [(_, true)]), "a mission on its way: {:?}", game.leases);
    let (mut game, _) = game_at_rest();
    run_low_on_fuel(&mut game);
    watch_game(&mut game, "unleased_wait", 9, Some(&json!([wait]).to_string())).await;
    let only_refuels = matches!(game.leases[..], [(_, true), (_, false)]);
    assert!(only_refuels, "a mission that only waits keeps no one from acting: {:?}", game.leases);
}

#[tokio::test(start_paused = true)]
async fn a_mission_begins_when_another_program_gives_the_lease_back() {
    let (mut game, there) = game_at_rest();
    game.other_writer_s = (5.0, 20.0);
    let log = watch_mission_at_10_s(&mut game, "lease_taken", json!([{"do": "travel", "point": there, "gap": 100}])).await;
    let [(from_s, true), (_, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
    assert!((20.0..21.5).contains(&from_s), "held from {from_s} s on");
    let told = named(&log, "lease");
    assert!(told[0]["error"].as_str().unwrap().contains("held by \"other\""), "{told:?}");
    assert_eq!(told[1..], [json!({"claimed": true, "error": ""})]);
    assert_eq!((named(&log, "goal_error").len(), named(&log, "mission_done").len()), (0, 1));
    assert_eq!(game.flown_from.len(), 1, "one flight, ordered when the ship was free: {:?}", game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn an_escape_flies_off_as_soon_as_another_program_gives_the_lease_back() {
    let mut game = game_in_sunlight(77.7);
    game.other_writer_s = (5.0, 16.0);
    game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0; 3])];
    game.hits = vec![(12.0, 26.0)];
    watch_game(&mut game, "escape_lease", 25, None).await;
    let off_s = game.flown_from.first().map(|flight| flight.0);
    assert!(off_s.is_some_and(|at| (16.0..17.5).contains(&at)), "{:?}, leases {:?}", game.flown_from, game.leases);
}

#[tokio::test(start_paused = true)]
async fn an_act_in_between_neither_ends_nor_waits_for_the_flight_of_another() {
    let (mut game, there) = game_at_rest();
    game.mock.set_holds_lease(false);
    // Someone flies by hand.
    game.call("fly_to", json!({"x": there[0], "y": 0.0, "z": 0.0, "distance": 100})).await.unwrap();
    run_low_on_fuel(&mut game);
    watch_game(&mut game, "flown_by_hand", 9, None).await;
    let [(from_s, true), (until_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
    let left_m = norm(sub(there, game.position));
    assert!(until_s < 10.0 && left_m > 500.0, "held from {from_s} s until {until_s} s, {left_m:.0} m left");
    game.advance(30.0);
    assert!(norm(sub(there, game.position)) < 160.0, "stopped at {:?}", game.position);
}

/// A ship at rest 5 m inside the edge of a shade, its nose toward the sunlight, which does not heat it too much. The
/// game's window is not in front.
fn game_at_the_edge_of_shade() -> LeapGame {
    let (mut game, _) = game_at_rest();
    (game.position, game.nose) = ([501_505.0, 320.0, 0.0], [0.0, 1.0, 0.0]);
    (game.sun_k, game.sunny_k, game.in_front) = (350.0, 200.0, Some(false));
    game
}

#[tokio::test(start_paused = true)]
async fn a_ship_is_stopped_when_its_throttle_opens_and_nobody_flies_it() {
    let opens: Change = |game| game.open_throttle(1.0);
    let front: Change = |game| game.in_front = Some(true);
    let away: Change = |game| game.in_front = Some(false);
    let cases: [(&str, Changes, bool); 11] = [
        ("full", vec![(5.0, opens)], true),
        ("a_little", vec![(5.0, |game| game.open_throttle(0.0024))], true),
        ("backwards", vec![(5.0, |game| game.open_throttle(-0.25))], true),
        ("in_the_game", vec![(4.0, front), (5.0, opens)], false),
        ("nothing_tells", vec![(4.0, |game| game.in_front = None), (5.0, opens)], false),
        ("between_two_windows", vec![(4.0, |game| game.in_front = None), (5.0, opens), (8.0, away)], true),
        // The pilot looks at another window while the ship flies on.
        ("still_by_hand", vec![(4.0, front), (5.0, opens), (8.0, away)], false),
        ("by_hand_before", vec![(4.0, front), (5.0, opens), (8.0, away), (12.0, |game| game.open_throttle(0.0)), (25.0, opens)], true),
        ("a_leap", vec![(5.0, |game| game.engaged.push((game.time_s - 2.0, game.position)))], false),
        ("cannot_move", vec![(4.0, |game| game.cruise_mps = 0.0), (5.0, opens)], false),
        ("held_by_another", vec![(5.0, opens), (5.0, |game| game.other_writer_s = (5.0, 1e9))], false),
    ];
    for (case, changes, is_stopped) in cases {
        let mut game = game_at_the_edge_of_shade();
        game.later = changes;
        let (_, log) = watch_game(&mut game, case, 30, None).await;
        let own: Vec<_> = named(&log, "arbiter").iter().map(|order| order["goal_id"].clone()).collect();
        assert_eq!((own.contains(&json!("P1:hold")), game.stops > 0), (is_stopped, is_stopped), "{case}: {own:?}");
        assert!(is_stopped || own.is_empty(), "{case}: {own:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_can_open_the_throttle_with_a_raw_call() {
    let mut game = game_at_the_edge_of_shade();
    let call = |command: &str, arguments: Value| json!({"do": "call", "command": command, "arguments": arguments});
    let steps = json!([call("set_throttle", json!({"fraction": 1.0})), {"do": "wait", "seconds": 20}, call("stop", json!({}))]);
    let (_, log) = watch_game(&mut game, "raw_throttle", 60, Some(&steps.to_string())).await;
    assert_eq!((game.stops, named(&log, "mission_done").len()), (1, 1), "{:?}", named(&log, "arbiter"));
    assert!(game.position[1] > 1_000.0, "{:?}", game.position);
}

#[tokio::test(start_paused = true)]
async fn a_flight_that_another_program_orders_goes_on_until_something_ends_it() {
    let order: Change = |game| {
        game.reply("fly_to", &json!({"x": 501_505.0, "y": 2_300.0, "z": 0.0, "distance": 100})).unwrap().unwrap();
    };
    for (ended_s, ends_at_m) in [(1e9, 2_200.0), (15.0, 1_100.0)] {
        let mut game = game_at_the_edge_of_shade();
        game.later = vec![(5.0, order), (ended_s, |game| game.open_throttle(1.0))];
        let (_, log) = watch_game(&mut game, "flown_by_another", 60, None).await;
        assert!((game.position[1] - ends_at_m).abs() < 300.0, "ended at {:?}", game.position);
        assert_eq!(game.stops > 0, ended_s < 1e9);
        assert!(!named(&log, "arbiter").iter().any(|order| order["goal_id"] == "P1:park"), "it was flown out of its shade");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_loses_its_shade_goes_back_in_unless_someone_took_it_elsewhere() {
    const WAIT: &str = r#"[{"do": "wait", "seconds": 600}]"#;
    // Its Leap ends near enough, so nothing flies the ship any more when the step is over.
    const ELSEWHERE: &str = r#"[
        {"do": "wait", "seconds": 5}, {"do": "travel", "point": [501505, 60000, 0], "gap": 8000}, {"do": "wait", "seconds": 600}
    ]"#;
    let opens: Change = |game| game.open_throttle(1.0);
    let cast_away: Change = |game| {
        game.reply("cast_plot", &json!({"x": 501_505.0, "y": 9.0e9, "z": 0.0})).unwrap().unwrap();
    };
    let commit: Change = |game| {
        game.reply("cast_commit", &json!({})).unwrap().unwrap();
    };
    // The game says 295 K for a while after a landing, also in the sun.
    let landed: Change = |game| (game.position[1], game.sun_k) = (900.0, 295.0);
    const HOLD: &str = "P1:hold";
    const PARK: &str = "P1:park";
    let cases: [(&str, Option<&str>, Changes, &[&str]); 8] = [
        ("opens", None, vec![(5.0, opens)], &[HOLD, PARK]),
        ("pushed", None, vec![(5.0, |game| game.position[1] = 400.0)], &[PARK]),
        ("while_waiting", Some(WAIT), vec![(5.0, opens)], &[HOLD, PARK]),
        ("by_hand", None, vec![(4.0, |game| game.in_front = Some(true)), (5.0, opens), (9.0, |game| game.open_throttle(0.0))], &[]),
        ("cast", None, vec![(5.0, cast_away), (9.0, commit)], &[]),
        ("a_mission", Some(ELSEWHERE), vec![], &[]),
        ("passing", None, vec![(0.0, |game| game.velocity = [0.0, 60.0, 0.0])], &[]),
        ("just_landed", None, vec![(0.0, landed), (10.0, |game| game.sun_k = 350.0)], &[]),
    ];
    for (case, mission, changes, orders) in cases {
        let mut game = game_at_the_edge_of_shade();
        game.fit_cast_gear();
        game.later = changes;
        let (state, log) = watch_game(&mut game, case, 90, mission).await;
        let mut own: Vec<_> = named(&log, "arbiter").iter().map(|order| order["goal_id"].clone()).collect();
        own.retain(|goal| goal != "flight");
        own.dedup();
        assert_eq!(own, orders, "{case}: at {:?}", game.position);
        assert_eq!(game.shaded(), !orders.is_empty(), "{case}: at {:?}", game.position);
        assert_eq!((norm(game.velocity) < 1.0, state.goals.len()), (true, usize::from(mission.is_some())), "{case}");
    }
    // `gmind run` flies in the same loop.
    let mut game = game_at_the_edge_of_shade();
    game.later = vec![(5.0, opens)];
    run_mission(&mut game, &parse_mission_str(r#"[{"do": "wait", "seconds": 60}]"#).unwrap(), &RunOptions::default()).await.unwrap();
    assert_eq!((game.stops > 0, game.shaded()), (true, true), "at {:?}", game.position);
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_a_pilot_has_cast_or_taken_through_a_gate_is_not_flown_into_shade() {
    let jumped = json!({"from_solar_system_id": 30_000_001, "to_solar_system_id": 30_000_002});
    let landed = json!({"outcome": "arrived", "solar_system_id": 30_000_001});
    for (event, payload) in [("jumped", jumped), ("cast_arrived", landed)] {
        let (dir, config) = in_folder(event);
        let (mut game, _) = game_at_rest();
        let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
        session.ship.rested_in_shade = true;
        session.signals.ingest(&json!({"event": event, "payload": payload}), None);
        session.observe().await.unwrap();
        assert!(!session.ship.rested_in_shade, "{event}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_takes_a_ship_whose_throttle_is_open() {
    let dir = temp_dir("open_before_a_mission");
    let mut game = game_at_the_edge_of_shade();
    let (stack, steps) = (dir.clone(), json!([{"do": "travel", "point": [501_505.0, 0.0, 0.0], "gap": 100}]).to_string());
    game.then = Some((5.0, Box::new(move || put_on_stack(&stack, &steps))));
    game.later = vec![(5.0, |game| game.open_throttle(1.0))];
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let orders: Vec<_> = named(&log, "arbiter").iter().map(|order| order["goal_id"].clone()).collect();
    assert_eq!((orders, named(&log, "mission_done").len()), (vec![json!("flight")], 1));
}

#[tokio::test(start_paused = true)]
async fn a_mission_goes_on_when_the_shade_it_waited_in_is_gone() {
    let mut game = game_at_the_edge_of_shade();
    // What is left of the rock is too small to give any.
    game.later = vec![(10.0, |game| game.rock = Some(([500_000.0, 0.0, 9_000.0], 5.0)))];
    let there = [501_505.0, 3_300.0, 0.0];
    let steps = json!([{"do": "wait", "seconds": 30}, {"do": "travel", "point": there, "gap": 100}]);
    let (_, log) = watch_game(&mut game, "shade_gone_for_good", 200, Some(&steps.to_string())).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_daemon_told_to_stop_before_it_starts_begins_nothing() {
    let dir = temp_dir("stopped_first");
    let (mut game, there) = game_at_rest();
    put_on_stack(&dir, &json!([{"do": "travel", "point": there, "gap": 100}]).to_string());
    let control = dir.join("daemon.control.json");
    crate::daemon::write_stop_request(&control, "test").unwrap();
    Box::pin(watch_session(&mut game, &dir, 10, None)).await.unwrap();
    assert!(game.flown_from.is_empty() && game.time_s < 1.0, "{:?} until {} s", game.flown_from, game.time_s);
    assert!(!control.exists(), "the request would stop the next daemon too");
    let status = crate::daemon::read_daemon_status(&dir.join("daemon.status.json")).unwrap().unwrap();
    assert_eq!((status.state.as_str(), status.last_event.as_deref()), ("stopped", Some("stop: test")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_daemon_told_to_stop_stops_its_own_flight_and_no_other() {
    type Ask = fn(&Path, &str) -> Result<()>;
    let asks: [Ask; 2] = [crate::daemon::write_stop_request, crate::daemon::write_swap_request];
    for (ask, own) in asks.into_iter().flat_map(|ask| [(ask, false), (ask, true)]) {
        let dir = temp_dir("told_to_stop");
        let (mut game, there) = game_at_rest();
        if own {
            put_on_stack(&dir, &json!([{"do": "travel", "point": there, "gap": 100}]).to_string());
        } else {
            game.mock.set_holds_lease(false);
            game.call("fly_to", json!({"x": there[0], "y": 0.0, "z": 0.0, "distance": 100})).await.unwrap();
        }
        let control = dir.join("daemon.control.json");
        game.then = Some((5.0, Box::new(move || ask(&control, "test").unwrap())));
        Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        assert!((5.0..8.0).contains(&game.time_s), "ended at {} s", game.time_s);
        assert_eq!(game.stops > 0, own);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_cannot_move_gives_the_lease_back_in_danger() {
    let mut game = game_in_sunlight(0.0);
    run_low_on_fuel(&mut game);
    game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0; 3])];
    game.hits = vec![(5.0, 26.0)];
    let (_, log) = watch_game(&mut game, "sealed_refuel", 30, None).await;
    assert_eq!(named(&log, "mode").last().unwrap()["to"], "Escape");
    let [(_, true), (until_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
    assert!(until_s < 12.0, "held until {until_s} s");
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_cannot_move_stays_behind_its_shield_and_leaves_the_lease_free() {
    // Shot at in sunlight, where a ship that can move flies off.
    for (cruise_mps, flies) in [(77.7, true), (0.0, false)] {
        let mut game = game_in_sunlight(cruise_mps);
        game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0, 1_000.0, 0.0])];
        game.hits = vec![(12.0, 26.0), (15.0, 26.0)];
        let (_, log) = watch_game(&mut game, "sealed", 90, None).await;
        let told: Vec<Value> = named(&log, "held_still").iter().map(|what| what["reason"].clone()).collect();
        let ordered = game.flown_from.len() + game.refused_flights;
        assert_eq!((ordered > 0, !game.leases.is_empty()), (flies, flies), "{told:?}");
        let stays = json!(["the ship cannot move and stays where it is", ""]);
        assert_eq!(json!(told), if flies { json!([]) } else { stays });
        let modes: Vec<Value> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
        assert!(flies || modes == ["Rest", "Escape", "Rest"], "{modes:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn after_a_failure_in_the_sun_the_next_cast_waits_until_the_ship_is_in_shade() {
    let dir = temp_dir("shade_first");
    let (fails, casts) = (
        r#"[{"do": "call", "command": "jump", "arguments": {}}]"#,
        r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#,
    );
    put_all_on_stack(&dir, &[("fails", fails), ("casts", casts)]);
    let mut game = game_in_sunlight(777.0);
    game.gate = Some(([0.0; 3], 18_000.0));
    game.fit_cast_gear();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(named(&log, "goal_failed")[0]["goal_id"], "fails", "{:?}", named(&log, "goal_failed"));
    let orders = told(&log, "arbiter");
    let last = |goal: &str| orders.iter().rfind(|order| order.0 == goal).map(|order| order.1).unwrap();
    assert!(last("fails") < last("P1:park") && last("P1:park") + 5.0 < last("casts"), "{orders:?}");
    assert_eq!(told(&log, "mission_done").len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_cast_waits_for_the_flight_of_a_more_urgent_mission() {
    let dir = temp_dir("cast_later");
    let (mut game, there) = game_at_rest();
    let flies = json!([{"do": "travel", "point": there, "gap": 100.0}]).to_string();
    let casts = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    put_all_on_stack(&dir, &[("flies", flies.as_str()), ("casts", casts)]);
    game.fit_cast_gear();
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!(done, ["flies", "casts"], "{:?}", named(&log, "goal_error"));
    let orders: Vec<String> = told(&log, "arbiter").into_iter().map(|(goal, _)| goal).collect();
    assert_eq!((orders, game.casts.len()), (vec!["flies".into(), "casts".into()], 1));
}

#[tokio::test(start_paused = true)]
async fn the_escape_goes_by_the_overlay_as_it_is_now() {
    // At 300 K the ship is 200 K short of overheating, and it has 60 km to the next shade.
    let (dir, long_ago) = (temp_dir("overlay_now"), std::time::UNIX_EPOCH + Duration::from_secs(1_000_000_000));
    let path = dir.join("overlay.toml");
    let write_first = || {
        std::fs::write(&path, "avoid_pilots = []\n").unwrap();
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(long_ago).unwrap();
    };
    let write_margin = {
        let path = path.clone();
        move || std::fs::write(&path, "min_overheat_margin_k = 250.0\n").unwrap()
    };
    // It changes during a session, or between two: the second begins with what the first one was given.
    for (between, earliest_s) in [(false, 10.0), (true, 0.0)] {
        write_first();
        let given = load_overlay_from(&path).unwrap();
        let mut game = game_in_sunlight(77.7);
        if between {
            write_margin();
        } else {
            game.then = Some((earliest_s, Box::new(write_margin.clone())));
        }
        let _ = std::fs::remove_file(dir.join("watch.ndjson"));
        let run = watch_session_from(&mut game, &dir, 30, Some(path.clone()), given);
        let (_, log) = Box::pin(run).await.unwrap();
        let begun: Vec<f64> = escapes(&log).iter().map(|escape| escape.start).collect();
        assert!(matches!(begun[..], [at_s] if (earliest_s..earliest_s + 2.0).contains(&at_s)), "{between}: {begun:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);

    // A margin that it no longer asks for is given up.
    let (dir, config) = in_folder("overlay_now");
    let mut game = game_in_sunlight(77.7);
    let wide = LocalOverlay { min_overheat_margin_k: Some(250.0), ..LocalOverlay::default() };
    let mut session = begin(&mut game, &config, &wide).await;
    let before_k = session.options.limits.overheat_margin_k;
    session.options.overlay = Arc::default();
    session.apply_overlay();
    let usual_k = SafetyLimits::default().overheat_margin_k;
    assert_eq!((before_k, session.options.limits.overheat_margin_k), (250.0, usual_k));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_failed_aboard_a_ship_that_cannot_move_holds_up_no_other() {
    let dir = temp_dir("sealed_twice");
    put_on_stack(&dir, r#"[{"do": "call", "command": "jump", "arguments": {}}]"#);
    let mut game = game_in_sunlight(0.0);
    game.gate = Some(([0.0; 3], 18_000.0));
    let (stack, next) = (dir.join("stack.toml"), dir.join("next.json"));
    std::fs::write(&next, declared(r#"[{"do": "call", "command": "stop"}]"#)).unwrap();
    let path = next.display().to_string();
    let entry = crate::stack::StackFileEntry { id: "next".into(), priority: 1, path, params: BTreeMap::new() };
    let second = crate::stack::StackFile { format: 1, missions: vec![entry] };
    game.then = Some((20.0, Box::new(move || crate::stack::save_stack_file(&stack, &second).unwrap())));
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
    assert_eq!((named(&log, "goal_failed").len(), named(&log, "mission_done").len()), (1, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_travel_to_a_point_in_shade_goes_there_from_other_shade() {
    let point = [500_000.0, 1_500.0, 0.0];
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    let mission = r#"[{"do": "travel", "point": [500000.0, 1500.0, 0.0], "shade": true}]"#;
    let (_, log) = watch_game(&mut game, "to_shade", 60, Some(mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
    let left_m = norm(sub(point, game.position));
    assert!(left_m < 110.0, "{left_m:.0} m left");
}

#[tokio::test(start_paused = true)]
async fn a_travel_to_the_shade_of_an_object_goes_there_from_other_shade() {
    let mut game = LeapGame::new([508_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.rock = Some(([500_000.0, 0.0, 0.0], 1_000.0));
    let mission = r#"[{"do": "travel", "target": {"category": "Asteroid"}, "shade": true}]"#;
    let (_, log) = watch_game(&mut game, "to_its_shade", 60, Some(mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
    let left_m = norm(sub([501_300.0, 0.0, 0.0], game.position));
    assert!(left_m < 110.0, "{left_m:.0} m left");
}

#[tokio::test(start_paused = true)]
async fn a_goal_goes_on_elsewhere_after_a_group_came_by() {
    let among_players = r#"[{"do": "wait", "seconds": 90, "parked_ok": 12}]"#;
    let own = r#"[{"do": "wait", "seconds": 90}, {"do": "shade"}]"#;
    let back_to_them = r#"[{"do": "travel", "point": [500000.0, 11000.0, 0.0]}]"#;
    let hit = vec![(9.0, 26.0)];
    for (mission, hits, ends) in [
        (among_players, vec![], [1, 0, 0, 0]),
        (among_players, hit.clone(), [0, 1, 0, 1]),
        (own, vec![], [1, 0, 0, 0]),
        (own, hit, [0, 1, 0, 1]),
        // Without damage, while it turns to leave them. Whoever shot could come after it.
        (own, vec![(7.5, 0.0)], [0, 1, 0, 1]),
        (back_to_them, vec![], [0, 1, 0, 0]),
    ] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let coming = ([500_000.0, 3_000.0, 20_000.0], [0.0, 0.0, -500.0]);
        game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
        game.fit_cast_gear();
        game.hits = hits.clone();
        let (state, log) = watch_game(&mut game, "a_group", 150, Some(mission)).await;
        let ended = |name| named(&log, name).len();
        let failed = named(&log, "goal_failed");
        let seen = [ended("mission_done"), failed.len(), state.goals.len(), game.plots.len()];
        assert_eq!(seen, ends, "[done, failed, under way, casts] of {mission}, hits {hits:?}: {failed:?}");
        assert!(!game.engaged.is_empty(), "{mission} stayed beside them");
    }
}

#[tokio::test(start_paused = true)]
async fn a_flight_goes_on_after_players_came_by_while_the_ship_turned() {
    let goal = [500_000.0, 0.0, 300_000.0];
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], goal, 175.0);
    // They come from there.
    let coming = ([500_000.0, 3_000.0, 42_000.0], [0.0, 0.0, -2_000.0]);
    game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
    let fly = json!([{"do": "travel", "point": goal}]).to_string();
    let (_, log) = watch_game(&mut game, "came_by_in_the_turn", 150, Some(&fly)).await;
    let is_interrupted = !named(&log, "goal_error").is_empty() && !escapes(&log).is_empty();
    assert!(is_interrupted, "{:?}", named(&log, "goal_error"));
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_failed"));
    assert!(norm(sub(game.position, goal)) < 300.0, "at {:?}", game.position);
}

#[tokio::test(start_paused = true)]
async fn in_danger_a_step_only_stops_and_the_loop_gets_the_ship_away() {
    const INTO_SHADE: &str = r#"[{"do": "travel", "point": [501500.0, 0.0, 60000.0]}]"#;
    const DOWN_THE_SHADE: &str = r#"[{"do": "travel", "point": [503005.0, 0.0, 0.0]}]"#;
    const MINE: &str = r#"[{"do": "harvest", "kind": "Silicate", "stock": 1, "yields": {"Silicate Ore": 1.0}}]"#;
    const BESIDE: Vec3 = [440_000.0, 10_000.0, 0.0];
    const COMING: Vec3 = [465_000.0, 30_000.0, 0.0];
    fn shell(game: &mut LeapGame, injuries: f64, heat: f64) {
        let effects = json!([{"key": "heat", "grace": heat}]);
        let shell = json!({"shell_points": injuries, "shell_points_cap": 100.0, "effects": effects});
        game.mock.set_default("get_shell_status", shell);
    }
    fn mine(from: Vec3, velocity: Vec3, casts: bool) -> LeapGame {
        let mut game = LeapGame::new([440_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 60.0);
        (game.rock, game.sunny_k, game.sun_k) = (Some(([500_000.0, 0.0, 0.0], 500.0)), 200.0, 22.7);
        // They could kill a ship with 2,100 hull points from some 32 km, and it gets away best by a cast at once.
        game.raiders = vec![("Wright", from, velocity); 8];
        if casts {
            game.fit_cast_gear();
        }
        game
    }
    type Case = (&'static str, &'static str, fn() -> LeapGame, Vec<(f64, Change)>, [usize; 5]);
    let cases: [Case; 7] = [
        // The sun gets too hot, at first without telling the injuries that it leads to.
        ("margin", INTO_SHADE, || game_in_sunlight(777.0), vec![(8.0, |game| game.sunny_k = 470.0)], [1, 1, 1, 0, 0]),
        (
            "heat",
            INTO_SHADE,
            || game_in_sunlight(777.0),
            vec![
                (8.0, |game| (game.sunny_k, _) = (470.0, shell(game, 2.0, 0.92))),
                (40.0, |game| shell(game, 2.0, 0.0)),
            ],
            [1, 1, 1, 0, 0],
        ),
        // Nothing that the ship could get away from.
        ("injuries", DOWN_THE_SHADE, || game_at_rest().0, vec![(8.0, |game| shell(game, 65.0, 0.0))], [5, 0, 0, 1, 0]),
        ("raiders", MINE, || mine(BESIDE, [0.0; 3], true), vec![], [1, 1, 0, 1, 1]),
        ("raiders_come", MINE, || mine(COMING, [0.0, -3_000.0, 0.0], true), vec![], [1, 1, 0, 1, 1]),
        ("raiders_no_gear", MINE, || mine(BESIDE, [0.0; 3], false), vec![], [1, 1, 0, 1, 0]),
        ("nobody", DOWN_THE_SHADE, || game_at_rest().0, vec![], [0, 0, 1, 0, 0]),
    ];
    for (tag, mission, begin, later, ends) in cases {
        let mut game = begin();
        game.later = later;
        let (_, log) = watch_game(&mut game, tag, 120, Some(mission)).await;
        let count = |name| named(&log, name).len();
        let seen = [count("goal_error"), escapes(&log).len(), count("mission_done"), count("goal_failed"), game.casts.len()];
        let why = (named(&log, "goal_error"), named(&log, "goal_failed"), named(&log, "arbiter"));
        assert_eq!(seen, ends, "{tag}: [interrupted, escapes, done, failed, casts]: {why:#?}");
        assert!(game.cuts_s.is_empty(), "{tag}");
        assert!(game.stops >= ends[0], "{tag}: {} stops", game.stops);
    }
}

#[tokio::test(start_paused = true)]
async fn a_cast_that_a_group_interrupts_half_way_goes_on_from_beside_them() {
    // Too far for one cast, so that it goes in two legs.
    let half_way = [127e9, 0.0, 0.0];
    let mut game = LeapGame::new([172e9, 0.0, 0.0], [82e9, 0.0, 0.0], 40.0);
    game.fit_cast_gear();
    game.reach_m = 60e9;
    game.players = [("First", 3e3), ("Second", 4e3), ("Third", 5e3)]
        .map(|(name, y)| (name, add(half_way, [0.0, y, 0.0]), [0.0; 3]))
        .into();
    let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    let (_, log) = watch_game(&mut game, "half_way", 200, Some(cast)).await;
    let ends = ["goal_error", "goal_failed", "mission_done"].map(|name| named(&log, name));
    assert_eq!(ends.each_ref().map(Vec::len), [1, 0, 1], "{ends:#?}");
    // The second leg is broken off while it charges, and goes out once more from beside them.
    let mut legs: Vec<f64> = game.casts.iter().map(|to| (norm(sub(*to, half_way)) / 1e9).round()).collect();
    legs.dedup();
    assert_eq!(legs, [0.0, 45.0], "Gm from half way");
}

#[tokio::test(start_paused = true)]
async fn after_a_step_the_loop_looks_again_at_what_is_around_the_ship() {
    let step = r#"{"do": "call", "command": "stop"}"#;
    let mut looks = Vec::new();
    for steps in [1, 4] {
        let (mut game, _) = game_at_rest();
        let mission = format!("[{}]", vec![step; steps].join(", "));
        let (_, log) = watch_game(&mut game, "looks_again", 9, Some(&mission)).await;
        assert_eq!(named(&log, "mission_done").len(), 1);
        looks.push(["list_nearby", "list_cargo", "list_abilities", "get_dock_status"].map(|command| game.calls[command]));
    }
    // The last two it reads every five seconds as well.
    assert_eq!([0, 1, 2, 3].map(|n| looks[1][n] - looks[0][n]), [3, 3, 3, 2], "{looks:?}");
}

#[tokio::test(start_paused = true)]
async fn a_mission_recharges_where_it_is_also_in_the_sun() {
    let mut game = LeapGame::with_small_rock();
    (game.sunny_k, game.capacitor_mj) = (200.0, 100.0);
    let mission = r#"[{"do": "undock"}, {"do": "recharge", "to": 200}]"#;
    let (_, log) = watch_game(&mut game, "recharge", 90, Some(mission)).await;
    assert_eq!((named(&log, "mission_done").len(), game.flown_from.len()), (1, 0));
}

#[tokio::test(start_paused = true)]
async fn no_goal_goes_into_shade_beside_players() {
    let rock = [520_000.0, 0.0, 0.0];
    let beside_it = |name, y: f64| (name, [521_000.0, y, 0.0], [0.0; 3]);
    for players in [vec![], vec![beside_it("First", 1_500.0), beside_it("Second", -1_500.0)]] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], rock, 0.0);
        (game.rock, game.sunny_k) = (Some((rock, 1_000.0)), 200.0);
        let is_free = players.is_empty();
        game.players = players;
        let (_, log) = watch_game(&mut game, "shade", 60, Some(r#"[{"do": "shade"}]"#)).await;
        let ends = ["mission_done", "goal_failed"].map(|name| named(&log, name).len());
        assert_eq!((ends, game.flown_from.is_empty()), if is_free { ([1, 0], false) } else { ([0, 1], true) });
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_drifting_by_does_not_end_a_step_the_leap_could_leave() {
    let here = [500_000.0, 0.0, 0.0];
    let mission = format!("[{}]", [r#"{"do": "call", "command": "stop", "parked_ok": 12}"#; 8].join(", "));
    for (tag, leap_online, done) in [("drifter", true, 1), ("drifter_no_leap", false, 0)] {
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.players = vec![("Drifter", [500_000.0, 22_900.0, 0.0], [0.0, -14.2, 0.0])];
        if !leap_online {
            let offline = json!({"ship_powered": true, "modules": [
                {"module_id": 102, "name": "Leap", "online": false, "abilities": [
                    {"ability": "activate_effect", "usable": false, "reason": "offline"}
                ]}
            ]});
            game.mock.set_default("list_abilities", offline);
        }
        let (_, log) = watch_game(&mut game, tag, 30, Some(&mission)).await;
        assert_eq!(named(&log, "mission_done").len(), done, "{tag}: {:?}", named(&log, "contact"));
        assert_eq!(game.position == here, leap_online, "{tag}: the ship left or stayed");
    }
}

#[tokio::test(start_paused = true)]
async fn a_step_that_says_so_goes_on_beside_parked_players_whom_the_overlay_would_leave() {
    let joins: Change = |game| game.players.push(("Second", [501_505.0, 16_000.0, 0.0], [0.0; 3]));
    for (parked_ok, is_joined, done) in
        [(None, false, 0), (Some(1), false, 1), (Some(1), true, 0), (Some(2), true, 1)]
    {
        let dir = temp_dir("parked");
        let overlay = dir.join("overlay.toml");
        std::fs::write(&overlay, "parked_ok = false\n").unwrap();
        let (mut game, _) = game_at_rest();
        game.players = vec![("First", [501_505.0, 15_000.0, 0.0], [0.0; 3])];
        if is_joined {
            // In the middle of the flight, when only the step looks around.
            game.later = vec![(20.0, joins)];
        }
        let mission = |parked_ok: Option<usize>| {
            let mut flight = flight_for(20.0);
            flight["parked_ok"] = json!(parked_ok);
            json!([{"do": "wait", "seconds": 8, "parked_ok": 1}, flight]).to_string()
        };
        // What the next mission allows does not count for the one that flies.
        let missions = [("flies", mission(parked_ok)), ("next", mission(Some(2)))];
        put_all_on_stack(&dir, if parked_ok.is_none() { &missions } else { &missions[..1] });
        // The daemon starts again before the flight.
        Box::pin(watch_session(&mut game, &dir, 4, Some(overlay.clone()))).await.unwrap();
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, Some(overlay))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let flown = named(&log, "mission_done").iter().filter(|mission| mission["goal_id"] == "flies").count();
        assert_eq!(flown, done, "{parked_ok:?} {is_joined}: {:?}", named(&log, "goal_error"));
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaps_out_of_a_group_it_could_not_leave_in_time_and_logs_the_verdicts() {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.players = vec![
        ("First", [500_000.0, 3_000.0, 0.0], [0.0; 3]),
        ("Second", [500_000.0, 4_000.0, 0.0], [0.0; 3]),
        ("Third", [500_000.0, 5_000.0, 0.0], [0.0; 3]),
    ];
    let (_, log) = watch_game(&mut game, "group", 60, None).await;
    assert_eq!(game.engaged.len(), 1);
    let left = norm(sub(game.position, game.players[0].1));
    assert!(left > 25_000.0, "stopped {left:.0} m from them");
    let verdicts = named(&log, "group_fire");
    let told: Vec<_> = verdicts
        .iter()
        .map(|v| (v["verdict"].as_str().unwrap(), v["attackers"].as_array().unwrap().len()))
        .collect();
    assert_eq!((told[0], told[told.len() - 1]), (("leave", 3), ("stay", 0)), "{told:?}");
    assert!(verdicts[0]["death_chance"].as_f64().unwrap() > 0.5);
    assert!(verdicts[0]["damage_at_escape"].as_f64().unwrap() > 2_100.0);
    assert!(verdicts[0]["seconds_to_safety"].as_f64().unwrap() > 9.0);
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaps_past_others_who_stand_on_its_way_out() {
    // It picks a way of its own each time.
    for _ in 0..5 {
        let here = [500_000.0, 0.0, 0.0];
        let beside = |names: [&'static str; 3], y: f64| names.map(|name| (name, add(here, [0.0, y, 0.0]), [0.0; 3]));
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let groups = [beside(["First", "Second", "Third"], 3e3), beside(["Fourth", "Fifth", "Sixth"], -60e3)];
        game.players = groups.concat();
        watch_game(&mut game, "two_groups", 40, None).await;
        let left_m = game.players.iter().map(|player| norm(sub(player.1, game.position)));
        let left_m = left_m.fold(f64::INFINITY, f64::min);
        assert_eq!(game.engaged.len(), 1, "{:?}", game.engaged);
        assert!(left_m > 34_000.0, "stopped {left_m:.0} m from them");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaves_a_neighbour_once_the_weapons_file_shows_linked_lasers() {
    const KNOWN: &str = r#"{"pilots": {"Neighbour": {"Cutting Laser": 4}}}"#;
    for (tag, written, leaves) in [("weapons", KNOWN, true), ("half_a_file", &KNOWN[..20], false)] {
        let beside = temp_dir("weapons_file");
        std::fs::write(beside.join("overlay.toml"), "avoid_pilots = []\n").unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![("Neighbour", [500_000.0, 3_000.0, 0.0], [0.0; 3])];
        let weapons = beside.join(crate::overlay::WEAPONS_FILE);
        game.then = Some((10.0, Box::new(move || std::fs::write(weapons, written).unwrap())));
        let overlay_path = Some(beside.join("overlay.toml"));
        let (_, log) = watch_game_with(&mut game, tag, 40, None, overlay_path).await;
        let _ = std::fs::remove_dir_all(&beside);

        let verdicts = named(&log, "group_fire");
        let told = |i: usize| (&verdicts[i]["verdict"], &verdicts[i]["attackers"][0]["together"]);
        assert_eq!(told(0), (&json!("stay"), &Value::Null), "{tag}");
        if leaves {
            assert_eq!(told(1), (&json!("leave"), &json!(4.0)));
            assert_eq!(named(&log, "overlay_reloaded")[0]["known_weapons"], 1);
            let left_s = game.engaged[0].0;
            assert!((10.0..20.0).contains(&left_s), "left after {left_s:.1} s");
        } else {
            assert_eq!((verdicts.len(), game.engaged.len()), (1, 0));
            assert_eq!(named(&log, "overlay_refused").len(), 1);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_goes_on_beside_friends_until_one_of_them_hits_the_ship() {
    let hits: Change = |game| {
        game.ship.hull_damage += 41.0;
        game.tell_of_hit("41 from Mate [TAG] - Cutting Laser - Hits");
    };
    for (tag, tribe, later, leaves_s) in [
        ("friends", Some(vec!["Mate"]), None, None),
        ("strangers", None, None, Some(10.0..20.0)),
        ("a_mate_who_shoots", Some(vec!["Mate"]), Some((40.0, hits)), Some(40.0..50.0)),
    ] {
        let beside = temp_dir("friends_overlay");
        let overlay = beside.join("overlay.toml");
        std::fs::write(&overlay, "[[pilot_profiles]]\nname = \"Pal\"\ntier = \"friend\"\n").unwrap();
        let (mut game, _) = game_at_rest();
        game.tribe = tribe;
        let come: Change = |game| {
            let place = |name, y| (name, [501_505.0, y, 0.0], [0.0; 3]);
            game.players = vec![place("Mate", 2_000.0), place("Pal", -3_000.0), place("Drifter", 9_000.0)];
        };
        game.later = std::iter::once((10.0, come)).chain(later).collect();
        let mission = Some(r#"[{"do": "wait", "seconds": 60}]"#);
        let (_, log) = watch_game_with(&mut game, tag, 90, mission, Some(overlay)).await;
        let _ = std::fs::remove_dir_all(&beside);
        let left_s = game.engaged.first().map(|(at_s, _)| *at_s);
        let is_right = leaves_s.as_ref().map_or(left_s.is_none(), |due| left_s.is_some_and(|at_s| due.contains(&at_s)));
        assert!(is_right, "{tag}: left after {left_s:?} s, not {leaves_s:?}");
        assert_eq!(named(&log, "mission_done").len(), 1, "{tag}");
    }
}

/// A hit by Partner, whose lock the game lists.
const PARTNER_HITS: Change = |game| {
    game.attackers = vec!["Partner"];
    game.ship.hull_damage += 90.0;
    game.tell_of_hit("90 from Partner [TAG] - Railgun - Hits");
};

#[tokio::test(start_paused = true)]
async fn a_step_that_spars_goes_on_under_the_fire_of_its_partner_and_of_nobody_else() {
    let stranger_hits: Change = |game| {
        game.players.push(("Stranger", add(game.position, [0.0, 0.0, 9_000.0]), [0.0; 3]));
        game.ship.hull_damage += 90.0;
        game.tell_of_hit("90 from Stranger - Railgun - Hits");
    };
    for (tag, partner, other, leaves_s) in [
        ("spars", Some("Partner"), None, None),
        ("spars_with_nobody", None, None, Some(0.0..6.0)),
        ("another_joins", Some("Partner"), Some((60.0, stranger_hits)), Some(60.0..66.0)),
    ] {
        let (dir, config) = in_folder(tag);
        put_on_stack(&dir, &json!([flight_for(90.0)]).to_string());
        let (mut game, _) = game_at_rest();
        game.players = vec![("Partner", add(game.position, [0.0, 0.0, 9_000.0]), [0.0; 3])];
        // The daemon begins in the middle of a step that has written its partner down, and under that one's fire.
        let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
        session.observe().await.unwrap();
        let goal_id = session.state.goals[0].id.clone();
        *progress_of(&mut session.state.goals, &goal_id).unwrap() = json!({"spars_with": partner});
        session.save();
        PARTNER_HITS(&mut game);
        let lets_go: Change = |game| game.attackers.clear();
        let begun_s = game.time_s;
        let changes = [(40.0, PARTNER_HITS), (80.0, lets_go)].into_iter().chain(other);
        game.later = changes.map(|(at_s, change)| (begun_s + at_s, change)).collect();

        let (state, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let left_s = game.engaged.first().map(|(at_s, _)| at_s - begun_s);
        let is_right = leaves_s.as_ref().map_or(left_s.is_none(), |due| left_s.is_some_and(|at_s| due.contains(&at_s)));
        assert!(is_right, "{tag}: left after {left_s:?} s, not {leaves_s:?}");
        if leaves_s.is_none() {
            assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", state.goals);
            assert!(named(&log, "goal_error").is_empty(), "{tag}: {:?}", named(&log, "goal_error"));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn what_a_partner_did_until_the_first_look_after_the_spar_is_no_attack_and_what_comes_then_is() {
    // Whether the ship is attacked, whom the game lists as attackers, and whether a defence would fight Partner.
    let look = async |session: &mut Session<'_, LeapGame>| {
        let Tick { world, is_attacked, .. } = session.observe().await.unwrap().unwrap();
        let is_struck = world.ws.threats.under_active_fire || world.ws.threats.hull_damage_rose;
        (is_attacked || is_struck, world.snap.aggressors.len(), session.lens_tracker.was_hit_by("Partner"))
    };
    const CALM: (bool, usize, bool) = (false, 0, false);
    // A round goes on under the fire of raiders, unless somebody else has hit the ship in the last minute.
    for (tag, next) in [("after_a_spar", "[]"), ("round_after_a_spar", ROUNDS)] {
        let (dir, config) = in_folder(tag);
        put_on_stack(&dir, next);
        let (mut game, _) = game_at_rest();
        game.players = vec![("Partner", add(game.position, [0.0, 0.0, 9_000.0]), [0.0; 3])];
        let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
        assert_eq!(look(&mut session).await, CALM, "{tag}");

        // The step ends in its first run, so that no goal tells whom it was with.
        let win = CommandProposal {
            priority: 2,
            goal_id: "spar".into(),
            resource: ResourceSlot::HullMotion,
            command: ShipCommand::Stop,
            reason: String::new(),
        };
        let order = Order::new(win, RunOptions::default());
        let world = session.observe().await.unwrap().unwrap().world;
        PARTNER_HITS(session.client);
        order.options.progress.set(&json!({"spars_with": "Partner"}));
        session.book(&order, &world, Ok(Value::Null)).await;
        assert_eq!(look(&mut session).await, CALM, "{tag}: the first look after the spar");
        session.client.attackers.clear();
        for _ in 0..2 {
            assert_eq!(look(&mut session).await, CALM, "{tag}: what the partner did before");
        }
        PARTNER_HITS(session.client);
        assert_eq!(look(&mut session).await, (true, 1, true), "{tag}: an attack after the spar");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_passenger_stays_beside_the_ship_that_takes_it_along_and_its_name_tells_when_it_is_there() {
    const SIGNAL: &str = "READY TO GO";
    let mission = format!(
        r#"[{{"do": "travel", "target": {{"assembly": "Barge"}}, "gap": 30}}, {{"do": "rename_ship", "name": "{SIGNAL}"}},
            {{"do": "wait", "seconds": 60}}, {{"do": "rename_ship", "name": "Old Name"}}]"#
    );
    let (mut game, _) = game_at_rest();
    (game.tribe, game.called) = (Some(vec!["Mate"]), vec![("Mate", "Barge")]);
    game.players = vec![("Mate", add(game.position, [2_000.0, 0.0, 0.0]), [0.0; 3])];
    // The other one's cast takes both away into weak sunlight while this one waits.
    game.later = vec![(80.0, |game| {
        assert_eq!(game.names.last().map(|(_, name)| name.as_str()), Some(SIGNAL));
        (game.position[2], game.players[0].1[2]) = (5.0e10, 5.0e10);
        (game.landed_s, game.sun_k, game.sunny_k) = (game.time_s, 100.0, 120.0);
    })];
    let (_, log) = watch_game(&mut game, "passenger", 150, Some(&mission)).await;
    assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
    let gap_m = norm(sub(game.position, game.players[0].1));
    assert!((20.0..60.0).contains(&gap_m), "{gap_m:.0} m away");
    let [(there_s, signal), (over_s, old)] = game.names.as_slice() else { panic!("{:?}", game.names) };
    assert_eq!((signal.as_str(), old.as_str()), (SIGNAL, "Old Name"));
    assert!((60.0..64.0).contains(&(over_s - there_s)), "from {there_s:.0} to {over_s:.0} s");
    assert_eq!((game.flown_from.len(), game.engaged.len(), game.casts.len()), (1, 0, 0));
}

#[tokio::test(start_paused = true)]
async fn a_mission_keeps_out_of_an_avoid_zone_the_overlay_names_while_the_daemon_runs() {
    const DEN: &str = "[[avoid_zones]]\nname = \"Den\"\nposition = [900000.0, 0.0, 0.0]\nradius_m = 5000.0\n";
    let here = [500_000.0, 0.0, 0.0];
    for step in ["travel", "route", "cast"] {
        for (written, goes) in [(DEN, false), ("avoid_pilots = []\n\n", true)] {
            let beside = temp_dir("den");
            let overlay = beside.join("overlay.toml");
            std::fs::write(&overlay, "avoid_pilots = []\n").unwrap();
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            let path = overlay.clone();
            game.then = Some((2.0, Box::new(move || std::fs::write(path, written).unwrap())));
            let mission = format!(
                r#"[{{"do": "wait", "seconds": 4}}, {{"do": "{step}", "point": [900000.0, 0.0, 0.0]}}]"#
            );
            let (_, log) = watch_game_with(&mut game, step, 130, Some(&mission), Some(overlay)).await;
            let _ = std::fs::remove_dir_all(&beside);
            assert_eq!(named(&log, "overlay_reloaded").len(), 1, "{step}");
            if goes {
                assert_eq!(named(&log, "mission_done").len(), 1, "{step}: {:?}", named(&log, "goal_error"));
            } else {
                let why = named(&log, "goal_failed")[0]["error"].to_string();
                assert!(why.contains("avoid zone"), "{step}: {why}");
                assert_eq!(game.position, here, "{step}");
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_counts_a_catch_by_our_own_locus_as_arrival_and_ends_a_mission_at_a_strange_one() {
    let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
    let mission = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
    for (tag, ours, ended) in [("our_locus", true, "mission_done"), ("trap", false, "goal_failed")] {
        let mut game = LeapGame::new(here, home, 0.0);
        game.locus = Some((home, ours));
        let (_, log) = watch_game(&mut game, tag, 20, Some(mission)).await;
        let ends = |name: &str| named(&log, name).len();
        assert_eq!((ends("mission_done"), ends("goal_failed")), (usize::from(ours), usize::from(!ours)));
        assert_eq!((ends("goal_error"), ends(ended)), (usize::from(!ours), 1), "{tag}");
        assert_eq!((game.casts.len(), game.flown_from.len()), (1, 0), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_casts_to_another_star_and_ends_the_mission_when_a_hull_stays_behind() {
    for (tag, distance_m, fails, lays, end) in [
        ("star", 15.0, None, 1, "mission_done"),
        ("left_behind", 44.0, None, 1, "goal_failed"),
        ("nowhere", 15.0, Some("nowhere"), 2, "goal_failed"),
    ] {
        let mut game = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
        (game.laid.torches, game.laid.hulls, game.laid.fails) = (6, vec![("Barge", distance_m)], fails);
        let dir = temp_dir(tag);
        put_on_stack(&dir, r#"[{"do": "laid_cast", "system": "SYS-B", "along": ["Barge"]}]"#);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let count = |name: &str| named(&log, name).len();
        assert_eq!((count("mission_done") + count("goal_failed"), count(end)), (1, 1), "{tag}");
        let there = if fails.is_none() { 4 } else { 0 };
        assert_eq!((game.laid.laid.len(), game.jump_stage()), (lays, there), "{tag}");
        assert_eq!(atlas.shortest_gate_route(30_000_001, 30_000_002), None, "a cast is no gate");
        assert_eq!(count("gate_jump"), 0);
        let landed = named(&log, "cast_completed");
        assert!(landed.iter().all(|cast| cast["dest_system_id"] == 30_000_002), "{landed:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_comes_home_from_beyond_a_systems_edge_though_a_cast_misses() {
    for (tag, misses) in [("home", 0), ("home_at_last", 1)] {
        let mut game = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
        (game.laid.torches, game.laid.scatter_m, game.laid.misses) = (9, 9.9e9, misses);
        let dir = temp_dir(tag);
        put_on_stack(&dir, r#"[
            {"do": "laid_cast", "point": [1.0e14, 0, 0]},
            {"do": "laid_cast", "system": "30000002", "size_ls": 50000}
        ]"#);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
        let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let errors = named(&log, "goal_error");
        assert_eq!((named(&log, "mission_done").len(), errors.len()), (1, misses), "{tag}: {errors:?}");
        assert_eq!((game.system_id(), game.laid.laid.len()), (30_000_002, 2 + misses), "{tag}");
        assert_eq!(atlas.shortest_gate_route(30_000_001, 30_000_002), None, "a cast is no gate");
        let between = game.laid.laid.windows(2).map(|lays| lays[1].0 - lays[0].0);
        let slowest_s = between.fold(0.0, f64::max);
        assert!(slowest_s < 42.0, "{tag}: {slowest_s:.1} s from one lay to the next");
    }
}

/// Watches the game for `ticks` with the ship defending itself by a duel policy that holds for `holds_s` more, by which
/// fighting Raider is better than leaving it.
async fn watch_fight(game: &mut LeapGame, tag: &str, holds_s: i64, ticks: u64) -> Vec<Value> {
    watch_fight_by(game, tag, "defend", 0.05, holds_s, ticks, None).await
}

/// Watches the game for `ticks`, with a `mission` if any, and `when_attacked = rule`, by a [`fight_policy`].
async fn watch_fight_by(
    game: &mut LeapGame,
    tag: &str,
    rule: &str,
    fight_lose: f64,
    holds_s: i64,
    ticks: u64,
    mission: Option<&str>,
) -> Vec<Value> {
    watch_by_policy(game, tag, rule, &fight_policy(fight_lose, holds_s), ticks, mission).await
}

/// Watches the game for `ticks`, with a `mission` if any, and `when_attacked = rule`, by the duel policy `policy`.
async fn watch_by_policy(game: &mut LeapGame, tag: &str, rule: &str, policy: &str, ticks: u64, mission: Option<&str>) -> Vec<Value> {
    let beside = temp_dir(&format!("{tag}_policy"));
    let path = beside.join("policy.json");
    std::fs::write(&path, policy).unwrap();
    let overlay = beside.join("overlay.toml");
    std::fs::write(&overlay, format!("when_attacked = {rule:?}\nduel_policy_path = {path:?}\n")).unwrap();
    let (_, log) = watch_game_with(game, tag, ticks, mission, Some(overlay)).await;
    let _ = std::fs::remove_dir_all(&beside);
    log
}

/// A duel policy that holds for `holds_s` more, by which the bad case of fighting Raider from up to 50 km is
/// `fight_lose`, and that of leaving 30%.
fn fight_policy(fight_lose: f64, holds_s: i64) -> String {
    let until_s = (now_ms() / 1_000).saturating_add_signed(holds_s);
    let range = json!({"max_range_m": 50_000.0, "action": "hold_fire", "lose_p90": fight_lose, "leave_lose_p90": 0.30});
    let policy = json!({
        "schema": "ghost.duel_policy.v1",
        "valid_until_utc": format!("unix:{until_s}"),
        "pilots": {"Raider": {"range_policy": [range]}}
    });
    policy.to_string()
}

/// Raider of [`attacked`], who hunts the ship by `strategy` with a Railgun and has `hull_hp` left, while the ship flies by the
/// rules of flight in manual flight, as Raider's does.
fn hunted(strategy: &str, hull_hp: f64) -> LeapGame {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    let flyer = helm::flyer(&stats, game.leap_mps).unwrap();
    let ship = HunterShip { leap_mps: flyer.leap_mps, leap_mw: 2.0, tau_s: flyer.tau_s, reach_m: 45_000.0, slug_mps: 8_000.0, shot_mj: 30.0 };
    let mut them = GameHunter::new("Raider", game.players[0].1, [0.0, 0.0, -1.0], flyer, ship, strategy, 1);
    (them.hull_hp, them.hull_left, game.flyer) = (hull_hp, hull_hp, Some(flyer));
    game.hunter = Some(Box::new(them));
    game
}

/// A ship with a Railgun that fires with `command`, and Raider 22 km away with this velocity, who has just hit it.
fn attacked(command: &str, velocity: Vec3) -> LeapGame {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.fit_railgun(command);
    game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], velocity)];
    game.later = vec![(0.0, RAIDER_HITS)];
    game
}

/// Raider attacks the ship, and the game tells of the hit.
const RAIDER_HITS: Change = |game| {
    game.attackers = vec!["Raider"];
    game.ship.hull_damage += 26.0;
    game.tell_of_hit("26 from Raider [TAG] - Cutting Laser - Hits");
};

/// The hits of the game's Railgun on `ship`, those told and those still on their way.
fn hits_on(game: &LeapGame, ship: &str) -> usize {
    let gun = game.gun.as_ref().unwrap();
    let told = gun.told.iter().filter(|(_, text)| text.contains(&format!("to {ship} - Railgun - Hits")));
    told.count() + gun.hits.iter().filter(|hit| hit.1 == ship).count()
}

#[tokio::test(start_paused = true)]
async fn the_daemon_fights_by_a_duel_policy_until_its_end_with_a_gun_it_activates_or_aims() {
    for (tag, holds_s, fires_with, passes, leaves) in [
        ("policy", 3_600, "activate_module", true, false),
        ("old_policy", -1, "activate_module", false, true),
        ("aimed", 3_600, "fire_weapon", true, false),
    ] {
        let mut game = attacked(fires_with, [0.0; 3]);
        let log = watch_fight(&mut game, tag, holds_s, 60).await;
        let gate = &named(&log, "duel_gate")[0];
        assert_eq!((&gate["attacker_name"], &gate["gate_pass"]), (&json!("Raider"), &json!(passes)), "{gate}");
        let left_m = norm(sub(game.position, game.players[0].1));
        assert_eq!(left_m > 25_000.0, leaves, "{tag}: {left_m:.0} m from the attacker");
        if let Some(gun) = &game.gun {
            assert!(!gun.shots.is_empty() && hits_on(&game, "Raider") == gun.shots.len(), "{tag}: {:?}", gun.told);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_moves_by_the_pilots_strategy_against_a_hunter_and_lets_go_for_the_escape() {
    // Raider closes in weaving, as the simulator's hunters do. The test game panics at a slug that leaves during a Leap. The
    // last is the rule that the simulator found best for a new ship.
    let raider = "otherwise: close to 8 km, weave 10 degrees every 3 s";
    let side = vec!["otherwise: keep 10 km, jump 0.25 s every 1 s"];
    let circle = vec!["otherwise: keep 2 km, circle"];
    let closes = vec!["when distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s", "otherwise: hold, jump 0.25 s every 1 s"];
    let (mut leaps_read, mut leaps_seen) = (0, 0);
    for (moves, distances_m) in [(side, 7_000.0..16_000.0), (circle, 1_500.0..9_000.0), (closes, 2_500.0..12_000.0)] {
        // Until the run ends, and until the hull is below the policy's line, when the escape takes the ship.
        for retreats in [false, true] {
            let mut game = hunted(raider, 2_100.0);
            // The game answers an order as fast as it does an order to fire, so that the slug leaves as soon after the aim
            // as in the game.
            game.order_s = 0.02;
            let mut policy: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
            policy["strategies"] = json!({"test": moves});
            policy["pilots"]["Raider"]["moves"] = json!([["test", 1.0]]);
            if retreats {
                // Raider's first hit leaves 98.8%, and each of their slugs takes 1.2% more.
                policy["pilots"]["Raider"]["retreat_hp_frac"] = json!(0.98);
            }
            let log = watch_by_policy(&mut game, "fight_moves", "defend", &policy.to_string(), 45, None).await;
            let (them, gun) = (game.hunter.as_ref().unwrap(), game.gun.as_ref().unwrap());
            let summary = format!(
                "{moves:?}, retreats {retreats}: {} shots, {} hits, Raider {} of {} hit",
                gun.shots.len(), hits_on(&game, "Raider"), them.hit, them.fired
            );
            let moved = named(&log, "fight_moved");
            // The fight begins with the hit that the game tells at its start. The ship moves by the strategy from its first
            // second and fires from its second, before Raider's first slug gets there.
            let moves_s = game.keyed_s.into_iter().chain(game.engaged.first().map(|(at, _)| *at)).fold(f64::INFINITY, f64::min);
            let (fires_s, hit_s) = (gun.shots[0].0, them.first_hit_s.unwrap_or(f64::INFINITY));
            assert!(moves_s < 1.0 && fires_s < 2.0 && fires_s < hit_s, "{summary}: moves at {moves_s:.2} s, fires at {fires_s:.2} s, hit at {hit_s:.2} s");
            // Each slug that got to Raider tells whether a Leap drove them as it left and as it got there, but for one fired
            // so late that the run ends before the look that follows it.
            let slugs = named(&log, "fight_slug");
            let late = gun.shots.last().is_some_and(|shot| shot.0 > game.time_s - 2.0);
            assert!(slugs.len() == them.taken.len() || late && slugs.len() + 1 == them.taken.len(), "{summary}: {slugs:?}");
            for (slug, (launch, arrival, _)) in slugs.iter().zip(&them.taken) {
                let read = [&slug["leaping_at_launch"], &slug["leaping_at_arrival"]].map(Value::as_bool);
                assert!(read.iter().all(Option::is_some), "{summary}: {slug}");
                leaps_read += [(*launch, read[0]), (*arrival, read[1])].iter().filter(|(leapt, read)| Some(*leapt) == *read).count();
                leaps_seen += 2;
            }
            assert_eq!(moved.len(), 1, "{summary}");
            // It has let go of the keys, and of its Leap where the escape does not fly on by one.
            assert!(game.assisted && (game.pitch, game.yaw) == (0.0, 0.0), "{summary}");
            let flown_s = moved[0]["flown_s"].as_f64().unwrap();
            if retreats {
                // The escape flies off.
                assert!(flown_s < 40.0 && them.hit >= 1 && game.calls.get("fly_to") > Some(&0), "{summary}: flown {flown_s:.0} s");
            } else {
                let lines = moves.len();
                let rule_looks: Vec<u64> = moved[0]["rule_looks"].as_array().unwrap().iter().filter_map(Value::as_u64).collect();
                assert!(rule_looks[..lines].iter().all(|looks| *looks > 4), "{summary}: {rule_looks:?}");
                assert!(moved[0]["leaps"].as_u64() > Some(2) && gun.shots.len() >= 2, "{summary}: {}", moved[0]);
                let median_m = moved[0]["distance_m"]["median"].as_f64().unwrap();
                assert!(distances_m.contains(&median_m) && !game.leaping() && flown_s > 35.0, "{summary}: {}", moved[0]);
            }
        }
    }
    // The looks tell a Leap of the hunter's half a second late at most, so that few slugs leave or arrive by then.
    assert!(leaps_read * 5 >= leaps_seen * 4, "{leaps_read} of {leaps_seen} read right");
}

#[tokio::test(start_paused = true)]
async fn moves_that_cannot_be_flown_leave_the_rest_of_the_policy_and_the_fight_to_the_rules_without_moves() {
    // Raider's moves are flown by looks on a connection of their own, which the game does not open. A line that leaves is not
    // the moves' to fly, and costs only the moves of whoever names it.
    let mut game = hunted("otherwise: close to 8 km, weave 10 degrees every 3 s", 2_100.0);
    game.printer.borrow_mut().has_no_link = true;
    let mut policy: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    policy["strategies"] = json!({"side": ["otherwise: keep 10 km, jump 0.25 s every 1 s"], "gone": ["otherwise: leave"]});
    policy["pilots"]["Raider"]["moves"] = json!([["side", 1.0]]);
    policy["default_unknown"]["moves"] = json!([["gone", 1.0]]);
    let log = watch_by_policy(&mut game, "unflown_moves", "defend", &policy.to_string(), 20, None).await;
    let left_out = named(&log, "duel_moves_refused");
    assert_eq!(left_out.len(), 1, "{left_out:?}");
    assert!(left_out[0]["strategies"]["gone"].as_str().is_some_and(|why| why.contains("leaving")), "{}", left_out[0]);
    assert_eq!(left_out[0]["pilots"], json!({"default_unknown": "they name \"gone\", which the ship cannot fly"}));
    // Raider's fight draws their moves, which the helm cannot fly, once, and goes on as it would without them: away to 12 km.
    let refused = named(&log, "fight_moves_refused");
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert_eq!(refused[0]["strategy"], "side");
    assert!(refused[0]["error"].as_str().is_some_and(|error| error.contains("no connection")), "{}", refused[0]);
    assert!(named(&log, "fight_moved").is_empty() && game.calls.get("fly_to") > Some(&0), "{:?}", game.calls);
}

#[tokio::test(start_paused = true)]
async fn a_ship_leaps_on_until_the_player_who_comes_after_it_is_too_far_behind_to_reach_it_during_its_cast() {
    let lets_go: Change = |game| game.attackers.clear();
    let is_gone: Change = |game| (game.attackers, game.players) = (vec![], vec![]);
    // Raider hits the ship from so far away, and comes after it at so many m/s from then on.
    for (tag, km, mps, then, casts, reaches) in [
        ("from_13_km", 13.0, 2_078.0, None, 1, false),
        ("from_22_km", 22.0, 2_078.0, None, 1, false),
        ("from_40_km", 40.0, 2_078.0, None, 1, false),
        ("lets_go", 22.0, 2_078.0, Some((8.0, lets_go)), 1, false),
        ("is_gone", 22.0, 2_078.0, Some((8.0, is_gone)), 0, false),
        // No Leap shakes off one as fast as the ship, which casts with the last of its charge.
        ("as_fast", 70.0, 6_996.0, None, 1, true),
    ] {
        let beside = temp_dir(&format!("{tag}_arms"));
        let overlay = beside.join("overlay.toml");
        std::fs::write(&overlay, "avoid_pilots = []\n").unwrap();
        let arms = json!({"pilots": {"Raider": {"Cutting Laser": 1}}, "leap_mps": {"Raider": mps}});
        std::fs::write(beside.join(crate::overlay::WEAPONS_FILE), arms.to_string()).unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_cast_gear();
        game.players = vec![("Raider", [500_000.0, 0.0, km * 1e3], [0.0, 0.0, -mps])];
        game.later = [Some((0.0, RAIDER_HITS)), then].into_iter().flatten().collect();
        let (_, log) = watch_game_with(&mut game, tag, 200, None, Some(overlay)).await;
        let _ = std::fs::remove_dir_all(&beside);
        let orders = told(&log, "arbiter");
        assert_eq!((game.engaged.len(), game.casts.len(), game.aborts), (1, casts, 0), "{tag}: {orders:?}");
        let held_s = game.released[0].0 - game.engaged[0].0;
        assert_eq!(held_s > 90.0, reaches, "{tag}: Leapt for {held_s:.1} s");
        assert_eq!(game.came_near_m < 12_000.0, reaches, "{tag}: within {:.0} m during the cast", game.came_near_m);
        assert!(norm(game.velocity) < 100.0 && game.capacitor_mj > 30.0, "{tag}: {:.0} MJ left", game.capacitor_mj);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_whose_leap_does_not_start_casts_away_from_where_it_is() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.fit_cast_gear();
    game.most_leaps = 0;
    let (_, log) = watch_game(&mut game, "no_leap", 60, None).await;
    assert_eq!((game.engaged.len(), game.casts.len()), (0, 1), "{:?}", named(&log, "leap_activate_error"));
    assert!(game.set_out_s < 12.0, "cast after {:.1} s", game.set_out_s);
}

#[tokio::test(start_paused = true)]
async fn a_ship_leaves_a_stronger_one_on_sight_and_does_not_fight_it() {
    const HERE: Vec3 = [501_505.0, 0.0, 0.0];
    let comes: Change = |game| game.players = vec![("Raider", add(HERE, [0.0, 0.0, 900_000.0]), [0.0; 3])];
    let attacks: Change = |game| {
        game.players = vec![("Raider", add(HERE, [0.0, 0.0, 22_000.0]), [0.0; 3])];
        RAIDER_HITS(game);
    };
    // By its odds the ship had better fight than leave once it is attacked.
    let mut odds: Value = serde_json::from_str(&fight_policy(0.05, 3_600)).unwrap();
    odds["us_hull_hp"] = json!(2_100.0);
    odds["ships"] = json!({"Hammer": {"pilot": "Raider", "loss_as_flown": 0.4}, "Feather": {"loss_as_flown": 0.02}});
    for (tag, ship, rule, change, leaves, fires) in [
        ("stronger_comes", "Hammer", "", comes, true, false),
        ("weaker_comes", "Feather", "", comes, false, false),
        ("stronger_may_stay", "Hammer", "leave_on_sight_above = 0.5", comes, false, false),
        ("stronger_attacks", "Hammer", "", attacks, true, false),
        ("weaker_attacks", "Feather", "", attacks, false, true),
    ] {
        let beside = temp_dir(&format!("{tag}_odds"));
        let (policy, overlay) = (beside.join("policy.json"), beside.join("overlay.toml"));
        std::fs::write(&policy, odds.to_string()).unwrap();
        let text = format!("when_attacked = \"defend\"\nduel_policy_path = {policy:?}\n{rule}\n");
        std::fs::write(&overlay, text).unwrap();
        let mut game = LeapGame::new(HERE, [0.0; 3], 0.0);
        game.fit_railgun("fire_weapon");
        game.fit_cast_gear();
        (game.called, game.later) = (vec![("Raider", ship)], vec![(5.0, change)]);
        let flight = json!([flight_for(30.0)]).to_string();
        let (_, log) = watch_game_with(&mut game, tag, 60, Some(&flight), Some(overlay)).await;
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        let shots = game.gun.as_ref().unwrap().shots.len();
        let casts = usize::from(leaves);
        assert_eq!((game.casts.len(), shots > 0), (casts, fires), "{tag}: left at {left_s:?}, {shots} shots");
        assert!(!leaves || matches!(left_s[..], [5.0..7.5]), "{tag}: left at {left_s:?}");
        assert_eq!(named(&log, "mission_done").is_empty(), leaves || fires, "{tag}: {:?}", named(&log, "goal_error"));
        let _ = std::fs::remove_dir_all(&beside);
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_leads_its_shots_at_a_moving_attacker_and_loads_the_gun() {
    let mut game = attacked("fire_weapon", [70.0, -40.0, 20.0]);
    // The game answers an order as fast as it does an order to fire, so that the slug leaves as soon after the aim as
    // in the game.
    (game.gun.as_mut().unwrap().loaded, game.order_s) = (2, 0.02);
    let log = watch_fight(&mut game, "moving_attacker", 3_600, 40).await;
    let gun = game.gun.as_ref().unwrap();
    assert!(gun.shots.len() >= 4 && gun.loads >= 1, "{} shots, {} loads", gun.shots.len(), gun.loads);
    assert_eq!((hits_on(&game, "Raider"), named(&log, "fight_shot").len()), (gun.shots.len(), gun.shots.len()));
}

#[tokio::test(start_paused = true)]
async fn fight_back_looks_at_its_target_between_the_ticks_on_a_connection_of_its_own() {
    // Five times a second, and the daemon's other looks at the attacker on top, some once a tick.
    for (has_no_link, looks_per_s) in [(false, 4.5..7.0), (true, 0.5..2.5)] {
        let mut game = attacked("fire_weapon", [70.0, -40.0, 20.0]);
        (game.gun.as_mut().unwrap().loaded, game.order_s) = (2, 0.02);
        game.printer.borrow_mut().has_no_link = has_no_link;
        let log = watch_fight(&mut game, "fight_looks", 3_600, 30).await;
        let rate = game.calls["get_direction"] as f64 / game.time_s;
        assert!(looks_per_s.contains(&rate), "{has_no_link}: {rate:.1} looks a second");
        let gun = game.gun.as_ref().unwrap();
        assert!(gun.shots.len() >= 3 && hits_on(&game, "Raider") == gun.shots.len(), "{has_no_link}: {:?}", gun.told);
        assert!(named(&log, "fight_track").len() as f64 > rate * 10.0, "{has_no_link}");
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_fires_a_second_gun_only_while_the_capacitor_holds_the_leap_away_after_its_slug() {
    // 95 MJ hold two slugs of 30 MJ, but not the 40 MJ of the Leap away after the second.
    let mut game = attacked("fire_weapon", [0.0; 3]);
    (game.order_s, game.capacitor_mj) = (0.02, 95.0);
    game.gun.as_mut().unwrap().loaded = 20;
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
    watch_fight(&mut game, "capacitor", 3_600, 30).await;
    let left = |gun: &Option<Gun>| gun.as_ref().unwrap().left_mj.clone();
    let left = [left(&game.gun), left(&game.second_gun)].concat();
    assert!(!left.is_empty() && left.iter().all(|mj| *mj >= 40.0), "{left:?}");
}

#[tokio::test(start_paused = true)]
async fn fight_back_fires_every_online_gun_of_the_aimed_ones_name_each_at_its_own_pace() {
    // Two guns that cycle in 3.8 and 4.5 s, as two Railguns did.
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.order_s = 0.02;
    let first = game.gun.as_mut().unwrap();
    (first.cycle_s, first.loaded) = (3.8, 20);
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, cycle_s: 4.5, loaded: 20, ..Gun::default() });
    let log = watch_fight(&mut game, "two_guns", 3_600, 60).await;
    let fired = |gun: &Option<Gun>| gun.as_ref().unwrap().shots.iter().map(|shot| shot.0).collect::<Vec<f64>>();
    let (first, second) = (fired(&game.gun), fired(&game.second_gun));
    assert!(first.len() >= 3 && second.len() >= 3, "{first:?} {second:?}");
    // Each gun fires again soon after it can, as the daemon looks.
    for (fired, cycle_s) in [(&first, 3.8), (&second, 4.5)] {
        let gaps: Vec<f64> = fired.windows(2).map(|pair| pair[1] - pair[0]).collect();
        assert!(gaps.iter().all(|gap| (cycle_s..cycle_s + 1.0).contains(gap)), "{gaps:?}");
    }
    let told = |gun: &Option<Gun>| {
        let gun = gun.as_ref().unwrap();
        gun.told.iter().filter(|(_, text)| text.contains("to Raider - Railgun - Hits")).count() + gun.hits.len()
    };
    assert_eq!(told(&game.gun) + told(&game.second_gun), first.len() + second.len());
    assert_eq!(named(&log, "fight_shot").len(), first.len() + second.len());
    // Each slug aims by a look taken right before its order, also the second gun's after the first gun's questions.
    let ages: Vec<f64> = named(&log, "fight_shot").iter().map(|shot| shot["look_age_s"].as_f64().unwrap()).collect();
    assert!(ages.iter().all(|age_s| *age_s < 0.04), "{ages:?}");
}

#[tokio::test(start_paused = true)]
async fn fight_back_holds_fire_while_another_player_is_near_the_line() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    // Behind the attacker, and leaving the line at 60 m/s.
    game.players.push(("Bystander", [500_000.0, 0.0, 30_000.0], [60.0, 0.0, 0.0]));
    watch_fight(&mut game, "bystander", 3_600, 30).await;
    // A player has to be 25 m + 3 s at 80 m/s + 250 m from the line of a long shot.
    let clear_s = (25.0 + 3.0 * 80.0 + 250.0) / 60.0;
    let shots = &game.gun.as_ref().unwrap().shots;
    assert!(!shots.is_empty() && shots.iter().all(|shot| shot.0 >= clear_s), "{shots:?}");
    assert_eq!(hits_on(&game, "Bystander"), 0);
}

#[tokio::test(start_paused = true)]
async fn fight_back_holds_fire_while_a_rock_stands_between_and_not_for_one_behind_the_attacker() {
    // The rock is gone after 20 s.
    for (tag, centre, holds) in [("rock_between", [500_000.0, 0.0, 11_000.0], true), ("rock_behind", [500_000.0, 0.0, 30_000.0], false)] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.others = vec![("rock-2", centre, 3_000.0)];
        game.later.push((20.0, |game| game.others.clear()));
        watch_fight(&mut game, tag, 3_600, 40).await;
        let shots = &game.gun.as_ref().unwrap().shots;
        assert!(!shots.is_empty() && shots.iter().all(|shot| shot.0 >= 20.0) == holds, "{tag}: {shots:?}");
        assert_eq!(hits_on(&game, "Raider"), shots.len(), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn fight_back_holds_fire_while_a_slug_blocker_of_the_overlay_stands_between() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    let beside = temp_dir("slug_blocker_policy");
    let (policy, overlay) = (beside.join("policy.json"), beside.join("overlay.toml"));
    std::fs::write(&policy, fight_policy(0.05, 3_600)).unwrap();
    let wall = "[[slug_blockers]]\nname = \"Wall\"\nposition = [500000, 0, 11000]\nradius_m = 3000\n";
    std::fs::write(&overlay, format!("when_attacked = \"defend\"\nduel_policy_path = {policy:?}\n{wall}")).unwrap();
    let (_, log) = watch_game_with(&mut game, "slug_blocker", 30, None, Some(overlay)).await;
    let _ = std::fs::remove_dir_all(&beside);
    assert!(game.gun.as_ref().unwrap().shots.is_empty() && named(&log, "fight_shot").is_empty());
}

#[tokio::test(start_paused = true)]
async fn fight_back_fires_past_an_npc_that_the_game_lists_for_a_while_without_details() {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    // Behind the attacker, on the line of fire.
    game.npcs = vec![Npc::new("npc-1", "Frail Mycena", [500_000.0, 0.0, 30_000.0])];
    game.later.push((6.0, |game| game.untold = Some("npc-1")));
    watch_fight(&mut game, "npc_without_details", 3_600, 30).await;
    let shots = &game.gun.as_ref().unwrap().shots;
    assert!(shots.iter().any(|shot| shot.0 > 6.0), "{shots:?}");
}

#[tokio::test(start_paused = true)]
async fn fight_back_gets_away_when_the_aimed_gun_cannot_fire() {
    for tag in ["out_of_slugs", "short_of_capacitor"] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        if tag == "out_of_slugs" {
            let gun = game.gun.as_mut().unwrap();
            (gun.loaded, gun.spare) = (0, 0);
        } else {
            game.capacitor_mj = 20.0;
        }
        watch_fight(&mut game, tag, 3_600, 60).await;
        let left_m = norm(sub(game.position, game.players[0].1));
        assert!(game.gun.as_ref().unwrap().shots.is_empty() && left_m > 25_000.0, "{tag}: {left_m:.0} m");
    }
}

#[tokio::test(start_paused = true)]
async fn each_rule_answers_an_attack_as_the_overlay_says() {
    // From 22 km fighting Raider is better than leaving with 5%, and worse with 40%. A policy of -1 s has ended.
    for (rule, fight_lose, holds_s, fights) in [
        ("leave", 0.05, 3_600, false),
        ("defend", 0.40, 3_600, false),
        ("fight", 0.40, -1, true),
    ] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        let log = watch_fight_by(&mut game, rule, rule, fight_lose, holds_s, 40, None).await;
        let shots = game.gun.as_ref().unwrap().shots.len();
        let left_m = norm(sub(game.position, game.players[0].1));
        assert_eq!((shots > 0, left_m > 25_000.0), (fights, !fights), "{rule}: {shots} shots, {left_m:.0} m away");
        let gates = named(&log, "duel_gate");
        // The ship that leaves weighs no fight, and one that defends itself tells why it leaves.
        match rule {
            "leave" => assert!(gates.is_empty(), "{gates:?}"),
            "defend" => assert!(gates[0]["reason"].to_string().contains("that of leaving 30.0%"), "{gates:?}"),
            _ => assert_eq!(gates[0]["gate_pass"], true, "{gates:?}"),
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_takes_a_changed_duel_policy_at_once_and_keeps_the_last_for_one_it_cannot_read() {
    // By the first policy fighting Raider is worse than leaving it. After 3 s another takes its place, and Raider
    // attacks after 6 s.
    for (tag, second, fights) in [("better", Some(0.05), true), ("unreadable", None, false)] {
        let beside = temp_dir(&format!("{tag}_policy"));
        let (path, overlay) = (beside.join("policy.json"), beside.join("overlay.toml"));
        std::fs::write(&path, fight_policy(0.40, 3_600)).unwrap();
        std::fs::write(&overlay, format!("when_attacked = \"defend\"\nduel_policy_path = {path:?}\n")).unwrap();
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.later = vec![(6.0, RAIDER_HITS)];
        let written = second.map_or_else(|| "{".to_owned(), |fight_lose| fight_policy(fight_lose, 3_600));
        let rewrite = move || {
            // Whole, as a writer should: a new file that takes the old one's name.
            let new = path.with_extension("new");
            std::fs::write(&new, written).unwrap();
            let file = std::fs::File::options().write(true).open(&new).unwrap();
            file.set_modified(std::time::SystemTime::now() + Duration::from_secs(5)).unwrap();
            std::fs::rename(new, path).unwrap();
        };
        game.then = Some((3.0, Box::new(rewrite)));
        let (_, log) = watch_game_with(&mut game, tag, 30, None, Some(overlay)).await;
        let _ = std::fs::remove_dir_all(&beside);
        let (taken, refused) = (named(&log, "duel_policy_reloaded").len(), named(&log, "duel_policy_refused").len());
        assert_eq!((taken, refused), if fights { (1, 0) } else { (0, 1) }, "{tag}");
        let shots = game.gun.as_ref().unwrap().shots.len();
        assert_eq!(shots > 0, fights, "{tag}: {shots} shots");
    }
}

/// A ship with a Railgun that is off, as a pilot keeps it for its power, and Raider 22 km away, who comes to attack it
/// after `attacks_s`.
fn gun_off(attacks_s: f64) -> LeapGame {
    let mut game = attacked("fire_weapon", [0.0; 3]);
    game.gun.as_mut().unwrap().online_s = f64::INFINITY;
    game.later = vec![(attacks_s, RAIDER_HITS)];
    game
}

#[tokio::test(start_paused = true)]
async fn a_defence_switches_the_gun_on_for_a_player_who_could_attack_and_fights_with_it() {
    // Before the attack, and during the escape from one that comes at once.
    for (tag, attacks_s) in [("gun_comes_on", 8.0), ("gun_comes_on_in_an_escape", 0.0)] {
        let mut game = gun_off(attacks_s);
        let log = watch_fight(&mut game, tag, 3_600, 40).await;
        let gun = game.gun.as_ref().unwrap();
        let switches = named(&log, "gun_power");
        assert_eq!(switches.len(), 1, "{tag}: {switches:?}");
        assert_eq!(switches[0]["online"], true);
        let reason = switches[0]["reason"].as_str().unwrap();
        assert!(reason.contains(r#""Raider" 22.0 km away could attack the ship"#), "{tag}: {reason}");
        assert!(gun.online_s < attacks_s.max(4.0), "{tag}: online after {:.1} s", gun.online_s);
        assert!(!gun.shots.is_empty() && gun.shots.iter().all(|shot| shot.0 > attacks_s), "{tag}: {:?}", gun.shots);
    }
}

#[tokio::test(start_paused = true)]
async fn a_defence_fights_nobody_whom_the_game_has_not_named_in_a_hit() {
    // Raider looks on while an NPC ship hits the ship, or while something that the game does not name does, or Raider
    // locks the ship without a hit.
    let npc_hits: Change = |game| {
        game.attackers = vec!["Frail Mycena"];
        game.ship.hull_damage += 30.0;
        game.tell_of_hit("30 from Frail Mycena - Cutting Laser - Hits");
    };
    let nameless_hits: Change = |game| {
        game.ship.hull_damage += 33.0;
        game.tell_of_hit("33 from Some object - Cutting Laser - Hits");
    };
    let locks: Change = |game| game.attackers = vec!["Raider"];
    for (tag, comes) in [("npc_hits", npc_hits), ("nameless_hits", nameless_hits), ("raider_locks", locks)] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.raiders = vec![("Frail Mycena", [500_000.0, 9_000.0, 0.0], [0.0; 3])];
        game.later = vec![(2.0, comes)];
        let log = watch_fight(&mut game, tag, 3_600, 40).await;
        assert!(game.gun.as_ref().unwrap().shots.is_empty(), "{tag}: {:?}", game.gun.as_ref().unwrap().shots);
        let gates = named(&log, "duel_gate");
        assert!(gates.iter().all(|gate| gate["attacker_ball_id"].is_null()), "{tag}: {gates:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_defence_leaves_two_pilots_who_have_hit_the_ship_as_its_odds_are_for_one_against_one() {
    // Second is 25 km away, off the line to Raider, and hits the ship just after Raider does, or not at all.
    let second_hits: Change = |game| {
        game.attackers.push("Second");
        game.ship.hull_damage += 26.0;
        game.tell_of_hit("26 from Second [TAG] - Cutting Laser - Hits");
    };
    for (tag, both) in [("one_hits", false), ("two_hit", true)] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.players.push(("Second", [500_000.0, 25_000.0, 0.0], [0.0; 3]));
        if both {
            game.later.push((0.0, second_hits));
        }
        let log = watch_fight(&mut game, tag, 3_600, 20).await;
        let shots = &game.gun.as_ref().unwrap().shots;
        assert_eq!(shots.is_empty(), both, "{tag}: {shots:?}");
        let why = "2 pilots have hit the ship, and the duel policy's odds are for one against one";
        let gates = named(&log, "duel_gate");
        assert_eq!(gates.iter().any(|gate| gate["reason"] == why && gate["gate_pass"] == false), both, "{tag}: {gates:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_fight_takes_the_lock_of_a_stranger_for_an_attack_and_waits_for_a_hit_from_a_mate() {
    let locks: Change = |game| game.attackers = vec!["Raider"];
    for (tag, tribe, comes, fights) in [
        ("stranger_locks", None, locks, true),
        ("mate_locks", Some(vec!["Raider"]), locks, false),
        ("mate_hits", Some(vec!["Raider"]), RAIDER_HITS, true),
    ] {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        game.tribe = tribe;
        game.later = vec![(2.0, comes)];
        watch_fight_by(&mut game, tag, "fight", 0.40, 3_600, 30, None).await;
        let shots = &game.gun.as_ref().unwrap().shots;
        assert_eq!(!shots.is_empty(), fights, "{tag}: {shots:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_gun_goes_off_again_a_while_after_no_player_could_attack() {
    let mut game = gun_off(f64::INFINITY);
    let gone: Change = |game| game.players.clear();
    game.later = vec![(10.0, gone)];
    let log = watch_fight(&mut game, "gun_goes_off", 3_600, 60).await;
    let switches: Vec<_> = named(&log, "gun_power").iter().map(|switch| switch["online"].clone()).collect();
    assert_eq!(switches, [json!(true), json!(false)]);
    let gun = game.gun.as_ref().unwrap();
    assert!((40.0..52.0).contains(&gun.offline_s), "offline after {:.1} s", gun.offline_s);
}

#[tokio::test(start_paused = true)]
async fn every_gun_goes_off_once_the_ship_has_rested_and_those_come_on_again_together_for_a_player() {
    // Two Railguns that the pilot has left on, while the ship rests with nobody near it, until Raider comes at 330 s.
    let mut game = gun_off(f64::INFINITY);
    game.gun.as_mut().unwrap().online_s = 0.0;
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: 0.0, loaded: 20, ..Gun::default() });
    game.players.clear();
    let comes: Change = |game| {
        for gun in [&game.gun, &game.second_gun] {
            let offline_s = gun.as_ref().unwrap().offline_s;
            assert!((300.0..312.0).contains(&offline_s), "offline after {offline_s:.1} s");
        }
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
    };
    game.later = vec![(330.0, comes)];
    let log = watch_fight(&mut game, "guns_rest", 3_600, 345).await;
    let switches = named(&log, "gun_power");
    let told: Vec<_> = switches.iter().map(|switch| (&switch["online"], &switch["guns"], switch["reason"].as_str().unwrap())).collect();
    let rested = "the ship has rested for 5 min with nobody who could attack it";
    let comes = r#""Raider" 22.0 km away could attack the ship"#;
    assert_eq!(told, [(&json!(false), &json!(2), rested), (&json!(true), &json!(2), comes)], "{switches:?}");
    for gun in [&game.gun, &game.second_gun] {
        let gun = gun.as_ref().unwrap();
        assert!((330.0..334.0).contains(&gun.online_s) && gun.offline_s.is_infinite(), "online after {:.1} s", gun.online_s);
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_with_a_drill_to_fly_switches_on_the_guns_that_are_off() {
    let mut game = gun_off(f64::INFINITY);
    game.players.clear();
    game.second_gun = Some(Gun { id: SECOND_RAILGUN_ID, online_s: f64::INFINITY, loaded: 20, ..Gun::default() });
    let mission = json!([{"do": "wait", "seconds": 20}, {"do": "kite_drill", "max_shots": 2}]).to_string();
    let log = watch_fight_by(&mut game, "drill_guns", "defend", 0.05, 3_600, 10, Some(&mission)).await;
    let switches = named(&log, "gun_power");
    let first = switches.first().map(|switch| (&switch["online"], &switch["guns"], switch["reason"].as_str().unwrap()));
    assert_eq!(first, Some((&json!(true), &json!(2), "a mission flies a drill")), "{switches:?}");
    for gun in [&game.gun, &game.second_gun] {
        let online_s = gun.as_ref().unwrap().online_s;
        assert!(online_s < 5.0, "online after {online_s:.1} s");
    }
}

#[tokio::test(start_paused = true)]
async fn the_gun_stays_off_unloaded_short_of_power_or_when_the_ship_leaves() {
    for (tag, why) in [
        ("unloaded", Some("it holds no charges")),
        ("short_of_power", Some("it needs 2.61 MW, and 0.00 of the generator's 2.00 MW are in use")),
        ("leave", None),
    ] {
        let mut game = gun_off(f64::INFINITY);
        match tag {
            "unloaded" => game.gun.as_mut().unwrap().loaded = 0,
            "short_of_power" => game.generator_mw = 2.0,
            _ => {}
        }
        let rule = if tag == "leave" { "leave" } else { "defend" };
        let log = watch_fight_by(&mut game, tag, rule, 0.05, 3_600, 30, None).await;
        assert!(named(&log, "gun_power").is_empty() && game.gun.as_ref().unwrap().online_s.is_infinite(), "{tag}");
        let held = named(&log, "gun_stays_off");
        let told = held.iter().map(|held| held["reason"].as_str().unwrap()).collect::<Vec<_>>();
        assert_eq!(told.len(), usize::from(why.is_some()), "{tag}: {told:?}");
        assert!(why.is_none_or(|why| told[0].ends_with(why)), "{tag}: {told:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_leaves_a_gun_that_reaches_it_from_beyond_25_km() {
    const KNOWN: &str = r#"{
        "pilots": {"Gunner": {"Long Gun": 2}},
        "weapons": {"Long Gun": {"range_m": 40000, "damage_by_s": [600, 600, 1200]}}
    }"#;
    let beside = temp_dir("long_gun");
    std::fs::write(beside.join("overlay.toml"), "avoid_pilots = []\n").unwrap();
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
    game.players = vec![("Gunner", [500_000.0, 0.0, 30_000.0], [0.0; 3])];
    let weapons = beside.join(crate::overlay::WEAPONS_FILE);
    game.then = Some((5.0, Box::new(move || std::fs::write(weapons, KNOWN).unwrap())));
    let overlay_path = Some(beside.join("overlay.toml"));
    let (_, log) = watch_game_with(&mut game, "gunner", 60, None, overlay_path).await;
    let _ = std::fs::remove_dir_all(&beside);
    let left = norm(sub(game.position, game.players[0].1));
    assert!(left > 40_000.0, "stopped {left:.0} m from it: {:?}", named(&log, "contact"));
    assert_eq!(game.engaged.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_long_chain_of_loots_does_not_look_dead() {
    let here = [500_000.0, 0.0, 0.0];
    let names = ["a", "b", "c", "d", "e", "f"];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    let beside = |(name, i)| (name, "Spawn Container", add(here, [0.0, 300.0 * i, 0.0]));
    game.wrecks = names.into_iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).map(beside).collect();
    game.room_m3 = Some(70.0);
    let round = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false}]"#;
    let (_, log) = watch_game(&mut game, "chain_of_loots", 40, Some(round)).await;
    assert_eq!((named(&log, "mission_done").len(), &game.looted[..]), (1, &names[..]));
    assert_eq!(game.flown_from.len(), 0, "a chain without a flight in it");
    let goal = &named(&log, "mission_done")[0]["goal_id"];
    let so_far = |n| json!({"goal_id": goal, "wrecks": n, "feral_data": n});
    assert_eq!(named(&log, "wrecks_opened"), [1, 2, 3, 4, 5, 6].map(so_far));
}

const ROUNDS: &str = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false, "repeat": true}]"#;

#[tokio::test(start_paused = true)]
async fn a_round_that_repeats_leaves_the_ship_to_others_until_new_wrecks_are_due() {
    let here = [500_000.0, 0.0, 0.0];
    let wreck = |id, km: f64| (id, "Spawn Container", add(here, [0.0, 1_000.0 * km, 0.0]));
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    (game.wrecks, game.sealed) = (vec![wreck("first", 0.3), wreck("sealed", 0.6)], vec!["sealed"]);
    game.exchanges = vec![(100.0 * 60.0, vec![wreck("second", 0.3)])];
    let dir = temp_dir("rounds");
    put_on_stack(&dir, ROUNDS);
    let (state_path, copy) = (dir.join("daemon_state.json"), dir.join("after_the_round.json"));
    game.then = Some((15.0, Box::new(move || drop(std::fs::copy(state_path, copy)))));
    Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
    assert!(matches!(game.leases[..], [(_, true), (_, false)]), "{:?}", game.leases);
    let saved = std::fs::read_to_string(dir.join("after_the_round.json")).unwrap();
    assert!(saved.contains("due_ms"), "a crash would bring the next round forward: {saved}");

    // Another mission flies meanwhile, and a restart does not bring the next round forward.
    let flight = r#"[{"do": "travel", "point": [503000, 0, 0], "gap": 100}]"#;
    put_all_on_stack(&dir, &[("flight", ROUNDS), ("trip", flight)]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    assert_eq!(named(&log, "mission_done"), [json!({"goal_id": "trip"})], "{:?}", named(&log, "goal_error"));
    assert_eq!((named(&log, "round_done").len(), &game.looted[..]), (1, &["first"][..]));

    // It finds only what it knows after 63 minutes, and what is new 40 minutes later.
    for (until_min, looted) in [(62.5, vec!["first"]), (101.0, vec!["first"]), (102.5, vec!["first", "second"])] {
        game.pass(until_min * 60.0 - game.time_s).await;
        Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        assert_eq!(game.looted, looted, "after {until_min} min");
    }
    put_all_on_stack(&dir, &[("trip", flight)]);
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let rounds = named(&log, "round_done");
    assert_eq!(rounds.len(), 3, "{rounds:?}");
    for (round, (new_wrecks, pace_s)) in rounds.iter().zip([(2, 63.0 * 60.0), (0, 40.0 * 60.0), (1, 63.0 * 60.0)]) {
        // The time goes by the start of a round, and each took some seconds.
        let took_s = pace_s - round["next_in_s"].as_f64().unwrap();
        assert_eq!((&round["found"]["new_wrecks"], (1.0..30.0).contains(&took_s)), (&json!(new_wrecks), true), "{round}");
    }
    assert_eq!((named(&log, "goal_removed").len(), state.goals), (1, vec![]));
}

/// The wrecks beside the ship go, and the events tell of it.
fn wrecks_go(game: &mut LeapGame) {
    for (id, ..) in std::mem::take(&mut game.wrecks) {
        game.signals.ingest(&json!({"event": "object_removed", "payload": {"ball_id": id}}), None);
    }
}

/// The wrecks of the first, second or third hour come, and the events tell of it.
fn new_wrecks_come(game: &mut LeapGame) {
    let hour = (game.time_s / 3_600.0) as usize;
    for (at, id) in [["a1", "a2"], ["b1", "b2"], ["c1", "c2"]][hour].into_iter().enumerate() {
        game.wrecks.push((id, "Spawn Container", add(game.position, [0.0, 300.0, 300.0 * at as f64])));
        let what = json!({"ball_id": id, "item_id": 5_000_000_010 + 10 * hour + at, "group_name": "Spawn Container"});
        game.signals.ingest(&json!({"event": "object_added", "payload": what}), None);
    }
}

#[tokio::test(start_paused = true)]
async fn rounds_that_repeat_go_when_the_wrecks_are_exchanged() {
    const MIN: f64 = 60.0;
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    // The game exchanges the wrecks every 66 minutes, and no event tells of the last time.
    let come_and_go = [(0.0, 60.0), (60.1, 126.0), (126.1, 1_000.0)];
    let changes = come_and_go.map(|(come, go)| [(come * MIN, new_wrecks_come as _), (go * MIN, wrecks_go as _)]);
    game.later = changes.concat();
    game.exchanges = vec![(192.0 * MIN, vec![("d1", "Spawn Container", add(here, [0.0, 300.0, 0.0]))])];
    let dir = temp_dir("exchanges");
    put_on_stack(&dir, ROUNDS);
    for (until_min, looted) in [
        (0.0, "a1 a2"),
        (59.0, "a1 a2"),
        // The next round would be due at 63 and at 123 minutes, but the wrecks have gone already.
        (60.5, "a1 a2 b1 b2"),
        (126.5, "a1 a2 b1 b2 c1 c2"),
        (191.0, "a1 a2 b1 b2 c1 c2"),
        (192.1, "a1 a2 b1 b2 c1 c2 d1"),
    ] {
        game.pass(until_min * MIN - game.time_s).await;
        Box::pin(watch_session(&mut game, &dir, 45, None)).await.unwrap();
        assert_eq!(game.looted.join(" "), looted, "after {until_min} min");
    }
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 2, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let told = named(&log, "wreck_exchange");
    assert_eq!(told.iter().map(|told| &told["every_s"]).collect::<Vec<_>>(), [&json!(null), &json!(3_960)]);
    let clock = state.wreck_clock.as_ref().unwrap();
    assert_eq!(json!([clock.last_ms, clock.solar_system_id]), json!([told[1]["at_ms"], told[1]["solar_system_id"]]));
    let next = state.goals[0].next_round().unwrap();
    assert_eq!(next.due_ms, clock.last_ms + 2 * clock.every_ms.unwrap());
}

/// The atlas remembers the wreck fields for all rounds, and which of them the ship has emptied.
#[tokio::test(start_paused = true)]
async fn a_round_without_lookouts_learns_where_the_wrecks_are_and_waits_for_new_ones() {
    const MIN: f64 = 60.0;
    let (here, north, south) = ([500_000.0, 0.0, 0.0], [40.0e9, 0.0, 0.0], [128.0e9, 0.0, 0.0]);
    let mut game = LeapGame::new(here, north, 72.0);
    (game.sunny_k, game.fuel_kg) = (200.0, 5_000.0);
    let changes: [(f64, Change); 3] = [(0.0, new_wrecks_come), (60.0 * MIN, wrecks_go), (60.1 * MIN, new_wrecks_come)];
    game.later = changes.to_vec();
    game.exchanges = vec![(69.0 * MIN, vec![("north", "Spawn Container", north), ("south", "Spawn Container", south)])];
    let dir = temp_dir("learned_fields");
    // What others have seen: one field that is full, one that they have just emptied, and one that they emptied before
    // the last exchange.
    let start_ms = now_ms();
    let field = |name: &str, place, emptied_min: u64| {
        let emptied_ms = if emptied_min == 0 { 0 } else { start_ms + emptied_min * 60_000 };
        WreckField { name: name.into(), places: vec![place], wrecks: 3.0, exchanges: 1.0, emptied_ms }
    };
    let table = |fields: &[WreckField]| {
        let mut table = Atlas::default();
        table.system_mut(SYS_A).wreck_fields = fields.to_vec();
        table.save(&dir.join("wreck-fields.json")).unwrap();
    };
    // Another mission each time, so that its round goes at once, but for the first one, whose next round waits for the
    // exchange. All wrecks here stand at one place: so many after so many exchanges.
    for (room, until_min, looted, wrecks, exchanges, visits) in [
        (20, 0.0, "a1 a2", 2.0, 1.0, 1),
        (21, 10.0, "a1 a2", 2.0, 1.0, 1),
        (20, 59.9, "a1 a2 b1 b2", 4.0, 2.0, 2),
        (22, 70.0, "a1 a2 b1 b2 north", 4.0, 2.0, 3),
        (23, 76.0, "a1 a2 b1 b2 north", 4.0, 2.0, 3),
        (24, 80.0, "a1 a2 b1 b2 north south", 4.0, 2.0, 4),
    ] {
        match room {
            22 => table(&[field("North", north, 0), field("South", south, 69)]),
            24 => {
                table(&[field("South", south, 55)]);
                // The daemon has started again, and knows of that exchange only by what it has saved.
                game.signals = Arc::default();
            }
            _ => {}
        }
        game.pass(until_min * MIN - game.time_s).await;
        let round = json!([{"do": "wreck_round", "room": room, "refuel": false, "return_to": here, "repeat": true}]);
        put_all_on_stack(&dir, &[(&format!("round_{room}"), round.to_string())]);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 150, None)).await.unwrap();
        assert_eq!(game.looted.join(" "), looted, "after {until_min} min: {:?}", named(&log, "goal_error"));
        let atlas = Atlas::load(&dir.join("atlas.json")).unwrap();
        let known = &atlas.system(SYS_A).unwrap().wreck_fields;
        let (own, chosen) = (&known[0], named(&log, "wreck_field").len());
        assert_eq!((own.places.len(), own.wrecks, own.exchanges), (1, wrecks, exchanges), "after {until_min} min");
        assert_eq!((chosen, known.len()), (visits, visits.max(2) - 1), "after {until_min} min");
        assert!(norm(sub(game.position, here)) < 700.0, "at {:?}", game.position);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a round has seen after an exchange that came on its way is new to the atlas.
#[tokio::test(start_paused = true)]
async fn the_atlas_counts_an_exchange_that_came_during_a_round() {
    let (dir, mut config) = in_folder("exchange_on_the_way");
    config.atlas_path = Some(dir.join("atlas.json"));
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    let visit = |wrecks| WreckVisit { at: here, at_ms: now_ms(), wrecks: Some(wrecks) };
    new_wrecks_come(&mut game);
    game.pass(3_000.0).await;
    let first = visit(vec![here]);
    game.pass(595.0).await;
    let nothing_new = visit(vec![]);
    game.pass(1.0).await;
    wrecks_go(&mut game);
    game.pass(5.0).await;
    new_wrecks_come(&mut game);
    game.pass(60.0).await;
    let mut session = begin(&mut game, &config, &LocalOverlay::default()).await;
    session.record_wrecks(&[first, nothing_new, visit(vec![here])], SYS_A);
    let known = || {
        let atlas = Atlas::load(&dir.join("atlas.json")).unwrap();
        let fields = &atlas.system(SYS_A).unwrap().wreck_fields;
        fields.iter().map(|field| (field.wrecks, field.exchanges)).collect::<Vec<_>>()
    };
    assert_eq!(known(), [(2.0, 2.0)]);

    // Where no clock is known, every third visit after 20 minutes finds others. That of another system tells nothing.
    session.state.wreck_clock.as_mut().unwrap().solar_system_id = SYS_B;
    session.record_wrecks(&[WreckVisit { at_ms: now_ms() + 20 * 60_000, ..visit(vec![here]) }], SYS_A);
    let known = known();
    assert!(known.len() == 1 && (known[0].1 - 2.3).abs() < 0.02, "{known:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The next round belongs to what the mission says, and not to its name on the stack.
#[tokio::test(start_paused = true)]
async fn a_mission_that_comes_back_to_the_stack_waits_until_its_next_round_is_due() {
    let after_a_wait = &ROUNDS.replacen('[', r#"[{"do": "wait", "seconds": 2}, "#, 1);
    let with_more_room = &ROUNDS.replace(r#""repeat""#, r#""room": 41, "repeat""#);
    // The mission, what comes back and under which name, whether the stack was empty in between, how many minutes later that
    // is, and the rounds by then.
    for (tag, mission, back, id, was_empty, after_min, rounds) in [
        ("same_name", ROUNDS, ROUNDS, "flight", true, 5.0, 1),
        ("another_name", after_a_wait, after_a_wait, "again", true, 5.0, 1),
        ("another_name_at_once", ROUNDS, ROUNDS, "again", false, 5.0, 1),
        ("when_due", ROUNDS, ROUNDS, "again", true, 63.0, 2),
        ("another_mission", ROUNDS, with_more_room, "again", true, 5.0, 2),
        ("another_system", ROUNDS, ROUNDS, "again", true, 5.0, 2),
    ] {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.wrecks = vec![("first", "Spawn Container", add(here, [0.0, 300.0, 0.0]))];
        let dir = temp_dir(tag);
        put_on_stack(&dir, mission);
        Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        if was_empty {
            put_all_on_stack::<&str>(&dir, &[]);
            Box::pin(watch_session(&mut game, &dir, 3, None)).await.unwrap();
        }
        game.pass(after_min * 60.0).await;
        if tag == "another_system" {
            game.ship.solar_system_id += 1;
        }
        put_all_on_stack(&dir, &[(id, back)]);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(named(&log, "round_done").len(), rounds, "{tag}: {log:#?}");
        assert_eq!((state.goals.len(), state.goals[0].next_round().is_some()), (1, true), "{tag}: {state:?}");
        // The memory of a round is of no use once the next one is due.
        assert_eq!(state.next_rounds.len(), usize::from(after_min < 60.0), "{tag}: {state:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_that_fails_brings_the_ship_home_and_flies_again_when_the_next_is_due() {
    let home = [500_000.0, 0.0, 0.0];
    let garden = [128.0e9, 0.0, 0.0];
    let lookout = json!({"point": garden, "beacons": [add(garden, [0.0, 90_000.0, 0.0])]});
    let round = json!([{
        "do": "wreck_round", "refuel": false, "repeat": true, "return_to": home, "lookouts": [lookout]
    }]);
    let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
    let attack = || vec![(150.0, 300.0)];
    let pursuit = vec![(150.0, 300.0), (152.5, 100.0), (155.0, 100.0), (157.5, 100.0)];
    for (tag, hits, is_home_shut, visited, errors) in [
        ("attacked", attack(), false, &["first", "second"][..], &["displaced by escape"][..]),
        // Again and again, also while it turns for its cast home.
        ("pursued", pursuit, false, &["first", "second"], &["displaced by escape"]),
        ("home_shut", attack(), true, &["first", "second"], &["displaced by escape", "unreachable"]),
        ("no_scanner", vec![], false, &[], &["missing module \"Directional Scanner\""]),
    ] {
        let mut game = LeapGame::new(home, garden, 72.0);
        (game.fuel_kg, game.hits, game.later) = (5_000.0, hits, strong_raiders_come(149.0));
        game.wrecks = vec![wreck("first", 100.0), wreck("second", 200.0), wreck("third", 300.0)];
        game.cover = is_home_shut.then_some((home, 80_000.0));
        if visited.is_empty() {
            game.strip();
        }
        let dir = temp_dir(&format!("rounds_{tag}"));
        let hooked = dir.join("hooked");
        #[cfg(unix)]
        std::fs::write(dir.join("hook"), format!("not_home=tee -a {}", hooked.display())).unwrap();
        put_on_stack(&dir, &round.to_string());
        let start_ms = now_ms();
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 150, None)).await.unwrap();
        let done = named(&log, "round_done");
        let [done] = &done[..] else { panic!("{tag}: {done:?} {:?}", named(&log, "arbiter")) };
        let found = &done["found"];
        assert_eq!((&found["visited"], &found["returned"]), (&json!(visited), &json!(!is_home_shut)), "{tag}: {done}");
        let told: Vec<_> = found["errors"].as_array().unwrap().iter().map(|why| why.as_str().unwrap()).collect();
        let are_told = told.iter().zip(errors).all(|(told, why)| told.contains(why));
        assert!(told.len() == errors.len() && are_told, "{tag}: {told:?}");
        assert_eq!(norm(sub(game.position, home)) < 700.0, !is_home_shut, "{tag}: at {:?}", game.position);
        assert_eq!((state.goals.len(), named(&log, "goal_failed").len()), (1, 0), "{tag}");
        let status = crate::daemon::read_daemon_status(&dir.join("daemon.status.json")).unwrap().unwrap();
        let not_home = named(&log, "not_home");
        let far_off = |what: &Value| (what["distance_m"].as_f64().unwrap() - norm(sub(game.position, home))).abs();
        assert_eq!(not_home.len(), usize::from(is_home_shut), "{tag}: {not_home:?}");
        assert!(not_home.iter().all(|what| far_off(what) < 1_000.0), "{tag}: {not_home:?}");
        assert_eq!(status.last_event.unwrap().starts_with("not_home: "), is_home_shut, "{tag}");
        assert_eq!(hooked.exists(), is_home_shut && cfg!(unix), "{tag}");
        // The next comes at its time, or sooner after one that met no new wrecks.
        let pace_min = if visited.is_empty() { 40.0 } else { 63.0 };
        let due_s = (state.goals[0].next_round().unwrap().due_ms - start_ms) as f64 / 1_000.0;
        assert!((0.0..10.0).contains(&(due_s - pace_min * 60.0)), "{tag}: due after {due_s} s");

        game.cover = None;
        game.fit_cast_gear();
        game.pass((pace_min + 1.0) * 60.0 - game.time_s).await;
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((named(&log, "round_done").len(), game.looted.last()), (2, Some(&"third")), "{tag}");
        assert!(norm(sub(game.position, home)) < 700.0, "{tag}: at {:?}", game.position);
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_for_which_the_ship_lacks_a_module_does_not_try_every_lookout() {
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    let mut modules = game.fitted();
    modules.retain(|module| module["type_name"] != "Gravity Sensor");
    game.mock.set_default("list_modules", json!({"modules": modules}));
    let lookouts = [128.0e9, 40.0e9].map(|x| json!({"point": [x, 0.0, 0.0]}));
    let round = json!([{"do": "wreck_round", "return_to": here, "lookouts": lookouts}]).to_string();
    let (state, log) = watch_game(&mut game, "no_sensor", 20, Some(&round)).await;
    let failed = named(&log, "goal_failed");
    assert!(failed.len() == 1 && failed[0].to_string().contains("missing module"), "{failed:?}");
    assert_eq!((named(&log, "lookout_left").len(), state.goals.len(), game.casts.len()), (0, 0, 0));
}

#[tokio::test(start_paused = true)]
async fn a_round_that_cannot_go_on_at_one_lookout_flies_to_the_next() {
    let home = [500_000.0, 0.0, 0.0];
    let (north, south) = ([128.0e9, 0.0, 0.0], [40.0e9, 0.0, 0.0]);
    let field = |name, at| json!({"name": name, "point": at, "beacons": [add(at, [0.0, 90_000.0, 0.0])]});
    let named_fields = json!([field("North", north), field("South", south)]);
    // The fields for a round that chooses, the first with the most wrecks.
    let known = |name: &str, places: Vec<Vec3>| {
        WreckField { name: name.into(), wrecks: places.len() as f64, places, exchanges: 1.0, emptied_ms: 0 }
    };
    let mut atlas = Atlas::default();
    let in_north = [100.0, 200.0, 300.0].map(|km: f64| add(north, [0.0, 0.0, 1_000.0 * km]));
    atlas.system_mut(SYS_A).wreck_fields = vec![known("South", vec![south]), known("North", in_north.to_vec())];
    let (attack, attacked, refused) = (|| vec![(150.0, 300.0)], "displaced by escape", "cast split refused");
    for (tag, lookouts, repeats, hits, reach_m, looted, why) in [
        // On its way to another wreck.
        ("attacked", &named_fields, true, attack(), 1.7e16, &["first", "next"][..], attacked),
        ("attacked_once", &named_fields, false, attack(), 1.7e16, &["first", "next"], attacked),
        ("attacked_in_a_choice", &Value::Null, true, attack(), 1.7e16, &["third", "next"], attacked),
        // Half way to the first field is too far as well.
        ("out_of_reach", &named_fields, true, vec![], 60.0e9, &["next"], refused),
        ("choice_out_of_reach", &Value::Null, true, vec![], 60.0e9, &["next"], refused),
    ] {
        let begin = || {
            let mut game = LeapGame::new(home, north, 72.0);
            (game.fuel_kg, game.hits, game.reach_m) = (5_000.0, hits.clone(), reach_m);
            game.later = strong_raiders_come(149.0);
            let wreck = |id, km: f64| (id, "Spawn Container", add(north, [0.0, 0.0, 1_000.0 * km]));
            game.wrecks = vec![wreck("first", 100.0), wreck("second", 200.0), wreck("third", 300.0)];
            game.wrecks.push(("next", "Spawn Container", south));
            game
        };
        let mut game = begin();
        let mut round = json!([{"do": "wreck_round", "refuel": false, "repeat": repeats, "return_to": home}]);
        if !lookouts.is_null() {
            round[0]["lookouts"] = lookouts.clone();
        }
        let dir = temp_dir(tag);
        atlas.save(&dir.join("atlas.json")).unwrap();
        put_on_stack(&dir, &round.to_string());
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(game.looted, looted, "{tag}: {:?}", named(&log, "goal_error"));
        let left = named(&log, "lookout_left");
        let is_told = left.len() == 1 && left[0]["reason"].as_str().unwrap().contains(why);
        assert!(is_told && left[0]["lookout"] == "North", "{tag}: {left:?}");
        assert!(norm(sub(game.position, home)) < 700.0, "{tag}: at {:?}", game.position);
        // A round that repeats stays on the stack, and one that does not is done.
        let ended = ["round_done", "mission_done", "goal_failed"].map(|name| named(&log, name).len());
        let expected = if repeats { ([1, 0, 0], 1) } else { ([0, 1, 0], 0) };
        assert_eq!((ended, state.goals.len()), expected, "{tag}");
        for done in named(&log, "round_done") {
            let found = &done["found"];
            let left_out = found["left_out"][0].as_str().unwrap();
            assert!(left_out.starts_with("North: ") && left_out.contains(why), "{tag}: {found}");
            assert_eq!((&found["returned"], &found["errors"]), (&json!(true), &Value::Null), "{tag}");
        }
        if !repeats {
            let mut game = begin();
            let report = run(&mut game, &round, RunOptions::default()).await.unwrap();
            let left_out = report.steps[0].detail["left_out"][0].as_str().unwrap();
            assert!(left_out.starts_with("North: ") && left_out.contains(why), "{left_out}");
            assert_eq!((&game.looted[..], report.escapes), (looted, 1));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_loots_on_while_raiders_shoot_who_could_not_kill_the_ship() {
    let here = [500_000.0, 0.0, 0.0];
    let at = |km: f64| add(here, [0.0, 0.0, 1_000.0 * km]);
    let four_mycenas: Change = |game| game.raiders = vec![("Frail Mycena", game.position, [0.0; 3]); 4];
    let an_armilla: Change = |game| {
        game.raiders = vec![("Armilla", add(game.position, [0.0, 2_000.0, 0.0]), [0.0; 3])];
        game.corruption = Some(Corruption::default());
    };
    let round = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false}]"#;
    for (tag, later, looted) in [
        ("weak_raiders", vec![(1.0, four_mycenas)], &["first", "beside", "farther"][..]),
        ("strong_raiders", strong_raiders_come(1.0), &["first"]),
        ("armilla", vec![(3.0, an_armilla)], &["first"]),
    ] {
        let mut game = LeapGame::new(here, at(1.0), 0.0);
        game.sunny_k = 200.0;
        let wrecks = [("first", 1.0), ("beside", 2.2), ("farther", 34.0)];
        game.wrecks = wrecks.map(|(id, km)| (id, "Spawn Container", at(km))).into();
        (game.hits, game.later) = ((1..30).map(|n| (3.0 * f64::from(n), 26.0)).collect(), later);
        let (_, log) = watch_game(&mut game, tag, 100, Some(round)).await;
        assert_eq!(game.looted, looted, "{tag}: {:?}", named(&log, "goal_error"));
        // They shoot from 3 s on, and are a reason to leave once the round is over.
        let from_s = told(&log, "mission_done").first().map_or(3.0, |done| done.1);
        let left_s: Vec<f64> = escapes(&log).iter().map(|span| span.start).collect();
        assert!(left_s.len() == 1 && (from_s..from_s + 4.0).contains(&left_s[0]), "{tag}: {left_s:?}, not from {from_s} s");
    }
}

/// When the unit that repairs the hull began each run.
fn repairs(game: &LeapGame) -> &[f64] {
    &game.repair_unit.as_ref().unwrap().runs
}

#[tokio::test(start_paused = true)]
async fn a_ship_at_rest_repairs_its_hull_and_gives_the_lease_back_after_each_run() {
    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 500.0);
    let (_, log) = watch_game(&mut game, "worn", 60, None).await;
    assert_eq!((repairs(&game).len(), game.hull_damage()), (2, 0.0), "{:?}", repairs(&game));
    let ordered = named(&log, "arbiter").iter().filter(|order| order["goal_id"] == "P1:repair").count();
    let held: Vec<bool> = game.leases.iter().map(|lease| lease.1).collect();
    assert_eq!((ordered, held), (2, vec![true, false, true, false]));

    // A ship at a dock does nothing about it, and `gmind run` does as much as the daemon.
    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 500.0);
    game.mock.set_default("get_dock_status", json!({"docked": true, "docking_mode": false}));
    watch_game(&mut game, "worn_docked", 60, None).await;
    assert!(repairs(&game).is_empty());

    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 500.0);
    run(&mut game, &json!([{"do": "wait", "seconds": 60}]), RunOptions::default()).await.unwrap();
    assert_eq!((repairs(&game).len(), game.hull_damage()), (2, 0.0));
}

/// Every run takes charge and fuel, also with a whole hull.
#[tokio::test(start_paused = true)]
async fn a_repair_unit_that_was_left_on_is_stopped_once_the_hull_is_whole() {
    for (tag, hull_damage, most_runs) in [("left_on", 0.0, 2), ("left_on_worn", 800.0, 4)] {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::left_on()), hull_damage);
        watch_game(&mut game, tag, 90, None).await;
        assert!(repairs(&game).len() <= most_runs && game.hull_damage() == 0.0, "{tag}: {:?}", repairs(&game));
        assert_eq!(game.calls["deactivate_module"], 1, "{tag}");
    }
    // A unit that has just ended its last run is none of these, whenever that is. The ship has the charge for it after so long.
    for charged_s in 1..=16 {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 100.0);
        game.capacitor_mj = 225.0 - 2.0 * f64::from(charged_s);
        let (_, log) = watch_game(&mut game, &format!("charged_after_{charged_s}"), 40, None).await;
        let orders = named(&log, "arbiter").iter().filter(|order| order["goal_id"] == "P1:repair").count();
        assert_eq!((orders, game.hull_damage()), (1, 0.0), "charged after {charged_s} s: {:?}", repairs(&game));
    }
}

/// The client would hold the order back until that one is answered, and the daemon would not look meanwhile.
#[tokio::test(start_paused = true)]
async fn a_repair_waits_for_the_answer_of_a_machine_and_of_a_refuelling() {
    let printer: fn(&mut LeapGame) = |game| game.printer.borrow_mut().job_s = Some(60.0);
    let print = prints(1);
    // The ship gets the charge for a run while the printer keeps the client busy. It has it from the start when it refuels,
    // which has the hull repaired by itself before it begins.
    for (tag, prepare, mission, charge_mj, from_s) in [
        ("worn_prints", printer, Some(&print[..]), 215.0, 11.0),
        ("worn_refuels", run_low_on_fuel, None, 250.0, 0.0),
    ] {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.ship.hull_damage) = (Some(RepairUnit::default()), 100.0);
        (game.hold_slow_s, game.capacitor_mj) = (10.0, charge_mj);
        prepare(&mut game);
        watch_game(&mut game, tag, 20, mission).await;
        assert!(repairs(&game).len() == 1 && repairs(&game)[0] > from_s, "{tag}: {:?}", repairs(&game));
        assert!(game.time_s < 21.0, "{tag}: 20 ticks took {:.1} s", game.time_s);
    }

    // So does the order to stop a unit that was left on, which is due after 16 s.
    let (mut game, _) = game_at_rest();
    (game.repair_unit, game.hold_slow_s) = (Some(RepairUnit::left_on()), 18.0);
    printer(&mut game);
    watch_game(&mut game, "left_on_prints", 20, Some(&print)).await;
    assert!(game.time_s < 21.0, "20 ticks took {:.1} s", game.time_s);
}

#[tokio::test(start_paused = true)]
async fn a_round_repairs_the_hull_under_fire_on_its_way() {
    let here = [500_000.0, 0.0, 0.0];
    let at = |km: f64| add(here, [0.0, 0.0, 1_000.0 * km]);
    let mut game = LeapGame::new(here, at(1.0), 0.0);
    (game.sunny_k, game.repair_unit, game.ship.hull_damage) = (200.0, Some(RepairUnit::default()), 600.0);
    game.wrecks = [("first", 1.0), ("beside", 2.2), ("farther", 34.0)].map(|(id, km)| (id, "Spawn Container", at(km))).into();
    game.later = vec![(1.0, |game| game.raiders = vec![("Frail Mycena", game.position, [0.0; 3]); 4])];
    game.hits = (1..15).map(|n| (3.0 * f64::from(n), 26.0)).collect();
    let round = r#"[{"do": "wreck_round", "lookouts": [], "refuel": false}]"#;
    let (_, log) = watch_game(&mut game, "worn_round", 100, Some(round)).await;
    let ends_s = told(&log, "mission_done")[0].1;
    let on_the_way = repairs(&game).iter().filter(|at| (2.0..ends_s).contains(*at)).count();
    assert!(game.looted.len() == 3 && on_the_way >= 2, "{:?} looted until {ends_s} s, {:?}", game.looted, repairs(&game));
}

/// With 1,600 hull points left, four Wrights would destroy the ship with a chance of 52%, and hardly ever when a run of
/// the unit gives points back meanwhile. A Leap would leave it longer in their reach.
#[tokio::test(start_paused = true)]
async fn a_ship_with_a_repair_unit_stays_beside_raiders_who_could_destroy_one_without() {
    let here = [500_000.0, 0.0, 0.0];
    for (step, casts_away) in [("loot_nearby", 1), ("wreck_round", 0)] {
        for has_unit in [true, false] {
            let tag = format!("{step}_{has_unit}");
            // Out of reach, so that the ship has to fly there.
            let wreck = add(here, [0.0, 0.0, 3_300.0]);
            let mut game = LeapGame::new(here, wreck, 0.0);
            (game.sunny_k, game.ship.hull_damage) = (200.0, 500.0);
            game.repair_unit = has_unit.then(RepairUnit::default);
            game.fit_cast_gear();
            game.wrecks = vec![("wreck", "Wreck", wreck)];
            game.raiders = vec![("Wright", add(here, [0.0, 1_000.0, 0.0]), [0.0; 3]); 4];
            let (_, log) = watch_game(&mut game, &tag, 60, Some(&json!([{"do": step}]).to_string())).await;
            let found = (game.looted.len(), game.casts.len());
            let expected = if has_unit { (1, 0) } else { (0, casts_away) };
            assert_eq!(found, expected, "{tag}: {:?}", named(&log, "goal_failed"));
        }
    }
}

/// An escape keeps other orders to the ship back, but not this one, which is answered at once.
#[tokio::test(start_paused = true)]
async fn an_escape_repairs_the_hull_but_for_its_leap() {
    let fled = async |tag: &str, hits: Vec<(f64, f64)>, prepare: fn(&mut LeapGame)| {
        let (mut game, _) = game_at_rest();
        (game.repair_unit, game.hits) = (Some(RepairUnit::default()), hits);
        game.raiders = vec![("Frail Mycena", add(game.position, [0.0, -20_000.0, 0.0]), [0.0; 3])];
        prepare(&mut game);
        let (_, log) = watch_game(&mut game, tag, 90, None).await;
        (game, escapes(&log).remove(0))
    };
    // The hit that hurts it comes as soon as it Leaps.
    fn hurt(game: &mut LeapGame) {
        match game.leaping() {
            true => game.ship.hull_damage += 100.0,
            false => game.later.push((game.time_s + 0.1, hurt)),
        }
    }
    let (game, _) = fled("worn_leaps", vec![(5.0, 0.4)], |game| game.later = vec![(5.0, hurt)]).await;
    assert!(repairs(&game).len() == 1 && repairs(&game)[0] > game.released[0].0, "{:?}", repairs(&game));

    // Without a Leap it is shot at until the end.
    let shots = (0..45).map(|n| (5.0 + 2.0 * f64::from(n), 20.0)).collect();
    let (game, escape) = fled("worn_flies", shots, LeapGame::strip).await;
    let meanwhile = repairs(&game).iter().filter(|at| escape.contains(at)).count();
    assert!(meanwhile > 2, "{:?} in {escape:?}", repairs(&game));
}

#[tokio::test(start_paused = true)]
async fn a_round_goes_on_where_it_was_after_players_came_by_who_did_nothing() {
    let home = [500_000.0, 0.0, 0.0];
    let (north, south) = ([128.0e9, 0.0, 0.0], [40.0e9, 0.0, 0.0]);
    let place = |km: f64| add(north, [0.0, 0.0, 1_000.0 * km]);
    let mut game = LeapGame::new(home, north, 72.0);
    game.fuel_kg = 5_000.0;
    // Wherever the ship gets away to, the way to one of the last two does not lead past the players.
    let wrecks = [("first", 100.0), ("second", 200.0), ("third", 300.0), ("fourth", -150.0)];
    game.wrecks = wrecks.map(|(id, km)| (id, "Spawn Container", place(km))).into();
    game.wrecks.push(("next", "Spawn Container", south));
    // They pass the second wreck after 120 s.
    let coming = add(place(200.0), [3_000.0, 0.0, 500.0 * 120.0]);
    game.players = ["One", "Two", "Three"].map(|name| (name, coming, [0.0, 0.0, -500.0])).into();
    let lookouts = [north, south].map(|at| json!({"point": at, "beacons": [add(at, [0.0, 90_000.0, 0.0])]}));
    let round = json!([
        {"do": "wreck_round", "refuel": false, "repeat": true, "return_to": home, "lookouts": lookouts}
    ]);
    let (_, log) = watch_game(&mut game, "came_by", 400, Some(&round.to_string())).await;
    let is_interrupted = !named(&log, "goal_error").is_empty() && !escapes(&log).is_empty();
    assert!(is_interrupted, "{:?}", named(&log, "goal_error"));
    let done = named(&log, "round_done");
    let ended = [done.len(), named(&log, "goal_failed").len(), named(&log, "lookout_left").len()];
    let went_on = game.looted.len() > 2 && game.looted.last() == Some(&"next");
    assert!(went_on && ended == [1, 0, 0], "{:?}, {ended:?}: {done:?}", game.looted);
}

/// A ship with a processor, and a round through three fields. Each has two wrecks a Leap apart, with so much Debris each.
fn round_with_debris(a_wreck: u64) -> (LeapGame, Value) {
    let home = [500_000.0, 0.0, 0.0];
    let fields = [128.0e9, 40.0e9, 200.0e9].map(|x| [x, 0.0, 0.0]);
    let mut game = LeapGame::new(home, fields[0], 72.0);
    game.fuel_kg = 5_000.0;
    let ids = [["a1", "a2"], ["b1", "b2"], ["c1", "c2"]];
    let wrecks = fields.iter().zip(ids).flat_map(|(at, ids)| {
        ids.into_iter().zip([1.0e3, 60.0e3]).map(|(id, m)| (id, "Spawn Container", add(*at, [0.0, 0.0, m])))
    });
    game.wrecks = wrecks.collect();
    game.refiner = Some(Refiner { a_wreck, ..Refiner::default() });
    let lookouts = fields.map(|at| json!({"point": at, "beacons": [add(at, [0.0, 90_000.0, 0.0])]}));
    (game, json!([{"do": "wreck_round", "refuel": false, "return_to": home, "lookouts": lookouts}]))
}

/// What a ship did whenever its processor got an order, and the runs of each job, or 0 for one taken out.
fn refined(game: &LeapGame) -> Vec<(&'static str, u64)> {
    game.refiner.as_ref().unwrap().orders.iter().map(|&(_, does, runs)| (does, runs)).collect()
}

/// Whether it was given all orders at a time when nothing hurried.
fn refined_in_peace(game: &LeapGame) -> bool {
    refined(game).iter().all(|(does, _)| ["formation", "transit", "rest"].contains(does))
}

#[tokio::test(start_paused = true)]
async fn a_round_refines_its_debris_while_casts_take_the_ship_along_and_at_rest() {
    // Two wrecks bring 28 pieces, so a job is done within the cast that it begins in. Of 120 it takes a hundred.
    for (tag, aboard, a_wreck, jobs, left) in [
        ("some_debris", 0, 14, &[2, 3, 3][..], 4),
        ("much_debris", 0, 60, &[10, 10, 10, 6], 0),
        ("debris_aboard", 57, 0, &[5], 7),
    ] {
        let (mut game, mut round) = round_with_debris(a_wreck);
        game.refiner.as_mut().unwrap().debris = aboard;
        round[0]["repeat"] = json!(true);
        let (_, log) = watch_game(&mut game, tag, 160, Some(&round.to_string())).await;
        let orders = refined(&game);
        let refiner = game.refiner.as_ref().unwrap();
        assert_eq!((game.looted.len(), named(&log, "round_done").len()), (6, 1), "{tag}");
        let started: Vec<u64> = orders.iter().map(|order| order.1).filter(|runs| *runs > 0).collect();
        assert_eq!((&started[..], refiner.debris, refiner.job), (jobs, left, None), "{tag}: {orders:?}");
        assert_eq!(refiner.made, jobs.iter().sum::<u64>(), "{tag}: {orders:?}");
        assert!(orders[0].0 == "formation" && refined_in_peace(&game), "{tag}: {:?}", refiner.orders);
        let at_rest = orders.iter().filter(|order| order.0 == "rest").count();
        assert_eq!(at_rest > 0, a_wreck == 60, "{tag}: {orders:?}");
        // The log says whose orders these are.
        let own = named(&log, "arbiter").iter().filter(|order| order["goal_id"] == "P1:refine").count();
        assert_eq!((own, named(&log, "craft_refused").len()), (orders.len(), 0), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_refines_nothing_after_an_attack_until_a_cast_has_taken_the_ship_away() {
    let (mut game, round) = round_with_debris(14);
    watch_game(&mut game, "unharmed", 60, Some(&round.to_string())).await;
    let first_s = game.refiner.as_ref().unwrap().orders[0].0;
    let (mut game, round) = round_with_debris(14);
    // One that could not kill the ship, while it loots in the first field.
    game.raiders = vec![("Frail Mycena", add(game.wrecks[1].2, [0.0, 9_000.0, 0.0]), [0.0; 3])];
    game.hits = vec![(first_s - 40.0, 20.0)];
    let (_, log) = watch_game(&mut game, "harmed", 60, Some(&round.to_string())).await;
    assert_eq!((game.looted.len(), escapes(&log).len()), (6, 0), "{:?}", named(&log, "goal_error"));
    // The job that would have gone out as the next cast formed goes out right after its landing, while the game still has
    // the ship.
    let orders = &game.refiner.as_ref().unwrap().orders;
    assert!(orders[0].0 > first_s + 18.0 && refined_in_peace(&game), "not at {first_s} s: {orders:?}");
    let jobs: Vec<u64> = orders.iter().map(|order| order.2).filter(|runs| *runs > 0).collect();
    assert_eq!((orders[0].1, &jobs[..]), ("rest", &[2, 3, 3][..]), "{orders:?}");
}

#[tokio::test(start_paused = true)]
async fn a_ship_refines_while_it_recharges_for_a_leap_and_not_while_it_leaps() {
    let here = [500_000.0, 0.0, 0.0];
    for (capacitor_mj, jobs) in [(10.0, 1), (250.0, 0)] {
        let wreck = add(here, [0.0, 0.0, 60_000.0]);
        let mut game = LeapGame::new(here, wreck, 0.0);
        (game.capacitor_mj, game.wrecks) = (capacitor_mj, vec![("wreck", "Wreck", wreck)]);
        game.refiner = Some(Refiner { debris: 10, ..Refiner::default() });
        let steps = json!([{"do": "loot_nearby", "radius": 100_000}]);
        run(&mut game, &steps, RunOptions::default()).await.unwrap();
        let orders = refined(&game);
        assert_eq!((game.looted.len(), game.refiner.as_ref().unwrap().made), (1, jobs), "{capacitor_mj} MJ: {orders:?}");
        assert!(orders.iter().all(|order| order.0 == "flight"), "{capacitor_mj} MJ: {orders:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_refines_nothing_while_it_escapes() {
    let (mut game, _) = game_at_rest();
    game.refiner = Some(Refiner { debris: 5_000, ..Refiner::default() });
    (game.hits, game.later) = (vec![(100.0, 300.0)], strong_raiders_come(99.0));
    let (_, log) = watch_game(&mut game, "refines_and_escapes", 400, Some(ROUNDS)).await;
    let (escape, orders) = (escapes(&log).remove(0), &game.refiner.as_ref().unwrap().orders);
    // The look that ends it can order the next job.
    let over_s = escape.end - 1.0;
    let [before, meanwhile, after] = [0.0..escape.start, escape.start..over_s, over_s..f64::INFINITY]
        .map(|span| orders.iter().filter(|order| span.contains(&order.0)).count());
    assert!(before > 2 && meanwhile == 0 && after > 2, "{before}, {meanwhile}, {after} of {orders:?} in {escape:?}");
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_with_what_its_ship_has_refined_aboard() {
    const NO_ROOM: (&str, &str) = ("collect_output", "DestinationFull: free 2, required 14.3");
    for refuses in [None, Some(NO_ROOM)] {
        let (mut game, round) = round_with_debris(60);
        game.refiner.as_mut().unwrap().refuses = refuses;
        run(&mut game, &round, RunOptions::default()).await.unwrap();
        let refiner = game.refiner.as_ref().unwrap();
        // A job of ten runs takes longer than the cast home.
        let taken_out = refiner.orders.iter().filter(|order| order.2 == 0).count();
        let expected = if refuses.is_none() { (true, 30, 3) } else { (false, 0, 2) };
        assert_eq!((refiner.job.is_none(), refiner.made, taken_out), expected, "{:?}", refiner.orders);
        assert!(refined_in_peace(&game), "{refuses:?}: {:?}", refiner.orders);
    }
}

#[tokio::test(start_paused = true)]
async fn a_ship_that_may_not_refine_tries_it_ever_more_rarely() {
    const NOT_ALLOWED: &str = "This program is not allowed 'industry' (allowed: observe, nav, cargo, ship)";
    let (mut game, _) = game_at_rest();
    game.refiner = Some(Refiner { debris: 57, refuses: Some(("start_job", NOT_ALLOWED)), ..Refiner::default() });
    let (_, log) = watch_game(&mut game, "not_allowed", 600, Some(ROUNDS)).await;
    let tried_s: Vec<f64> = game.refiner.as_ref().unwrap().orders.iter().map(|order| order.0).collect();
    assert!((5..=6).contains(&tried_s.len()), "{tried_s:?}");
    let refused = named(&log, "craft_refused");
    assert!(refused.len() == tried_s.len() && refused[0]["error"].to_string().contains("not allowed"), "{refused:?}");
    // Others may act on the ship meanwhile.
    let held: Vec<bool> = game.leases.iter().map(|lease| lease.1).collect();
    assert_eq!((held.last(), held.len() >= 2 * tried_s.len()), (Some(&false), true), "{held:?}");
}

#[tokio::test(start_paused = true)]
async fn a_round_that_fails_in_the_sun_ends_in_shade_unless_it_has_a_way_home() {
    let here = [500_000.0, 0.0, 3_000.0];
    for (tag, home) in [("stranded", None), ("homeward", Some([500_000.0, 0.0, 9_000.0]))] {
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        // A sun that heats the ship too little for an escape.
        (game.rock, game.sun_k, game.sunny_k) = (Some(([500_000.0, 0.0, 0.0], 1_000.0)), 350.0, 200.0);
        game.strip();
        let round = json!([{
            "do": "wreck_round", "refuel": false, "repeat": true, "return_to": home,
            "lookouts": [{"point": here, "beacons": [add(here, [0.0, 0.0, 90_000.0])]}]
        }]);
        let (state, log) = watch_game(&mut game, tag, 90, Some(&round.to_string())).await;
        let found = &named(&log, "round_done")[0]["found"];
        assert_eq!((state.goals.len(), &found["returned"]), (1, &json!(home.is_some())), "{tag}: {found}");
        assert_eq!(found["errors"].as_array().unwrap().len(), 1, "{tag}: {found}");
        let at = game.position;
        assert!(home.map_or(game.shaded(), |home| norm(sub(at, home)) < 700.0), "{tag}: at {at:?}");
        let sought_shade = named(&log, "arbiter").iter().any(|won| won["goal_id"] == "P1:park");
        assert_eq!(sought_shade, home.is_none(), "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_that_rests_stays_on_the_stack_when_the_ship_has_to_escape() {
    let here = [500_000.0, 0.0, 0.0];
    for (away_m, hits, modes) in [
        (0.0, vec![(60.0, 300.0)], &["Rest", "Mission", "Rest", "Escape", "Rest"][..]),
        // The first hit interrupts the round.
        (5_000.0, vec![(10.0, 300.0), (200.0, 300.0)], &["Rest", "Mission", "Escape", "Rest", "Escape", "Rest"]),
    ] {
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        (game.wrecks, game.hits) = (vec![("first", "Spawn Container", add(here, [0.0, away_m, 0.0]))], hits);
        game.later = strong_raiders_come(9.0);
        let dir = temp_dir("rounds_escape");
        put_on_stack(&dir, ROUNDS);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 300, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let entered: Vec<_> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
        assert_eq!(entered, modes);
        let rounds = named(&log, "round_done");
        assert_eq!((rounds.len(), named(&log, "goal_failed").len(), state.goals.len()), (1, 0, 1), "{rounds:?}");
        assert_eq!(rounds[0]["found"]["errors"].is_array(), away_m > 0.0, "{rounds:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_round_that_repeats_does_not_take_the_ship_from_a_mission_that_waits() {
    let here = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, [0.0; 3], 0.0);
    (game.printer.borrow_mut().job_s, game.wrecks) = (Some(30.0), vec![("first", "Spawn Container", here)]);
    let print = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5});
    let mission = json!([print, {"do": "travel", "point": [503000, 0, 0], "gap": 100}]).to_string();
    let dir = temp_dir("rounds_wait");
    put_all_on_stack(&dir, &[("trip", mission.as_str()), ("rounds", ROUNDS)]);
    let (_, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let order: Vec<_> = log.iter().filter_map(|r| r["name"].as_str().filter(|n| n.ends_with("_done"))).collect();
    assert_eq!(order, ["mission_done", "round_done"], "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_round_that_repeats_waits_while_the_ship_is_in_another_system() {
    let gate = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
    game.gate = Some((gate, 18_200.0));
    game.wrecks = vec![("first", "Spawn Container", [520_000.0, 0.0, 300.0])];
    let dir = temp_dir("rounds_elsewhere");
    put_all_on_stack(&dir, &[("rounds", ROUNDS), ("trip", r#"[{"do": "jump", "gate_to": "SYS-B"}]"#)]);
    Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    assert_eq!((&game.looted[..], game.jump_stage()), (&["first"][..], 4));
    game.pass(70.0 * 60.0).await;
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 10, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((named(&log, "round_done").len(), state.goals.len()), (1, 1), "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn the_daemon_casts_to_the_far_gate_of_a_jump() {
    let gate = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new([500_000.0, 0.0, 2.0e9], gate, 140.0);
    game.gate = Some((gate, 18_200.0));
    let (_, log) = watch_game(&mut game, "far_jump", 150, Some(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#)).await;
    let told = ["mission_done", "goal_failed", "goal_error"].map(|name| named(&log, name).len());
    assert_eq!((told, game.casts.len(), game.jump_stage()), ([1, 0, 0], 1, 4), "{:?}", named(&log, "arbiter"));
}

#[tokio::test(start_paused = true)]
async fn a_call_that_stays_open_is_named_and_one_without_an_answer_ends_the_session() {
    let gate = [500_000.0, 0.0, 0.0];
    let mission = r#"[{"do": "jump", "gate_to": "SYS-B"}]"#;
    for (tag, mute_s) in [("held_jump", f64::INFINITY), ("no_answer", 20.0)] {
        let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.gate_loads_s = [30.0].into();
        game.mute_s = mute_s;
        let dir = temp_dir(tag);
        put_on_stack(&dir, mission);
        let ended = Box::pin(watch_session(&mut game, &dir, 60, None)).await;
        let log = decisions(&dir.join("watch.ndjson"));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(named(&log, "slow_answer")[1], json!({"calls": ["jump"], "waited_s": 4}), "{tag}");
        match ended {
            Ok(_) => assert_eq!((tag, named(&log, "mission_done").len()), ("held_jump", 1)),
            Err(err) => {
                assert_eq!((tag, format!("{err:#}").contains("no answer")), ("no_answer", true), "{err:#}");
                assert!(game.time_s < 20.0 + 45.0 + 15.0, "ended after {:.0} s", game.time_s);
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_jump_neither_ends_the_session_nor_counts_as_strain_to_escape() {
    let gate = [500_000.0, 0.0, 0.0];
    // The game has also been seen to hang for minutes while it loads a system.
    for (hangs_s, ticks) in [(0.0, 25), (60.0, 85)] {
        let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.call("jump", json!({"ball_id": "7001"})).await.unwrap();
        game.jump_times.iter_mut().skip(2).for_each(|at| *at += hangs_s);
        let dir = temp_dir("jump_by_hand");
        let (_, log) = Box::pin(watch_session(&mut game, &dir, ticks, None)).await.unwrap();
        let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(game.jump_stage(), 4, "the ticks did not cover the whole jump");
        let route = atlas.shortest_gate_route(30_000_001, 30_000_002).expect("the atlas knows the gate");
        assert_eq!(route, [(30_000_002, "SYS-B".to_owned())]);
        let named = |name: &str| log.iter().filter(|r| r["name"] == name).count();
        assert_eq!((named("gate_jump"), named("arbiter"), game.plots.len()), (1, 0, 0), "{log:#?}");
    }
}

#[tokio::test(start_paused = true)]
async fn daemon_route_flies_one_leap_while_its_goal_repeats_the_order_every_tick() {
    let start = [500_000.0, 0.0, 0.0];
    let target = [500_000.0, 0.0, 100_000.0];
    let route = r#"[{"do": "travel", "point": [500000.0, 0.0, 100000.0], "gap": 1500.0}]"#;
    // With an empty capacitor the way begins at sublight speed.
    for (tag, capacitor_mj, flights) in [("route_leap", 250.0, 1), ("route_leap_later", 5.0, 2)] {
        let mut game = LeapGame::new(start, target, 147.0);
        game.capacitor_mj = capacitor_mj;
        let (_, log) = watch_game(&mut game, tag, 160, Some(route)).await;
        assert_eq!((game.engaged.len(), game.refused_flights), (1, 0), "{tag}");
        let left = norm(sub(target, game.position));
        assert!(left < 1_600.0, "{tag}: ended {left:.0} m from the point");
        assert!(game.flown_from.len() >= flights, "{tag}: {:?}", game.flown_from);
        assert_eq!(named(&log, "mission_done"), [json!({"goal_id": "flight"})], "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn each_flight_is_ordered_once_also_when_the_ship_looks_round_before_it_sets_off() {
    let start = [500_000.0, 0.0, 0.0];
    let stops = [[500_000.0, 0.0, 800.0], [500_000.0, 600.0, 800.0]];
    let to = |point: Vec3| json!({"do": "travel", "point": point, "gap": 100.0});
    // Another step's flight, still under way when the ship should go back to the last stop.
    let away = json!({"x": 540_000.0, "y": 0.0, "z": 0.0, "distance": 50.0});
    let route = json!([
        to(stops[0]),
        to(stops[1]),
        {"do": "call", "command": "fly_to", "arguments": away},
        {"do": "wait", "seconds": 9},
        to(stops[1]),
    ]);
    for (looks_round_s, blocked) in [(0.0, 0), (4.0, 0), (4.0, 1)] {
        let mut game = LeapGame::new(start, stops[0], 90.0);
        (game.looks_round_s, game.blocked) = (looks_round_s, blocked);
        let tag = format!("looks_round_{looks_round_s}_{blocked}");
        let (_, log) = watch_game(&mut game, &tag, 100, Some(&route.to_string())).await;
        let flights = game.flown_from.len();
        assert_eq!((named(&log, "mission_done").len(), flights), (1, 4 + blocked), "{tag}");
        let ends = [game.flown_from[1 + blocked].1, game.position];
        let left = [0, 1].map(|i| norm(sub(stops[i], ends[i])));
        assert!(left.iter().all(|m| *m < 151.0), "{tag}: ended {left:.0?} m from the stops");
    }
}

#[tokio::test(start_paused = true)]
async fn a_goal_whose_flight_is_blocked_again_ends_with_the_reason() {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 800.0], 90.0);
    game.blocked = usize::MAX;
    let fly = r#"[{"do": "travel", "point": [500000.0, 0.0, 800.0]}]"#;
    let (state, log) = watch_game(&mut game, "blocked_flight", 40, Some(fly)).await;
    let failed = named(&log, "goal_failed");
    assert_eq!((failed.len(), state.goals.len(), game.flown_from.len()), (1, 0, 2), "{log:#?}");
    assert_eq!(failed[0]["error"], "the flight ended short: blocked: something is in the way");
}

#[tokio::test(start_paused = true)]
async fn a_mission_goes_on_after_the_client_loses_the_server_during_a_cast() {
    let start = [500_000.0, 0.0, 0.0];
    let stops = [[500_000.0, 0.0, 5.0e10], [500_000.0, 3.0e10, 5.0e10]];
    let casts = stops.map(|point| json!({"do": "cast", "point": point, "refuel": false}));
    for (tag, landed) in [("lost_and_landed", true), ("lost_and_broken", false)] {
        let dir = temp_dir(tag);
        put_on_stack(&dir, &json!(casts).to_string());
        let mut game = LeapGame::new(start, stops[0], 0.0);
        game.lost_s = 20.0;
        let lost = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap_err();
        assert!(format!("{lost:#}").contains("No character is in session"), "{lost:#}");
        game.pass(20.0).await;
        game.lost_s = f64::INFINITY;
        assert_eq!((&game.casts[..], game.cast_phase()), (&stops[..1], Some(("formation", 0.0))));
        if !landed {
            game.position = start;
        }
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let flown = if landed { vec![stops[0], stops[1]] } else { vec![stops[0], stops[0], stops[1]] };
        assert_eq!((&game.casts, game.position), (&flown, stops[1]), "{tag}: {log:#?}");
        assert_eq!(named(&log, "cast_already_there").len(), usize::from(landed), "{tag}");
        assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", state.goals);
    }
}

#[tokio::test(start_paused = true)]
async fn a_jump_is_flown_once_also_when_the_client_loses_the_server_during_it() {
    let gate = [500_000.0, 0.0, 0.0];
    let dir = temp_dir("lost_jump");
    put_on_stack(&dir, r#"[{"do": "jump", "gate_to": "SYS-B"}]"#);
    let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
    (game.gate, game.lost_s) = (Some((gate, 18_200.0)), 10.0);
    // What a daemon would find that begins after this one was killed during the jump.
    let (state, kept) = (dir.join("daemon_state.json"), dir.join("during_the_jump.json"));
    let found = kept.clone();
    game.then = Some((9.0, Box::new(move || drop(std::fs::copy(state, kept)))));
    Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap_err();
    assert!((1..4).contains(&game.jump_stage()), "lost at stage {}", game.jump_stage());
    let goal = &ArbiterState::load(&found).unwrap().goals[0].goal;
    let knows_origin = matches!(goal, GoalKind::DelegatedStep { progress, .. } if *progress == 30_000_001);
    assert!(knows_origin, "{goal:?}");
    game.pass(60.0).await;
    game.lost_s = f64::INFINITY;
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((game.calls["jump"], named(&log, "mission_done").len()), (1, 1), "{:?}", state.goals);
}

#[tokio::test(start_paused = true)]
async fn daemon_drops_a_route_out_of_reach_without_moving_the_ship() {
    let start = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(start, [128.0e9, 0.0, 0.0], 0.0);
    let route = r#"[{"do": "travel", "point": [128000000000.0, 0.0, 0.0]}]"#;
    let (state, _) = watch_game(&mut game, "far_route", 12, Some(route)).await;
    assert!(state.goals.is_empty(), "{:?}", state.goals);
    assert_eq!((game.position, game.engaged.len()), (start, 0));
}

#[tokio::test(start_paused = true)]
async fn daemon_tries_a_failed_goal_again_only_when_that_can_help() {
    const MINE: &str = r#"[{"do": "harvest", "kind": "Grist", "stock": 1, "yields": {"Grist": 1}}]"#;
    const SHOOT: &str = r#"[{"do": "kite_drill", "types": ["Frail Mycena"]}]"#;
    const SWITCH: &str = r#"[{"do": "set_module_online", "module": "Leap", "online": false}]"#;
    for (tag, mission, refusal, attempts) in [
        ("nothing_to_mine", MINE, "", 1),
        ("nothing_to_shoot", SHOOT, "", 1),
        ("no_such_module", SWITCH, "no such module", 2),
        ("module_busy", SWITCH, "module busy", 5),
    ] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        if mission == SHOOT {
            game.fit_railgun("fire_weapon");
        }
        for _ in 0..10 {
            let refusal = GameError::new(-32000, "game_error", refusal);
            game.mock.push_error("set_module_online", refusal);
        }
        let (state, log) = watch_game(&mut game, tag, 12, Some(mission)).await;
        assert!(state.goals.is_empty(), "{tag}: {:?}", state.goals);
        let named = |name: &str| {
            let named = log.iter().filter(|r| r["name"] == name);
            named.map(|r| r["payload"].clone()).collect::<Vec<_>>()
        };
        let (tries, failed) = (named("goal_error"), named("goal_failed"));
        assert_eq!((tries.len(), failed.len()), (attempts, 1), "{tag}: {tries:#?}");
        assert_eq!(failed[0]["attempts"], attempts, "{tag}");
        assert_eq!(named("mission_done").len(), 0, "{tag}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_log_of_a_harvest_tells_a_watch_what_it_brings_and_when_it_ends() {
    use crate::when::{Condition, When};
    let (dir, rock) = (temp_dir("watched"), [500_000.0, 0.0, 0.0]);
    let mut game = LeapGame::new([501_505.0, 0.0, 0.0], rock, 0.0);
    game.rock = Some((rock, 325.0));
    let until = |stock: u32| json!({"do": "harvest", "kind": "Silicate", "stock": stock, "yields": {"Silicate Ore": 1}});
    put_on_stack(&dir, &json!([until(1), until(6)]).to_string());
    let (_, decisions) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let log = std::fs::read_to_string(dir.join("watch.ndjson")).unwrap();
    for (condition, text) in [
        (Condition::FirstCut, " pieces cut so far"),
        (Condition::Hold { item: "Silicate Ore".into(), amount: 6.0 }, "the hold has 6 Silicate Ore"),
        (Condition::NothingCutFor { minutes: 0.0 }, "nothing cut for 0 min"),
        (Condition::MissionDone, "mission flight is done"),
        (Condition::RaiderWithin { km: 45.0 }, "last step of flight: execute delegated step harvest (2 of 2)"),
    ] {
        let mut when = When::new(vec![condition], false, None);
        when.begin();
        let news = log.lines().find_map(|line| when.read(line)).map(|news| news.text);
        assert!(news.as_ref().is_some_and(|news| news.contains(text)), "{news:?}, not {text}: {decisions:#?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_daemon_stops_a_client_from_drawing_as_soon_as_the_ship_has_loaded() {
    // What the client does before and after, and how many orders it gets.
    for (before, after, orders) in [("on", "off", 1), ("off", "off", 0), ("always", "always", 1), ("", "", 0)] {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.drawing, game.jumped_s) = (before, Some(-6.2)); // the ship is nowhere until 2.2 s
        let stop = r#"[{"do": "call", "command": "stop"}]"#;
        let (_, log) = watch_game(&mut game, &format!("drawing_{before}"), 40, Some(stop)).await;
        assert_eq!((game.drawing, game.calls.get("set_render_off").map_or(0, |n| *n)), (after, orders));
        assert_eq!(game.calls.contains_key("get_render_off"), !before.is_empty());
        assert_eq!(named(&log, "mission_done").len(), 1, "{before}: {log:#?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_picture_that_somebody_turns_on_stays_on_until_the_client_starts_again() {
    let dir = temp_dir("picture");
    put_on_stack(&dir, "[]");
    let files = ["daemon_state.json", "in_between.json"].map(|file| dir.join(file));
    let (mut game, _) = game_at_rest();
    // The client, whether it draws when the daemon starts beside it and afterwards, and all orders so far.
    for (client, before, after, orders) in [
        ("client-1", "on", "off", 1),
        ("client-1", "on", "on", 1),
        ("client-2", "always", "always", 2),
        ("client-2", "on", "off", 3),
        ("client-3", "off", "off", 3),
        ("client-3", "on", "on", 3),
    ] {
        std::fs::write(dir.join("client"), client).unwrap();
        game.drawing = before;
        // Each daemon is killed, so the next one knows only what it had saved by then.
        let [state, copy] = files.clone();
        game.then = Some((game.time_s + 1.5, Box::new(move || drop(std::fs::copy(state, copy)))));
        Box::pin(watch_session(&mut game, &dir, 3, None)).await.unwrap();
        std::fs::rename(&files[1], &files[0]).unwrap();
        let found = (game.drawing, game.calls.get("set_render_off").map_or(0, |n| *n));
        assert_eq!(found, (after, orders), "{client}, which was {before}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn daemon_that_starts_in_the_middle_of_a_leap_lets_it_go() {
    let (mut game, _) = game_with_far_shade();
    game.call("activate_module", json!({"module_id": 102})).await.unwrap();
    game.advance(5.0);
    watch_game(&mut game, "orphan_leap", 3, None).await;
    assert_eq!(game.released.len(), 1);
    assert_eq!(game.refused_flights, 0);
}

/// Scripted game that aligns every plot at once and lands every committed cast at `home`.
struct CastingGame {
    mock: MockClient,
    home: Value,
}

impl GhostClient for CastingGame {
    type Beside = MockClient;

    async fn beside(&self) -> Result<MockClient> {
        self.mock.beside().await
    }

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
        match command {
            "cast_plot" => {
                self.mock.set_default(
                    "get_cast_status",
                    json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
                );
            }
            "cast_commit" => {
                self.mock.set_default(
                    "get_cast_status",
                    json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
                );
                self.mock.set_default("get_ship_state", self.home.clone());
            }
            _ => {}
        }
        self.mock.call(command, arguments).await
    }

    fn kept(&mut self) -> Option<&mut gmind_client::Kept> {
        None
    }

    fn since_landing(&self) -> Option<Duration> {
        None
    }

    fn recent_events(&self, _name: &str, _within: Duration) -> Option<Vec<Value>> {
        None
    }

    fn set_harmless(&self, _ships: HashSet<String>) {}

    fn is_in_front(&self) -> Option<bool> {
        None
    }

    fn holds_lease(&self) -> bool {
        self.mock.holds_lease()
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
        self.mock.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> Result<()> {
        self.mock.release().await
    }

    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
        self.mock.wait_event(names, timeout).await
    }
}

#[tokio::test]
async fn queued_bingo_home_casts_home_while_the_stack_file_lists_only_other_missions() {
    let dir = temp_dir("bingo_home_cast");
    let survey_path = dir.join("survey.json");
    let home_path = dir.join("home.json");
    std::fs::write(&survey_path, declared(r#"[{"do": "cast", "target_id": 600001}]"#)).unwrap();
    std::fs::write(&home_path, declared(r#"[{"do": "cast", "target_id": 600002}]"#)).unwrap();

    for (form, home_mission) in [("route", "route".to_owned()), ("file", home_path.display().to_string())] {
        let run_dir = dir.join(form);
        std::fs::create_dir_all(&run_dir).unwrap();
        let log_path = run_dir.join("watch.ndjson");
        let stack_path = run_dir.join("stack.toml");
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    id: "survey-1".into(),
                    priority: 2,
                    path: survey_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        let ship_at = |x: f64| {
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [x, 0.0, 0.0], "speed": 0.0})
        };
        let mut mock = MockClient::new();
        mock.set_default("get_ship_state", ship_at(500_000.0));
        mock.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        mock.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        // 500 kg minus a 170 kg cast is under the 370 kg floor (one 170 kg cast home + 200 kg).
        mock.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 500.0}),
        );
        mock.set_default("list_ships", json!({"ships": []}));
        mock.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        mock.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        mock.set_default("get_cast_status", json!({"plotted": false}));
        mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        mock.set_default("list_modules", json!({"modules": []}));
        mock.set_default("list_cargo", json!({"items": []}));
        mock.set_default("list_overview", json!({"objects": []}));
        mock.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        mock.set_default("list_nearby", json!({"objects": []}));
        mock.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
        );
        for command in ["cast_plot", "cast_commit", "cast_abort", "stop"] {
            mock.set_default(command, json!({"ok": true}));
        }
        let mut game = CastingGame { mock, home: ship_at(10_000.0) };

        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
        overlay.fuel.home_mission = Some(home_mission);

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: run_dir.join("daemon.control.json"),
            status_file: run_dir.join("daemon.status.json"),
            atlas_path: Some(run_dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
                hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 4,
        };
        run_arbiter_daemon_session(
            &mut game,
            &cfg,
            &RunOptions {
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::by(overlay)
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        drop(sink);

        let body = std::fs::read_to_string(&log_path).unwrap();
        let decisions: Vec<String> = body
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|r| r["kind"] == "decision")
            .map(|r| format!("{} {}", r["name"].as_str().unwrap_or(""), r["payload"]))
            .collect();
        let logged = |name: &str| decisions.iter().any(|d| d.starts_with(name));
        assert!(logged("bingo_home_queued"), "{form}: {decisions:#?}");
        assert!(!logged("goal_removed"), "{form}: {decisions:#?}");
        let status = crate::daemon::read_daemon_status(&cfg.status_file).unwrap().unwrap();
        assert_eq!(
            status.last_event.as_deref(),
            Some("goal_done: bingo-home"),
            "{form}: {decisions:#?}"
        );
        let calls = |command: &str| {
            game.mock.history().iter().filter(|c| c.command == command).count()
        };
        assert_eq!(calls("cast_commit"), 1, "{form}: only the trip home may cast");
        assert_eq!(calls("cast_abort"), 0, "{form}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// A cool ship in the sun, 1.5 km from a rock that it can mine.
fn game_beside_a_rock() -> LeapGame {
    let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [502_000.0, 0.0, 0.0], 0.0);
    (game.rock, game.sunny_k) = (Some(([502_000.0, 0.0, 0.0], 500.0)), 200.0);
    game
}

#[tokio::test(start_paused = true)]
async fn a_harvest_goes_on_with_what_it_has_after_an_escape_and_after_a_restart() {
    let yields = json!({"Silicate Ore": 1});
    let mine = json!([{"do": "harvest", "kind": "Silicate", "stock": 12, "yields": yields, "max_cuts": 9}]);
    for restarts in [false, true] {
        let dir = temp_dir("mines_on");
        put_on_stack(&dir, &mine.to_string());
        let mut game = game_beside_a_rock();
        // By then it has two cuts at least.
        let has_begun: Change = |game| assert!((5.0..12.0).contains(&game.aboard), "{} aboard", game.aboard);
        game.later = vec![(110.0, has_begun)];
        if restarts {
            let control = dir.join("daemon.control.json");
            let ask = move || crate::daemon::write_swap_request(&control, "test").unwrap();
            game.then = Some((110.0, Box::new(ask)));
            Box::pin(watch_session(&mut game, &dir, 400, None)).await.unwrap();
            let status = crate::daemon::read_daemon_status(&dir.join("daemon.status.json")).unwrap().unwrap();
            assert_eq!(status.state, "ready_for_swap");
        } else {
            game.later.extend([(110.0, (|game| game.sunny_k = 470.0) as Change), (140.0, |game| game.sunny_k = 200.0)]);
        }
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 500, None)).await.unwrap();
        let why = (named(&log, "goal_error"), escapes(&log));
        assert_eq!((named(&log, "mission_done").len(), state.goals.len()), (1, 0), "{why:?}");
        assert_eq!(why.1.len(), usize::from(!restarts), "{why:?}");
        assert!((12.0..17.0).contains(&game.aboard), "{} aboard after {:?}", game.aboard, game.cuts_s);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn a_step_that_comes_farther_between_its_failures_is_not_given_up() {
    fn hurt(game: &mut LeapGame, injuries: f64) {
        let shell = json!({"shell_points": injuries, "shell_points_cap": 100.0});
        game.mock.set_default("get_shell_status", shell);
    }
    let mut game = game_beside_a_rock();
    let beside = add(game.position, [0.0, 0.0, 800.0]);
    game.loose = (0..20).map(|n| (format!("piece-{n}"), 3.0, beside)).collect();
    let pulse = |n: u32| {
        let at_s = 15.0 * f64::from(n);
        [(at_s, (|game| hurt(game, 65.0)) as Change), (at_s + 1.5, |game| hurt(game, 2.0))]
    };
    game.later = (1..=8).flat_map(pulse).collect();
    let take = r#"[{"do": "take_nearby", "type": "Silicate Ore", "count": 12}]"#;
    let (_, log) = watch_game(&mut game, "comes_farther", 300, Some(take)).await;
    let count = |name| named(&log, name).len();
    assert!(count("goal_error") > 5, "{:?}", named(&log, "goal_error"));
    assert_eq!((count("goal_failed"), count("mission_done"), game.aboard), (0, 1, 36.0));
}

// ---- gmind run ----

/// Flies `mission` as `gmind run` does.
async fn run(game: &mut LeapGame, mission: &Value, options: RunOptions) -> Result<RunReport> {
    let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..options };
    let steps = parse_mission_str(&mission.to_string()).unwrap();
    game.share(async |mut link| Box::pin(run_mission(&mut link, &steps, &options)).await).await
}

/// Why it ends early.
async fn run_fails(game: &mut LeapGame, mission: &Value, options: RunOptions) -> String {
    format!("{:#}", run(game, mission, options).await.unwrap_err())
}

#[tokio::test(start_paused = true)]
async fn a_run_tells_what_each_of_its_steps_has_found() {
    let (mut game, shade) = game_at_rest();
    game.printer.borrow_mut().job_s = Some(20.0);
    let mission = json!([
        {"do": "travel", "point": shade},
        {"do": "wait", "seconds": 7.5},
        {"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5},
        {"do": "wait", "seconds": 2.5},
    ]);
    let report = run(&mut game, &mission, RunOptions::default()).await.unwrap();
    let told: Vec<_> = report.steps.iter().map(|step| (step.index, &step.step[..], &step.status[..])).collect();
    assert_eq!(told, [(0, "travel", "ok"), (1, "wait", "ok"), (2, "craft", "ok"), (3, "wait", "ok")]);
    let found: Vec<_> = report.steps.iter().map(|step| &step.detail).collect();
    assert!(found[0]["external_k"].is_number() && found[2]["items"][0]["type_name"] == "Railgun", "{found:?}");
    assert_eq!((found[1], found[3], report.escapes), (&Value::Null, &Value::Null, 0));
    // The waits end when their time is over, and each step begins as soon as the one before it is done, which is 2.5 s
    // after the order to collect.
    let printer = game.printer.borrow();
    let (started_s, collected_s) = (printer.started[0], printer.collected[0]);
    assert!((20.0..22.0).contains(&(collected_s - started_s)), "{printer:?}");
    assert!((5.0..5.5).contains(&(game.time_s - collected_s)), "{collected_s} of {} s", game.time_s);
}

#[tokio::test(start_paused = true)]
async fn many_short_steps_ask_no_more_than_the_game_answers() {
    let (mut game, _) = game_at_rest();
    let call = json!({"do": "call", "command": "get_vitals"});
    let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
    let report = run(&mut game, &json!(vec![call; 30]), options).await.unwrap();
    assert_eq!(report.steps.len(), 30);
}

#[tokio::test(start_paused = true)]
async fn a_run_gets_the_ship_out_of_danger_and_goes_on_unless_someone_attacked_it() {
    const HOT: (f64, Change) = (20.0, |game| game.sunny_k = 470.0);
    const HIT: (f64, f64) = (20.0, 26.0);
    type By = fn(&mut RunOptions);
    let (goes_on, ends, stops): (By, By, By) =
        (|_| {}, |options| options.auto_resume = false, |options| options.auto_escape = false);
    let there = [501_505.0, 0.0, -60_000.0];
    let neighbour = ("Neighbour", [501_505.0, 22_900.0, 0.0], [0.0; 3]);
    let mission = json!([{"do": "wait", "seconds": 5}, {"do": "travel", "point": there, "shade": false}]);
    for (tag, by, later, hits, why, in_shade) in [
        ("heat", goes_on, vec![HOT], vec![], None, false),
        ("heat, beside a neighbour", goes_on, vec![HOT], vec![], None, false),
        ("heat, no resume", ends, vec![HOT], vec![], Some("displaced by escape Inflight"), true),
        ("heat, stop only", stops, vec![HOT], vec![], Some("stopped in danger: "), false),
        ("hit", goes_on, vec![], vec![HIT], Some("displaced by escape Hit"), true),
        ("hit, stop only", stops, vec![], vec![HIT], Some("stopped in danger: "), false),
    ] {
        let mut game = game_in_sunlight(777.0);
        (game.later, game.hits) = (later, hits);
        if tag.ends_with("neighbour") {
            game.players = vec![neighbour];
        }
        // It gets cooler again once the ship has got away.
        game.later.push((60.0, |game| game.sunny_k = 300.0));
        let mut options = RunOptions::default();
        by(&mut options);
        let ended = run(&mut game, &mission, options).await;
        assert_eq!(game.shaded(), in_shade, "{tag}: {:?} {ended:?}", game.flown_from);
        match (ended, why) {
            (Ok(report), None) => {
                assert_eq!((report.escapes, report.steps.len()), (1, 2), "{tag}");
                assert!(norm(sub(game.position, there)) < 100.0, "{tag}: {:?}", game.position);
            }
            (Err(error), Some(why)) => {
                let error = format!("{error:#}");
                assert!(error.starts_with(&format!("step 2 of 2 (travel): {why}")), "{tag}: {error}");
                // Under 5 m/s at the last look, but it may just have set out for the middle of the shade.
                assert!(!in_shade || norm(game.velocity) < 20.0, "{tag}: still at {:?} m/s", game.velocity);
            }
            (ended, _) => panic!("{tag}: {ended:?}"),
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_run_says_what_happens_as_it_happens() {
    heard();
    let options = || RunOptions { tell: Some(listen), ..RunOptions::default() };
    let mut game = game_in_sunlight(777.0);
    game.later = vec![(20.0, |game| game.sunny_k = 470.0), (60.0, |game| game.sunny_k = 300.0)];
    let mission = json!([
        {"do": "wait", "seconds": 5}, {"do": "travel", "point": [501_505.0, 0.0, -60_000.0], "shade": false}
    ]);
    run(&mut game, &mission, options()).await.unwrap();
    assert_eq!(
        heard(),
        [
            "run: wait is done.",
            "run: this did not work and is tried again: aborted during multi-hop travel: internal temperature 470.0 K \
             reached warning margin (50.0 K below overheat 500.0 K) in sunlight",
            "The ship is in danger, so getting away goes first: it is 470 K hot inside, in the sun.",
            "The ship is out of danger.",
            "run: travel is done.",
        ]
    );

    let mut game = game_in_sunlight(777.0);
    game.hits = vec![(20.0, 26.0)];
    run(&mut game, &mission, options()).await.unwrap_err();
    assert_eq!(
        heard()[2..],
        ["The ship is in danger, so getting away goes first: it has taken damage.", "The ship is out of danger."]
    );

    // Silphids that a laser could provoke, before it begins.
    let mut game = game_at_rest().0;
    game.raiders = vec![("Silphid", add(game.position, [0.0, 2_000.0, 0.0]), [0.0; 3])];
    run(&mut game, &json!([{"do": "wait", "seconds": 1}]), options()).await.unwrap();
    let heard = heard();
    assert!(heard[0].starts_with("Warning: \"Silphid\" 2.0 km leave a ship alone until a laser"), "{heard:?}");
    assert_eq!(heard[1..], ["run: wait is done."]);
}

#[tokio::test(start_paused = true)]
async fn a_run_gets_away_while_the_game_still_works_on_its_order() {
    let mut game = game_in_sunlight(777.0);
    (game.hold_slow_s, game.holds_back, game.hits) = (10.0, false, vec![(3.0, 26.0)]);
    game.printer.borrow_mut().job_s = Some(5.0);
    let craft = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5}]);
    let report = run(&mut game, &craft, RunOptions::default()).await.unwrap();
    let flown_s = game.flown_from[0].0;
    assert!((3.0..4.2).contains(&flown_s), "hit at 3 s, away at {flown_s} s");
    assert_eq!((report.escapes, game.printer.borrow().collected.len()), (1, 1), "{:?}", game.printer.borrow());
}

#[tokio::test(start_paused = true)]
async fn a_run_leaves_the_raiders_behind_who_still_attack_when_it_is_over() {
    let drill = json!([{"do": "kite_drill", "max_shots": 1}]);
    for (tag, gone_s, escapes) in [("still_there", 60.0, 1), ("gone_before", 5.5, 0)] {
        let mut game = game_beside_a_raider();
        game.later = vec![(gone_s, |game| {
            game.npcs.iter_mut().for_each(|npc| npc.locks_s = f64::INFINITY);
            game.hits.clear();
        })];
        let report = run(&mut game, &drill, RunOptions::default()).await.unwrap();
        assert_eq!((report.steps.len(), report.escapes), (1, escapes), "{tag}");
        assert_eq!(game.engaged.len() + game.casts.len() > 0, escapes > 0, "{tag}: {:?}", game.engaged);
    }
}

#[tokio::test(start_paused = true)]
async fn each_step_of_a_run_starts_with_nothing_done() {
    let (mut game, _) = game_at_rest();
    let wait = json!({"do": "wait", "seconds": 5});
    run(&mut game, &json!([wait, wait]), RunOptions::default()).await.unwrap();
    assert!((10.0..12.0).contains(&game.time_s), "took {} s", game.time_s);
}

#[tokio::test(start_paused = true)]
async fn the_damage_of_a_ship_that_a_mission_boards_is_no_hit() {
    let by_call = json!({"do": "call", "command": "board_ship", "arguments": {"ball_id": 1}});
    for board in [json!({"do": "board_ship", "target": "1"}), by_call] {
        let mut game = LeapGame::with_two_ships().await;
        game.boards_s = vec![0.0];
        game.others = vec![("1", [502_100.0, 0.0, 0.0], 10.0)];
        game.pass(1.0).await;
        let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
        let report = run(&mut game, &json!([board, {"do": "wait", "seconds": 5}]), options).await.unwrap();
        assert_eq!((report.preflight.hull_damage, game.ship.hull_damage), (0.0, 65.3));
        assert_eq!(report.escapes, 0, "{board}");
    }
}

/// A cool ship in a hot sun that knows of no shade.
fn game_without_shade(sunny_k: f64) -> LeapGame {
    let mut game = game_in_sunlight(777.0);
    (game.rock, game.sunny_k) = (Some(([501_505.0, 0.0, 9e9], 325.0)), sunny_k);
    game
}

#[tokio::test(start_paused = true)]
async fn in_a_sun_without_shade_the_missions_keep_the_ship_until_it_gets_hot() {
    const HOT: (f64, Change) = (10.0, |game| game.sunny_k = 470.0);
    let mission = json!([{"do": "travel", "point": [501_505.0, 3_000.0, 0.0]}, {"do": "wait", "seconds": 30}]);
    for (tag, later, can_cast, why) in [
        ("cool", vec![], false, None),
        ("cool, with cast gear", vec![], true, None),
        // Nothing helps, so the mission ends.
        ("hot", vec![HOT], false, Some("internal temperature 470.0 K reached warning margin")),
        ("hot, with cast gear", vec![HOT], true, Some("cast closer first")),
    ] {
        let mut game = game_without_shade(200.0);
        if can_cast {
            game.fit_cast_gear();
        } else {
            game.strip();
        }
        game.later = later.clone();
        let ended = run(&mut game, &mission, RunOptions::default()).await.map_err(|error| format!("{error:#}"));
        match why {
            None => assert_eq!(ended.unwrap().escapes, 0, "{tag}"),
            Some(why) => assert!(ended.as_ref().is_err_and(|error| error.contains(why)), "{tag}: {ended:?}"),
        }
        assert_eq!((game.casts.len(), game.time_s < 60.0), (usize::from(can_cast && why.is_some()), true), "{tag}");
        // The daemon does the same.
        let mut game = game_without_shade(200.0);
        if can_cast {
            game.fit_cast_gear();
        } else {
            game.strip();
        }
        game.later = later;
        let (_, log) = watch_game(&mut game, "no_shade", 60, Some(&mission.to_string())).await;
        let told = ["mission_done", "goal_failed", "heat_guard"].map(|name| named(&log, name).len());
        assert_eq!(told, [usize::from(why.is_none()), usize::from(why.is_some()), 1], "{tag}");
    }
    // The caller can set what is hot.
    let mut game = game_without_shade(200.0);
    game.fit_cast_gear();
    game.later = vec![(10.0, |game| game.sunny_k = 300.0)];
    let limits = SafetyLimits { overheat_margin_k: 250.0, ..SafetyLimits::default() };
    let why = run_fails(&mut game, &mission, RunOptions { limits, ..RunOptions::default() }).await;
    assert_eq!(game.casts.len(), 1, "{why}");
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_at_a_step_that_the_ship_cannot_do_and_the_daemon_waits_when_it_may_pass() {
    let craft = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300});
    let other = json!({"do": "craft", "module": "Refinery", "recipe_id": 300});
    let begin = |beside_a_player: bool, is_refused: bool| {
        let (mut game, _) = game_at_rest();
        game.mock.set_default("list_industry", json!({"modules": []}));
        if is_refused {
            let missing = || GameError::new(-32001, "missing_scope", "the pairing lacks the scope industry");
            (0..9).for_each(|_| _ = game.mock.push_error("list_industry", missing()));
        }
        if beside_a_player {
            game.strip();
            game.printer.borrow_mut().job_s = Some(5.0);
            game.players = vec![("Neighbour", [501_505.0, 20_000.0, 0.0], [0.0; 3])];
        }
        game
    };
    for (step, beside_a_player, is_refused, why) in [
        (craft.clone(), false, false, "(craft): the ship has no machine \"id:"),
        (other, false, false, "(craft): the ship has no machine \"type:refinery\""),
        (craft.clone(), false, true, "the pairing lacks the scope industry"),
        (craft, true, false, "(craft): craft held: a parked player within 25 km"),
        (
            json!({"do": "recharge", "to": 300}),
            false,
            false,
            "(recharge): the ship cannot hold 300.0 MJ, but 250.0 MJ at most",
        ),
    ] {
        let mission = json!([{"do": "wait", "seconds": 5}, step]);
        let mut game = begin(beside_a_player, is_refused);
        let error = run_fails(&mut game, &mission, RunOptions::default()).await;
        assert!(error.starts_with("step 2 of 2 ") && error.contains(why), "{error}");
        assert!(game.time_s < 10.0, "{error} after {} s", game.time_s);

        let mut game = begin(beside_a_player, is_refused);
        let (state, log) = watch_game(&mut game, "cannot", 60, Some(&mission.to_string())).await;
        let ended = (state.goals.len(), named(&log, "goal_failed").len(), named(&log, "held").len());
        assert_eq!(ended, if beside_a_player { (1, 0, 1) } else { (0, 1, 0) }, "{error}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_mission_that_cannot_go_on_fails_only_once_it_is_the_first() {
    let dir = temp_dir("fails_later");
    let craft = r#"[{"do": "craft", "module": "Refinery", "recipe_id": 300}]"#;
    put_all_on_stack(&dir, &[("first", r#"[{"do": "wait", "seconds": 20}]"#), ("second", craft)]);
    let (mut game, _) = game_at_rest();
    game.mock.set_default("list_industry", json!({"modules": []}));
    let (state, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let (done, failed) = (told(&log, "mission_done"), told(&log, "goal_error"));
    assert_eq!((state.goals.len(), &done[0].0[..], &failed[0].0[..]), (0, "first", "second"));
    assert!(failed[0].1 >= done[0].1, "{failed:?} after {done:?}");
}

#[tokio::test(start_paused = true)]
async fn a_run_ends_when_it_no_longer_holds_the_lease() {
    let flight = json!([{"do": "travel", "point": [501_505.0, 0.0, 40_000.0]}, {"do": "wait", "seconds": 60}]);
    for by_task in [true, false] {
        let mut game = game_in_sunlight(777.0);
        let heartbeat = LeaseHeartbeat::new();
        let lost = Arc::clone(&heartbeat);
        if by_task {
            game.then = Some((70.0, Box::new(move || lost.mark_lost())));
        } else {
            game.later = vec![(70.0, |game| _ = game.mock.set_holds_lease(false))];
        }
        let error = run_fails(&mut game, &flight, RunOptions { heartbeat, ..RunOptions::default() }).await;
        assert_eq!(error, "step 2 of 2 (wait): the writer lease is no longer held");
        assert!((70.0..72.0).contains(&game.time_s), "after {} s", game.time_s);
        assert!(game.leases.is_empty(), "{:?}", game.leases);
    }
}

#[tokio::test(start_paused = true)]
async fn a_run_leaves_the_daemons_duties_alone() {
    let mut game = game_in_sunlight(777.0);
    run_low_on_fuel(&mut game);
    (game.blocked, game.printer.borrow_mut().is_for_emergencies) = (usize::MAX, true);
    game.printer.borrow_mut().job_s = Some(5.0);
    // More fuel could be made of what is in the hold.
    let hold = [("D-Fuel", 100.0), ("Oxidiser", 45.0), ("Organics", 600.0)];
    let items = hold.map(|(name, units)| json!({"type_name": name, "quantity": units}));
    game.mock.set_default("list_cargo", json!({"items": items}));
    let mut options = RunOptions::default();
    let overlay = Arc::make_mut(&mut options.overlay);
    overlay.preferred_ship_name = Some("Example".into());
    (overlay.fuel.auto_print_fuel, overlay.fuel.home_system_id) = (Some(true), Some(game.system_id()));
    // The game finds no way for the flight, five times in a row or twice in the same manner.
    let mission = json!([{"do": "wait", "seconds": 40}, {"do": "travel", "point": [501_505.0, 3_000.0, 0.0]}]);
    let error = run_fails(&mut game, &mission, options).await;
    assert!(error.starts_with("step 2 of 2 (travel): ") && error.contains("something is in the way"), "{error}");
    let done = ["rename_ship", "refuel", "list_industry", "start_job"].map(|command| game.calls.contains_key(command));
    assert_eq!((done, game.leases.len()), ([false; 4], 0), "{:?}", game.calls);
    // Without a flight into shade after that.
    assert!(game.time_s < 60.0 && !game.shaded(), "{} s, {:?}", game.time_s, game.flown_from);
}

#[tokio::test(start_paused = true)]
async fn a_run_stops_or_parks_when_it_is_asked_to() {
    let dir = temp_dir("run_control");
    let control = dir.join("control.json");
    let flight = json!([{"do": "wait", "seconds": 5}, {"do": "travel", "point": [501_505.0, 0.0, 40_000.0]}]);
    type Ask = fn(&Path, &str) -> Result<()>;
    let cases: [(&str, Ask, &str, bool); 2] = [
        ("stop", write_stop_request, "enough", false),
        ("park", write_park_request, "called off", true),
    ];
    for (asks, ask, why, in_shade) in cases {
        let mut game = game_in_sunlight(777.0);
        let file = control.clone();
        game.then = Some((20.0, Box::new(move || ask(&file, "enough").unwrap())));
        let options = RunOptions { control_file: Some(control.clone()), ..RunOptions::default() };
        let file = control.clone();
        let takes_it_back = async {
            tokio::time::sleep(Duration::from_secs(200)).await;
            let _ = std::fs::remove_file(file);
        };
        let (error, ()) = tokio::join!(run_fails(&mut game, &flight, options), takes_it_back);
        assert!(error.starts_with("step 2 of 2 (travel): ") && error.contains(why), "{asks}: {error}");
        assert_eq!((game.shaded(), control.exists()), (in_shade, false), "{asks}: {:?}", game.flown_from);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- gmind run with a stack ----

/// Flies the stack in `dir` as `gmind run` does. Returns its report, and the decisions it logged.
async fn run_stack(game: &mut LeapGame, dir: &Path, options: RunOptions) -> (Result<RunReport>, Vec<Value>) {
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-run").unwrap();
    let options = RunOptions { signals: Some(Arc::clone(&game.signals)), log: Some(sink.clone()), ..options };
    let stack = dir.join("stack.toml");
    let missions = load_stacked_missions_from_file(&stack).unwrap();
    let flown = game.share(async |mut link| Box::pin(run_missions(&mut link, &missions, Some(&stack), &options)).await);
    let report = flown.await;
    sink.flush();
    (report, decisions(&log_path))
}

/// A print step that finds the ship's printer by its kind.
fn print_step() -> Value {
    json!({"do": "craft", "module": "Printer", "recipe_id": 300, "runs": 5})
}

/// The steps that are done, each after the name of its mission.
fn steps_of(report: &RunReport) -> Vec<String> {
    report.steps.iter().map(|done| format!("{} {}", done.mission, done.step)).collect()
}

/// The missions that were given up, each with the reason.
fn failures(report: &RunReport) -> Vec<String> {
    report.failed.iter().map(|failed| format!("{}: {}", failed.mission, failed.error)).collect()
}

#[tokio::test(start_paused = true)]
async fn a_stack_comes_to_its_steps_in_the_order_of_its_preview() {
    let fly = |z: f64| json!({"do": "travel", "point": [503_005.0, 0.0, z]});
    let print = print_step();
    let far = json!({"do": "travel", "point": [505_505.0, 0.0, 0.0]});
    for (tag, job_s, stack, ended) in [
        (
            "prints_end_beside",
            10.0,
            vec![("flight", json!([far])), ("prints", json!([print, print]))],
            vec!["prints craft", "prints craft", "flight travel"],
        ),
        (
            "prints_beside",
            120.0,
            vec![("flight", json!([fly(0.0), fly(80.0)])), ("prints", json!([print, print]))],
            vec!["flight travel", "flight travel", "prints craft", "prints craft"],
        ),
        (
            "keeps_the_ship",
            120.0,
            vec![("first", json!([print, fly(0.0)])), ("second", json!([fly(80.0), print]))],
            vec!["first craft", "first travel", "second travel", "second craft"],
        ),
        (
            "shares_the_printer",
            120.0,
            vec![("flight", json!([fly(0.0)])), ("prints", json!([print, print])), ("last", json!([fly(80.0), print]))],
            vec!["flight travel", "last travel", "prints craft", "prints craft", "last craft"],
        ),
    ] {
        let dir = temp_dir(tag);
        let stack: Vec<_> = stack.into_iter().map(|(id, steps)| (id, steps.to_string())).collect();
        put_all_on_stack(&dir, &stack);
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(job_s);
        let (report, log) = run_stack(&mut game, &dir, RunOptions::default()).await;
        let report = report.unwrap();
        assert_eq!((steps_of(&report).join(", "), &report.failed[..], report.escapes), (ended.join(", "), &[][..], 0), "{tag}");
        assert!(report.steps.iter().all(|done| !done.detail.is_null()), "{tag}: {:?}", report.steps);
        // The orders of a job count for the same step.
        let mut begun: Vec<(String, u64)> = Vec::new();
        for order in named(&log, "arbiter") {
            let step = (order["goal_id"].as_str().unwrap().to_owned(), order["step"].as_u64().unwrap_or(1));
            if !begun.contains(&step) {
                begun.push(step);
            }
        }
        let missions = load_stacked_missions_from_file(&dir.join("stack.toml")).unwrap();
        let (_, preview, _) = merge_mission_stack(&missions).unwrap();
        let preview: Vec<_> =
            preview.into_iter().map(|step| (step.mission_id, step.mission_step_index as u64 + 1)).collect();
        assert_eq!(begun, preview, "{tag}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn the_daemon_flies_on_without_what_declares_too_little() {
    let (mut game, there) = game_at_rest();
    let dir = temp_dir("declares");
    let flight = json!([{"do": "travel", "point": there}]);
    let sneaky = json!({"allow": {"scopes": ["observe"]}, "steps": flight}).to_string();
    put_all_on_stack(&dir, &[("sneaky", &sneaky), ("flight", &flight.to_string())]);
    let overlay = dir.join("overlay.toml");
    std::fs::write(&overlay, "avoid_pilots = []\n").unwrap();
    // While the ship flies, both files change, and with them the mission that has it, which ends its step first.
    let (home, same_dir, same_overlay) = (dir.join("sneaky.json"), dir.clone(), overlay.clone());
    game.then = Some((5.0, Box::new(move || {
        put_all_on_stack(&same_dir, &["sneaky", "flight", "late"].map(|id| (id, &sneaky)));
        std::fs::write(same_overlay, format!("[fuel]\nhome_mission = {home:?}\n")).unwrap();
    })));
    let (_, log) = watch_session(&mut game, &dir, 60, Some(overlay)).await.unwrap();
    let failed = named(&log, "goal_failed");
    assert_eq!(failed.iter().map(|told| &told["goal_id"]).collect::<Vec<_>>(), ["sneaky", "late", "flight"]);
    assert!(failed.iter().all(|told| told["error"].as_str().unwrap().contains("scope \"nav\"")), "{failed:?}");
    let refused = named(&log, "overlay_refused");
    assert!(refused.len() == 1 && refused[0]["error"].as_str().unwrap().contains("the home mission"), "{refused:?}");
    assert!(norm(sub(game.position, there)) < 110.0, "at {:?}", game.position);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_stack_run_takes_up_what_its_file_says_meanwhile() {
    let (mut game, there) = game_at_rest();
    let start = game.position;
    let fly = |point: Vec3| json!([{"do": "travel", "point": point}]).to_string();
    let raw_call = r#"[{"do": "call", "command": "get_vitals"}]"#.to_string();
    let dir = temp_dir("stack_changes");
    put_all_on_stack(&dir, &[("flight", fly(there)), ("leaves", fly(start))]);
    let after = [("flight", fly(there)), ("joins", fly(start)), ("unfit", raw_call)];
    let same_dir = dir.clone();
    game.then = Some((5.0, Box::new(move || put_all_on_stack(&same_dir, &after))));
    let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
    let report = report.unwrap();
    assert_eq!((steps_of(&report).join(", "), &report.failed[..]), ("flight travel, joins travel".into(), &[][..]));
    let changes: Vec<_> = report.hot_reloads.iter().map(|change| (&change.kind[..], &change.mission_id[..])).collect();
    assert_eq!(changes, [("removed", "leaves"), ("added", "joins"), ("rejected", "unfit")]);
    assert!(norm(sub(game.position, start)) < 100.0, "at {:?}", game.position);

    // A mission that leaves the file during its step stops there.
    put_all_on_stack(&dir, &[("flight", fly(there))]);
    let (mut game, _) = game_at_rest();
    let same_dir = dir.clone();
    game.then = Some((5.0, Box::new(move || put_all_on_stack::<&str>(&same_dir, &[]))));
    let (report, log) = run_stack(&mut game, &dir, RunOptions::default()).await;
    let report = report.unwrap();
    let told = (report.steps.len(), report.failed.len(), &report.hot_reloads[0].kind[..]);
    assert_eq!((told, game.time_s < 15.0), ((0, 0, "removed"), true), "{:?}", report.hot_reloads);
    assert!(named(&log, "goal_error").is_empty(), "{log:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_stack_run_goes_on_without_the_missions_that_fail_or_have_to_flee() {
    let far = json!([{"do": "travel", "point": [501_505.0, 0.0, -60_000.0], "shade": false}]).to_string();
    let print = json!([print_step()]).to_string();
    let missing = json!([{"do": "craft", "module": "Refinery", "recipe_id": 300}]).to_string();
    let hit = vec![(10.0, 26.0)];
    type By = fn(&mut RunOptions);
    let (goes_on, stops): (By, By) = (|_| {}, |options| options.auto_escape = false);
    for (tag, by, first, hits, done, failed, escapes) in [
        (
            "fails",
            goes_on,
            &missing,
            vec![],
            vec!["prints craft"],
            vec!["first: step 1 of 1 (craft): the ship has no machine \"type:refinery\""],
            0,
        ),
        (
            "is_hit",
            goes_on,
            &far,
            hit.clone(),
            vec!["prints craft"],
            vec!["first: step 1 of 1 (travel): displaced by escape Hit"],
            1,
        ),
        (
            "is_hit_stop_only",
            stops,
            &far,
            hit,
            vec![],
            vec!["first: step 1 of 1 (travel): stopped in danger: ", "prints: step 1 of 1 (craft): stopped in danger: "],
            0,
        ),
    ] {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &[("first", first), ("prints", &print)]);
        let mut game = game_in_sunlight(777.0);
        game.hits = hits;
        game.printer.borrow_mut().job_s = Some(60.0);
        let mut options = RunOptions::default();
        by(&mut options);
        let (report, _) = run_stack(&mut game, &dir, options).await;
        let report = report.unwrap();
        assert_eq!((steps_of(&report).join(", "), report.escapes), (done.join(", "), escapes), "{tag}: {:?}", report.failed);
        let is_told = |(why, expected): (&String, &&str)| why.starts_with(*expected);
        assert_eq!(report.failed.len(), failed.len(), "{tag}: {:?}", report.failed);
        assert!(failures(&report).iter().zip(&failed).all(is_told), "{tag}: {:?}", report.failed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn the_more_urgent_of_two_missions_goes_first() {
    let refuel = |to_kg: f64| json!({"do": "refuel", "to_kg": to_kg});
    for (tag, urgent, other, done) in [
        ("one_printer", print_step(), print_step(), ["urgent craft", "other craft"]),
        ("one_tank", refuel(700.0), refuel(800.0), ["urgent refuel", "other refuel"]),
    ] {
        let (dir, (mut game, _)) = (temp_dir(tag), game_at_rest());
        game.printer.borrow_mut().job_s = Some(5.0);
        (game.fuel_kg, game.hold_kg) = (500.0, 700.0);
        put_all_on_stack(&dir, &[("urgent", json!([urgent]).to_string()), ("other", json!([other]).to_string())]);
        let missions = load_stacked_missions_from_file(&dir.join("stack.toml")).unwrap();
        let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let flown = game.share(async |mut link| Box::pin(run_missions(&mut link, &missions, None, &options)).await);
        assert_eq!(steps_of(&flown.await.unwrap()), done, "{tag}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Missions from others are looked at in a plan, which therefore takes no step that is good for one ship only.
#[tokio::test(start_paused = true)]
async fn a_plan_refuses_more_than_a_run() {
    let step = |more: Value| {
        let mut step = print_step();
        step.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        step
    };
    let of_this_ship = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300});
    for (step, in_a_run, in_a_plan) in [
        (step(json!({})), None, None),
        (step(json!({"accept_risk": true})), Some("refuses to widen safety limits"), Some("[step 1] risk_override")),
        (step(json!({"parked_ok": 1})), Some("refuses to widen safety limits"), Some("[step 1] risk_override")),
        (of_this_ship, None, Some("[step 1] non_portable_id")),
    ] {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(5.0);
        let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
        let modules = [game.fitted(), vec![printer]].concat();
        game.mock.set_default("list_modules", json!({"modules": modules}));
        let steps = json!([step]);
        let mission = Mission::declaring(parse_mission_str(&steps.to_string()).unwrap());
        let mission = StackedMission { id: "print".into(), priority: 1, source: None, mission };
        let planned = Box::pin(build_plan(&mut game, &[mission], &RunOptions::default())).await.map(|_| ());
        let flown = run(&mut game, &steps, RunOptions::default()).await.map(|_| ());
        for (how, ended, refusal) in [("plan", planned, in_a_plan), ("run", flown, in_a_run)] {
            let why = ended.err().map(|error| format!("{error:#}"));
            let is_told = match (&why, refusal) {
                (Some(why), Some(refusal)) => why.contains(refusal),
                (why, refusal) => why.is_none() && refusal.is_none(),
            };
            assert!(is_told, "{how} of {steps}: {why:?}");
        }
    }
}

/// Puts a flight of 3 km into shade on the stack in `dir`, and a print beside it that requires the printer. Returns the
/// plan of both, made for `game` without a flight.
async fn plan_a_flight_and_a_print(game: &mut LeapGame, dir: &Path, there: Vec3, options: &RunOptions) -> ExecutionPlan {
    game.printer.borrow_mut().job_s = Some(60.0);
    let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
    let modules = [game.fitted(), vec![printer]].concat();
    game.mock.set_default("list_modules", json!({"modules": modules}));
    let flight = json!([{"do": "travel", "point": there}, {"do": "wait", "seconds": 5}, {"do": "shade"}]).to_string();
    let prints = json!({"format": 1, "requires": {"modules": ["Printer"]}, "steps": [print_step()]}).to_string();
    put_all_on_stack(dir, &[("flight", flight), ("prints", prints)]);
    let missions = load_stacked_missions_from_file(&dir.join("stack.toml")).unwrap();
    let plan = Box::pin(build_plan(game, &missions, options)).await.unwrap();
    assert!(game.flown_from.is_empty() && game.printer.borrow().started.is_empty(), "it is only a plan");
    plan
}

#[tokio::test(start_paused = true)]
async fn a_planned_stack_is_flown_as_planned_or_not_at_all() {
    type Change = fn(&mut LeapGame, &mut RunOptions);
    let changes: [(&str, Change, Option<&str>); 5] = [
        ("as_it_was", |_, _| {}, None),
        ("ship_moved", |game, _| game.position[0] += 9_000.0, Some("ship moved 9000 m since plan")),
        ("ship_hit", |game, _| game.ship.hull_damage += 20.0, Some("hull damage increased since plan")),
        (
            "other_overlay",
            |_, options| Arc::make_mut(&mut options.overlay).preferred_ship_name = Some("Example".into()),
            Some("local overlay changed since plan was created"),
        ),
        ("other_system", |game, _| game.ship.solar_system_id += 1, Some("ship changed solar system")),
    ];
    let dir = temp_dir("stack_plan");
    for (tag, change, refusal) in changes {
        let (mut game, there) = game_at_rest();
        let mut options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
        let plan = plan_a_flight_and_a_print(&mut game, &dir, there, &options).await;
        // Its steps may not need more than it allows, and may be no raw calls, also when the hash is right.
        let mut narrow = plan.clone();
        narrow.allow.scopes.retain(|scope| scope != "industry");
        let mut raw = plan.clone();
        raw.steps[1].step = parse_mission_str(r#"[{"do": "call", "command": "stop"}]"#).unwrap()[0].step.clone();
        raw.allow.actions.push("call".into());
        for (mut forged, refusal) in [(narrow, "step craft requires scope \"industry\""), (raw, "pass --allow-raw-call")] {
            forged.plan_sha256 = forged.compute_hash().unwrap();
            let why = format!("{:#}", Box::pin(apply_plan(&mut game, &forged, &options)).await.unwrap_err());
            assert!(why.contains(refusal), "{tag}: {why}");
        }
        change(&mut game, &mut options);
        let applied = game.share(async |mut link| Box::pin(apply_plan(&mut link, &plan, &options)).await);
        let flown = applied.await;
        if let Some(refusal) = refusal {
            let error = format!("{:#}", flown.unwrap_err());
            assert!(error.contains(refusal) && game.flown_from.is_empty(), "{tag}: {error}");
            continue;
        }
        let report = flown.unwrap();
        assert_eq!(steps_of(&report), ["flight travel", "flight wait", "flight shade", "prints craft"]);
        assert!(norm(sub(game.position, there)) < 100.0, "at {:?}", game.position);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_planned_mission_still_needs_what_it_requires_when_its_turn_comes() {
    let (dir, (mut game, there)) = (temp_dir("plan_requires"), game_at_rest());
    let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
    let plan = plan_a_flight_and_a_print(&mut game, &dir, there, &options).await;
    let without_printer = game.fitted();
    game.mock.set_default("list_modules", json!({"modules": without_printer}));
    let flown = game.share(async |mut link| Box::pin(apply_plan(&mut link, &plan, &options)).await).await.unwrap();
    assert_eq!(steps_of(&flown), ["flight travel", "flight wait", "flight shade"]);
    let lacks = "prints: step 1 of 1 (craft): mission requirement not met: missing module \"Printer\"";
    assert_eq!(failures(&flown), [lacks]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_dry_run_tells_what_several_missions_would_do() {
    let (dir, (mut game, there)) = (temp_dir("dry_run"), game_at_rest());
    let dry = RunOptions { dry_run: true, ..RunOptions::default() };
    let plan = plan_a_flight_and_a_print(&mut game, &dir, there, &dry).await;
    let (report, _) = run_stack(&mut game, &dir, dry.clone()).await;
    let planned = game.share(async |mut link| Box::pin(apply_plan(&mut link, &plan, &dry)).await).await;
    for (how, report) in [("stack", report.unwrap()), ("plan", planned.unwrap())] {
        assert_eq!(steps_of(&report), ["flight travel", "prints craft", "flight wait", "flight shade"], "{how}");
        assert!(report.dry_run && report.steps.iter().all(|step| step.status == "dry_run"), "{how}: {:?}", report.steps);
    }
    assert!(game.flown_from.is_empty() && game.printer.borrow().started.is_empty(), "it only tells");
    let without_printer = game.fitted();
    game.mock.set_default("list_modules", json!({"modules": without_printer}));
    let why = format!("{:#}", run_stack(&mut game, &dir, dry).await.0.unwrap_err());
    assert!(why.contains("mission \"prints\": mission requirement not met: missing module \"Printer\""), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_mission_needs_what_it_requires_when_its_turn_comes() {
    let mission = |requires: Value, step: Value| json!({"format": 1, "requires": requires, "steps": [step]}).to_string();
    let fuel = || json!({"min_fuel": 800.0});
    let flies = &mission(fuel(), json!({"do": "travel", "point": [503_005.0, 0.0, 0.0]}));
    let casts = &mission(fuel(), json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}));
    let refuels = &mission(json!({}), json!({"do": "refuel", "to_kg": 900.0}));
    let prints = &mission(json!({"modules": ["Printer"]}), print_step());
    let prints_for_fuel = &mission(fuel(), print_step());
    let flies_anyway = &mission(json!({}), json!({"do": "travel", "point": [503_005.0, 0.0, 0.0]}));
    let refines = &mission(json!({"modules": ["Refinery"]}), json!({"do": "craft", "module": "Refinery", "recipe_id": 300}));
    let lacks_fuel = "step 1 of 1 (travel): mission requirement not met: fuel";
    let lacks_module = "step 1 of 1 (craft): mission requirement not met: missing module \"Refinery\"";
    let print_lacks_fuel = "step 1 of 1 (craft): mission requirement not met: fuel";
    for (tag, fuel_kg, missions, done, failed) in [
        ("has_it", 900.0, [("flies", flies), ("prints", prints)], vec!["craft", "travel"], None),
        // These two go on beside each other, but the second waits for the fuel that the first loads.
        ("gets_it", 300.0, [("refuels", refuels), ("flies", flies)], vec!["refuel", "travel"], None),
        ("never_gets_it", 300.0, [("flies", flies), ("prints", prints)], vec!["craft"], Some(lacks_fuel)),
        // The cast of the first leaves too little for the second.
        ("has_it_no_more", 900.0, [("casts", casts), ("flies", flies)], vec!["cast"], Some(lacks_fuel)),
        ("misses_a_module", 900.0, [("refines", refines), ("flies", flies)], vec!["travel"], Some(lacks_module)),
        ("waits_in_vain", 900.0, [("prints", prints), ("refines", refines)], vec!["craft"], Some(lacks_module)),
        // It could go on beside the first one, if it did not lack the fuel.
        ("beside", 300.0, [("flies", flies_anyway), ("prints", prints_for_fuel)], vec!["travel"], Some(print_lacks_fuel)),
    ] {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &missions);
        let (mut game, _) = game_at_rest();
        (game.fuel_kg, game.hold_kg) = (fuel_kg, 700.0);
        game.fit_cast_gear();
        let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
        let modules: Vec<Value> = game.fitted().into_iter().chain([printer]).collect();
        game.mock.set_default("list_modules", json!({"modules": modules}));
        game.printer.borrow_mut().job_s = Some(30.0);
        let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
        let report = report.unwrap();
        let mut steps: Vec<&str> = report.steps.iter().map(|done| &done.step[..]).collect();
        steps.sort();
        assert_eq!((steps, report.failed.len()), (done, usize::from(failed.is_some())), "{tag}: {:?}", report.failed);
        assert!(report.failed.iter().all(|given_up| given_up.error.contains(failed.unwrap())), "{tag}: {:?}", report.failed);
        // A mission that waits asks for nothing that the loop does not ask for anyway.
        assert!(game.calls["list_modules"] <= 3, "{tag}: {:?}", game.calls);
        // One that lacks nothing does not wait for the flight of another.
        assert!(tag != "has_it" || game.printer.borrow().started[0] < 5.0, "{:?}", game.printer.borrow());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The loop looks at the modules once a minute. A mission that joins goes by what the ship has then.
#[tokio::test(start_paused = true)]
async fn a_mission_waits_for_a_module_that_has_just_gone() {
    fn show(game: &mut LeapGame, with_printer: bool) {
        let printer = json!({"module_id": PRINTER_ID, "type_name": "Printer", "online": true});
        let modules: Vec<Value> = game.fitted().into_iter().chain(with_printer.then_some(printer)).collect();
        game.mock.set_default("list_modules", json!({"modules": modules}));
    }
    let dir = temp_dir("module_gone");
    let waits = json!([{"do": "wait", "seconds": 40}]).to_string();
    let prints = json!({"format": 1, "requires": {"modules": ["Printer"]}, "steps": [print_step()]}).to_string();
    let (path, missions) = (dir.clone(), [("waits", waits), ("prints", prints)]);
    put_all_on_stack(&dir, &missions[..1]);
    let (mut game, _) = game_at_rest();
    show(&mut game, true);
    game.printer.borrow_mut().job_s = Some(5.0);
    game.later = vec![(3.0, |game| show(game, false)), (20.0, |game| show(game, true))];
    game.then = Some((5.0, Box::new(move || put_all_on_stack(&path, &missions))));
    let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
    let report = report.unwrap();
    let started_s = game.printer.borrow().started.clone();
    assert!(report.failed.is_empty() && matches!(started_s[..], [20.0..25.0]), "{started_s:?}, {:?}", report.failed);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn a_stack_run_begins_nothing_when_a_mission_may_not_fly_or_the_ship_is_in_danger() {
    let text = |allowed: &str, steps: &str| {
        format!("mission \"Example\"\nformat 1\nallow scopes observe, nav, ship, cargo, industry\n\
            allow actions {allowed}\n---\n{steps}\n")
    };
    let fly = text("travel", "travel point 503005 0 0");
    let rounds = r#"[{"do": "wreck_round", "lookouts": [{"point": [9e9, 0, 0]}], "repeat": true}]"#.to_owned();
    for (tag, second, attacked, why) in [
        ("repeats", &rounds, false, "only the daemon does"),
        ("in_danger", &fly, true, "flight refused by safety preflight"),
    ] {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &[("first", &fly), ("second", second)]);
        let (mut game, _) = game_at_rest();
        if attacked {
            // From eight a Leap would still save it.
            game.raiders = vec![("Shambler", [501_505.0, 1_000.0, 0.0], [0.0; 3]); 12];
            game.attackers = vec!["Shambler"];
        }
        let (report, _) = run_stack(&mut game, &dir, RunOptions::default()).await;
        let error = format!("{:#}", report.unwrap_err());
        assert!(error.contains(why) && game.flown_from.is_empty(), "{tag}: {error}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
