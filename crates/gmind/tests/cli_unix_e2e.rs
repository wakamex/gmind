//! End-to-end CLI tests exercising the compiled `gmind` binary against a real framed Unix domain
//! socket server (instances, pair, doctor, status, events, run --dry-run, and live run).

#![cfg(unix)]

use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixListener;

fn gmind_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gmind")
}

/// The game renews its sign of life every 2 s, and gmind takes one older than 30 s for that of a game that has ended. The
/// games of these tests give theirs once, for as long as a test can last.
const NEVER_STALE_S: f64 = 3_600.0;

fn registry_path_under(home: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        home.join("Library")
            .join("Application Support")
            .join("frontier-client-api")
            .join("registry")
    }
    #[cfg(not(target_os = "macos"))]
    {
        home.join(".local")
            .join("share")
            .join("frontier-client-api")
            .join("registry")
    }
}

async fn read_frame(stream: &mut tokio::net::UnixStream) -> Option<Value> {
    let mut hdr = [0u8; 4];
    stream.read_exact(&mut hdr).await.ok()?;
    let len = u32::from_be_bytes(hdr) as usize;
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).await.ok()?;
    serde_json::from_slice(&buf).ok()
}

async fn write_frame(stream: &mut tokio::net::UnixStream, value: &Value) {
    let bytes = serde_json::to_vec(value).unwrap();
    let len = (bytes.len() as u32).to_be_bytes();
    stream.write_all(&len).await.unwrap();
    stream.write_all(&bytes).await.unwrap();
    stream.flush().await.unwrap();
}

fn handle_catalog_call(
    cmd: &str,
    shaded: &Arc<AtomicBool>,
    craft_started: &Arc<AtomicBool>,
    craft_collected: &Arc<AtomicBool>,
) -> Value {
    match cmd {
        "get_ship_state" => json!({
            "in_space": true,
            "ball_id": "self-1",
            "ship_name": "E2E Scout",
            "type_name": "Reflex",
            "solar_system_id": 30000001,
            "position": [10_000.0, 0.0, 0.0],
            "speed": 0.0
        }),
        "get_temperature" => {
            let ext = if shaded.load(Ordering::SeqCst) {
                95.0
            } else {
                540.0
            };
            json!({"external": ext, "internal": 150.0, "overheat_at": 500.0})
        }
        "get_shell_status" => json!({"shell_points": 3.0, "shell_points_cap": 100.0}),
        "get_vitals" => json!({
            "hull_hp": 2000.0,
            "hull_damage": 0.0,
            "capacitor": 240.0,
            "capacitor_capacity": 250.0,
            "fuel": 500.0
        }),
        // Another hull of the same character, parked beside the ship.
        "list_ships" => json!({"ships": [
            {
                "ball_id": "self-2", "pilot_id": 1001, "pilot_name": "MacPilot", "npc": false,
                "distance": 2_400.0, "speed": 0.0
            },
            {"ball_id": "npc-1", "type_name": "Silphid", "npc": true, "distance": 3_100.0, "speed": null}
        ]}),
        "list_modules" => json!({
            "modules": [
                {"module_id": 1, "type_name": "Emergency Printer", "group_name": "Printer", "online": true}
            ]
        }),
        "list_industry" => {
            let has_job = craft_started.load(Ordering::SeqCst) && !craft_collected.load(Ordering::SeqCst);
            let job = has_job.then(|| json!({"recipe_id": 68, "state": "ready"}));
            json!({"modules": [
                {"module_id": 1, "name": "Emergency Printer", "kind": "printer", "online": true, "job": job},
            ]})
        }
        "start_job" => {
            craft_started.store(true, Ordering::SeqCst);
            craft_collected.store(false, Ordering::SeqCst);
            json!({"ok": true})
        }
        "collect_output" => {
            craft_collected.store(true, Ordering::SeqCst);
            json!({"items": [{"type_name": "Thermal Salve", "quantity": 2.0}]})
        }
        "list_nearby" => json!({
            "objects": [
                {"ball_id": "ast-e2e", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_800.0}
            ]
        }),
        "get_direction" => json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 2_000.0, "distance": 1_800.0}),
        "list_landmarks" => json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        "fly_to" => {
            shaded.store(true, Ordering::SeqCst);
            json!({"ok": true})
        }
        "stop" => json!({"ok": true}),
        "get_flight_input" => json!({"guided": {"flight": null}}),
        other => json!({"echo": other}),
    }
}

#[tokio::test]
async fn end_to_end_cli_over_framed_unix_socket() {
    use std::os::unix::fs::PermissionsExt;

    let unique = format!("gmind-e2e-{}", std::process::id());
    let home = std::env::temp_dir().join(&unique);
    let _ = std::fs::remove_dir_all(&home);
    let reg_dir = registry_path_under(&home);
    std::fs::create_dir_all(&reg_dir).unwrap();
    std::fs::set_permissions(&reg_dir, std::fs::Permissions::from_mode(0o700)).unwrap();

    // Keep the Unix socket path short so macOS's 103-byte sun_path limit is never exceeded.
    let sock_path = PathBuf::from(format!("/tmp/{unique}.sock"));
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).unwrap();

    let token_dir = home.join("tokens");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();

    let reg_entry = json!({
        "schema": 1,
        "instance_id": "client-e2e-aabbccdd",
        "pid": std::process::id(),
        "socket_path": sock_path.to_str().unwrap(),
        "started_at": now - 5.0,
        "heartbeat": now + NEVER_STALE_S,
        "character_id": 1001,
        "character_name": "MacPilot",
        "solar_system_id": 30000001
    });
    std::fs::write(reg_dir.join("client-e2e-aabbccdd.json"), reg_entry.to_string()).unwrap();

    let shaded = Arc::new(AtomicBool::new(false));
    let fly_seen = Arc::new(AtomicBool::new(false));
    let lease_released = Arc::new(AtomicBool::new(false));
    let craft_started = Arc::new(AtomicBool::new(false));
    let craft_collected = Arc::new(AtomicBool::new(false));

    let shaded_srv = shaded.clone();
    let fly_srv = fly_seen.clone();
    let rel_srv = lease_released.clone();
    let cs_srv = craft_started.clone();
    let cc_srv = craft_collected.clone();

    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let shaded_c = shaded_srv.clone();
            let fly_c = fly_srv.clone();
            let rel_c = rel_srv.clone();
            let cs_c = cs_srv.clone();
            let cc_c = cc_srv.clone();
            tokio::spawn(async move {
                while let Some(msg) = read_frame(&mut stream).await {
                    if let Some(batch) = msg.as_array() {
                        let replies: Vec<Value> = batch
                            .iter()
                            .map(|item| {
                                let id = item["id"].as_u64().unwrap();
                                let cmd = item["params"]["command"].as_str().unwrap();
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": handle_catalog_call(cmd, &shaded_c, &cs_c, &cc_c)
                                })
                            })
                            .collect();
                        write_frame(&mut stream, &Value::Array(replies)).await;
                        continue;
                    }

                    let id = msg["id"].as_u64().unwrap();
                    let method = msg["method"].as_str().unwrap();
                    let params = &msg["params"];

                    match method {
                        "handshake" => {
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "id": id, "result": {"protocol": 1}}),
                            )
                            .await;
                        }
                        "ping" => {
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "id": id, "result": {"pong": true}}),
                            )
                            .await;
                        }
                        "pair" => {
                            write_frame(
                                &mut stream,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "token": "e2e_token_43_chars_long_1234567890123456789",
                                        "program": params["program"],
                                        "character": params["character"],
                                        "scopes": params["scopes"],
                                        "created": "2026-12-21T00:00:00Z"
                                    }
                                }),
                            )
                            .await;
                        }
                        "control_claim" => {
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "id": id, "result": {"lease": "e2e-lease-1", "ttl_seconds": 120}}),
                            )
                            .await;
                        }
                        "control_renew" => {
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}}),
                            )
                            .await;
                        }
                        "control_release" => {
                            rel_c.store(true, Ordering::SeqCst);
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}}),
                            )
                            .await;
                        }
                        "subscribe" => {
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "id": id, "result": {"events": ["temp", "nav"]}}),
                            )
                            .await;
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "method": "event", "params": {"event": "temp", "external": 100.0}}),
                            )
                            .await;
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "method": "event", "params": {"event": "nav", "speed": 0.0}}),
                            )
                            .await;
                            break;
                        }
                        "call" => {
                            let cmd = params["command"].as_str().unwrap();
                            if cmd == "fly_to" {
                                fly_c.store(true, Ordering::SeqCst);
                            }
                            let result = handle_catalog_call(cmd, &shaded_c, &cs_c, &cc_c);
                            write_frame(
                                &mut stream,
                                &json!({"jsonrpc": "2.0", "id": id, "result": result}),
                            )
                            .await;
                        }
                        _ => {
                            write_frame(
                                &mut stream,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": {"code": -32601, "message": "unknown", "data": {"code": "unknown"}}
                                }),
                            )
                            .await;
                        }
                    }
                }
            });
        }
    });

    // 1. instances sees our live MacPilot entry.
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        move || {
            Command::new(gmind_bin())
                .args(["instances", "--json"])
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "instances failed: {}", String::from_utf8_lossy(&out.stderr));
    let inst_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(inst_json["instances"][0]["character_name"], "MacPilot");

    // 2. pair saves token privately without printing the token value.
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        move || {
            Command::new(gmind_bin())
                .args(["pair"])
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "pair failed: {}", String::from_utf8_lossy(&out.stderr));
    let pair_stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!pair_stdout.contains("e2e_token_43_chars"));

    // 3. doctor passes handshake, ping, token, and authenticated read.
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        move || {
            Command::new(gmind_bin())
                .args(["doctor", "--json"])
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success());
    let doc_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    let checks = doc_json["checks"].as_array().unwrap();
    assert!(checks.iter().any(|c| c["check"] == "handshake" && c["status"] == "PASS"));
    assert!(checks.iter().any(|c| c["check"] == "auth_read" && c["status"] == "PASS"));

    // 4. status returns safe preflight and fitted module.
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        move || {
            Command::new(gmind_bin())
                .args(["status", "--json"])
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "status failed: {}", String::from_utf8_lossy(&out.stderr));
    let status_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(status_json["preflight_safe"], true);
    assert_eq!(status_json["modules"][0]["type_name"], "Emergency Printer");
    assert_eq!(status_json["warnings"].as_array().unwrap().len(), 1);
    let warning = "\"Silphid\" 3.1 km leave a ship alone until a laser touches one of them";
    assert!(status_json["warnings"][0].as_str().unwrap().starts_with(warning));
    let out = tokio::task::spawn_blocking({
        let (home, token_dir) = (home.clone(), token_dir.clone());
        move || {
            let mut status = Command::new(gmind_bin());
            status.arg("status").env("HOME", &home).env("GMIND_TOKEN_DIR", &token_dir).output().unwrap()
        }
    });
    let status = String::from_utf8(out.await.unwrap().stdout).unwrap();
    for line in ["NPC ships: Silphid at 3.1 km\n", &format!("Warning: {warning}"), "Preflight: SAFE\n"] {
        assert!(status.contains(line), "no {line:?} in {status}");
    }

    // 5. events streams 2 events and exits cleanly.
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        move || {
            Command::new(gmind_bin())
                .args(["events", "--limit", "2", "--json"])
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "events failed: {}", String::from_utf8_lossy(&out.stderr));
    let lines: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().lines().collect();
    assert_eq!(lines.len(), 2);

    // 6. run --dry-run plans asteroid shade without calling fly_to.
    let mission_path = home.join("test-mission.json");
    let mission = json!({
        "allow": {"scopes": ["observe", "nav", "ship"]},
        "steps": [{"do": "travel", "target": {"category": "Asteroid"}, "shade": true}],
    });
    std::fs::write(&mission_path, mission.to_string()).unwrap();
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        let m = mission_path.clone();
        move || {
            Command::new(gmind_bin())
                .args(["run", "--dry-run", "--json"])
                .arg(&m)
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "dry-run failed: {}", String::from_utf8_lossy(&out.stderr));
    let dry_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(dry_json["steps"][0]["detail"]["target_ball_id"], "ast-e2e");
    assert!(!fly_seen.load(Ordering::SeqCst));

    // 7. plan -> plan --diff -> run of the saved plan, with a parameterized plain-text .gmind mission.
    let gmind_mission_path = home.join("shade.gmind");
    std::fs::write(
        &gmind_mission_path,
        "mission \"E2E Shade\"\nformat 1\nallow scopes observe, nav, ship\nallow actions travel, wait\nparam wait_s: seconds = 1 [0..60]\n---\ntravel category:Asteroid shade\nwait $wait_s\n",
    )
    .unwrap();
    let plan_path = home.join("e2e.plan.json");
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        let m = gmind_mission_path.clone();
        let p = plan_path.clone();
        move || {
            Command::new(gmind_bin())
                .args(["plan", "--param", "wait_s=0", "--out"])
                .arg(&p)
                .arg(&m)
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "plan failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(plan_path.exists());
    assert!(!fly_seen.load(Ordering::SeqCst));

    // 7b. plan --diff compares updated parameter binding against the saved baseline plan.
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        let m = gmind_mission_path.clone();
        let p = plan_path.clone();
        move || {
            Command::new(gmind_bin())
                .args(["plan", "--param", "wait_s=15", "--diff"])
                .arg(&p)
                .arg("--json")
                .arg(&m)
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "plan --diff failed: {}", String::from_utf8_lossy(&out.stderr));
    let diff_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(diff_json["diff"]["mission_changed"], true);
    assert!(diff_json["diff"]["step_diffs"].as_array().is_some_and(|a| !a.is_empty()));

    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        let p = plan_path.clone();
        move || {
            Command::new(gmind_bin())
                .args(["run", "--json"])
                .arg(&p)
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "run of the plan failed: {}", String::from_utf8_lossy(&out.stderr));
    let planned_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(planned_json["dry_run"], false);
    assert!(fly_seen.load(Ordering::SeqCst));
    assert!(lease_released.load(Ordering::SeqCst));

    // 8. live run claims lease, flies into shade, and releases lease.
    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        let m = mission_path.clone();
        move || {
            Command::new(gmind_bin())
                .arg("run")
                .arg(&m)
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    let [told, report] = [&out.stderr, &out.stdout].map(|text| String::from_utf8_lossy(text));
    assert!(out.status.success(), "live run failed: {told}");
    assert!(told.contains("travel is done."), "{told}");
    assert!(report.starts_with("COMPLETED: ") && report.contains(r#""shaded":true"#), "{report}");
    assert!(fly_seen.load(Ordering::SeqCst));
    assert!(lease_released.load(Ordering::SeqCst));

    // 9. Several missions over the real Unix socket: stack add -> plan -> run of the plan, of the stack and of the files.
    let craft_mission_path = home.join("craft.gmind");
    std::fs::write(
        &craft_mission_path,
        "mission \"E2E Craft\"\nformat 1\nallow scopes observe, nav, cargo, industry\nallow actions craft\nrequire module \"Emergency Printer\"\n---\ncraft \"Emergency Printer\" recipe=68 runs=1\n",
    )
    .unwrap();
    let stack_toml = home.join("active.toml");
    let stack_plan = home.join("stack.plan.json");

    let out = tokio::task::spawn_blocking({
        let s = stack_toml.clone();
        let m = gmind_mission_path.clone();
        move || {
            Command::new(gmind_bin())
                .args(["stack", "add"])
                .arg(&s)
                .args(["--priority", "1", "--id", "shade-fg", "--param", "wait_s=0"])
                .arg(&m)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "stack add 1 failed: {}", String::from_utf8_lossy(&out.stderr));

    let out = tokio::task::spawn_blocking({
        let s = stack_toml.clone();
        let m = craft_mission_path.clone();
        move || {
            Command::new(gmind_bin())
                .args(["stack", "add"])
                .arg(&s)
                .args(["--priority", "2", "--id", "craft-bg"])
                .arg(&m)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "stack add 2 failed: {}", String::from_utf8_lossy(&out.stderr));

    let out = tokio::task::spawn_blocking({
        let home = home.clone();
        let token_dir = token_dir.clone();
        let s = stack_toml.clone();
        let sp = stack_plan.clone();
        move || {
            Command::new(gmind_bin())
                .arg("plan")
                .arg(&s)
                .args(["--out"])
                .arg(&sp)
                .arg("--json")
                .env("HOME", &home)
                .env("GMIND_TOKEN_DIR", &token_dir)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(out.status.success(), "plan of the stack failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(stack_plan.exists());

    let stack = ["shade-fg travel", "shade-fg wait", "craft-bg craft"];
    let files = ["E2E Shade travel", "E2E Shade wait", "E2E Craft craft"];
    for (given, flown) in [
        (vec![stack_plan], stack),
        (vec![stack_toml], stack),
        (vec![gmind_mission_path, craft_mission_path], files),
    ] {
        craft_started.store(false, Ordering::SeqCst);
        craft_collected.store(false, Ordering::SeqCst);
        let mut run = Command::new(gmind_bin());
        run.args(["run", "--json"]).args(&given).env("HOME", &home).env("GMIND_TOKEN_DIR", &token_dir);
        let out = tokio::task::spawn_blocking(move || run.output().unwrap()).await.unwrap();
        assert!(out.status.success(), "run of {given:?} failed: {}", String::from_utf8_lossy(&out.stderr));
        assert!(!String::from_utf8_lossy(&out.stderr).contains("is done."), "a program reads the report");
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        let name = |done: &Value| format!("{} {}", done["mission"].as_str().unwrap(), done["step"].as_str().unwrap());
        let done: BTreeSet<String> = report["steps"].as_array().unwrap().iter().map(name).collect();
        assert_eq!(done, flown.map(String::from).into(), "{given:?}");
        assert!(craft_started.load(Ordering::SeqCst) && craft_collected.load(Ordering::SeqCst), "{given:?}");
    }

    server.abort();
    let _ = std::fs::remove_file(&sock_path);
    let _ = std::fs::remove_dir_all(&home);
}

/// How the fake game takes control away from a program that flies.
#[derive(Clone, Copy, PartialEq)]
enum ControlLoss {
    /// The daemon's loop stands still for a while, so its watchdog hands control over.
    LoopHangs,
    /// Another program holds the lease when the program next renews it.
    TakenOver,
    Never,
}

#[derive(Default)]
struct FakeControl {
    /// Leases granted to the program.
    claims: u32,
    /// Set once the program lost control: when the other one lets go of it.
    free_at: Option<Instant>,
    /// Whether the ship is on a flight. It gets nowhere, and ends only with the control.
    flies: bool,
    /// The messages that the wallet has signed.
    signed: Vec<String>,
    /// The programs that were paired, each with its scopes.
    paired: Vec<(String, Value)>,
    /// Whether the game has stopped drawing its world, and how often somebody has switched that.
    render_off: bool,
    switches: u32,
}

/// The fake game's answer to one framed message.
fn answer(msg: Value, loss: ControlLoss, control: &Mutex<FakeControl>) -> Value {
    let idle = Arc::new(AtomicBool::new(true));
    let read = |params: &Value| {
        let command = params["command"].as_str().unwrap();
        let mut c = control.lock().unwrap();
        c.flies |= command == "fly_to";
        match command {
            "get_flight_input" if c.flies => json!({"guided": {"flight": {"distance": 100.0}}}),
            "get_flight_input" => json!({"guided": {"flight": null, "last_end": "control was lost"}}),
            "get_render_off" => json!({"render_off": c.render_off}),
            _ => handle_catalog_call(command, &idle, &idle, &idle),
        }
    };
    if let Some(batch) = msg.as_array() {
        return batch
            .iter()
            .map(|c| json!({"jsonrpc": "2.0", "id": c["id"], "result": read(&c["params"])}))
            .collect();
    }

    if matches!(msg["params"]["command"].as_str(), Some("sign_dapp_message" | "set_render_off")) {
        let mut c = control.lock().unwrap();
        let (is_free, lease) = (c.claims == 0 || c.free_at.is_some(), format!("lease-{}", c.claims));
        if is_free || msg["params"]["control"] == json!({"controller_id": "gmind-daemon", "lease": lease}) {
            if let Some(on) = msg["params"]["arguments"]["on"].as_bool() {
                (c.render_off, c.switches) = (on, c.switches + 1);
                return json!({"jsonrpc": "2.0", "id": msg["id"], "result": {"render_off": on}});
            }
            c.signed.push(msg["params"]["arguments"]["message"].as_str().unwrap().to_owned());
            let signature = json!({"bytes": "of the message", "signature": "by the wallet"});
            return json!({"jsonrpc": "2.0", "id": msg["id"], "result": signature});
        }
        let refusal = json!({"code": -32001, "message": "Another writer has it.", "data": {"code": "control_busy"}});
        return json!({"jsonrpc": "2.0", "id": msg["id"], "error": refusal});
    }
    let is_order = matches!(msg["params"]["command"].as_str(), Some("fly_to" | "stop"));
    if msg["method"] == "call" && !(is_order && msg["params"]["control"].is_null()) {
        return json!({"jsonrpc": "2.0", "id": msg["id"], "result": read(&msg["params"])});
    }
    let mut c = control.lock().unwrap();
    let hand_over = |c: &mut FakeControl| {
        c.free_at.get_or_insert(Instant::now() + Duration::from_secs(1));
        c.flies = false;
    };
    let taken = c.free_at.is_some_and(|t| Instant::now() < t);
    let result = match msg["method"].as_str().unwrap() {
        "call" => Err("control_required"),
        "handshake" => Ok(json!({"protocol": 1})),
        "pair" => {
            c.paired.push((msg["params"]["program"].as_str().unwrap().to_owned(), msg["params"]["scopes"].clone()));
            Ok(json!({
                "token": "e2e_token_43_chars_long_1234567890123456789",
                "program": msg["params"]["program"],
                "character": msg["params"]["character"],
                "scopes": msg["params"]["scopes"],
                "created": "2026-12-21T00:00:00Z"
            }))
        }
        "subscribe" => Ok(json!({"events": ["temp"]})),
        "control_status" => Ok(json!({"writer": {"controller_id": "other-guard"}})),
        "control_claim" if taken => Err("control_busy"),
        "control_claim" => {
            c.claims += 1;
            Ok(json!({"lease": format!("lease-{}", c.claims)}))
        }
        "control_renew" if loss == ControlLoss::TakenOver && c.claims == 1 => {
            hand_over(&mut c);
            Err("control_required")
        }
        "control_release" => {
            hand_over(&mut c);
            Ok(json!({"ok": true}))
        }
        _ => Ok(json!({"ok": true})),
    };
    match result {
        Ok(result) => json!({"jsonrpc": "2.0", "id": msg["id"], "result": result}),
        Err(code) => json!({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "error": {"code": -32001, "message": "no control", "data": {"code": code}}
        }),
    }
}

/// A fake game with a paired program, and in its folder a flight that takes no end until the program loses control.
struct FakeGame {
    home: PathBuf,
    sock_path: PathBuf,
    control: Arc<Mutex<FakeControl>>,
    server: tokio::task::JoinHandle<()>,
}

impl FakeGame {
    fn start(loss: ControlLoss, name: &str) -> Self {
        use std::os::unix::fs::PermissionsExt;

        let unique = format!("gmind-{name}-{}", std::process::id());
        let home = std::env::temp_dir().join(&unique);
        let _ = std::fs::remove_dir_all(&home);
        let reg_dir = registry_path_under(&home);
        std::fs::create_dir_all(&reg_dir).unwrap();
        std::fs::set_permissions(&reg_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let sock_path = PathBuf::from(format!("/tmp/{unique}.sock"));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
        let instance = format!("client-{name}-aabbccdd");
        let reg_entry = json!({
            "schema": 1,
            "instance_id": instance,
            "pid": std::process::id(),
            "socket_path": sock_path,
            "started_at": now,
            "heartbeat": now + NEVER_STALE_S,
            "character_id": 1001,
            "character_name": "MacPilot",
            "solar_system_id": 30000001
        });
        std::fs::write(reg_dir.join(format!("{instance}.json")), reg_entry.to_string()).unwrap();
        let flight = json!({
            "allow": {"scopes": ["observe", "nav", "ship"]},
            "steps": [{"do": "travel", "point": [12_000.0, 0.0, 0.0], "gap": 100}],
        });
        std::fs::write(home.join("flight.json"), flight.to_string()).unwrap();

        let control = Arc::new(Mutex::new(FakeControl::default()));
        let game = Arc::clone(&control);
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let game = Arc::clone(&game);
                tokio::spawn(async move {
                    while let Some(msg) = read_frame(&mut stream).await {
                        let listens = msg["method"] == "subscribe";
                        let reply = answer(msg, loss, &game);
                        write_frame(&mut stream, &reply).await;
                        // Events come, and go into the log, also while the program's loop hangs.
                        if listens {
                            loop {
                                let event = json!({"event": "temp", "external": 100.0});
                                let note = json!({"jsonrpc": "2.0", "method": "event", "params": event});
                                write_frame(&mut stream, &note).await;
                                tokio::time::sleep(Duration::from_millis(500)).await;
                            }
                        }
                    }
                });
            }
        });
        let game = Self { home, sock_path, control, server };
        assert!(game.gmind().arg("pair").output().unwrap().status.success());
        game
    }

    fn gmind(&self) -> Command {
        let mut cmd = Command::new(gmind_bin());
        cmd.env("HOME", &self.home).env("GMIND_TOKEN_DIR", self.home.join("tokens"));
        cmd.env("GMIND_COMMS", self.home.join("comms.toml")).env("GMIND_ROSTER", self.home.join("roster.toml"));
        cmd
    }

    /// Leases granted to the program so far.
    fn claims(&self) -> u32 {
        self.control.lock().unwrap().claims
    }

    /// The daemon, once it flies.
    async fn flying_daemon(&self) -> Running {
        self.flying_daemon_with(&[]).await
    }

    async fn flying_daemon_with(&self, options: &[&str]) -> Running {
        self.control.lock().unwrap().flies = false;
        let mut daemon = self.gmind();
        daemon.args(["daemon", "run"]).args(options);
        for file in ["stack", "control", "status", "atlas", "overlay"] {
            daemon.arg(format!("--{file}")).arg(self.home.join(file));
        }
        std::fs::write(self.home.join("stack"), FLIGHT).unwrap();
        let daemon = Running(daemon.spawn().unwrap());
        let deadline = Instant::now() + Duration::from_secs(25);
        while Instant::now() < deadline && !self.control.lock().unwrap().flies {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        daemon
    }

    fn flies_under_one_lease(&self) -> bool {
        let control = self.control.lock().unwrap();
        control.flies && control.claims == 1
    }
}

impl Drop for FakeGame {
    fn drop(&mut self) {
        self.server.abort();
        let _ = std::fs::remove_dir_all(&self.home);
        let _ = std::fs::remove_file(&self.sock_path);
    }
}

/// A stack with a flight that does not end.
const FLIGHT: &str = "format = 1\n[[missions]]\nid = \"flight\"\npriority = 2\npath = \"flight.json\"\n";

/// A program that ends with its test, also when that fails.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Runs the daemon until it loses control, and checks that it starts a fresh session and claims control again once
/// the other program lets go.
async fn daemon_regains_control_after(loss: ControlLoss, name: &str) {
    let game = FakeGame::start(loss, name);
    let home = &game.home;
    let log = home.join("watch.ndjson");
    let mut daemon = game.gmind();
    daemon.args(["daemon", "run", "--deadman-timeout-s", "2", "--log"]).arg(&log);
    for file in ["stack", "control", "status", "atlas", "overlay"] {
        daemon.arg(format!("--{file}")).arg(home.join(file));
    }
    std::fs::write(home.join("stack"), FLIGHT).unwrap();
    let daemon = Running(daemon.spawn().unwrap());

    let sessions = || {
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        let records = text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok());
        records.filter(|r| r["kind"] == "meta" && r["name"] == "start").count()
    };
    let deadline = Instant::now() + Duration::from_secs(25);
    if loss == ControlLoss::LoopHangs {
        while Instant::now() < deadline && game.claims() < 1 {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        // The loop reads its control file on every round, and reading from a pipe waits for its writer to end.
        let pipe = home.join("control");
        assert!(Command::new("mkfifo").arg(&pipe).status().unwrap().success());
        let writer = std::fs::OpenOptions::new().write(true).open(&pipe).unwrap();
        std::fs::remove_file(&pipe).unwrap();
        while Instant::now() < deadline && game.control.lock().unwrap().free_at.is_none() {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        drop(writer);
    }
    while Instant::now() < deadline && (sessions() < 2 || game.claims() < 2) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    drop(daemon);
    assert_eq!((sessions(), game.claims()), (2, 2), "sessions started and leases granted");
}

#[tokio::test(flavor = "multi_thread")]
async fn daemon_regains_control_after_its_watchdog_gave_it_up() {
    daemon_regains_control_after(ControlLoss::LoopHangs, "hang").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn daemon_regains_control_after_another_program_took_it() {
    daemon_regains_control_after(ControlLoss::TakenOver, "taken").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_wallet_signs_for_the_command_line_while_the_daemon_flies() {
    let game = FakeGame::start(ControlLoss::Never, "wallet");
    let call = |command: &str, arguments: Value| {
        let out = game.gmind().args(["call", command, &arguments.to_string()]).output().unwrap();
        (out.status.success(), String::from_utf8([out.stdout, out.stderr].concat()).unwrap())
    };
    let signs = |message: &str| {
        let (went, said) = call("sign_dapp_message", json!({"message": message}));
        assert!(went && said.contains("by the wallet"), "{said}");
    };
    signs("at rest");

    let daemon = game.flying_daemon().await;
    signs("in flight");
    signs("again");
    let (went, said) = call("stop", json!({}));
    assert!(!went && said.contains("control_required"), "what needs the ship borrows no lease: {said}");
    assert!(game.flies_under_one_lease());
    drop(daemon);
    assert_eq!(game.control.lock().unwrap().signed, ["at rest", "in flight", "again"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_game_draws_its_world_for_a_while_and_then_stops_again_also_beside_a_flight() {
    let game = FakeGame::start(ControlLoss::Never, "render");
    let drawing = || {
        let control = game.control.lock().unwrap();
        (!control.render_off, control.switches)
    };
    let render = |args: &[&str]| {
        let out = game.gmind().arg("render").args(args).output().unwrap();
        (out.status.success(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    let look = ["--", "sh", "-c", r#""$0" call get_render_off"#, gmind_bin()];
    let (went, looked, said) = render(&look);
    assert!(went && looked.contains(r#""render_off": false"#) && said.contains("already"), "{looked}{said}");
    assert!(render(&[]).0, "there is nothing to wait for");
    assert_eq!(drawing(), (true, 0), "it draws on, as before");

    game.control.lock().unwrap().render_off = true;
    assert_eq!((render(&look).0, drawing()), (true, (false, 2)), "at rest");
    let daemon = game.flying_daemon().await;
    let mut switches = 2;
    for (args, goes_well, says) in [
        (&look[..], true, ""),
        (&["--", "sh", "-c", "exit 3"], false, "sh ended with exit status: 3"),
        (&["--", "/no/such/program"], false, "starting /no/such/program"),
        (&["--max-s", "1"], true, ""),
        (&["--max-s", "1", "--", "sleep", "60"], false, "sleep 60 did not end within 1 s"),
    ] {
        let (went, looked, said) = render(args);
        switches += 2;
        assert_eq!((went, drawing()), (goes_well, (false, switches)), "{args:?}: {said}");
        assert!(said.contains(says) && looked.contains(r#""render_off": false"#) == (args == look), "{looked}{said}");
    }
    for signal in ["-INT", "-TERM"] {
        let mut waits = Running(game.gmind().arg("render").spawn().unwrap());
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && !drawing().0 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(Command::new("kill").args([signal, &waits.0.id().to_string()]).status().unwrap().success());
        switches += 2;
        assert_eq!((waits.0.wait().unwrap().success(), drawing()), (true, (false, switches)), "{signal}");
    }
    let draws = game.gmind().args(["call", "set_render_off", r#"{"on": false}"#]).status().unwrap();
    assert_eq!((draws.success(), drawing()), (true, (true, switches + 1)));
    assert!(game.flies_under_one_lease());
    drop(daemon);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_daemon_that_starts_again_leaves_a_picture_on_that_somebody_has_turned_on() {
    let game = FakeGame::start(ControlLoss::Never, "picture");
    for (run, looks_after_it) in [("first.ndjson", true), ("second.ndjson", false)] {
        let path = game.home.join(run);
        let daemon = game.flying_daemon_with(&["--render-off", "--log", path.to_str().unwrap()]).await;
        let deadline = Instant::now() + Duration::from_secs(25);
        let mut log = String::new();
        while Instant::now() < deadline && !log.contains("fly_to") {
            tokio::time::sleep(Duration::from_millis(100)).await;
            log = std::fs::read_to_string(&path).unwrap_or_default();
        }
        drop(daemon);
        assert!(log.contains("fly_to"), "it flew: {log}");
        assert_eq!(log.contains("render_off"), looks_after_it, "{run}: {log}");
        assert_eq!(std::mem::take(&mut game.control.lock().unwrap().render_off), looks_after_it, "{run}");
    }
}

/// Ends the daemon that has written this status, because a swap leaves one that is nobody's child.
struct Swapped(PathBuf);

impl Swapped {
    fn status(&self) -> Value {
        let text = std::fs::read_to_string(&self.0).unwrap_or_default();
        serde_json::from_str(&text).unwrap_or_default()
    }

    /// The process of a daemon that rests, once it has looked at the game again.
    async fn looks_again(&self) -> u64 {
        let before = self.status()["ticks"].clone();
        let deadline = Instant::now() + Duration::from_secs(25);
        while self.status()["ticks"] == before {
            assert!(Instant::now() < deadline, "no daemon flies: {}", self.status());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        self.status()["pid"].as_u64().unwrap()
    }
}

impl Drop for Swapped {
    fn drop(&mut self) {
        if let Some(pid) = self.status()["pid"].as_u64() {
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_swap_that_fails_leaves_the_ship_with_its_daemon() {
    use std::os::unix::fs::PermissionsExt;

    let game = FakeGame::start(ControlLoss::Never, "swap");
    let at = |name: &str| game.home.join(name);
    let program = |name: &str, does: &str| {
        std::fs::write(at(name), format!("#!/bin/sh\n{does}\n")).unwrap();
        std::fs::set_permissions(at(name), std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::read_to_string(at(name)).unwrap()
    };
    let (gmind, stack) = (program("gmind", "exit 1"), at("stack"));
    let flies = program("flies", &format!("exec '{}' \"$@\"", gmind_bin()));
    program("ends", "[ \"$1\" = --version ] || { echo it does not know \"$1\" >&2; exit 3; }");
    program("hangs", "[ \"$1\" = --version ] || exec sleep 600");
    let swap = |to: &str, target: &Path, timeout_s: &str| {
        let mut swap = game.gmind();
        swap.args(["daemon", "swap", "--json", "--timeout-s", timeout_s, "--replace"]).arg(at(to));
        for (option, path) in [("--target", target), ("--control", &at("control")), ("--status", &at("status"))] {
            swap.arg(option).arg(path);
        }
        let out = swap.output().unwrap();
        (out.status.success(), String::from_utf8([out.stdout, out.stderr].concat()).unwrap())
    };
    let signal = |signal: &str, pid: u64| {
        assert!(Command::new("kill").args([signal, &pid.to_string()]).status().unwrap().success());
    };
    let is_there = |name: &str, text: &str| assert_eq!(std::fs::read_to_string(at(name)).unwrap(), text, "{name}");

    let mut daemon = game.flying_daemon().await;
    // A process that has ended goes only when its parent has asked for it.
    std::thread::spawn(move || daemon.0.wait());
    let daemon = Swapped(at("status"));
    std::fs::write(at("stack"), "format = 1\n").unwrap();
    let first = daemon.looks_again().await;
    let flies_on = format!("pid {first} flies on");

    let (went, said) = swap("flies", &stack.join("gmind"), "60");
    assert!(!went && said.contains(&flies_on), "a folder that cannot be made: {said}");
    assert_eq!(daemon.looks_again().await, first);

    signal("-STOP", first);
    let (went, said) = swap("flies", &at("gmind"), "1");
    signal("-CONT", first);
    assert!(!went && said.contains("the daemon flies on") && said.contains("timed out after 1s"), "{said}");
    is_there("gmind", &gmind);
    assert_eq!(daemon.looks_again().await, first);

    let mut last = first;
    let said_why = "exit status: 3. it does not know daemon";
    for (new, timeout_s, why) in [("ends", "60", said_why), ("hangs", "10", "at the game after 10s")] {
        let (went, said) = swap(new, &at("gmind"), timeout_s);
        let pid = daemon.looks_again().await;
        let is_back = format!("the old one is back in its place and flies as pid {pid}");
        assert!(!went && said.contains(&is_back) && said.contains(why), "{new}: {said}");
        is_there("gmind", &gmind);
        assert_ne!(std::mem::replace(&mut last, pid), pid);
    }

    // The new daemon goes straight into a flight that keeps it from a second look.
    std::fs::write(at("stack"), FLIGHT).unwrap();
    let (went, said) = swap("flies", &at("gmind"), "60");
    let pid = daemon.status()["pid"].as_u64().unwrap();
    assert!(went && said.contains(&format!("\"new_pid\": {pid},")), "{said}");
    is_there("gmind", &flies);
    is_there("gmind.bak", &gmind);
    assert_ne!(pid, last);
}

#[cfg(feature = "comms")]
#[tokio::test(flavor = "multi_thread")]
async fn the_wallet_signs_for_the_tribe_with_a_pairing_that_leaves_no_token() {
    let game = FakeGame::start(ControlLoss::Never, "join");
    let said = |args: &[&str]| {
        let out = game.gmind().args(args).output().unwrap();
        (out.status.success(), String::from_utf8([out.stdout, out.stderr].concat()).unwrap())
    };
    let (_, init) = said(&["comms", "init", "--relay", "ws://127.0.0.1:1", "--json"]);
    let init: Value = serde_json::from_str(&init).unwrap();
    let tokens = || std::fs::read_dir(game.home.join("tokens")).unwrap().count();
    let before = tokens();
    let other = game.home.join("phone").join("comms.toml");
    let (_, phone) = said(&["comms", "init", "--config", other.to_str().unwrap(), "--relay", "ws://127.0.0.1:1", "--json"]);
    let phone: Value = serde_json::from_str(&phone).unwrap();
    let phone = phone["npub"].as_str().unwrap();
    let (_, text) = said(&["comms", "join", "--print", "1001", "--key", &format!("{phone}:human:phone")]);
    let (joined, told) = said(&["comms", "join", "--key", &format!("{phone}:human:phone")]);

    let control = game.control.lock().unwrap();
    let paired = ("gmind-join".to_owned(), json!(["wallet"]));
    assert_eq!((control.paired.last(), tokens()), (Some(&paired), before));
    let [signed] = &control.signed[..] else { panic!("{:?}", control.signed) };
    let lines = |text: &str| -> Vec<String> {
        let is_date = |line: &&str| line.starts_with("created ") || line.starts_with("expires ");
        text.trim_end().lines().filter(|line| !is_date(line)).map(str::to_owned).collect()
    };
    assert_eq!(lines(signed), lines(&text));
    assert!(signed.contains("\ncharacter 1001\n") && told.contains(signed.as_str()), "{told}");
    let keys = format!("\nkey {} agent\nkey {phone} human phone\n", init["npub"].as_str().unwrap());
    assert!(signed.contains(&keys), "{signed}");
    // What it has signed is kept, whatever comes of it then.
    let kept = game.home.join("comms").join("signed-claim.json");
    assert!(told.contains(&format!("{} holds the claim", kept.display())), "{told}");
    let kept: Value = serde_json::from_str(&std::fs::read_to_string(kept).unwrap()).unwrap();
    assert_eq!(kept, json!({"bytes": "of the message", "signature": "by the wallet"}));
    assert!(!joined && told.contains("this is no claim that gmind has written"), "{told}");
}

#[cfg(feature = "comms")]
#[tokio::test(flavor = "multi_thread")]
async fn the_wallet_signs_for_the_public_room_what_it_was_asked_before() {
    use std::os::unix::fs::PermissionsExt;
    let game = FakeGame::start(ControlLoss::Never, "public");
    let room = game.home.join("public");
    std::fs::create_dir(&room).unwrap();
    // The key with the number 1, which is nobody's. She has noted its secret, and then the wallet has not signed.
    let key = "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798";
    let npub = "npub10xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqpkge6d";
    let nsec = "nsec1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqsmhltgl";
    let file = room.join(format!("{key}.nsec.key"));
    std::fs::write(&file, json!({"format": 1, "nsec": nsec, "npub": npub}).to_string()).unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
    let hash = "5".repeat(64);
    let about = format!(
        "ends-by {hash}\nVerifying that I control the following Nostr public key: {npub}\n\
         Everybody can see this and what the key posts. This text sends nothing and spends nothing."
    );
    let days = "created 1800000000 (2027-01-15 UTC)\nexpires 1807776000 (2027-04-15 UTC)";
    let asked = format!("gmind-public/1\ncharacter 1001\n{days}\n{about}");
    std::fs::write(room.join("room.json"), json!({"asked": asked}).to_string()).unwrap();

    let out = game.gmind().args(["public", "join", "--relay", "ws://127.0.0.1:1"]).output().unwrap();
    let told = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    let control = game.control.lock().unwrap();
    assert_eq!(control.paired.last(), Some(&("gmind-join".to_owned(), json!(["wallet"]))));
    let [signed] = &control.signed[..] else { panic!("{:?}: {told}", control.signed) };
    assert!(signed.starts_with("gmind-public/1\ncharacter 1001\n") && signed.ends_with(&about), "{signed}");
    assert!(told.contains(signed.as_str()), "{told}");
    let kept: Value = serde_json::from_str(&std::fs::read_to_string(room.join("signed.json")).unwrap()).unwrap();
    assert_eq!(kept, json!({"bytes": "of the message", "signature": "by the wallet"}));
    assert!(!out.status.success() && told.contains("its text is not in base64"), "{told}");
}

#[cfg(feature = "comms")]
#[tokio::test(flavor = "multi_thread")]
async fn the_daemon_shows_the_ship_to_those_whom_its_owner_names() {
    let game = FakeGame::start(ControlLoss::Never, "share");
    let said = |args: &[&str]| {
        let out = game.gmind().args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let init: Value = serde_json::from_str(&said(&["comms", "init", "--relay", "ws://127.0.0.1:1", "--json"])).unwrap();
    said(&["roster", "peer-add", "--alias", "bob", "--npub", init["npub"].as_str().unwrap()]);
    assert!(!said(&["status"]).contains("Shown to"));
    said(&["comms", "share", "bob"]);
    assert!(said(&["status"]).contains("\nShown to: bob until 20"));

    let log = game.home.join("watch.ndjson");
    let mut daemon = game.gmind();
    daemon.args(["daemon", "run", "--log"]).arg(&log);
    for file in ["control", "status", "atlas", "overlay"] {
        daemon.arg(format!("--{file}")).arg(game.home.join(file));
    }
    let daemon = Running(daemon.spawn().unwrap());
    let shown = || {
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        let mut records = text.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok());
        records.find(|record| record["name"] == "ship_shown")
    };
    let deadline = Instant::now() + Duration::from_secs(25);
    while Instant::now() < deadline && shown().is_none() {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    drop(daemon);
    let shown = shown().expect("the daemon tells to whom it shows the ship")["payload"].take();
    // His relay cannot be reached.
    assert_eq!(shown["to"], "bob");
    assert!(shown["error"].as_str().is_some_and(|why| why.contains("relay")), "{shown}");
}

#[cfg(feature = "comms")]
#[tokio::test(flavor = "multi_thread")]
async fn a_daemon_that_starts_flies_no_mission_of_a_co_pilot_whose_time_is_over() {
    let game = FakeGame::start(ControlLoss::Never, "copilot");
    let said = |args: &[&str]| {
        let out = game.gmind().args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let init: Value = serde_json::from_str(&said(&["comms", "init", "--relay", "ws://127.0.0.1:1", "--json"])).unwrap();
    let bob = init["npub"].as_str().unwrap();
    said(&["roster", "peer-add", "--alias", "bob", "--npub", bob]);
    let folder = game.home.join("missions").join("copilot").join(bob);
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::copy(game.home.join("flight.json"), folder.join("bob-1.json")).unwrap();
    let stack = game.home.join("stack");
    let mission = |id: &str, path: &str| format!("[[missions]]\nid = \"{id}\"\npriority = 1\npath = \"{path}\"\n");
    let both = mission("his", &format!("missions/copilot/{bob}/bob-1.json")) + &mission("hers", "flight.json");

    // Without a log nobody sees the ship, and nobody flies one that they cannot see.
    for (may_fly, has_log) in [(true, true), (true, false), (false, true)] {
        said(&["comms", "share", "bob", if may_fly { "--fly" } else { "--days=3" }]);
        assert_eq!(said(&["status"]).contains("(may fly it)"), may_fly);
        let stays = may_fly && has_log;
        std::fs::write(&stack, format!("format = 1\n{both}")).unwrap();
        let mut daemon = game.gmind();
        daemon.args(["daemon", "run"]).stderr(std::process::Stdio::piped());
        for file in ["stack", "control", "status", "atlas", "overlay", "log"].into_iter().take(5 + usize::from(has_log)) {
            daemon.arg(format!("--{file}")).arg(game.home.join(file));
        }
        game.control.lock().unwrap().flies = false;
        let mut daemon = Running(daemon.spawn().unwrap());
        let deadline = Instant::now() + Duration::from_secs(25);
        while Instant::now() < deadline && !game.control.lock().unwrap().flies {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let mut told = daemon.0.stderr.take().unwrap();
        drop(daemon);
        assert!(game.control.lock().unwrap().flies, "one of them flies");
        let left = std::fs::read_to_string(&stack).unwrap();
        assert_eq!((left.contains("\"his\""), left.contains("\"hers\"")), (stays, true), "{left}");
        let mut words = String::new();
        std::io::Read::read_to_string(&mut told, &mut words).unwrap();
        assert_eq!(words.contains("may no longer fly them: his"), !stays, "{words}");
    }
    let log = std::fs::read_to_string(game.home.join("log")).unwrap();
    assert_eq!(log.matches("\"copilot_ended\"").count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_ends_when_another_program_takes_control() {
    let game = FakeGame::start(ControlLoss::TakenOver, "run");
    let (flight, log) = (game.home.join("flight.json"), game.home.join("watch.ndjson"));
    let mut run = game.gmind();
    run.arg("run").arg(flight).arg("--log").arg(&log).stderr(std::process::Stdio::piped());
    let mut run = run.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(25);
    while run.try_wait().unwrap().is_none() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let _ = run.kill();
    let ended = run.wait_with_output().unwrap();
    let why = String::from_utf8_lossy(&ended.stderr);
    assert!(why.contains("step 1 of 1 (travel): the writer lease is no longer held"), "{:?}: {why}", ended.status);
    assert_eq!(game.claims(), 1);
    let log = std::fs::read_to_string(&log).unwrap();
    let records: Vec<Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert!(records.iter().any(|r| r["src"] == "gmind-run" && r["name"] == "fly_to"), "{log}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_ends_when_the_last_mission_leaves_its_stack_file() {
    let game = FakeGame::start(ControlLoss::Never, "follows");
    let stack = game.home.join("stack.toml");
    let mission = "[[missions]]\nid = \"flight\"\npriority = 1\npath = \"flight.json\"\n";
    std::fs::write(&stack, format!("format = 1\n{mission}")).unwrap();
    let mut run = game.gmind();
    run.args(["run", "--json"]).arg(&stack).stdout(std::process::Stdio::piped());
    let mut run = run.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(25);
    while !game.control.lock().unwrap().flies && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    std::fs::write(&stack, "format = 1\n").unwrap();
    while run.try_wait().unwrap().is_none() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let _ = run.kill();
    let ended = run.wait_with_output().unwrap();
    assert!(ended.status.success(), "{:?}", ended.status);
    let report: Value = serde_json::from_slice(&ended.stdout).unwrap();
    let change = &report["hot_reloads"][0];
    assert_eq!((&change["kind"], &change["mission_id"]), (&json!("removed"), &json!("flight")), "{report}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_does_not_begin_without_what_its_mission_requires() {
    let game = FakeGame::start(ControlLoss::TakenOver, "requires");
    let mission = json!({
        "allow": {"scopes": ["observe", "nav", "ship"]},
        "requires": {"modules": ["Refinery"]},
        "steps": [{"do": "travel", "point": [12_000.0, 0.0, 0.0]}],
    });
    let path = game.home.join("needs.json");
    std::fs::write(&path, mission.to_string()).unwrap();
    for how in [&["run"][..], &["run", "--dry-run"]] {
        let out = game.gmind().args(how).arg(&path).output().unwrap();
        let why = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && why.contains("missing module \"Refinery\""), "{how:?}: {why}");
    }
}
