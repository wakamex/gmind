//! Long-running daemon mode with client reconnect backoff, live `stack.toml` hot-reload,
//! continuous idle safety-chain guard, clean `--stop` cancellation (aborting/skipping crafting
//! immediately), and external JSON plugin hooks so private repositories only supply missions and
//! intel/alarm overlays.

use crate::exec::nav::WaypointDetourHook;
use crate::exec::wreck_clock::{Exchange, WreckWatch};
use crate::overlay::{
    LocalOverlay, PilotThreatAction, default_atlas_path, load_overlay_from, overlay_written,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, StaggeredPollCache, build_live_world_state_from_tick, fight_so_far, hull_base,
    read_live_tick_batch,
};
use crate::telemetry::LogSink;
use anyhow::{Context, Result};
use ghost_world::atlas::Atlas;
use ghost_world::safety_filter::{ChainState, RiskEnvelope, SafetyCalibration, chain};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::{EventFeed, GhostClient};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// A child session that stays healthy this long resets reconnect backoff and fast-failure counts.
pub const DAEMON_HEALTHY_AFTER: Duration = Duration::from_secs(15);
/// The daemon's name as a writer.
pub const DAEMON_CONTROLLER_ID: &str = "gmind-daemon";
/// Multi-pipe writer lease TTL (s) with 26 s stall margin on 4 s renew ticks.
pub const DAEMON_LEASE_TTL_S: u32 = 30;
/// Multi-pipe lease renewal cadence (s) using `MissedTickBehavior::Delay`.
pub const DAEMON_LEASE_RENEW_S: u64 = 4;
/// Maximum allowed age of the owner loop's heartbeat before the F Prime dead-man lease renewer
/// refuses to renew the writer lease (letting the 30 s lease expire cleanly on a real hang).
pub const LEASE_HEARTBEAT_MAX_AGE: Duration = Duration::from_secs(10);
/// Default silence threshold (seconds) before Pipe 2 proactively releases the writer lease and
/// triggers any configured dead-man fallback command so another guard can take over immediately.
pub const DEFAULT_DEADMAN_TIMEOUT_S: u64 = 20;
/// Default continuous disconnect window (seconds) before invoking `--on-client-exit CMD`.
pub const DEFAULT_CLIENT_EXIT_AFTER_S: u64 = 15;
/// Minimum cooldown (seconds) between repeated `--on-client-exit CMD` invocations.
pub const DEFAULT_CLIENT_EXIT_COOLDOWN_S: u64 = 120;
/// Cadence for passive `get_character_sheet` skills/memories snapshots in `watch.ndjson` (60 s).
pub const CHARACTER_SHEET_POLL_INTERVAL: Duration = Duration::from_secs(60);
/// Exact metres per light-second (speed of light in vacuum).
pub const LIGHT_SECOND_M: f64 = 299_792_458.0;
/// Exact metres per Julian light-year (`365.25 * 86400 * c`).
pub const LIGHT_YEAR_M: f64 = 9_460_730_472_580_800.0;

/// F Prime-style dead-man heartbeat shared between the owner loop and the Pipe 2 lease renewer.
/// Pipe 2 renews the writer lease ONLY while `is_alive(LEASE_HEARTBEAT_MAX_AGE)` is true.
/// When Pipe 2 has to re-claim after a client freeze (`control_required`), it sets `reclaimed`
/// so the owner loop re-observes live world state before emitting the next mutating command. When it cannot
/// keep the lease, it sets `lost`, which ends the session.
#[derive(Debug)]
pub struct LeaseHeartbeat {
    last_beat: Mutex<tokio::time::Instant>,
    reclaimed: AtomicBool,
    lost: AtomicBool,
}

impl Default for LeaseHeartbeat {
    fn default() -> Self {
        Self {
            last_beat: Mutex::new(tokio::time::Instant::now()),
            reclaimed: AtomicBool::new(false),
            lost: AtomicBool::new(false),
        }
    }
}

impl LeaseHeartbeat {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Records that the owner loop is running.
    pub fn beat(&self) {
        *self.last_beat.lock().expect("nothing panics while holding it") = tokio::time::Instant::now();
    }

    /// Runs `owner`, and beats each time that an answer of the game, an event or the end of a wait wakes it. So no step
    /// looks dead for being long, and a call that is never answered does.
    pub async fn beat_while<T>(&self, owner: impl Future<Output = T>) -> T {
        let mut owner = Box::pin(owner);
        std::future::poll_fn(|cx| {
            self.beat();
            owner.as_mut().poll(cx)
        })
        .await
    }

    /// Returns true if the owner loop has run within `max_age`.
    pub fn is_alive(&self, max_age: Duration) -> bool {
        self.last_beat.lock().expect("nothing panics while holding it").elapsed() <= max_age
    }

    /// Marks that Pipe 2 re-claimed the writer lease after `control_required` (Kleppmann fencing).
    pub fn mark_reclaimed(&self) {
        self.reclaimed.store(true, Ordering::Release);
    }

    /// Consumes the `reclaimed` flag so the owner loop forces a fresh observation tick.
    pub fn take_reclaimed(&self) -> bool {
        self.reclaimed.swap(false, Ordering::AcqRel)
    }

    /// Marks that Pipe 2 has given the lease away, that another writer has taken it, or that its connection is gone,
    /// without which it could renew none.
    pub fn mark_lost(&self) {
        self.lost.store(true, Ordering::Release);
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
}

/// A jump through a gate, by the ids of the two systems and the name of the second.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateJump {
    pub from: u64,
    pub to: u64,
    pub to_name: Option<String>,
}

/// Lock-free signal flags populated by Pipe 1 (`into_events`) and consumed by the owner loop /
/// shadow poller. Includes an immediate `tokio::sync::Notify` wakeup so incoming events cut
/// tick latency to <1 ms without polling or lock contention.
#[derive(Debug, Default)]
pub struct EventSignals {
    pub incoming_combat_hit: AtomicBool,
    pub attacked_by: AtomicBool,
    pub locked_by: AtomicBool,
    pub hull_low: AtomicBool,
    pub industry_job_ready: AtomicBool,
    pub object_changed: AtomicBool,
    pub dock_changed: AtomicBool,
    pub scan_finished: AtomicBool,
    /// Whether a cast has taken the ship to where it was cast.
    pub got_away: AtomicBool,
    /// Whether a Leap that was to take the ship out of danger did not start.
    pub(crate) leap_refused: AtomicBool,
    /// How many [`NeedsAnswers`] there are.
    need_answers: AtomicUsize,
    /// How many [`OnlyWaits`] there are.
    wait: AtomicUsize,
    pub events_received: AtomicU64,
    /// Counts the events that change what a goal can do, such as an object coming into view.
    pub changes: AtomicU64,
    gate_jumps: Mutex<Vec<GateJump>>,
    /// The system the last cast came down in. 0 when the ship has jumped since.
    cast_to: AtomicU64,
    /// The same for the owner loop, until it takes it.
    cast_arrived: Mutex<Option<u64>>,
    /// Every event, for the client whose waits inside a step end when theirs arrives.
    pub feed: Arc<EventFeed>,
    combat_messages: Mutex<VecDeque<(u64, Value)>>,
    wrecks: Mutex<WreckWatch>,
    wake: tokio::sync::Notify,
}

/// Keeps the daemon's orders to printers and refineries back for as long as it lives, because the game answers nothing
/// at all for up to some seconds while it empties one. A Leap under way and an escape cannot wait that long.
#[derive(Debug)]
pub(crate) struct NeedsAnswers(Arc<EventSignals>);

impl NeedsAnswers {
    pub(crate) fn new(signals: Option<&Arc<EventSignals>>) -> Option<Self> {
        let signals = Arc::clone(signals?);
        signals.need_answers.fetch_add(1, Ordering::AcqRel);
        Some(Self(signals))
    }
}

impl Drop for NeedsAnswers {
    fn drop(&mut self) {
        self.0.need_answers.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Tells for as long as it lives that the step does nothing but wait, as while a cast takes the ship along. So the daemon
/// can give an order now that nothing hurries, and none of the step's own has to wait for the answer to it.
#[derive(Debug)]
pub(crate) struct OnlyWaits(Arc<EventSignals>);

impl OnlyWaits {
    pub(crate) fn new(signals: Option<&Arc<EventSignals>>) -> Option<Self> {
        let signals = Arc::clone(signals?);
        signals.wait.fetch_add(1, Ordering::AcqRel);
        Some(Self(signals))
    }
}

impl Drop for OnlyWaits {
    fn drop(&mut self) {
        self.0.wait.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Whether one of these `ships`, by ball id, locks or attacks the ship as the game tells it.
fn is_by_one_of(ships: &HashSet<String>, attack: &Value) -> bool {
    attack["ball_id"].as_str().is_some_and(|id| ships.contains(id))
}

impl EventSignals {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Whether something is under way that needs every answer of the game at once.
    pub(crate) fn needs_answers(&self) -> bool {
        self.need_answers.load(Ordering::Acquire) > 0
    }

    /// Whether the step under way does nothing but wait.
    pub(crate) fn only_waits(&self) -> bool {
        self.wait.load(Ordering::Acquire) > 0
    }

    /// Classifies a subscribed Ghost Protocol event JSON frame, updating lock-free threat/wakeup
    /// signals and forwarding the event verbatim to `LogSink` when present.
    pub fn ingest(&self, message: &Value, sink: Option<&LogSink>) {
        let body = if message.get("params").is_some_and(Value::is_object) {
            &message["params"]
        } else {
            message
        };
        let event_name = body["event"]
            .as_str()
            .or_else(|| message["method"].as_str())
            .unwrap_or("event");
        let payload = body
            .get("payload")
            .cloned()
            .unwrap_or_else(|| body.clone());
        // Seconds by the clock of the game's machine. The message may arrive much later.
        let game_time = body["time"].as_f64();
        let at_ms = game_time.map_or_else(now_ms, |s| (s * 1_000.0) as u64);

        self.events_received.fetch_add(1, Ordering::Relaxed);
        if let Some(s) = sink {
            s.write_event(event_name, payload.clone(), game_time);
            if let Some(skills_ev) = classify_skills_pipe_event(event_name, &payload) {
                s.write("decision", "skills_event", skills_ev);
            }
            if event_name == "game_message"
                && let Some(combat_ev) = parse_combat_game_message(&payload)
            {
                s.write("decision", "combat_event", combat_ev);
            }
            if event_name == "scan_finished" {
                s.write(
                    "decision",
                    "scan_event",
                    json!({
                        "source": "pipe1",
                        "outcome": payload["outcome"],
                        "reason": payload["reason"],
                        "signatures": payload["signatures"],
                    }),
                );
            }
        }

        let mut urgent_wake = false;
        let mut combat = false;
        match event_name {
            "game_message" => {
                if is_incoming_combat_hit(&payload) {
                    self.incoming_combat_hit.store(true, Ordering::Release);
                    if let Ok(mut q) = self.combat_messages.lock() {
                        while q.len() >= 128 {
                            q.pop_front();
                        }
                        q.push_back((at_ms, payload.clone()));
                    }
                    combat = true;
                }
            }
            // The ship stays until such an attack hits.
            "attacked_by" | "locked_by" if is_by_one_of(&self.feed.harmless(), &payload) => {}
            "attacked_by" => {
                self.attacked_by.store(true, Ordering::Release);
                combat = true;
            }
            "locked_by" => {
                self.locked_by.store(true, Ordering::Release);
                combat = true;
            }
            "hull_low" | "hull_critical" => {
                self.hull_low.store(true, Ordering::Release);
                combat = true;
            }
            "industry_job_ready" => {
                self.industry_job_ready.store(true, Ordering::Release);
                urgent_wake = true;
            }
            "object_added" | "object_removed" => {
                self.object_changed.store(true, Ordering::Release);
            }
            "dock_changed" => {
                self.dock_changed.store(true, Ordering::Release);
                urgent_wake = true;
            }
            "jumped" => {
                let system = |key: &str| payload[key].as_u64().unwrap_or(0);
                let (from, to) = (system("from_solar_system_id"), system("to_solar_system_id"));
                // A cast to another system ends with a jump, too.
                if self.cast_to.swap(0, Ordering::AcqRel) != to
                    && let Ok(mut jumps) = self.gate_jumps.lock()
                {
                    let to_name = payload["to_solar_system_name"].as_str().map(str::to_owned);
                    jumps.push(GateJump { from, to, to_name });
                }
                urgent_wake = true;
            }
            "scan_finished" => {
                self.scan_finished.store(true, Ordering::Release);
                urgent_wake = true;
            }
            "cast_arrived" => {
                let landed_in = payload["solar_system_id"].as_u64().unwrap_or(0);
                self.cast_to.store(landed_in, Ordering::Release);
                if let Ok(mut arrived) = self.cast_arrived.lock() {
                    *arrived = Some(landed_in);
                }
                if cast_got_away(&payload) {
                    // Whoever hit or locked the ship before the cast is not where it is now.
                    for signal in
                        [&self.incoming_combat_hit, &self.attacked_by, &self.locked_by, &self.hull_low]
                    {
                        signal.store(false, Ordering::Release);
                    }
                    self.got_away.store(true, Ordering::Release);
                }
                urgent_wake = true;
            }
            "came_to_rest" | "status_effect_armed" | "status_effect_disarmed"
            | "status_effect_triggered" | "shell_injured" | "fuel_low" => {
                urgent_wake = true;
            }
            _ => {}
        }
        if let Ok(mut wrecks) = self.wrecks.lock() {
            wrecks.note(event_name, &payload, at_ms);
        }
        if matches!(
            event_name,
            "object_added" | "object_removed" | "scan_finished" | "industry_job_ready"
                | "dock_changed" | "jumped" | "cast_arrived" | "status_effect_disarmed"
        ) {
            self.changes.fetch_add(1, Ordering::Release);
        }
        self.feed.push(event_name, json!({"event": event_name, "payload": payload}), combat);
        if urgent_wake || combat {
            self.wake.notify_one();
        }
    }

    /// Wakes the owner loop immediately when a Pipe 1 event arrives, or returns after `timeout`.
    /// Whether an event came.
    pub async fn wait_or_timeout(&self, timeout: Duration) -> bool {
        !timeout.is_zero() && tokio::time::timeout(timeout, self.wake.notified()).await.is_ok()
    }

    /// Ends the wait of the owner loop, or its next one.
    pub(crate) fn end_wait(&self) {
        self.wake.notify_one();
    }

    /// Consumes the one-shot `industry_job_ready` wakeup flag.
    pub fn take_industry_job_ready(&self) -> bool {
        self.industry_job_ready.swap(false, Ordering::AcqRel)
    }

    /// Consumes the one-shot `object_changed` wakeup flag.
    pub fn take_object_changed(&self) -> bool {
        self.object_changed.swap(false, Ordering::AcqRel)
    }

    /// Consumes the one-shot `dock_changed` flag (used to refresh cached fitted modules).
    pub fn take_dock_changed(&self) -> bool {
        self.dock_changed.swap(false, Ordering::AcqRel)
    }

    /// The gate jumps since the last call.
    pub fn take_gate_jumps(&self) -> Vec<GateJump> {
        self.gate_jumps.lock().map(|mut jumps| std::mem::take(&mut *jumps)).unwrap_or_default()
    }

    pub fn take_scan_finished(&self) -> bool {
        self.scan_finished.swap(false, Ordering::AcqRel)
    }

    /// The system a cast has come down in since the last call, 0 when the game did not say.
    pub fn take_cast_arrived(&self) -> Option<u64> {
        self.cast_arrived.lock().ok().and_then(|mut arrived| arrived.take())
    }

    /// The last exchange of the wrecks around the ship that [`Self::take_exchange`] has not told of yet.
    pub(crate) fn last_exchange(&self) -> Option<Exchange> {
        self.wrecks.lock().ok().and_then(|mut wrecks| wrecks.last(now_ms()))
    }

    /// The last exchange of the wrecks around the ship since the last call.
    pub(crate) fn take_exchange(&self) -> Option<Exchange> {
        self.wrecks.lock().ok().and_then(|mut wrecks| wrecks.take(now_ms()))
    }

    pub fn take_got_away(&self) -> bool {
        self.got_away.swap(false, Ordering::AcqRel)
    }

    /// Feeds the signals from the messages of a subscribed connection until it closes.
    pub fn listen(
        self: &Arc<Self>,
        mut messages: tokio::sync::mpsc::Receiver<Value>,
        sink: Option<LogSink>,
    ) -> tokio::task::JoinHandle<()> {
        let signals = Arc::clone(self);
        tokio::spawn(async move {
            while let Some(message) = messages.recv().await {
                signals.ingest(&message, sink.as_ref());
            }
        })
    }

    /// Consumes transient combat-event triggers (`incoming_combat_hit || attacked_by || hull_low`).
    pub fn take_under_fire(&self) -> bool {
        let hit = self.incoming_combat_hit.swap(false, Ordering::AcqRel);
        let atk = self.attacked_by.swap(false, Ordering::AcqRel);
        let low = self.hull_low.swap(false, Ordering::AcqRel);
        hit || atk || low
    }

    /// Drops the attacks and locks by ships that the last look has found to be no danger, as if the game had not told of
    /// them.
    pub(crate) fn forget_harmless_attackers(&self) {
        let harmless = self.feed.harmless();
        for (name, told) in [("attacked_by", &self.attacked_by), ("locked_by", &self.locked_by)] {
            let any = self.feed.forget(name, |event| is_by_one_of(&harmless, &event["payload"]));
            if any && self.feed.recent(name, fight_so_far(self.feed.since_landing())).is_empty() {
                told.store(false, Ordering::Release);
            }
        }
    }

    pub(crate) fn tells_of_hit(&self) -> bool {
        let told = [&self.incoming_combat_hit, &self.attacked_by, &self.hull_low];
        told.into_iter().any(|told| told.load(Ordering::Acquire))
    }

    pub(crate) fn tells_of_lock(&self) -> bool {
        self.locked_by.load(Ordering::Acquire)
    }

    /// Consumes the transient `locked_by` flag.
    pub fn take_locked(&self) -> bool {
        self.locked_by.swap(false, Ordering::AcqRel)
    }

    /// Drains queued incoming `game_message` combat hit payloads recorded by Pipe 1.
    pub fn drain_combat_messages(&self) -> Vec<(u64, Value)> {
        if let Ok(mut q) = self.combat_messages.lock() {
            q.drain(..).collect()
        } else {
            Vec::new()
        }
    }
}

/// The record of a cast that has come down, whoever made it, from the system and place of the ship before
/// and `now`, and the system the game named. A ship cast to another system stays where it was until the jump
/// that ends the cast.
pub(crate) fn passive_cast(
    from: (Option<u64>, Option<Vec3>),
    landed_in: u64,
    now: (u64, Option<Vec3>),
) -> Value {
    let to = if landed_in == 0 { now.0 } else { landed_in };
    let within_system = from.0.is_none_or(|system| system == to);
    let places = from.1.zip(now.1).filter(|_| within_system);
    let distance_m = places.map(|(from, to)| norm(sub(to, from)));
    json!({
        "source": "passive",
        "origin_system_id": from.0,
        "dest_system_id": to,
        "distance_m": distance_m,
        "distance_ls": distance_m.map(|m| m / LIGHT_SECOND_M),
        "distance_ly": distance_m.map(|m| m / LIGHT_YEAR_M),
    })
}

/// Whether a `cast_arrived` event says that the ship came down where it was cast. One that broke or was
/// caught may have left it beside those it was casting away from.
pub(crate) fn cast_got_away(payload: &Value) -> bool {
    matches!(payload["outcome"].as_str(), Some("arrived" | "off_target"))
}

/// Detects incoming combat hits in `game_message` events (including manual Cutting Laser hits
/// that deal hull damage without setting `attacking_me` or `targeting_me` on `list_ships`).
pub fn is_incoming_combat_hit(payload: &Value) -> bool {
    if payload["kind"].as_str() != Some("combat") {
        return false;
    }
    let Some(text) = payload["text"].as_str() else {
        return false;
    };
    let lower = text.to_ascii_lowercase();
    lower.contains(" from ") && !lower.contains("misses") && !lower.contains("missed")
}

/// Classifies Pipe 1 game events that mark session resets, Ascension, Crown weaving, or
/// Memory card purchases so passive skills-progression analysis can cleanly exclude those
/// intervals from normal activity gains.
pub fn classify_skills_pipe_event(event_name: &str, payload: &Value) -> Option<Value> {
    match event_name {
        "death_screen" | "respawn_map" => Some(json!({
            "event_type": event_name,
            "source": "pipe1",
        })),
        "notification" | "game_message" => {
            let mut parts: Vec<&str> = Vec::new();
            for key in ["text", "message", "body", "title", "header", "name", "type"] {
                if let Some(s) = payload[key].as_str()
                    && !s.trim().is_empty()
                {
                    parts.push(s.trim());
                }
            }
            if parts.is_empty() {
                return None;
            }
            let joined = parts.join(" | ");
            let lower = joined.to_ascii_lowercase();
            let event_type = if lower.contains("ascend") || lower.contains("ascension") {
                "ascend"
            } else if lower.contains("crown woven")
                || lower.contains("weave crown")
                || lower.contains("created a crown")
                || lower.contains("crown created")
                || lower.contains("crown fitted")
                || lower.contains("fitted a crown")
            {
                "crown_woven"
            } else if lower.contains("memory card")
                || lower.contains("bought memory")
                || lower.contains("purchased memory")
            {
                "memory_card_bought"
            } else if lower.contains("implant") {
                if lower.contains("removed")
                    || lower.contains("unplugged")
                    || lower.contains("destroyed")
                    || lower.contains("uninstalled")
                {
                    "implant_removed"
                } else if lower.contains("fitted")
                    || lower.contains("installed")
                    || lower.contains("plugged")
                {
                    "implant_fitted"
                } else {
                    "implant_changed"
                }
            } else {
                return None;
            };
            Some(json!({
                "event_type": event_type,
                "source": "pipe1",
                "pipe_event": event_name,
                "text": joined,
            }))
        }
        _ => None,
    }
}

/// Parses a Pipe 1 `game_message` with `kind == "combat"` into a structured `decision/combat_event`
/// payload capturing damage dealt/taken, hit/miss, kill flag, and target label.
pub fn parse_combat_game_message(payload: &Value) -> Option<Value> {
    if payload["kind"].as_str() != Some("combat") {
        return None;
    }
    let text = payload["text"].as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let direction = if lower.contains(" from ") || lower.contains("misses you") {
        "taken"
    } else {
        "dealt"
    };
    let miss = lower.contains("misses") || lower.contains("missed");
    let kill = lower.contains("destroyed") || lower.contains("killed") || lower.contains("wrecked");
    let damage = text
        .split_whitespace()
        .find_map(|tok| tok.trim_matches(|c: char| !c.is_ascii_digit() && c != '.').parse::<f64>().ok())
        .filter(|_| !miss)
        .unwrap_or(0.0);
    let hit = !miss
        && (damage > 0.0
            || kill
            || lower.contains("hit")
            || lower.contains("smash")
            || lower.contains("penetr")
            || lower.contains("graze")
            || lower.contains("glanc"));
    let target_type = if let Some(idx) = lower.find(" from ") {
        let rest = &text[idx + 6..];
        rest.split(" - ")
            .next()
            .and_then(|s| s.split(" (").next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    } else if let Some(idx) = lower.find(" to ") {
        let rest = &text[idx + 4..];
        rest.split(" - ")
            .next()
            .and_then(|s| s.split(" (").next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    } else {
        None
    };
    Some(json!({
        "source": "pipe1",
        "direction": direction,
        "damage": damage,
        "hit": hit,
        "kill": kill,
        "target_type": target_type,
        "text": text,
    }))
}

/// Summarizes a `list_signatures` reply into structured scan metrics (`signatures_count`,
/// `signatures_resolved`, `max_scan_strength`, and per-signature strengths) for `decision/scan_event`.
pub fn summarize_scan_signatures(sig_reply: &Value) -> Value {
    let entries = sig_reply["signatures"]
        .as_array()
        .or_else(|| sig_reply["items"].as_array());
    let mut count = 0usize;
    let mut resolved = 0usize;
    let mut max_strength = 0.0_f64;
    let mut details = Vec::new();
    for sig in entries.into_iter().flatten() {
        count += 1;
        let mut sig_max = sig["scan_strength"]
            .as_f64()
            .or_else(|| sig["signal_strength"].as_f64())
            .or_else(|| sig["strength"].as_f64())
            .unwrap_or(0.0);
        if let Some(bars) = sig["bars"].as_object().or_else(|| sig["signals"].as_object()) {
            for val in bars.values() {
                if let Some(v) = val.as_f64() {
                    sig_max = sig_max.max(v);
                }
            }
        } else if let Some(bars) = sig["bars"].as_array() {
            for b in bars {
                if let Some(v) = b["value"]
                    .as_f64()
                    .or_else(|| b["strength"].as_f64())
                    .or_else(|| b.as_f64())
                {
                    sig_max = sig_max.max(v);
                }
            }
        }
        let is_resolved = sig["resolved"] == true || sig_max >= 0.999;
        if is_resolved {
            resolved += 1;
        }
        max_strength = max_strength.max(sig_max);
        details.push(json!({
            "id": sig["scan_id"].as_u64().or_else(|| sig["id"].as_u64()),
            "title": sig["title"].as_str().or_else(|| sig["name"].as_str()),
            "scan_strength": sig_max,
            "resolved": is_resolved,
            "blur_radius_m": sig["blur_radius"].as_f64().or_else(|| sig["blur_radius_m"].as_f64()),
            "distance_m": sig["distance"].as_f64(),
        }));
    }
    json!({
        "source": "post_scan_poll",
        "signatures_count": count,
        "signatures_resolved": resolved,
        "max_scan_strength": max_strength,
        "signatures": details,
    })
}

/// Extracts `(system_name, security, status)` from a `get_map_info` reply.
pub fn extract_system_security(map_info: &Value) -> (Option<String>, Option<Value>, Option<String>) {
    let name = map_info["title"]
        .as_str()
        .or_else(|| map_info["name"].as_str())
        .or_else(|| map_info["solar_system_name"].as_str())
        .map(str::to_owned);
    let mut security = map_info
        .get("security")
        .or_else(|| map_info.get("security_status"))
        .filter(|v| !v.is_null())
        .cloned();
    let mut status = map_info["status"].as_str().map(str::to_owned);
    if let Some(chips) = map_info["chips"].as_array() {
        for chip in chips {
            let label = chip["label"]
                .as_str()
                .or_else(|| chip["name"].as_str())
                .or_else(|| chip["key"].as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let val = chip.get("value").or_else(|| chip.get("text"));
            if label.contains("sec") && security.is_none() {
                security = val.filter(|v| !v.is_null()).cloned();
            } else if label.contains("status") && status.is_none() {
                status = val.and_then(Value::as_str).map(str::to_owned);
            } else if status.is_none()
                && let Some(s) = chip.as_str()
                && !s.trim().is_empty()
            {
                status = Some(s.trim().to_owned());
            }
        }
    } else if let Some(chips) = map_info["chips"].as_object() {
        if security.is_none() {
            security = chips
                .get("security")
                .or_else(|| chips.get("security_status"))
                .filter(|v| !v.is_null())
                .cloned();
        }
        if status.is_none() {
            status = chips
                .get("status")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
    }
    (name, security, status)
}

/// Passive diff tracker over periodic `get_character_sheet` polls. Emits `decision/skills_event`
/// markers whenever an Ascension, Crown weave/change, Memory card purchase, Implant fit/remove,
/// or session boundary occurs so offline skill-rate analysis can exclude discontinuous jumps.
#[derive(Debug, Default, Clone)]
pub struct CharacterSheetTracker {
    initialized: bool,
    incarnation: Option<String>,
    crown: Option<bool>,
    crown_cooldown_seconds: Option<f64>,
    shell_memory_ids: BTreeSet<String>,
    char_memory_ids: BTreeSet<String>,
    crown_memory_ids: BTreeSet<String>,
    implants: Option<BTreeSet<String>>,
    module_implants: Option<BTreeSet<String>>,
    total_acquired_complexity: Option<f64>,
    total_inherited_complexity: Option<f64>,
}

fn memory_id_str(m: &Value) -> Option<String> {
    m["memory_id"]
        .as_u64()
        .map(|n| n.to_string())
        .or_else(|| m["memory_id"].as_str().map(str::to_owned))
        .or_else(|| m["id"].as_u64().map(|n| n.to_string()))
        .or_else(|| m["id"].as_str().map(str::to_owned))
}

fn collect_memory_ids(
    arr: Option<&Vec<Value>>,
) -> (BTreeSet<String>, BTreeSet<String>, HashMap<String, String>) {
    let mut ids = BTreeSet::new();
    let mut on_crown = BTreeSet::new();
    let mut titles = HashMap::new();
    for m in arr.into_iter().flatten() {
        if let Some(id) = memory_id_str(m) {
            if m["on_crown"] == true {
                on_crown.insert(id.clone());
            }
            if let Some(t) = m["title"].as_str() {
                titles.insert(id.clone(), t.to_owned());
            }
            ids.insert(id);
        }
    }
    (ids, on_crown, titles)
}

fn sum_skill_complexities(skills: &Value) -> (Option<f64>, Option<f64>) {
    let mut acq_sum = 0.0;
    let mut inh_sum = 0.0;
    let mut saw_acq = false;
    let mut saw_inh = false;

    let mut visit = |entry: &Value| {
        if let Some(a) = entry["acquired"]
            .as_f64()
            .or_else(|| entry["acquired_complexity"].as_f64())
        {
            acq_sum += a;
            saw_acq = true;
        }
        if let Some(i) = entry["inherited"]
            .as_f64()
            .or_else(|| entry["inherited_complexity"].as_f64())
        {
            inh_sum += i;
            saw_inh = true;
        }
    };

    if let Some(arr) = skills.as_array() {
        for entry in arr {
            visit(entry);
        }
    } else if let Some(obj) = skills.as_object() {
        for entry in obj.values() {
            visit(entry);
        }
    }

    (saw_acq.then_some(acq_sum), saw_inh.then_some(inh_sum))
}

fn collect_implant_set(val: &Value) -> Option<BTreeSet<String>> {
    let arr = val.as_array()?;
    let mut set = BTreeSet::new();
    for item in arr {
        let label = item["type_name"]
            .as_str()
            .or_else(|| item["name"].as_str())
            .or_else(|| item.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| item["item_id"].as_u64().map(|n| n.to_string()))
            .or_else(|| item["type_id"].as_u64().map(|n| n.to_string()));
        if let Some(l) = label {
            set.insert(l);
        }
    }
    Some(set)
}

fn diff_implant_sets(
    prev: &BTreeSet<String>,
    curr: &BTreeSet<String>,
    source: &str,
) -> Option<Value> {
    if prev == curr {
        return None;
    }
    let added: Vec<String> = curr.difference(prev).cloned().collect();
    let removed: Vec<String> = prev.difference(curr).cloned().collect();
    let event_type = match (!added.is_empty(), !removed.is_empty()) {
        (true, false) => "implant_fitted",
        (false, true) => "implant_removed",
        _ => "implant_changed",
    };
    Some(json!({
        "event_type": event_type,
        "source": source,
        "added_implants": added,
        "removed_implants": removed,
        "implants": curr.iter().cloned().collect::<Vec<_>>(),
    }))
}

impl CharacterSheetTracker {
    /// Observes a `list_modules` snapshot for any fitted implant modules (on/off or added/removed).
    pub fn observe_modules(&mut self, mods: &Value) -> Vec<Value> {
        let Some(arr) = mods["modules"].as_array() else {
            return Vec::new();
        };
        let mut curr = BTreeSet::new();
        for m in arr {
            let ty = m["type_name"].as_str().unwrap_or("");
            let grp = m["group_name"]
                .as_str()
                .or_else(|| m["group"].as_str())
                .unwrap_or("");
            let cat = m["category_name"]
                .as_str()
                .or_else(|| m["category"].as_str())
                .unwrap_or("");
            let is_implant = ty.to_ascii_lowercase().contains("implant")
                || grp.to_ascii_lowercase().contains("implant")
                || cat.to_ascii_lowercase().contains("implant");
            if is_implant && m["online"] != false {
                let id = m["module_id"]
                    .as_u64()
                    .map(|n| n.to_string())
                    .or_else(|| m["module_id"].as_str().map(str::to_owned))
                    .unwrap_or_default();
                curr.insert(format!("{ty}:{id}"));
            }
        }
        let mut out = Vec::new();
        if let Some(ref prev) = self.module_implants
            && let Some(ev) = diff_implant_sets(prev, &curr, "list_modules")
        {
            out.push(ev);
        }
        self.module_implants = Some(curr);
        out
    }

    /// Observes one `get_character_sheet` RPC result and returns zero or more structured
    /// `decision/skills_event` payloads marking discontinuous events to exclude from activity rates.
    pub fn observe(&mut self, sheet: &Value) -> Vec<Value> {
        let Some(obj) = sheet.as_object() else {
            return Vec::new();
        };
        if obj.is_empty() {
            return Vec::new();
        }

        let incarnation = sheet["incarnation"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let crown = sheet["crown"].as_bool();
        let crown_cd = sheet["crown_cooldown_seconds"].as_f64();
        let (shell_ids, shell_crown_ids, shell_titles) =
            collect_memory_ids(sheet["memories"].as_array());
        let (char_ids, char_crown_ids, char_titles) =
            collect_memory_ids(sheet["character_memories"].as_array());
        let mut crown_mem_ids = shell_crown_ids;
        crown_mem_ids.extend(char_crown_ids);
        let (acq_total, inh_total) = sum_skill_complexities(&sheet["skills"]);
        let sheet_implants = sheet.get("implants").and_then(collect_implant_set);

        let mut events = Vec::new();
        if !self.initialized {
            self.initialized = true;
            events.push(json!({
                "event_type": "session_start",
                "source": "character_sheet",
                "incarnation": incarnation,
                "crown": crown,
                "shell_memory_count": shell_ids.len(),
                "character_memory_count": char_ids.len(),
                "total_acquired_complexity": acq_total,
                "total_inherited_complexity": inh_total,
            }));
        } else {
            let mut saw_ascend = false;
            let inc_changed = match (&self.incarnation, &incarnation) {
                (Some(prev), Some(curr)) => prev != curr,
                _ => false,
            };
            let new_char_ids: Vec<String> =
                char_ids.difference(&self.char_memory_ids).cloned().collect();
            let shell_reset = !self.shell_memory_ids.is_empty()
                && sheet["memories"].is_array()
                && shell_ids.len() < self.shell_memory_ids.len();
            let acq_dropped = match (self.total_acquired_complexity, acq_total) {
                (Some(prev), Some(curr)) => curr + 1e-6 < prev,
                _ => false,
            };
            if inc_changed || (!new_char_ids.is_empty() && (shell_reset || acq_dropped)) {
                saw_ascend = true;
                events.push(json!({
                    "event_type": "ascend",
                    "source": "character_sheet",
                    "prev_incarnation": self.incarnation,
                    "incarnation": incarnation,
                    "banked_memory_ids": new_char_ids,
                    "prev_acquired_complexity": self.total_acquired_complexity,
                    "acquired_complexity": acq_total,
                }));
            }

            let cooldown_jumped = match (self.crown_cooldown_seconds, crown_cd) {
                (None, Some(c)) if c > 0.0 => true,
                (Some(prev), Some(curr)) if curr > prev + 5.0 => true,
                _ => false,
            };
            if cooldown_jumped {
                events.push(json!({
                    "event_type": "crown_woven",
                    "source": "character_sheet",
                    "prev_cooldown_s": self.crown_cooldown_seconds,
                    "cooldown_s": crown_cd,
                }));
            }

            let crown_flipped = match (self.crown, crown) {
                (Some(prev), Some(curr)) => prev != curr,
                _ => false,
            };
            let crown_mems_changed = !crown_mem_ids.is_empty()
                && crown_mem_ids != self.crown_memory_ids
                && !saw_ascend;
            if crown_flipped || crown_mems_changed {
                let kind = match (self.crown, crown) {
                    (Some(false), Some(true)) => "crown_fitted",
                    (Some(true), Some(false)) => "crown_removed",
                    _ => "crown_changed",
                };
                events.push(json!({
                    "event_type": kind,
                    "source": "character_sheet",
                    "prev_crown": self.crown,
                    "crown": crown,
                    "crown_memory_ids": crown_mem_ids.iter().cloned().collect::<Vec<_>>(),
                }));
            }

            if !saw_ascend {
                let new_shell_ids: Vec<String> = shell_ids
                    .difference(&self.shell_memory_ids)
                    .cloned()
                    .collect();
                let mut added_ids = new_shell_ids;
                for id in &new_char_ids {
                    if !added_ids.contains(id) {
                        added_ids.push(id.clone());
                    }
                }
                let inh_jumped = !crown_flipped
                    && match (self.total_inherited_complexity, inh_total) {
                        (Some(prev), Some(curr)) => curr > prev + 1e-6,
                        _ => false,
                    };
                if !added_ids.is_empty() || inh_jumped {
                    let added_titles: Vec<String> = added_ids
                        .iter()
                        .filter_map(|id| {
                            shell_titles
                                .get(id)
                                .or_else(|| char_titles.get(id))
                                .cloned()
                        })
                        .collect();
                    events.push(json!({
                        "event_type": "memory_card_bought",
                        "source": "character_sheet",
                        "added_memory_ids": added_ids,
                        "added_titles": added_titles,
                        "prev_inherited_complexity": self.total_inherited_complexity,
                        "inherited_complexity": inh_total,
                    }));
                }
            }
        }

        if let Some(curr_implants) = sheet_implants {
            if let Some(ref prev_implants) = self.implants
                && let Some(ev) = diff_implant_sets(prev_implants, &curr_implants, "character_sheet")
            {
                events.push(ev);
            }
            self.implants = Some(curr_implants);
        }
        if incarnation.is_some() {
            self.incarnation = incarnation;
        }
        if crown.is_some() {
            self.crown = crown;
        }
        self.crown_cooldown_seconds = crown_cd;
        if sheet["memories"].is_array() {
            self.shell_memory_ids = shell_ids;
        }
        if sheet["character_memories"].is_array() {
            self.char_memory_ids = char_ids;
        }
        if !crown_mem_ids.is_empty() || crown == Some(false) {
            self.crown_memory_ids = crown_mem_ids;
        }
        if acq_total.is_some() {
            self.total_acquired_complexity = acq_total;
        }
        if inh_total.is_some() {
            self.total_inherited_complexity = inh_total;
        }

        events
    }
}

/// Step-boundary mission checkpoint (`mission_state.json`) enabling safe restarts and binary swaps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissionCheckpoint {
    pub mission_path: String,
    pub next_step: usize,
    pub updated_ms: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

impl MissionCheckpoint {
    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading mission checkpoint {}", path.display()))?;
        let cp: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing mission checkpoint {}", path.display()))?;
        Ok(Some(cp))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn clear(path: &Path) {
        let _ = std::fs::remove_file(path);
    }
}

/// Configuration for read-only `gmind daemon shadow` (Pipe 1 events + Pipe 2 staggered 1 Hz polls,
/// zero writer lease, emitting `watch.ndjson` v1 + `psf_snapshot` / `psf_calibration`).
#[derive(Debug, Clone)]
pub struct ShadowConfig {
    pub atlas_path: Option<PathBuf>,
    /// Optional local `overlay.toml` path watched for mtime hot-reloads (for example from a
    /// periodic on-chain hunter/intel exporter).
    pub overlay_path: Option<PathBuf>,
    pub tick_interval: Duration,
    /// Optional cap on total shadow ticks (`0` = run until interrupted).
    pub max_ticks: u64,
    /// Optional duration cap (when `Some`, exits cleanly once elapsed).
    pub max_duration: Option<Duration>,
    /// Optional control file watched for `gmind daemon stop`.
    pub control_file: Option<PathBuf>,
    /// Character ID recorded in `meta/start` for speedrun/viewer consumers.
    pub character_id: Option<u64>,
    /// Character name recorded in `meta/start`.
    pub character_name: Option<String>,
    /// Accepted Ghost Protocol event names from Pipe 1 `subscribe`, recorded in `meta/start`.
    pub subscribed_events: Vec<String>,
}

/// Summary returned by `run_shadow_session`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowReport {
    pub ticks: u64,
    pub events_received: u64,
    pub psf_snapshots_emitted: u64,
    pub contacts_seen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ContactLevel {
    Watch = 1,
    Closing = 2,
    Evade = 3,
}

#[derive(Debug, Clone, Copy)]
struct TrackedContact {
    last_distance_m: f64,
    last_pos: Option<[f64; 3]>,
    last_seen: Instant,
    last_level: ContactLevel,
}

/// Tracks every observed player across ticks (profiled and unprofiled), computing closing speed
/// and (when `list_ships` omits other ships' speed on Sigils 0.8.3.0+) deriving observed speed
/// from consecutive 3D world-frame positions or distance deltas, updating `ws.nearby_players`
/// and emitting `decision/contact` on first sighting and on escalation (`watch` -> `closing` ->
/// `evade`).
///
/// A contact is one to evade when the ship has to leave by its [`SafetySnapshot::danger`], or by its
/// distance, speed and profile where that does not decide. A `stranded` ship evades attackers only.
#[derive(Debug, Default)]
pub(crate) struct ContactTracker {
    seen: HashMap<String, TrackedContact>,
    /// Whether the ship is leaving the players around it, which it does until none of them could hit it
    /// any more, so that it does not stop as soon as the danger is just small enough to stay.
    leaving: bool,
}

impl ContactTracker {
    pub(crate) fn evaluate_tick(
        &mut self,
        snap: &SafetySnapshot,
        limits: &SafetyLimits,
        overlay: &LocalOverlay,
        ws: &mut ghost_world::safety_filter::WorldState,
        sink: Option<&LogSink>,
    ) -> u64 {
        let now = Instant::now();
        let players = if snap.all_players.is_empty() {
            &snap.nearby_players
        } else {
            &snap.all_players
        };
        let active_ids: HashSet<&str> = players.iter().map(|p| p.ball_id.as_str()).collect();
        self.seen.retain(|id, _| active_ids.contains(id.as_str()));
        self.leaving = snap.danger.as_ref().is_some_and(|danger| {
            danger.must_leave() || (self.leaving && !danger.attackers.is_empty())
        });
        ws.threats.leap_first = self.leaving;

        let mut emitted = 0u64;
        for ship in players {
            let prev = self.seen.get(&ship.ball_id).copied();
            // Extract real world-frame 3D position resolved via `get_direction` (skipping the
            // synthetic `[ship_pos[0] + dist, ship_pos[1], ship_pos[2]]` fallback).
            let resolved_pos = ship.position.or_else(|| {
                let np = ws.nearby_players.iter().find(|n| n.ball_id == ship.ball_id)?;
                let is_synthetic = snap.position.is_some_and(|sp| {
                    (np.pos[0] - (sp[0] + ship.distance_m)).abs() < 1e-3
                        && (np.pos[1] - sp[1]).abs() < 1e-3
                        && (np.pos[2] - sp[2]).abs() < 1e-3
                });
                (!is_synthetic).then_some(np.pos)
            });

            let (closing, closing_mps, observed_speed_mps) = match prev {
                Some(p) => {
                    let dt = now.duration_since(p.last_seen).as_secs_f64().max(0.1);
                    let delta = p.last_distance_m - ship.distance_m;
                    let rate = (delta / dt).max(0.0);
                    let is_closing = delta > 50.0 || rate >= 25.0;
                    let derived_speed = if let (Some(a), Some(b)) = (p.last_pos, resolved_pos) {
                        ghost_world::shapes::norm(ghost_world::shapes::sub(b, a)) / dt
                    } else if snap.speed < crate::safety::CRAFT_PARKED_SPEED_MPS {
                        delta.abs() / dt
                    } else {
                        (rate - snap.speed).max(0.0)
                    };
                    (is_closing, rate, derived_speed)
                }
                None => (false, 0.0, 0.0),
            };

            let effective_speed_mps = if ship.speed_known {
                ship.speed_mps
            } else {
                observed_speed_mps
            };
            if !ship.speed_known
                && let Some(np) = ws
                    .nearby_players
                    .iter_mut()
                    .find(|n| n.ball_id == ship.ball_id)
            {
                np.speed_mps = effective_speed_mps;
            }
            let mut effective_ship = ship.clone();
            effective_ship.speed_mps = effective_speed_mps;

            let profile = overlay.find_pilot_profile(&ship.name);
            let tier_str = if let Some(p) = profile {
                p.tier.as_str()
            } else if !ship.name.is_empty()
                && overlay
                    .avoid_pilots
                    .iter()
                    .any(|h| h.eq_ignore_ascii_case(&ship.name))
            {
                "avoid_pilot"
            } else {
                "unknown"
            };
            let cast_str = profile
                .map(|p| p.cast_ability.as_str())
                .unwrap_or("unknown");

            let in_clearance = ship.distance_m <= limits.player_clearance_m;
            let counts = snap.danger.as_ref().is_some_and(|danger| danger.counts(&ship.ball_id));
            let stronger = snap.stronger.iter().find(|other| other.ball_id == ship.ball_id);
            let on_sight = stronger.map(|other| PilotThreatAction::Evade { prefer_cast: true, reason: other.reason() });
            let overlay_action = on_sight.unwrap_or_else(|| match &snap.danger {
                None if !snap.stranded => overlay.evaluate_pilot_threat(&effective_ship, closing),
                Some(danger)
                    if self.leaving && danger.to_leave().any(|p| p.ball_id == ship.ball_id) =>
                    PilotThreatAction::Evade {
                    prefer_cast: false,
                    reason: if danger.must_leave() {
                        danger.reason()
                    } else {
                        "still leaving the players around the ship".into()
                    },
                },
                _ if counts || in_clearance || tier_str != "unknown" => PilotThreatAction::Watch {
                    reason: format!(
                        "player \"{}\" sighted at {:.1} km, {}",
                        ship.name,
                        ship.distance_m / 1000.0,
                        if snap.stranded {
                            "and nothing fitted could get the ship away"
                        } else {
                            "not enough to keep the ship from getting away"
                        }
                    ),
                },
                _ => PilotThreatAction::Ignore,
            });

            let (level, action_taken, prefer_cast, reason, mark_hostile_evade) = match overlay_action
            {
                PilotThreatAction::Evade {
                    prefer_cast,
                    reason,
                } => (ContactLevel::Evade, "evade", prefer_cast, reason, true),
                PilotThreatAction::Watch { reason } => {
                    if ship.attacking_me || ship.targeting_me {
                        (
                            ContactLevel::Evade,
                            "evade",
                            false,
                            format!(
                                "pilot \"{}\" ({:.1} km) targeting/attacking",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                            true,
                        )
                    } else if closing {
                        (ContactLevel::Closing, "watch", false, reason, false)
                    } else {
                        (ContactLevel::Watch, "watch", false, reason, false)
                    }
                }
                PilotThreatAction::Ignore => {
                    let is_explicit_neutral =
                        profile.is_some_and(|p| p.tier == crate::overlay::PilotThreatTier::Neutral);
                    if ship.attacking_me || ship.targeting_me {
                        (
                            ContactLevel::Evade,
                            "evade",
                            false,
                            format!(
                                "player \"{}\" ({:.1} km) targeting/attacking",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                            true,
                        )
                    } else if ship.attacks_from_afar {
                        let (who, km) = (&ship.name, ship.distance_m / 1000.0);
                        let why = format!("player \"{who}\" attacks from {km:.1} km, where no weapon reaches");
                        (ContactLevel::Watch, "watch", false, why, false)
                    } else if in_clearance {
                        // FCU quad Cutting Laser lethality guard (~1.7-4.6 s TTK inside 12 km):
                        // any fast/closing unknown player inside clearance, or any unprofiled
                        // non-neutral unknown inside 15 km when parked_ok is not set, triggers
                        // known_hostile_evade immediately so the ship Leaps clear past 15 km
                        // BEFORE first hit instead of waiting for combat damage.
                        let fast_or_closing =
                            !is_explicit_neutral && (closing || effective_speed_mps >= 25.0);
                        let close_unknown_fcu = !is_explicit_neutral
                            && ship.distance_m <= ghost_world::cast::FCU_LEAP_CLEAR_RANGE_M
                            && limits.parked_ok_limit.is_none()
                            && overlay.parked_ok != Some(true);
                        if fast_or_closing || close_unknown_fcu {
                            (
                                ContactLevel::Evade,
                                "evade",
                                false,
                                format!(
                                    "player \"{}\" within {:.1} km (speed {:.0} m/s, closing {:.0} m/s)",
                                    ship.name,
                                    ship.distance_m / 1000.0,
                                    effective_speed_mps,
                                    closing_mps
                                ),
                                true,
                            )
                        } else {
                            (
                                ContactLevel::Watch,
                                "watch",
                                false,
                                format!(
                                    "nearby player \"{}\" sighted at {:.1} km",
                                    ship.name,
                                    ship.distance_m / 1000.0
                                ),
                                false,
                            )
                        }
                    } else {
                        continue;
                    }
                }
            };

            if mark_hostile_evade {
                ws.threats.known_hostile_evade = true;
                if let Some(pos) = resolved_pos.or_else(|| {
                    ws.nearby_players
                        .iter()
                        .find(|n| n.ball_id == ship.ball_id)
                        .map(|n| n.pos)
                }) {
                    let here = snap.position.unwrap_or(ws.pos);
                    let closer = ws.threats.known_hostile_pos.is_none_or(|cur| {
                        ghost_world::shapes::norm(ghost_world::shapes::sub(pos, here))
                            < ghost_world::shapes::norm(ghost_world::shapes::sub(cur, here))
                    });
                    if closer {
                        ws.threats.known_hostile_pos = Some(pos);
                    }
                }
            }

            let is_first_or_escalated = match prev {
                None => true,
                Some(p) => level > p.last_level,
            };

            self.seen.insert(
                ship.ball_id.clone(),
                TrackedContact {
                    last_distance_m: ship.distance_m,
                    last_pos: resolved_pos,
                    last_seen: now,
                    last_level: prev
                        .map(|p| p.last_level.max(level))
                        .unwrap_or(level),
                },
            );

            if is_first_or_escalated {
                emitted += 1;
                let reaction = match level {
                    ContactLevel::Evade => {
                        if prefer_cast {
                            "evade_far"
                        } else {
                            "evade_course"
                        }
                    }
                    ContactLevel::Closing => "close_company",
                    ContactLevel::Watch => {
                        if in_clearance {
                            "close_company"
                        } else {
                            "tolerated"
                        }
                    }
                };
                if let Some(s) = sink {
                    s.write(
                        "decision",
                        "contact",
                        json!({
                            "name": ship.name,
                            "pilot": ship.name,
                            "ball_id": ship.ball_id,
                            "distance_m": ship.distance_m.round(),
                            "speed_mps": (effective_speed_mps * 10.0).round() / 10.0,
                            "speed_derived": !ship.speed_known,
                            "closing_mps": (closing_mps * 10.0).round() / 10.0,
                            "closing": closing,
                            "tier": tier_str,
                            "kind": tier_str,
                            "cast_ability": cast_str,
                            "reaction": reaction,
                            "action_taken": action_taken,
                            "action": action_taken,
                            "prefer_cast": prefer_cast,
                            "reason": reason,
                        }),
                    );
                }
            }
        }

        emitted
    }
}

/// Runs a 100% read-only shadow observer session (NO writer lease):
/// - Consumes live events from `signals` (populated by Pipe 1 `into_events`),
/// - Runs batched 1 Hz polls (`read_live_tick_batch`) + cached per-system occluder/sun/module
///   geometry + batched 3D player position resolution + staggered `list_nearby` / `list_overview`
///   / `list_cargo` on Pipe 2, emitting full `watch.ndjson` v1 records (`meta/start`,
///   `psf_calibration`, polls, events, `psf_snapshot`, `contact`, `mode`) compatible with
///   `ghost-replay`, `ghost-speedrun`, `ghost-players`, `ghost-alarm`, and dashboards.
pub async fn run_shadow_session(
    client: &mut impl GhostClient,
    sink: &LogSink,
    signals: Arc<EventSignals>,
    config: &ShadowConfig,
    overlay: &LocalOverlay,
) -> Result<ShadowReport> {
    sink.write(
        "meta",
        "start",
        json!({
            "mode": "shadow",
            "version": crate::BUILD_VERSION,
            "git_sha": crate::GIT_SHA,
            "pid": std::process::id(),
            "read_only": true,
            "character_id": config.character_id,
            "character_name": config.character_name,
            "events": config.subscribed_events,
        }),
    );
    sink.write("decision", "mode", json!({"mode": "shadow"}));

    let atlas = config
        .atlas_path
        .as_deref()
        .and_then(|p| Atlas::load(p).ok())
        .unwrap_or_default();
    let mut live_overlay = overlay.clone();
    let mut self_char_id = config.character_id;
    let mut character_sheet_tracker = CharacterSheetTracker::default();
    let mut last_character_sheet_at: Option<Instant> = None;
    if self_char_id.is_none()
        && let Ok(sheet) = client.call("get_character_sheet", json!({})).await
    {
        self_char_id = sheet["character_id"]
            .as_u64()
            .or_else(|| sheet["character_id"].as_str().and_then(|s| s.parse().ok()));
        last_character_sheet_at = Some(Instant::now());
        for ev in character_sheet_tracker.observe(&sheet) {
            sink.write("decision", "skills_event", ev);
        }
    }
    let mut limits = live_overlay.tighten_limits(SafetyLimits {
        self_character_id: self_char_id,
        ..SafetyLimits::default()
    });
    let cal = SafetyCalibration::default();
    let env = RiskEnvelope::default();

    let mut poll_cache = StaggeredPollCache::new();
    let mut contacts = ContactTracker::default();
    let mut last_chain_key: Option<String> = None;
    let mut baseline_hull = None;
    let mut prev_hull_damage: Option<(f64, Instant)> = None;
    let mut prev_pos: Option<ghost_world::shapes::Vec3> = None;
    let mut prev_sys: Option<u64> = None;
    let mut overview_tick = 0u64;
    let mut ticks = 0u64;
    let mut psf_snapshots_emitted = 0u64;
    let mut contacts_seen = 0u64;
    let started = Instant::now();

    loop {
        if let Some(ref ctrl) = config.control_file
            && stop_requested(ctrl).is_some()
        {
            clear_control_file(ctrl);
            break;
        }
        if config.max_ticks > 0 && ticks >= config.max_ticks {
            break;
        }
        if let Some(max_dur) = config.max_duration
            && started.elapsed() >= max_dur
        {
            break;
        }

        let tick_started = Instant::now();
        ticks += 1;
        if let Some(ref ov_path) = config.overlay_path
            && let written @ Some(_) = overlay_written(ov_path)
            && live_overlay.written != written
        {
            live_overlay.written = written;
            if let Ok(reloaded) = load_overlay_from(ov_path) {
                sink.write(
                    "decision",
                    "overlay_reloaded",
                    json!({
                        "avoid_zones": reloaded.avoid_zones.len(),
                        "avoid_pilots": reloaded.avoid_pilots.len(),
                        "pilot_profiles": reloaded.pilot_profiles.len(),
                        "known_weapons": reloaded.arms.known_pilots(),
                    }),
                );
                live_overlay = reloaded;
                limits = live_overlay.tighten_limits(SafetyLimits {
                    self_character_id: self_char_id,
                    ..SafetyLimits::default()
                });
            }
        }
        if signals.take_object_changed() {
            poll_cache.notify_object_event();
        }
        if signals.take_dock_changed() {
            poll_cache.invalidate_modules();
        }

        let (snap, extras) = read_live_tick_batch(client, &limits, &mut poll_cache).await?;
        // Nothing read from one ship holds for another.
        if extras.new_ship {
            (baseline_hull, prev_hull_damage, prev_pos, prev_sys) = (None, None, None, None);
        }
        // Passive repair tracking: emit `decision/repair` whenever hull_damage decreases.
        if let Some((prev_hd, prev_at)) = prev_hull_damage
            && snap.hull_damage + 0.05 < prev_hd
        {
            sink.write(
                "decision",
                "repair",
                json!({
                    "hull_damage_before": prev_hd,
                    "hull_damage_after": snap.hull_damage,
                    "hp_repaired": prev_hd - snap.hull_damage,
                    "hull_hp": snap.hull_hp,
                    "dt_s": prev_at.elapsed().as_secs_f64(),
                }),
            );
        }
        prev_hull_damage = Some((snap.hull_damage, Instant::now()));

        if let Some(landed_in) = signals.take_cast_arrived() {
            let now = (snap.solar_system_id, snap.position);
            sink.write("decision", "cast_completed", passive_cast((prev_sys, prev_pos), landed_in, now));
        }

        // Passive gate jump logging with destination system security/status.
        if let Some(jump) = signals.take_gate_jumps().last() {
            let map_info = client
                .call("get_map_info", json!({"system": ""}))
                .await
                .ok();
            let (dest_name, dest_security, dest_status) = map_info
                .as_ref()
                .map(extract_system_security)
                .unwrap_or((None, None, None));
            sink.write(
                "decision",
                "gate_jump",
                json!({
                    "source": "passive",
                    "origin_system_id": jump.from,
                    "dest_system_id": jump.to,
                    "dest_system_name": dest_name,
                    "dest_security": dest_security,
                    "dest_status": dest_status,
                }),
            );
        }
        if snap.solar_system_id != 0 {
            prev_sys = Some(snap.solar_system_id);
        }
        if let Some(p) = snap.position {
            prev_pos = Some(p);
        }

        // Passive post-scan signature strength logging when Pipe 1 fires `scan_finished`.
        if signals.take_scan_finished()
            && let Ok(sigs) = client.call("list_signatures", json!({})).await
        {
            sink.write("decision", "scan_event", summarize_scan_signatures(&sigs));
        }

        let base_hull = hull_base(&mut baseline_hull, snap.hull_damage, signals.take_got_away());

        // Staggered `list_overview` (20 s parked / 6 s moving) to match watch.ndjson consumers.
        let overview_period = if snap.speed >= crate::safety::CRAFT_PARKED_SPEED_MPS {
            6
        } else {
            20
        };
        if ticks == 1 || ticks.saturating_sub(overview_tick) >= overview_period {
            overview_tick = ticks;
            let _ = client.call("list_overview", json!({})).await;
        }

        // Passive 60 s `get_character_sheet` poll for full-precision skills/memories logging and
        // ascend/crown/memory exclusion markers.
        if last_character_sheet_at
            .is_none_or(|t| t.elapsed() >= CHARACTER_SHEET_POLL_INTERVAL)
        {
            last_character_sheet_at = Some(Instant::now());
            if let Ok(sheet) = client.call("get_character_sheet", json!({})).await {
                for ev in character_sheet_tracker.observe(&sheet) {
                    sink.write("decision", "skills_event", ev);
                }
            }
            if let Some(mods) = poll_cache.cached_modules() {
                for ev in character_sheet_tracker.observe_modules(mods) {
                    sink.write("decision", "skills_event", ev);
                }
            }
        }

        let mut ws =
            build_live_world_state_from_tick(client, &snap, &extras, &live_overlay, &mut poll_cache)
                .await;
        atlas.populate_world_state(snap.solar_system_id, &mut ws);

        // Apply live Pipe 1 combat events (catches manual Cutting Laser hits without attacking_me).
        if signals.take_under_fire() {
            ws.threats.under_active_fire = true;
            ws.threats.attacking_me = true;
        }
        if signals.take_locked() {
            ws.threats.targeting_me = true;
        }
        if snap.hull_damage > base_hull + 0.5 {
            ws.threats.hull_damage_rose = true;
        }

        contacts_seen += contacts.evaluate_tick(&snap, &limits, &live_overlay, &mut ws, Some(sink));

        let state = chain(&ws, &env, &cal);
        let chain_key = match &state {
            ChainState::Closed { best_backup, .. } => {
                format!("Closed:{:?}", best_backup.primitive)
            }
            ChainState::Open { contact, plan, .. } => {
                format!(
                    "Open:{contact:?}:{:?}",
                    plan.as_ref().map(|p| &p.primitive)
                )
            }
        };
        if last_chain_key.as_deref() != Some(chain_key.as_str()) {
            last_chain_key = Some(chain_key);
            sink.write_chain_snapshot("shadow_chain", None, &ws, &env, &state);
            psf_snapshots_emitted += 1;
        }

        let remaining = config.tick_interval.saturating_sub(tick_started.elapsed());
        if remaining > Duration::ZERO {
            signals.wait_or_timeout(remaining).await;
        }
    }

    Ok(ShadowReport {
        ticks,
        events_received: signals.events_received.load(Ordering::Relaxed),
        psf_snapshots_emitted,
        contacts_seen,
    })
}

/// Reconnect backoff state machine (reused from the hardened supervisor contract: 1 s -> 2 s -> 5 s,
/// resetting once a connection stays up >= 15 s; environmental disconnects retry indefinitely).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconnectState {
    pub consecutive_failures: u32,
    pub backoff_s: u64,
    pub reconnects: u64,
    pub disconnected_since_ms: Option<u64>,
    pub last_client_exit_ms: Option<u64>,
}

impl ReconnectState {
    /// Computes the next backoff duration (in seconds) after a disconnect or connection error.
    pub fn record_disconnect(&mut self, session_uptime: Duration) -> Duration {
        self.reconnects += 1;
        if session_uptime >= DAEMON_HEALTHY_AFTER {
            self.consecutive_failures = 0;
            self.backoff_s = 1;
            self.disconnected_since_ms = Some(now_ms());
        } else {
            self.consecutive_failures += 1;
            self.backoff_s = match self.backoff_s {
                0 => 1,
                1 => 2,
                _ => 5,
            };
            self.disconnected_since_ms.get_or_insert_with(now_ms);
        }
        Duration::from_secs(self.backoff_s)
    }

    /// Marks the daemon as connected so future disconnects start a fresh client-exit window.
    pub fn note_connected(&mut self) {
        self.disconnected_since_ms = None;
    }

    /// Returns `true` when the client pipe has been unavailable for at least `after` and the
    /// cooldown since the last `--on-client-exit` invocation has elapsed, recording `current_ms`.
    pub fn should_trigger_client_exit(
        &mut self,
        current_ms: u64,
        after: Duration,
        cooldown: Duration,
    ) -> bool {
        let since = *self.disconnected_since_ms.get_or_insert(current_ms);
        if current_ms.saturating_sub(since) < after.as_millis() as u64 {
            return false;
        }
        if let Some(last) = self.last_client_exit_ms
            && current_ms.saturating_sub(last) < cooldown.as_millis() as u64
        {
            return false;
        }
        self.last_client_exit_ms = Some(current_ms);
        true
    }

    pub fn reset(&mut self) {
        self.consecutive_failures = 0;
        self.backoff_s = 0;
        self.disconnected_since_ms = None;
    }
}

/// Control-file command written by `gmind daemon stop` / `swap` / `park` (or external supervisors).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum DaemonControl {
    Stop {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
    },
    /// Graceful binary-swap handoff: waits until P0 safety chain is closed and no non-idempotent
    /// intent is in flight, flushes `daemon_state.json` + telemetry, releases the lease, and exits 0.
    Swap {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
    },
    /// Emergency park-now command: preempts all active missions, moves to the nearest certified
    /// shade, and holds stationary in shade until cleared or stopped.
    Park {
        #[serde(default)]
        reason: String,
        #[serde(default)]
        requested_ms: u64,
    },
}

/// Status snapshot written periodically by `gmind daemon run` and read by `gmind daemon status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub pid: u32,
    pub state: String,
    pub updated_ms: u64,
    pub ticks: u64,
    pub reconnects: u64,
    pub guard_escapes: u64,
    pub stack_runs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exe_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub launch_args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar_system_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_k: Option<f64>,
}

impl DaemonStatus {
    /// Initializes a `DaemonStatus` snapshot populated with the current process PID, build
    /// version/SHA, executable path, and CLI arguments (for atomic `daemon swap --replace`).
    pub fn for_current_process(state: &str, reconnects: u64, last_event: Option<String>) -> Self {
        let exe_path = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().into_owned());
        let launch_args: Vec<String> = std::env::args().skip(1).collect();
        Self {
            pid: std::process::id(),
            state: state.to_owned(),
            updated_ms: now_ms(),
            ticks: 0,
            reconnects,
            guard_escapes: 0,
            stack_runs: 0,
            version: Some(crate::BUILD_VERSION.to_owned()),
            git_sha: Some(crate::GIT_SHA.to_owned()),
            exe_path,
            launch_args,
            last_event,
            solar_system_id: None,
            external_k: None,
        }
    }

    /// Whether its last session is over, so that nobody flies the ship any more.
    fn is_over(&self) -> bool {
        matches!(self.state.as_str(), "stopped" | "ready_for_swap" | "idle_done" | "deadman_released")
    }
}

/// External plugin hook invoked on daemon lifecycle or safety events (receives event JSON on stdin).
/// Allows private repositories to attach custom alarm/intel scripts without forking `gmind`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginHook {
    /// Event filter (`"*"` for all events, or `"contact_open"`, `"guard_escape"`, `"goal_failed"`, `"not_home"`,
    /// `"stack_complete"`, `"reconnect"`, `"stop"`).
    pub event: String,
    /// Executable command (plus optional arguments) to spawn with event JSON on stdin.
    pub command: Vec<String>,
}

impl PluginHook {
    /// Parses a CLI `--hook EVENT=CMD` specification (or plain `CMD` defaulting to `"*"`).
    pub fn parse_spec(spec: &str) -> Result<Self> {
        let (event, cmd_str) = match spec.split_once('=') {
            Some((ev, rest)) if !ev.trim().is_empty() && !rest.trim().is_empty() => {
                (ev.trim().to_owned(), rest.trim())
            }
            _ => ("*".to_owned(), spec.trim()),
        };
        let command: Vec<String> = cmd_str
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        if command.is_empty() {
            anyhow::bail!("plugin hook command cannot be empty: {spec:?}");
        }
        Ok(Self { event, command })
    }

    pub fn matches(&self, event_name: &str) -> bool {
        self.event == "*" || self.event.eq_ignore_ascii_case(event_name)
    }

    /// Invokes this hook synchronously with `payload` serialized as JSON on stdin.
    /// Never fails the daemon if an external plugin exits non-zero.
    pub fn invoke(&self, event_name: &str, payload: &Value) -> Result<()> {
        if !self.matches(event_name) || self.command.is_empty() {
            return Ok(());
        }
        let body = serde_json::to_vec(&json!({
            "event": event_name,
            "ts_ms": now_ms(),
            "payload": payload,
        }))?;
        let mut child = Command::new(&self.command[0])
            .args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("spawning plugin hook {}", self.command[0]))?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&body);
        }
        let _ = child.wait();
        Ok(())
    }
}

/// Configuration for `gmind daemon run`.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub stack_file: PathBuf,
    pub control_file: PathBuf,
    pub status_file: PathBuf,
    pub atlas_path: Option<PathBuf>,
    /// Optional local `overlay.toml` path watched for mtime hot-reloads without restarting.
    pub overlay_path: Option<PathBuf>,
    /// Optional local `ghost.duel_policy.v1` JSON policy path (hot-reloaded on mtime change).
    pub duel_policy_path: Option<PathBuf>,
    pub hooks: Vec<PluginHook>,
    pub detour_hook: Option<WaypointDetourHook>,
    /// Stop the client from drawing the game world, once each time it has started.
    pub render_off: bool,
    pub tick_interval: Duration,
    /// Optional cap on total idle/active ticks (0 = run indefinitely until `--stop`).
    pub max_ticks: u64,
}

impl DaemonConfig {
    pub fn with_defaults(stack_file: PathBuf) -> Result<Self> {
        let base = default_daemon_dir()?;
        Ok(Self {
            stack_file,
            control_file: base.join("daemon.control.json"),
            status_file: base.join("daemon.status.json"),
            atlas_path: default_atlas_path().ok(),
            overlay_path: crate::overlay::default_overlay_path().ok(),
            duel_policy_path: None,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::from_secs(1),
            max_ticks: 0,
        })
    }
}

/// Returns the default per-user runtime directory for daemon control and status files.
pub fn default_daemon_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("GMIND_DAEMON_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let atlas = default_atlas_path()?;
    Ok(atlas
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(".")))
}

/// Writes a clean `Stop` request into `control_file` so a running daemon exits cleanly without
/// starting or waiting on new craft passes.
pub fn write_stop_request(control_file: &Path, reason: &str) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::Stop {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some(reason)` when `control_file` currently requests an immediate stop.
pub fn stop_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Stop { reason, .. } => Some(if reason.is_empty() {
            "stop requested".into()
        } else {
            reason
        }),
        DaemonControl::Swap { .. } | DaemonControl::Park { .. } => None,
    }
}

/// Writes a graceful `Swap` request into `control_file` so a running daemon finishes any active
/// P0 safety escape, flushes `daemon_state.json`, releases its writer lease, and exits 0 cleanly
/// (unlocking `gmind.exe` on Windows for binary replacement and supervisor relaunch).
pub fn write_swap_request(control_file: &Path, reason: &str) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::Swap {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some(reason)` when `control_file` currently requests a graceful binary-swap handoff.
pub fn swap_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Swap { reason, .. } => Some(if reason.is_empty() {
            "binary swap requested".into()
        } else {
            reason
        }),
        DaemonControl::Stop { .. } | DaemonControl::Park { .. } => None,
    }
}

/// Writes an emergency `Park` request into `control_file` so a running daemon preempts all active
/// missions, flies to the nearest certified shade, and holds stationary there until cleared.
pub fn write_park_request(control_file: &Path, reason: &str) -> Result<()> {
    if let Some(parent) = control_file.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let ctrl = DaemonControl::Park {
        reason: reason.to_owned(),
        requested_ms: now_ms(),
    };
    let tmp = control_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&ctrl)?)?;
    std::fs::rename(&tmp, control_file)?;
    Ok(())
}

/// Returns `Some(reason)` when `control_file` currently requests emergency park-in-shade hold.
pub fn park_requested(control_file: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(control_file).ok()?;
    let ctrl: DaemonControl = serde_json::from_str(&raw).ok()?;
    match ctrl {
        DaemonControl::Park { reason, .. } => Some(if reason.is_empty() {
            "emergency park requested".into()
        } else {
            reason
        }),
        DaemonControl::Stop { .. } | DaemonControl::Swap { .. } => None,
    }
}

/// Spawns an external fallback or client-exit command detached from this process, passing a small
/// JSON event payload on stdin so fallback guards outlive `gmind` without blocking shutdown.
pub fn spawn_detached_command(cmd_spec: &str, event_name: &str, payload: &Value) -> Result<()> {
    let parts: Vec<String> = cmd_spec
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    if parts.is_empty() {
        anyhow::bail!("external command cannot be empty");
    }
    let body = serde_json::to_vec(&json!({
        "event": event_name,
        "ts_ms": now_ms(),
        "payload": payload,
    }))?;
    let mut child = Command::new(&parts[0])
        .args(&parts[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("spawning external command {}", parts[0]))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&body);
    }
    Ok(())
}

/// Structured result returned by `execute_daemon_swap`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwapReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_exe: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup_exe: Option<PathBuf>,
    pub verified: bool,
    pub waited_ready: bool,
    pub replaced: bool,
    pub relaunched: bool,
}

/// Configuration for `execute_daemon_swap`.
#[derive(Debug, Clone)]
pub struct SwapOptions {
    pub control_file: PathBuf,
    pub status_file: PathBuf,
    pub reason: String,
    pub wait: bool,
    pub replace_with: Option<PathBuf>,
    pub target_exe: Option<PathBuf>,
    pub verify: bool,
    pub verify_duration_s: u64,
    pub program: String,
    pub character: Option<String>,
    pub pid: Option<u64>,
    /// For the old daemon to leave, and again for the next one to look at the game.
    pub timeout: Duration,
    pub no_relaunch: bool,
}

/// Verifies a staged `gmind` binary before swapping: always checks `--version` so we know the
/// binary executes cleanly and prints its version/SHA, and when `shadow_duration_s > 0`, runs a
/// read-only shadow observer + `replay --wire` check against the live game pipe before touching
/// the running daemon.
pub fn verify_staged_binary(
    staged_exe: &Path,
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    shadow_duration_s: u64,
) -> Result<String> {
    if !staged_exe.exists() {
        anyhow::bail!("staged binary does not exist: {}", staged_exe.display());
    }
    let ver_out = Command::new(staged_exe)
        .arg("--version")
        .output()
        .with_context(|| format!("running {} --version", staged_exe.display()))?;
    if !ver_out.status.success() {
        anyhow::bail!(
            "staged binary {} --version failed (rc={:?}): {}",
            staged_exe.display(),
            ver_out.status.code(),
            String::from_utf8_lossy(&ver_out.stderr).trim()
        );
    }
    let version = String::from_utf8_lossy(&ver_out.stdout).trim().to_owned();

    if shadow_duration_s > 0 {
        let tmp_log = std::env::temp_dir().join(format!(
            "gmind_preswap_shadow_{}_{}.ndjson",
            std::process::id(),
            now_ms()
        ));
        let mut cmd = Command::new(staged_exe);
        cmd.args(["--program", program]);
        if let Some(ch) = character {
            cmd.args(["--character", ch]);
        }
        if let Some(p) = pid {
            cmd.args(["--pid", &p.to_string()]);
        }
        cmd.args([
            "daemon",
            "shadow",
            "--duration",
            &shadow_duration_s.to_string(),
            "--log",
        ]);
        cmd.arg(&tmp_log);
        let shadow_out = cmd
            .output()
            .with_context(|| format!("running pre-swap shadow check with {}", staged_exe.display()))?;
        if !shadow_out.status.success() {
            let _ = std::fs::remove_file(&tmp_log);
            anyhow::bail!(
                "pre-swap shadow check failed (live daemon untouched): {}",
                String::from_utf8_lossy(&shadow_out.stderr).trim()
            );
        }
        let replay_out = Command::new(staged_exe)
            .args(["replay", "--wire", "--zero-diff", "--logs"])
            .arg(&tmp_log)
            .output()
            .with_context(|| format!("running pre-swap wire replay with {}", staged_exe.display()))?;
        let _ = std::fs::remove_file(&tmp_log);
        if !replay_out.status.success() {
            anyhow::bail!(
                "pre-swap wire replay failed (live daemon untouched): {}",
                String::from_utf8_lossy(&replay_out.stderr).trim()
            );
        }
    }

    Ok(version)
}

/// A program that has taken the place of another, whose file lies in the same folder under another name.
struct Replacement {
    target_exe: PathBuf,
    backup_exe: PathBuf,
    /// Where the new file lay before it was at `target_exe`.
    staging: PathBuf,
}

impl Replacement {
    /// Puts a copy of `staged_exe` at `target_exe`. The old program can run all the while, also on Windows, which only
    /// keeps its file from being removed or overwritten. On an error it is in its place as before.
    fn make(staged_exe: &Path, target_exe: &Path) -> Result<Self> {
        if !staged_exe.exists() {
            anyhow::bail!("staged binary not found: {}", staged_exe.display());
        }
        if let (Ok(a), Ok(b)) = (
            std::fs::canonicalize(staged_exe),
            std::fs::canonicalize(target_exe),
        ) && a == b
        {
            anyhow::bail!(
                "staged binary and target binary are the same file: {}",
                target_exe.display()
            );
        }
        if let Some(folder) = target_exe.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let made = Self {
            target_exe: target_exe.to_owned(),
            backup_exe: free_backup(target_exe),
            staging: beside(target_exe, &format!(".new.{}", std::process::id())),
        };
        made.put_in_place(staged_exe).inspect_err(|_| {
            let _ = std::fs::remove_file(&made.staging);
        })?;
        Ok(made)
    }

    fn put_in_place(&self, staged_exe: &Path) -> Result<()> {
        std::fs::copy(staged_exe, &self.staging).with_context(|| {
            format!("copying staged binary {} -> {}", staged_exe.display(), self.staging.display())
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.staging, std::fs::Permissions::from_mode(0o755));
        }
        take_place(&self.staging, &self.target_exe, &self.backup_exe)
    }

    /// Puts the old program back into its place, whether the new one runs or not.
    fn undo(&self) -> Result<()> {
        if self.backup_exe.exists() {
            take_place(&self.backup_exe, &self.target_exe, &self.staging)?;
        } else {
            move_file(&self.target_exe, &self.staging)?;
        }
        let _ = std::fs::remove_file(&self.staging);
        Ok(())
    }
}

/// The path of a file beside this one, whose name begins with that of this one.
fn beside(file: &Path, ending: &str) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(ending);
    name.into()
}

/// A free name for a program that has to make room: `<target>.bak`, or `<target>.bak2` and so on while a process still
/// runs from an older one, because Windows does not remove its file. All others are removed.
fn free_backup(target_exe: &Path) -> PathBuf {
    let backup = |n: u32| beside(target_exe, &if n == 1 { ".bak".to_owned() } else { format!(".bak{n}") });
    for n in 1..10 {
        let _ = std::fs::remove_file(backup(n));
    }
    (1..).map(backup).find(|path| !path.exists()).expect("a file name with one of these numbers is free")
}

/// Moves the file `new` to `place`, and the one that is there, if any, to `aside`. On an error that one is back.
fn take_place(new: &Path, place: &Path, aside: &Path) -> Result<()> {
    let had_one = place.exists();
    if had_one {
        move_file(place, aside)?;
    }
    move_file(new, place).or_else(|err| {
        if had_one {
            move_file(aside, place).with_context(|| format!("{err:#}, and nothing is at {} now", place.display()))?;
        }
        Err(err)
    })
}

/// Renames a file. For up to 5 s it tries again while another program holds the file open, as a virus scanner on Windows
/// does with a program that it has not seen before.
fn move_file(from: &Path, to: &Path) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match std::fs::rename(from, to) {
            Err(err) if err.kind() != std::io::ErrorKind::NotFound && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100));
            }
            done => {
                return done.with_context(|| {
                    format!("moving {} -> {} (is another process holding it open?)", from.display(), to.display())
                });
            }
        }
    }
}

/// Has the daemon finish what must not go out twice, and waits until its process has ended. One that does not get that
/// far in time flies on.
fn see_off(opts: &SwapOptions, pid: u32) -> Result<()> {
    write_swap_request(&opts.control_file, &opts.reason)?;
    let has_ended = || {
        let deadline = Instant::now() + opts.timeout;
        while gmind_client::process_alive(u64::from(pid)) {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        true
    };
    // The daemon removes the request when it goes by it, so without one to take back it is about to end.
    let is_gone = has_ended() || std::fs::remove_file(&opts.control_file).is_err() && has_ended();
    clear_control_file(&opts.control_file);
    if !is_gone {
        let status = read_daemon_status(&opts.status_file).ok().flatten();
        anyhow::bail!(
            "timed out after {}s waiting for daemon pid {pid} to reach ready_for_swap and exit ({})",
            opts.timeout.as_secs(),
            status.and_then(|st| st.last_event).unwrap_or_else(|| "it does not say why".into())
        );
    }
    Ok(())
}

/// Starts a detached daemon and waits until it has looked at the game, for as long as the swap waits at most. Returns its
/// status then, or none for one that has not looked yet. One that ends is an error.
fn launch(exe: &Path, args: &[String], opts: &SwapOptions) -> Result<(Child, Option<DaemonStatus>)> {
    let started_ms = now_ms();
    let stderr_file = opts.status_file.with_extension("stderr.txt");
    let stderr = std::fs::File::create(&stderr_file).map_or_else(|_| Stdio::null(), Stdio::from);
    let mut cmd = Command::new(exe);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(stderr);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS (0x00000008) | CREATE_NEW_PROCESS_GROUP (0x00000200)
        cmd.creation_flags(0x0000_0208);
    }
    let mut daemon = cmd.spawn().with_context(|| format!("starting {}", exe.display()))?;
    let deadline = Instant::now() + opts.timeout;
    while Instant::now() < deadline {
        let status = read_daemon_status(&opts.status_file).ok().flatten();
        let looks = status.filter(|st| st.updated_ms >= started_ms && st.ticks >= 1 && !st.is_over());
        if looks.is_some() {
            return Ok((daemon, looks));
        }
        if let Some(end) = daemon.try_wait()? {
            let said = std::fs::read_to_string(&stderr_file).unwrap_or_default();
            anyhow::bail!("it ended with {end}. {}", said.trim());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Ok((daemon, None))
}

/// Executes a fire-and-forget, wait-for-ready, or full atomic binary swap + relaunch workflow.
///
/// The old daemon flies on until the new program is in its place. When the new one does not come up, the old one is put
/// back and started again, so that a swap that fails leaves the ship with a daemon.
pub fn execute_daemon_swap(opts: &SwapOptions) -> Result<SwapReport> {
    let mut report = SwapReport {
        old_pid: None,
        new_pid: None,
        old_version: None,
        new_version: None,
        target_exe: None,
        backup_exe: None,
        verified: false,
        waited_ready: false,
        replaced: false,
        relaunched: false,
    };

    // 1. Validate (and optionally live-shadow-verify) the staged binary BEFORE disturbing the live daemon.
    if let Some(ref staged) = opts.replace_with {
        let shadow_s = if opts.verify {
            opts.verify_duration_s.max(1)
        } else {
            0
        };
        let ver = verify_staged_binary(
            staged,
            &opts.program,
            opts.character.as_deref(),
            opts.pid,
            shadow_s,
        )?;
        report.new_version = Some(ver);
        report.verified = opts.verify;
    }

    // 2. Inspect current daemon status (if any) to capture old PID, exe path, and launch args.
    let prior = read_daemon_status(&opts.status_file).ok().flatten();
    if let Some(st) = &prior {
        report.old_pid = Some(st.pid);
        report.old_version = st.version.clone();
    }
    let flying = prior.as_ref().filter(|st| !st.is_over() && gmind_client::process_alive(u64::from(st.pid)));

    // 3. Fire-and-forget mode (default when neither --wait nor --replace is given).
    if !opts.wait && opts.replace_with.is_none() {
        write_swap_request(&opts.control_file, &opts.reason)?;
        return Ok(report);
    }

    // 4. Without a new program only see the old one off.
    let Some(staged) = &opts.replace_with else {
        if let Some(old) = flying {
            see_off(opts, old.pid)?;
            report.waited_ready = true;
        }
        return Ok(report);
    };

    // 5. Put the new program in place while the old daemon flies on.
    let target_exe = opts
        .target_exe
        .clone()
        .or_else(|| prior.as_ref()?.exe_path.as_deref().map(PathBuf::from))
        .or_else(|| std::env::current_exe().ok())
        .context("could not determine target gmind executable path; pass --target <PATH>")?;
    let relaunched = flying.filter(|_| !opts.no_relaunch);
    if let Some(old) = relaunched.filter(|old| old.launch_args.is_empty()) {
        anyhow::bail!("daemon pid {} does not tell how it was started, so it takes --no-relaunch", old.pid);
    }
    let made = Replacement::make(staged, &target_exe).with_context(|| match flying {
        Some(old) => format!("nothing was swapped, and daemon pid {} flies on", old.pid),
        None => "nothing was swapped".into(),
    })?;

    // 6. Request graceful swap and wait for the old PID's exit when daemon is active.
    if let Some(old) = flying {
        if let Err(err) = see_off(opts, old.pid) {
            made.undo().with_context(|| format!("{err:#}, and its program is not back in its place"))?;
            return Err(err.context("nothing was swapped, and the daemon flies on"));
        }
        report.waited_ready = true;
    }
    report.target_exe = Some(target_exe.clone());
    report.backup_exe = Some(made.backup_exe.clone());
    report.replaced = true;

    // 7. Relaunch detached with saved launch_args and verify the new PID ticks cleanly, or go back.
    let Some(old) = relaunched else { return Ok(report) };
    let failure = match launch(&target_exe, &old.launch_args, opts) {
        Ok((_, Some(new))) => {
            report.new_pid = Some(new.pid);
            report.new_version = new.version.or(report.new_version);
            report.relaunched = true;
            return Ok(report);
        }
        Ok((mut new, None)) => {
            new.kill()?;
            new.wait()?;
            anyhow::anyhow!("it had not looked at the game after {}s", opts.timeout.as_secs())
        }
        Err(failure) => failure,
    };
    let old_exe = old.exe_path.as_deref().map_or(target_exe, PathBuf::from);
    match made.undo().and_then(|()| launch(&old_exe, &old.launch_args, opts)) {
        // One that has not looked yet either waits for the game, so it stays.
        Ok((back, looks)) => Err(failure.context(format!(
            "the new program did not come up, so the old one is back in its place and {} as pid {}",
            looks.map_or("waits for the game", |_| "flies"),
            back.id()
        ))),
        Err(err) => Err(failure.context(format!(
            "NO DAEMON FLIES THE SHIP. Start {} by hand: neither the new program came up nor the old one ({err:#})",
            old_exe.display()
        ))),
    }
}

/// Health verdict returned by `check_daemon_health` (used by `gmind daemon status --max-stale-s`
/// so host watchers or standby guards can decide when to take over the writer lease).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DaemonHealth {
    pub healthy: bool,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_age_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_age_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<DaemonStatus>,
}

/// Evaluates whether a `gmind daemon run` instance is actively guarding based on its status file
/// and optional `watch.ndjson` mtime. Returns `healthy == false` when stopped, missing, or silent
/// beyond `max_stale_s` seconds.
pub fn check_daemon_health(
    status_file: &Path,
    log_file: Option<&Path>,
    max_stale_s: u64,
) -> DaemonHealth {
    let now = now_ms();
    let status = match read_daemon_status(status_file) {
        Ok(Some(st)) => st,
        Ok(None) => {
            return DaemonHealth {
                healthy: false,
                reason: format!("no daemon status file at {}", status_file.display()),
                status_age_s: None,
                log_age_s: None,
                status: None,
            };
        }
        Err(err) => {
            return DaemonHealth {
                healthy: false,
                reason: format!("unreadable daemon status: {err:#}"),
                status_age_s: None,
                log_age_s: None,
                status: None,
            };
        }
    };

    let status_age_s = now.saturating_sub(status.updated_ms) / 1000;
    let log_age_s = log_file.and_then(|p| {
        let modified = std::fs::metadata(p).ok()?.modified().ok()?;
        let m_ms = modified.duration_since(UNIX_EPOCH).ok()?.as_millis() as u64;
        Some(now.saturating_sub(m_ms) / 1000)
    });

    if status.is_over() {
        return DaemonHealth {
            healthy: false,
            reason: format!("daemon is not active (state={})", status.state),
            status_age_s: Some(status_age_s),
            log_age_s,
            status: Some(status),
        };
    }
    if status_age_s > max_stale_s {
        return DaemonHealth {
            healthy: false,
            reason: format!("daemon status stale ({status_age_s}s > {max_stale_s}s)"),
            status_age_s: Some(status_age_s),
            log_age_s,
            status: Some(status),
        };
    }
    if let Some(lp) = log_file {
        match log_age_s {
            None => {
                return DaemonHealth {
                    healthy: false,
                    reason: format!("watch log missing at {}", lp.display()),
                    status_age_s: Some(status_age_s),
                    log_age_s: None,
                    status: Some(status),
                };
            }
            Some(age) if age > max_stale_s => {
                return DaemonHealth {
                    healthy: false,
                    reason: format!("watch.ndjson silent ({age}s > {max_stale_s}s)"),
                    status_age_s: Some(status_age_s),
                    log_age_s: Some(age),
                    status: Some(status),
                };
            }
            _ => {}
        }
    }

    DaemonHealth {
        healthy: true,
        reason: format!("healthy (state={}, status_age={}s)", status.state, status_age_s),
        status_age_s: Some(status_age_s),
        log_age_s,
        status: Some(status),
    }
}

/// Clears any stale control file on clean daemon startup or shutdown.
pub fn clear_control_file(control_file: &Path) {
    for attempt in 0..5 {
        match std::fs::remove_file(control_file) {
            Ok(()) => return,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(_) if attempt < 4 => std::thread::sleep(Duration::from_millis(50)),
            Err(_) => return,
        }
    }
}

/// Reads the latest `DaemonStatus` written by a running or recently stopped daemon.
pub fn read_daemon_status(status_file: &Path) -> Result<Option<DaemonStatus>> {
    if !status_file.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(status_file)
        .with_context(|| format!("reading daemon status {}", status_file.display()))?;
    let st: DaemonStatus = serde_json::from_str(&raw)
        .with_context(|| format!("parsing daemon status {}", status_file.display()))?;
    Ok(Some(st))
}

pub(crate) fn write_daemon_status(status_file: &Path, status: &DaemonStatus) {
    if let Some(parent) = status_file.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(status) {
        let tmp = status_file.with_extension("json.tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, status_file);
        }
    }
}

pub(crate) fn dispatch_hooks(hooks: &[PluginHook], event: &str, payload: &Value) {
    for hook in hooks {
        let _ = hook.invoke(event, payload);
    }
}

fn wall_clock_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(not(test))]
pub(crate) fn now_ms() -> u64 {
    wall_clock_ms()
}

/// Moves with the clock of the test's runtime, which stands still but for what the test waits for. It starts in the
/// first hour of the day, because the log goes on in a new file at midnight, and some tests last for hours by this clock.
#[cfg(test)]
pub(crate) fn now_ms() -> u64 {
    use tokio::time::Instant;
    const HOUR_MS: u64 = 3_600_000;
    thread_local! {
        static START: (u64, Instant) = {
            let ms = wall_clock_ms();
            (ms - ms % (24 * HOUR_MS) + ms % HOUR_MS, Instant::now())
        };
    }
    START.with(|(ms, start)| ms + start.elapsed().as_millis() as u64)
}

/// Summary returned when a daemon session ends cleanly on `--stop` or `max_ticks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonReport {
    pub ticks: u64,
    pub guard_escapes: u64,
    pub stack_runs: u64,
    pub stopped_cleanly: bool,
    pub stop_reason: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::group_fire::Exposure;
    use gmind_client::MockClient;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gmind_daemon_{tag}_{}_{}",
            std::process::id(),
            now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reconnect_backoff_escalates_and_resets_after_healthy_uptime() {
        let mut st = ReconnectState::default();
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(1));
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(2));
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(5));
        assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(5));
        assert_eq!(st.record_disconnect(Duration::from_secs(20)), Duration::from_secs(1));
        assert_eq!(st.consecutive_failures, 0);
    }

    #[tokio::test]
    async fn events_end_the_waits_for_them_and_combat_ends_every_wait() {
        let signals = EventSignals::new();
        let mut seen = 0;
        let hit = json!({"kind": "combat", "text": "112 hits from HostileLaser"});
        for (event, payload, combat, change) in [
            ("object_added", json!({}), false, true),
            ("scan_finished", json!({}), false, true),
            ("cast_arrived", json!({}), false, true),
            ("status_effect_disarmed", json!({}), false, true),
            ("came_to_rest", json!({}), false, false),
            ("game_message", json!({"kind": "info", "text": "hello"}), false, false),
            ("game_message", hit, true, false),
            ("attacked_by", json!({}), true, false),
            ("locked_by", json!({}), true, false),
            ("hull_low", json!({}), true, false),
            ("hull_critical", json!({}), true, false),
        ] {
            let changes = signals.changes.load(Ordering::Acquire);
            signals.ingest(&json!({"params": {"event": event, "payload": payload}}), None);
            let now = Duration::ZERO;
            let (mut unseen, name) = (seen, [event]);
            let named = tokio::time::timeout(now, signals.feed.next(&mut unseen, &name)).await;
            assert_eq!(named.unwrap(), json!({"event": event, "payload": payload}));
            let other = tokio::time::timeout(now, signals.feed.next(&mut seen, &["jumped"])).await;
            assert_eq!(other.is_ok(), combat, "{event}");
            let changes = signals.changes.load(Ordering::Acquire) - changes;
            assert_eq!(changes, u64::from(change), "{event}");
        }
    }

    #[test]
    fn a_jump_goes_through_a_gate_unless_it_ends_a_cast() {
        let signals = EventSignals::new();
        let tell = |event: &str, payload: Value| {
            signals.ingest(&json!({"event": event, "payload": payload}), None);
        };
        let cast = |to: u64| tell("cast_arrived", json!({"outcome": "arrived", "solar_system_id": to}));
        let jump = |from: u64, to: u64| {
            tell("jumped", json!({"from_solar_system_id": from, "to_solar_system_id": to}));
        };
        cast(1);
        for (from, to) in [(1, 2), (2, 3), (3, 2), (2, 1)] {
            jump(from, to);
        }
        assert_eq!(signals.take_cast_arrived(), Some(1));
        cast(4);
        jump(1, 4);
        jump(4, 5);
        assert_eq!([signals.take_cast_arrived(), signals.take_cast_arrived()], [Some(4), None]);
        let gates: Vec<_> = signals.take_gate_jumps().iter().map(|jump| (jump.from, jump.to)).collect();
        assert_eq!(gates, [(1, 2), (2, 3), (3, 2), (2, 1), (4, 5)]);
        assert_eq!(signals.take_gate_jumps(), []);
    }

    #[test]
    fn the_record_of_a_cast_names_the_system_it_came_down_in() {
        let now = (1, Some([3e8, 0.0, 0.0]));
        for (landed_in, to, distance_m) in [(2, 2, json!(null)), (1, 1, json!(3e8)), (0, 1, json!(3e8))] {
            let record = passive_cast((Some(1), Some([0.0; 3])), landed_in, now);
            assert_eq!((&record["dest_system_id"], &record["distance_m"]), (&json!(to), &distance_m));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn attacks_are_forgotten_only_when_nobody_else_has_attacked_since_the_last_cast() {
        let far = || ["far-1", "far-2"].map(str::to_owned).into();
        type Told = &'static [(&'static str, &'static str)];
        let cases: [(Told, [bool; 2]); 7] = [
            (&[("attacked_by", "far-1"), ("attacked_by", "far-2"), ("locked_by", "far-1")], [false, false]),
            (&[("attacked_by", "far-1"), ("attacked_by", "near")], [true, false]),
            (&[("attacked_by", "far-1"), ("locked_by", "near"), ("locked_by", "far-1")], [false, true]),
            (&[("attacked_by", "near"), ("cast_arrived", "arrived"), ("attacked_by", "far-1")], [false, false]),
            (&[("attacked_by", "near"), ("cast_arrived", "broke"), ("attacked_by", "far-1")], [false, false]),
            (&[("attacked_by", "near"), ("cast_arrived", "broke")], [true, false]),
            (&[("attacked_by", "")], [true, false]),
        ];
        for (events, counts) in cases {
            let signals = EventSignals::new();
            for (event, who) in events {
                let payload = match *event {
                    "cast_arrived" => json!({"outcome": who}),
                    _ => json!({"ball_id": (!who.is_empty()).then_some(who)}),
                };
                signals.ingest(&json!({"event": event, "payload": payload}), None);
                tokio::time::advance(Duration::from_secs(1)).await;
            }
            signals.feed.set_harmless(far());
            signals.forget_harmless_attackers();
            assert_eq!([signals.take_under_fire(), signals.take_locked()], counts, "{events:?}");
        }
        let signals = EventSignals::new();
        signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "far-1"}}), None);
        signals.ingest(&json!({"event": "hull_low", "payload": {}}), None);
        signals.feed.set_harmless(far());
        signals.forget_harmless_attackers();
        assert!(signals.take_under_fire(), "the hull tells of a hit");
    }

    #[tokio::test(start_paused = true)]
    async fn an_attack_from_out_of_reach_neither_counts_nor_ends_a_wait_until_the_ship_has_landed_elsewhere() {
        let signals = EventSignals::new();
        let mut seen = 0;
        let mut counts = async |event: &str, who: &str| {
            signals.ingest(&json!({"event": event, "payload": {"ball_id": who, "outcome": "arrived"}}), None);
            let ends_a_wait = tokio::time::timeout(Duration::ZERO, signals.feed.next(&mut seen, &[])).await.is_ok();
            (signals.take_under_fire() || signals.take_locked(), ends_a_wait)
        };
        signals.feed.set_harmless(["far".to_owned()].into());
        for event in ["attacked_by", "locked_by"] {
            assert_eq!(counts(event, "far").await, (false, false), "{event}");
            assert_eq!(counts(event, "near").await, (true, true), "{event}");
        }
        assert_eq!(counts("cast_arrived", "").await, (false, false));
        for event in ["attacked_by", "locked_by"] {
            assert_eq!(counts(event, "far").await, (true, true), "{event} at another place");
        }
    }

    #[test]
    fn a_cast_that_arrives_leaves_older_hits_and_locks_behind() {
        let signals = EventSignals::new();
        let tell = |event: &str, payload: Value| {
            signals.ingest(&json!({"event": event, "payload": payload}), None);
        };
        let hit = json!({"kind": "combat", "text": "30 from Frail Mycena - Penetrates"});
        for (outcome, left_behind) in
            [("arrived", true), ("off_target", true), ("broke", false), ("locus", false)]
        {
            for (event, payload) in [
                ("game_message", hit.clone()),
                ("attacked_by", json!({})),
                ("hull_low", json!({})),
                ("locked_by", json!({})),
            ] {
                tell(event, payload.clone());
                tell("cast_arrived", json!({"outcome": outcome}));
                let left = (signals.take_got_away(), signals.take_under_fire() || signals.take_locked());
                assert_eq!(left, (left_behind, !left_behind), "{event}, then {outcome}");

                tell("cast_arrived", json!({"outcome": outcome}));
                tell(event, payload);
                assert!(signals.take_under_fire() || signals.take_locked(), "{outcome}, then {event}");
                signals.take_got_away();
            }
        }
    }

    #[test]
    fn a_hit_happened_when_the_game_says_not_when_it_arrives() {
        let dir = temp_dir("game_time");
        let log_path = dir.join("watch.ndjson");
        let sink = LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let signals = EventSignals::new();
        let hit = json!({"kind": "combat", "text": "41 from Raider Alpha - Cutting Laser - Hits"});
        let arrives_ms = now_ms();
        for params in [
            json!({"event": "game_message", "time": 1_000.5, "payload": hit}),
            json!({"event": "game_message", "payload": hit}),
        ] {
            signals.ingest(&json!({"method": "event", "params": params}), Some(&sink));
        }
        let at_ms: Vec<u64> = signals.drain_combat_messages().iter().map(|hit| hit.0).collect();
        assert!(at_ms[0] == 1_000_500 && at_ms[1] >= arrives_ms, "{at_ms:?}");
        sink.flush();
        let log = std::fs::read_to_string(&log_path).unwrap();
        let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        let events: Vec<Value> = records.filter(|record| record["kind"] == "event").collect();
        assert_eq!((&events[0]["game_time"], &events[0]["payload"]), (&json!(1_000.5), &hit));
        assert!(events[1].get("game_time").is_none(), "{}", events[1]);
        drop(sink);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn shadow_session_emits_watch_ndjson_v1_events_polls_and_zero_diff_psf_snapshots() {
        let dir = temp_dir("shadow");
        let log_path = dir.join("watch.ndjson");
        let sink = LogSink::spawn(&log_path, "gmind-shadow").unwrap();
        let signals = EventSignals::new();

        // Simulate Pipe 1 receiving a manual Cutting Laser combat hit + object_added event.
        signals.ingest(
            &json!({"event": "object_added", "payload": {"ball_id": "rock-2"}}),
            Some(&sink),
        );
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "112 hits from HostileLaser"}}),
            Some(&sink),
        );
        assert!(signals.incoming_combat_hit.load(Ordering::Acquire));

        let mut raw = MockClient::new();
        raw.set_holds_lease(false);
        raw.set_strict_lease_check(true); // Proves shadow mode NEVER calls any mutating command!
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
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
        // Tick 1: unprofiled nearby pilot parked at 18 km (outside 15 km FCU range -> watch).
        // Tick 2: same pilot accelerates and closes to 12 km at 900 m/s (evade escalation!).
        raw.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": "p-unk", "npc": false, "pilot_name": "ScoutAnon", "distance": 18_000.0, "speed": 0.0}]}),
        );
        raw.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "p-unk", "npc": false, "pilot_name": "ScoutAnon", "distance": 12_000.0, "speed": 900.0}]}),
        );
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        raw.push_reply(
            "get_direction",
            json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 12_030.0, "distance": 12_000.0}),
        );
        raw.push_reply(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        raw.set_default(
            "get_direction",
            json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 12_030.0, "distance": 12_000.0}),
        );
        raw.set_default("get_collision_shapes", json!({"shapes": []}));
        raw.set_default("list_cargo", json!({"items": []}));
        raw.set_default("list_modules", json!({"modules": []}));
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = ShadowConfig {
            atlas_path: None,
            overlay_path: None,
            tick_interval: Duration::ZERO,
            max_ticks: 3,
            max_duration: None,
            control_file: None,
            character_id: Some(12345),
            character_name: Some("TestPilot".into()),
            subscribed_events: vec!["game_message".into(), "object_added".into()],
        };
        let rep = run_shadow_session(
            &mut logged,
            &sink,
            signals,
            &cfg,
            &LocalOverlay::default(),
        )
        .await
        .unwrap();
        assert_eq!(rep.ticks, 3);
        assert_eq!(rep.events_received, 2);
        assert!(rep.psf_snapshots_emitted >= 1);
        assert_eq!(rep.contacts_seen, 2, "must emit watch on first sighting + evade on escalation");

        // Verify static occluder collision shapes were queried ONCE across 3 ticks.
        let inner = logged.into_inner();
        let shape_calls = inner
            .history()
            .iter()
            .filter(|c| c.command == "get_collision_shapes")
            .count();
        assert_eq!(shape_calls, 1, "get_collision_shapes must be cached per static rock");
        sink.flush();
        drop(sink);

        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"kind\":\"meta\",\"name\":\"start\""), "{body}");
        assert!(body.contains("\"character_id\":12345"), "{body}");
        assert!(body.contains("\"events\":[\"game_message\",\"object_added\"]"), "{body}");
        assert!(body.contains("\"name\":\"get_flight_input\""), "{body}");
        assert!(body.contains("\"kind\":\"event\",\"name\":\"game_message\""), "{body}");
        assert!(body.contains("\"action_taken\":\"watch\""), "{body}");
        assert!(body.contains("\"action_taken\":\"evade\""), "{body}");
        assert!(body.contains("\"reaction\":\"close_company\""), "{body}");
        assert!(body.contains("\"reaction\":\"evade_course\""), "{body}");
        assert!(body.contains("\"kind\":\"unknown\""), "{body}");
        assert!(body.contains("\"closing_mps\":"), "{body}");
        // Verify resolved player 3D position [10000, 12030, 0] appears in psf_snapshot (NOT own [10000, 0, 0]).
        assert!(body.contains("12030.0"), "player pos must reflect get_direction offset: {body}");
        let replay = ghost_world::decision_replay::replay_log_files(&[log_path], None).unwrap();
        assert!(replay.total_snapshots >= 1);
        assert_eq!(replay.exact, replay.total_snapshots);
        assert_eq!(replay.loosening, 0);
        assert_eq!(replay.tightening, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(start_paused = true)]
    async fn the_damage_of_a_ship_just_boarded_is_no_hit_and_the_other_ship_was_not_repaired() {
        let dir = temp_dir("two_ships");
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-shadow").unwrap();
        let cfg = ShadowConfig {
            atlas_path: None,
            overlay_path: None,
            tick_interval: Duration::from_secs(1),
            max_ticks: 12,
            max_duration: None,
            control_file: None,
            character_id: None,
            character_name: None,
            subscribed_events: Vec::new(),
        };
        let overlay = LocalOverlay::default();
        let mut game = LeapGame::with_two_ships().await;
        game.boards_s = vec![3.5, 7.5];
        run_shadow_session(&mut game, &sink, EventSignals::new(), &cfg, &overlay).await.unwrap();
        assert_eq!((game.ship.item_id, game.boards_s.len()), (1, 0));
        sink.flush();
        let log = std::fs::read_to_string(&log_path).unwrap();
        assert!(log.contains("psf_snapshot") && !log.contains(r#""contact":"Hit""#), "{log}");
        assert!(!log.contains(r#""name":"repair""#), "{log}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mission_checkpoint_round_trips_and_clears() {
        let dir = temp_dir("ckpt");
        let path = dir.join("mission_state.json");
        let cp = MissionCheckpoint {
            mission_path: "missions/mine-and-shade.gmind".into(),
            next_step: 2,
            updated_ms: 12345,
            note: "in shade".into(),
        };
        cp.save(&path).unwrap();
        assert_eq!(MissionCheckpoint::load(&path).unwrap(), Some(cp));
        MissionCheckpoint::clear(&path);
        assert_eq!(MissionCheckpoint::load(&path).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(start_paused = true)]
    async fn lease_heartbeat_tracks_liveness_and_reclaim_fencing() {
        let hb = LeaseHeartbeat::new();
        assert!(hb.is_alive(LEASE_HEARTBEAT_MAX_AGE));
        assert!(!hb.take_reclaimed());
        hb.mark_reclaimed();
        assert!(hb.take_reclaimed());
        assert!(!hb.take_reclaimed());
        // Simulate stale owner loop heartbeat -> dead-man switch refuses renewal.
        tokio::time::advance(Duration::from_secs(30)).await;
        assert!(!hb.is_alive(LEASE_HEARTBEAT_MAX_AGE));
        hb.beat();
        assert!(hb.is_alive(LEASE_HEARTBEAT_MAX_AGE));
    }

    #[test]
    fn park_control_client_exit_window_and_daemon_health_behave_as_specified() {
        let dir = temp_dir("deadman_park");
        let ctrl = dir.join("daemon.control.json");
        let status_file = dir.join("daemon.status.json");
        let log_file = dir.join("watch.ndjson");

        write_park_request(&ctrl, "operator emergency").unwrap();
        assert_eq!(park_requested(&ctrl).as_deref(), Some("operator emergency"));
        assert!(stop_requested(&ctrl).is_none());
        assert!(swap_requested(&ctrl).is_none());
        clear_control_file(&ctrl);
        assert!(park_requested(&ctrl).is_none());

        // Client-exit trigger fires once pipe loss crosses window and honors cooldown.
        let mut r = ReconnectState::default();
        assert!(!r.should_trigger_client_exit(1_000, Duration::from_secs(15), Duration::from_secs(120)));
        assert!(!r.should_trigger_client_exit(15_999, Duration::from_secs(15), Duration::from_secs(120)));
        assert!(r.should_trigger_client_exit(16_000, Duration::from_secs(15), Duration::from_secs(120)));
        assert!(!r.should_trigger_client_exit(60_000, Duration::from_secs(15), Duration::from_secs(120)));
        assert!(r.should_trigger_client_exit(136_000, Duration::from_secs(15), Duration::from_secs(120)));
        r.note_connected();
        assert!(r.disconnected_since_ms.is_none());

        // Dead-man health check detects fresh vs stale/stopped daemon status and log.
        std::fs::write(&log_file, "{}\n").unwrap();
        let fresh = DaemonStatus {
            pid: 42,
            state: "arbiter".into(),
            updated_ms: now_ms(),
            ticks: 10,
            reconnects: 0,
            guard_escapes: 0,
            stack_runs: 0,
            version: Some(crate::BUILD_VERSION.to_owned()),
            git_sha: Some(crate::GIT_SHA.to_owned()),
            exe_path: None,
            launch_args: Vec::new(),
            last_event: None,
            solar_system_id: Some(1),
            external_k: Some(2.7),
        };
        write_daemon_status(&status_file, &fresh);
        assert!(check_daemon_health(&status_file, Some(&log_file), 20).healthy);

        let stale = DaemonStatus {
            updated_ms: now_ms().saturating_sub(35_000),
            ..fresh.clone()
        };
        write_daemon_status(&status_file, &stale);
        assert!(!check_daemon_health(&status_file, Some(&log_file), 20).healthy);

        let stopped = DaemonStatus {
            state: "stopped".into(),
            ..fresh
        };
        write_daemon_status(&status_file, &stopped);
        assert!(!check_daemon_health(&status_file, Some(&log_file), 20).healthy);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The files of a folder with what they hold, by their names.
    fn files(dir: &Path) -> Vec<(String, String)> {
        let entries = std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path());
        let files = entries.filter(|path| path.is_file());
        let name = |path: &Path| path.file_name().unwrap().to_str().unwrap().to_owned();
        let mut files: Vec<_> = files.map(|path| (name(&path), std::fs::read_to_string(&path).unwrap())).collect();
        files.sort();
        files
    }

    #[test]
    fn a_new_program_takes_the_place_of_the_old_one_which_can_come_back() {
        let dir = std::env::temp_dir().join(format!("gmind_replacement_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (target, staged) = (dir.join("gmind"), dir.join("staged"));
        std::fs::write(&target, "v1").unwrap();
        std::fs::write(&staged, "v2").unwrap();
        let owned = |(name, text): &(&str, &str)| (name.to_string(), text.to_string());
        let holds = |files: &[(&str, &str)]| files.iter().map(owned).collect::<Vec<_>>();
        let (before, after) = (
            holds(&[("gmind", "v1"), ("staged", "v2")]),
            holds(&[("gmind", "v2"), ("gmind.bak", "v1"), ("staged", "v2")]),
        );

        let made = Replacement::make(&staged, &target).unwrap();
        assert_eq!((files(&dir), &made.backup_exe), (after.clone(), &dir.join("gmind.bak")));
        made.undo().unwrap();
        assert_eq!(files(&dir), before);
        // The next one takes the place of an old backup.
        Replacement::make(&staged, &target).unwrap();
        std::fs::write(&target, "v3").unwrap();
        Replacement::make(&staged, &target).unwrap();
        assert_eq!(files(&dir), holds(&[("gmind", "v2"), ("gmind.bak", "v3"), ("staged", "v2")]));

        // A folder is as hard to remove as the file of a program that runs on Windows.
        std::fs::remove_file(dir.join("gmind.bak")).unwrap();
        std::fs::create_dir(dir.join("gmind.bak")).unwrap();
        std::fs::write(dir.join("gmind.bak2"), "older").unwrap();
        std::fs::write(&target, "v1").unwrap();
        let made = Replacement::make(&staged, &target).unwrap();
        assert_eq!(files(&dir), holds(&[("gmind", "v2"), ("gmind.bak2", "v1"), ("staged", "v2")]));
        made.undo().unwrap();
        assert_eq!(files(&dir), before);

        // Whatever goes wrong, the old one is in its place.
        for (new, why) in [(dir.join("missing"), "not found"), (target.clone(), "same file"), (dir.clone(), "copying")] {
            let refused = Replacement::make(&new, &target).err().unwrap();
            assert!(format!("{refused:#}").contains(why), "{refused:#}");
            assert_eq!(files(&dir), before);
        }
        let refused = take_place(&dir.join("missing"), &target, &dir.join("aside")).unwrap_err();
        assert!(format!("{refused:#}").contains("missing"), "{refused:#}");
        assert_eq!(files(&dir), before);

        // Where there was none, there is none afterwards.
        std::fs::remove_file(&target).unwrap();
        Replacement::make(&staged, &target).unwrap().undo().unwrap();
        assert_eq!(files(&dir), holds(&[("staged", "v2")]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Windows keeps the file of a program that runs from being removed or overwritten, but not from being renamed.
    #[cfg(windows)]
    #[test]
    fn a_program_is_replaced_while_it_runs_and_while_another_runs_from_its_backup() {
        let dir = std::env::temp_dir().join(format!("gmind_running_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (target, staged) = (dir.join("gmind.exe"), dir.join("staged.exe"));
        let ping = Path::new(&std::env::var("SystemRoot").unwrap()).join("System32").join("ping.exe");
        std::fs::copy(&ping, &target).unwrap();
        std::fs::copy(&ping, &staged).unwrap();
        let runs = |exe: &Path| {
            let mut runs = Command::new(exe);
            runs.args(["-n", "120", "127.0.0.1"]).stdout(Stdio::null()).spawn().unwrap()
        };

        let watcher = runs(&target);
        let first = Replacement::make(&staged, &target).unwrap();
        assert_eq!(first.backup_exe, dir.join("gmind.exe.bak"));
        let daemon = runs(&target);
        let second = Replacement::make(&staged, &target).unwrap();
        assert_eq!(second.backup_exe, dir.join("gmind.exe.bak2"));
        assert!(target.exists() && first.backup_exe.exists());
        second.undo().unwrap();
        assert!(target.exists() && !second.backup_exe.exists());
        for mut process in [watcher, daemon] {
            assert!(process.try_wait().unwrap().is_none(), "it runs on");
            process.kill().unwrap();
            process.wait().unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn character_sheet_tracker_emits_exclusion_decisions_for_session_ascend_crown_and_memory() {
        let mut tracker = CharacterSheetTracker::default();

        // Initial snapshot emits session_start.
        let s1 = json!({
            "character_id": 1000001,
            "incarnation": "Shell Alpha",
            "crown": false,
            "crown_cooldown_seconds": 0.0,
            "skills": [
                {"name": "Navigation", "acquired": 1.2500001, "inherited": 0.5}
            ],
            "memories": [
                {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.25}, "on_crown": false}
            ],
            "character_memories": []
        });
        let ev1 = tracker.observe(&s1);
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0]["event_type"], "session_start");

        // Normal passive complexity growth emits NO exclusion decision.
        let s2 = json!({
            "character_id": 1000001,
            "incarnation": "Shell Alpha",
            "crown": false,
            "crown_cooldown_seconds": 0.0,
            "skills": [
                {"name": "Navigation", "acquired": 1.3754321, "inherited": 0.5}
            ],
            "memories": [
                {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": false}
            ],
            "character_memories": []
        });
        assert!(tracker.observe(&s2).is_empty());

        // New memory card added without ascend emits memory_card_bought.
        let s3 = json!({
            "character_id": 1000001,
            "incarnation": "Shell Alpha",
            "crown": false,
            "crown_cooldown_seconds": 0.0,
            "skills": [
                {"name": "Navigation", "acquired": 1.3754321, "inherited": 0.8}
            ],
            "memories": [
                {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": false},
                {"memory_id": 102, "title": "Bought Card", "depth": {"Navigation": 0.3}, "on_crown": false}
            ],
            "character_memories": []
        });
        let ev3 = tracker.observe(&s3);
        assert!(ev3.iter().any(|e| e["event_type"] == "memory_card_bought"), "{ev3:?}");

        // Crown woven (cooldown jumps) + fitted emits crown_woven and crown_fitted.
        let s4 = json!({
            "character_id": 1000001,
            "incarnation": "Shell Alpha",
            "crown": true,
            "crown_cooldown_seconds": 3600.0,
            "skills": [
                {"name": "Navigation", "acquired": 1.3754321, "inherited": 1.5}
            ],
            "memories": [
                {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": true},
                {"memory_id": 102, "title": "Bought Card", "depth": {"Navigation": 0.3}, "on_crown": true}
            ],
            "character_memories": []
        });
        let ev4 = tracker.observe(&s4);
        assert!(ev4.iter().any(|e| e["event_type"] == "crown_woven"), "{ev4:?}");
        assert!(ev4.iter().any(|e| e["event_type"] == "crown_fitted"), "{ev4:?}");

        // Ascension banks memories into character_memories and starts a new incarnation.
        let s5 = json!({
            "character_id": 1000001,
            "incarnation": "Shell Beta",
            "crown": true,
            "crown_cooldown_seconds": 3540.0,
            "skills": [
                {"name": "Navigation", "acquired": 0.0, "inherited": 1.5}
            ],
            "memories": [],
            "character_memories": [
                {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": true},
                {"memory_id": 102, "title": "Bought Card", "depth": {"Navigation": 0.3}, "on_crown": true}
            ]
        });
        let ev5 = tracker.observe(&s5);
        assert!(ev5.iter().any(|e| e["event_type"] == "ascend"), "{ev5:?}");

        // Pipe 1 event classification.
        assert_eq!(
            classify_skills_pipe_event("death_screen", &json!({})).unwrap()["event_type"],
            "death_screen"
        );
        assert_eq!(
            classify_skills_pipe_event(
                "notification",
                &json!({"title": "Ascension", "body": "You ascended to a fresh shell"})
            )
            .unwrap()["event_type"],
            "ascend"
        );
        assert_eq!(
            classify_skills_pipe_event(
                "game_message",
                &json!({"text": "Crown woven and placed in cargo"})
            )
            .unwrap()["event_type"],
            "crown_woven"
        );
        assert!(
            classify_skills_pipe_event("game_message", &json!({"text": "Ship stopping"})).is_none()
        );

        // Implant fit/remove tracking from character sheet and list_modules.
        let imp1 = json!({
            "character_id": 1000001,
            "incarnation": "Shell Beta",
            "implants": [{"type_name": "Neural Accelerator"}]
        });
        let _ = tracker.observe(&imp1);
        let imp2 = json!({
            "character_id": 1000001,
            "incarnation": "Shell Beta",
            "implants": []
        });
        let ev_imp = tracker.observe(&imp2);
        assert!(ev_imp.iter().any(|e| e["event_type"] == "implant_removed"), "{ev_imp:?}");

        let _ = tracker.observe_modules(&json!({"modules": []}));
        let ev_mod_imp = tracker.observe_modules(&json!({"modules": [
            {"module_id": 501, "type_name": "Mining Implant Mk1", "group": "Implant", "online": true}
        ]}));
        assert!(ev_mod_imp.iter().any(|e| e["event_type"] == "implant_fitted"), "{ev_mod_imp:?}");

        // Combat message parsing (taken vs dealt + kill).
        let taken = parse_combat_game_message(&json!({
            "kind": "combat",
            "text": "142 from Frail Mycena - Hits"
        }))
        .unwrap();
        assert_eq!(taken["direction"], "taken");
        assert_eq!(taken["damage"], 142.0);
        assert_eq!(taken["hit"], true);
        assert_eq!(taken["target_type"], "Frail Mycena");

        let dealt_kill = parse_combat_game_message(&json!({
            "kind": "combat",
            "text": "310 to Frail Mycena - Destroyed"
        }))
        .unwrap();
        assert_eq!(dealt_kill["direction"], "dealt");
        assert_eq!(dealt_kill["damage"], 310.0);
        assert_eq!(dealt_kill["kill"], true);

        // Someone else's miss names its shooter, and ours names the target.
        for (text, direction) in [
            ("Frail Mycena misses you completely", "taken"),
            ("Your 150mm Autocannon misses Frail Mycena completely", "dealt"),
        ] {
            let miss = parse_combat_game_message(&json!({"kind": "combat", "text": text})).unwrap();
            assert_eq!(miss["direction"], direction, "{text}");
            assert_eq!((&miss["hit"], &miss["damage"]), (&json!(false), &json!(0.0)), "{text}");
        }

        // Scan signatures summary & system security extraction.
        let scan_sum = summarize_scan_signatures(&json!({
            "signatures": [
                {"scan_id": 1, "title": "Garden", "bars": {"BASE": 1.0, "MASS": 0.8}, "distance": 50000.0},
                {"scan_id": 2, "title": "Unknown", "bars": {"BASE": 0.4}, "distance": 120000.0}
            ]
        }));
        assert_eq!(scan_sum["signatures_count"], 2);
        assert_eq!(scan_sum["signatures_resolved"], 1);
        assert_eq!(scan_sum["max_scan_strength"], 1.0);

        let (sys_name, sec, status) = extract_system_security(&json!({
            "title": "System Alpha",
            "chips": [
                {"label": "Security", "value": -0.5},
                {"label": "Status", "value": "PRISTINE"}
            ]
        }));
        assert_eq!(sys_name.as_deref(), Some("System Alpha"));
        assert_eq!(sec, Some(json!(-0.5)));
        assert_eq!(status.as_deref(), Some("PRISTINE"));
    }

    #[test]
    fn contact_tracker_triggers_pre_hit_evade_and_hostile_pos_inside_15km_fcu_range() {
        let mut tracker = ContactTracker::default();
        let limits = SafetyLimits::default();
        let mut overlay = LocalOverlay::default();
        overlay.pilot_profiles.push(crate::overlay::PilotProfile {
            name: "NeutralCarebear".into(),
            tier: crate::overlay::PilotThreatTier::Neutral,
            cast_ability: crate::overlay::CastCapability::NonCaster,
            parked_radius_m: None,
            notes: String::new(),
        });

        let make_snap = |name: &str, ball_id: &str, dist: f64, speed: f64| {
            let ship = crate::safety::NearbyShipSummary {
                pilot_id: None,
                ball_id: ball_id.into(),
                name: name.into(),
                ship_name: String::new(),
                type_name: "Hull".into(),
                distance_m: dist,
                speed_mps: speed,
                speed_known: true,
                position: Some([dist, 0.0, 0.0]),
                npc: false,
                attacking_me: false,
                targeting_me: false,
                attacks_from_afar: false,
                friend: false,
            };
            SafetySnapshot {
                friends: vec![],
                npcs: vec![],
                in_space: true,
                ship_ball_id: Some("self-1".into()),
                ship_name: "Self".into(),
                ship_type: "Hull".into(),
                solar_system_id: 1,
                position: Some([0.0, 0.0, 0.0]),
                velocity: [0.0; 3],
                speed: 0.0,
                max_speed: None,
                throttle: None,
                external_k: 2.7,
                internal_k: 40.0,
                overheat_at_k: 500.0,
                shell_points: 0.0,
                shell_points_cap: 100.0,
                heat_grace: 0.0,
                heat_triggered: false,
                heat_immune: false,
                strain_grace: 0.0,
                strain_armed: false,
                strain_triggered: false,
                corruption_grace: 0.0,
                corruption_armed: false,
                corruption_triggered: false,
                corruption_immune: false,
                hull_hp: 2100.0,
                hull_damage: 0.0,
                capacitor: 250.0,
                capacitor_capacity: 257.0,
                fuel: Some(500.0),
                danger: None,
                stronger: vec![],
                stranded: false,
                nearby_players: vec![ship.clone()],
                all_players: vec![ship],
                raid: None,
                raiders_are_dangerous: false,
                stands_raiders: false,
                hit_by_another: false,
                leap_out_mps: None,
                since_landing_s: None,
                aggressors: Vec::new(),
            }
        };

        // 1. Explicit Neutral at 14 km stays Watch (never triggers hostile evade).
        let snap_neutral = make_snap("NeutralCarebear", "p-neutral", 14_000.0, 0.0);
        let mut ws_neutral = ghost_world::WorldState::default();
        tracker.evaluate_tick(&snap_neutral, &limits, &overlay, &mut ws_neutral, None);
        assert!(!ws_neutral.threats.known_hostile_evade);

        // 2. Unprofiled unknown at 14 km (no hit yet, strict mode) triggers immediate evade + pos
        //    so EscapeMode Leaps clear past 15 km before an FCU quad-laser battery fires.
        let snap_unk = make_snap("UnknownHunter", "p-unk-1", 14_000.0, 0.0);
        let mut ws_unk = ghost_world::WorldState::default();
        tracker.evaluate_tick(&snap_unk, &limits, &overlay, &mut ws_unk, None);
        assert!(ws_unk.threats.known_hostile_evade);
        assert_eq!(ws_unk.threats.known_hostile_pos, Some([14_000.0, 0.0, 0.0]));

        // 3. Even with overlay.parked_ok = true, a moving unknown player at 14 km triggers evade.
        let mut parked_overlay = overlay.clone();
        parked_overlay.parked_ok = Some(true);
        let snap_moving = make_snap("FastUnknown", "p-unk-2", 14_000.0, 60.0);
        let mut ws_moving = ghost_world::WorldState::default();
        tracker.evaluate_tick(&snap_moving, &limits, &parked_overlay, &mut ws_moving, None);
        assert!(ws_moving.threats.known_hostile_evade);
        assert_eq!(
            ws_moving.threats.known_hostile_pos,
            Some([14_000.0, 0.0, 0.0])
        );

        // 4. With a Leap ready to get the ship away, none of them is a reason to leave.
        for mut snap in [snap_unk, snap_moving] {
            snap.danger = Some(Exposure::new(&snap.all_players, &limits.arms, 2_100.0, 4_000.0));
            let mut ws = ghost_world::WorldState::default();
            ContactTracker::default().evaluate_tick(&snap, &limits, &overlay, &mut ws, None);
            assert!(!ws.threats.known_hostile_evade, "{:?}", snap.nearby_players);
        }

        // 5. Without anything to get away with, only those who attack are.
        for (attacking, leave) in [(false, false), (true, true)] {
            let mut snap = make_snap("UnknownHunter", "p-unk-1", 2_000.0, 60.0);
            (snap.stranded, snap.all_players[0].attacking_me) = (true, attacking);
            let mut ws = ghost_world::WorldState::default();
            ContactTracker::default().evaluate_tick(&snap, &limits, &overlay, &mut ws, None);
            assert_eq!(ws.threats.known_hostile_evade, leave, "attacking: {attacking}");
        }

        // One who attacks from farther away than any weapon reaches is only watched, and told of once.
        for from_afar in [true, false] {
            let mut tracker = ContactTracker::default();
            for emitted in [u64::from(from_afar), 0] {
                let mut snap = make_snap("", "p-far", 178_500.0, 0.0);
                (snap.nearby_players, snap.all_players[0].attacks_from_afar) = (vec![], from_afar);
                let mut ws = ghost_world::WorldState::default();
                assert_eq!(tracker.evaluate_tick(&snap, &limits, &overlay, &mut ws, None), emitted, "{from_afar}");
                assert!(!ws.threats.known_hostile_evade);
                let level = tracker.seen.get("p-far").map(|contact| contact.last_level);
                assert_eq!(level, from_afar.then_some(ContactLevel::Watch));
            }
        }

        // 6. Three within reach are, until none of them could come in time.
        let mut tracker = ContactTracker::default();
        for (dist, leave) in [(3_000.0, true), (20_000.0, true), (36_000.0, false), (20_000.0, false)] {
            let mut snap = make_snap("Stranger", "p-0", dist, 0.0);
            let more = ["p-1", "p-2"].map(|id| {
                let mut ship = snap.all_players[0].clone();
                (ship.ball_id, ship.distance_m) = (id.into(), dist + 500.0);
                ship.position = Some([dist + 500.0, 0.0, 0.0]);
                ship
            });
            snap.all_players.extend(more);
            snap.danger = Some(Exposure::new(&snap.all_players, &limits.arms, 2_100.0, 4_000.0));
            let mut ws = ghost_world::WorldState::default();
            tracker.evaluate_tick(&snap, &limits, &overlay, &mut ws, None);
            assert_eq!(ws.threats.known_hostile_evade, leave, "{dist} m");
            let nearest = leave.then_some([dist, 0.0, 0.0]);
            assert_eq!(ws.threats.known_hostile_pos, nearest, "{dist} m");
        }
    }
}
