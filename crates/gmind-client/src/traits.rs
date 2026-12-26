//! Core trait and error types shared between live Ghost Protocol clients and offline tests.

use anyhow::{Result, anyhow};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::time::Duration;
use tokio::time::Instant;

/// Maximum number of read commands allowed in one Ghost Protocol JSON-RPC batch frame.
pub const MAX_BATCH_CALLS: usize = 16;

/// An error returned by the game client, with its JSON-RPC code and `data.code` reason.
#[derive(Debug, Clone, PartialEq)]
pub struct GameError {
    pub code: i64,
    pub reason: String,
    pub message: String,
    pub data: Value,
}

impl GameError {
    pub fn new(code: i64, reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code,
            reason: reason.into(),
            message: message.into(),
            data: Value::Null,
        }
    }

    pub fn from_rpc_error(error: &Value) -> Self {
        Self {
            code: error["code"].as_i64().unwrap_or_default(),
            reason: error["data"]["code"]
                .as_str()
                .unwrap_or("error")
                .to_owned(),
            message: error["message"].as_str().unwrap_or_default().to_owned(),
            data: error["data"].clone(),
        }
    }
}

impl std::fmt::Display for GameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.reason, self.code, self.message)
    }
}

impl std::error::Error for GameError {}

/// A reply kept for later looks, with the time it came, the ship and its place then.
#[derive(Debug, Clone)]
pub struct KeptReply {
    pub at: Instant,
    pub ship_item_id: Option<u64>,
    pub place: Option<[f64; 3]>,
    pub reply: Value,
}

/// What a client keeps from earlier replies.
#[derive(Debug, Clone, Default)]
pub struct Kept {
    /// The last temperature reading, for callers that can do without a new one while it holds.
    pub temperature: Option<KeptReply>,
    /// The last entry of `list_ships` that told what a ship is, by ball id.
    pub ships: HashMap<String, Value>,
    /// The ball id of the ship that last leapt, and how fast its Leap was in m/s.
    pub leap: Option<(String, f64)>,
    /// The ball id of the ship whose Sections the game last listed, and the reach of its root Section (m), by which it
    /// turns.
    pub turn_radius_m: Option<(String, f64)>,
    /// The character ids of the members of the ship's tribe, and when the game told them.
    pub tribe: Option<(Instant, HashSet<u64>)>,
    /// When the pilot last took a Psyche Inoculation.
    pub inoculated: Option<Instant>,
    /// When a player who is no friend was last in view.
    pub stranger: Option<Instant>,
    /// When the ship last landed at an empty place far away, and by when somebody who cast after it would be there too.
    pub empty_place: Option<(Instant, Instant)>,
}

/// Minimal async client interface shared between live `Client` and offline test clients.
#[allow(async_fn_in_trait)]
pub trait GhostClient {
    /// A further connection to the same game.
    type Beside: GhostClient + 'static;

    async fn call(&mut self, command: &str, arguments: Value) -> Result<Value>;
    /// Opens a further connection for the same character, under the same lease and with what this one knows. The game
    /// answers there while it still works on an order that was given here, and the other way round.
    async fn beside(&self) -> Result<Self::Beside>;
    fn holds_lease(&self) -> bool;
    /// Asks once for the character's writer lease, which keeps other programs from acting. Fails while one of them
    /// has it.
    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value>;
    /// Gives the lease back, if this client has it. The game then ends a guided flight begun under it.
    async fn release(&mut self) -> Result<()>;

    /// Waits up to `timeout` for one of the named game events, keeping the connection and lease
    /// alive. Any combat event ends the wait too. When several came, the one named first counts and the
    /// others are over. Returning `Ok(None)` means no such event arrived before `timeout` (or this
    /// connection has no event feed).
    async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>>;

    /// Runs 1 to `MAX_BATCH_CALLS` (16) read commands. Defaults to sequential calls; live clients
    /// override this to send a single JSON-RPC array frame.
    async fn call_batch(&mut self, calls: &[(&str, Value)]) -> Result<Vec<Result<Value>>> {
        if calls.is_empty() || calls.len() > MAX_BATCH_CALLS {
            return Err(anyhow!(GameError::new(
                -32600,
                "invalid_request",
                format!("a batch holds 1 to {MAX_BATCH_CALLS} read calls"),
            )));
        }
        let mut out = Vec::with_capacity(calls.len());
        for (command, arguments) in calls {
            out.push(self.call(command, arguments.clone()).await);
        }
        Ok(out)
    }

    /// Writes a decision to the log when `key` is not the one last given under this `name`. The first key
    /// is taken to be empty. A client without a log, as here, drops it.
    fn log_change(&mut self, _name: &str, _key: &str, _payload: Value) {}

    /// What is kept from earlier replies. A client without room for it has everything read at every look. There
    /// is no default, because a wrapper that forgets to pass this on would go unnoticed.
    fn kept(&mut self) -> Option<&mut Kept>;

    /// Time since the ship last landed from a cast, after which the game keeps hold of it for some
    /// seconds. `None` when this client has heard of no landing. No default either, for the same reason.
    fn since_landing(&self) -> Option<Duration>;

    /// The events called `name` that came within the last `within`, as far as they are kept. `None` when this client
    /// hears of no events. No default either.
    fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>>;

    /// Takes note of the ships, by ball id, whose attacks are no reason to leave as long as they do not hit, for all who
    /// [follow the same events](crate::events::EventFeed::set_harmless). No default either.
    fn set_harmless(&self, ships: HashSet<String>);

    /// Whether the game's window is in front, as it is for a pilot who flies by hand. `None` where nothing tells. No
    /// default either.
    fn is_in_front(&self) -> Option<bool>;
}

/// Parses a transient Ghost Protocol throttle or rate-limit refusal into a retry delay.
///
/// Covers server-side `ThrottleGeneric: remainingTime <n>`, which counts in units of 100 ns (a
/// second `stop` within a second is refused this way), client-side `rate_limited` /
/// `"One read every X s: wait Y s"` refusals, and a connection's own limit (see [`room_wait`]).
pub fn rate_limit_wait(error: &anyhow::Error) -> Option<Duration> {
    if let Some(wait) = room_wait(error) {
        return Some(wait);
    }
    let text = error.to_string();
    if text.contains("ThrottleGeneric") {
        let units: u64 = text
            .split("remainingTime ")
            .nth(1)
            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(10_000_000);
        let wait = Duration::from_nanos(units.saturating_mul(100)).min(Duration::from_secs(5));
        return Some(wait + Duration::from_millis(50));
    }

    let (game_rate, data_wait) = error
        .downcast_ref::<GameError>()
        .map(|ge| {
            (
                ge.reason == "rate_limited",
                ge.data["wait_seconds"]
                    .as_f64()
                    .or_else(|| ge.data["retry_after"].as_f64()),
            )
        })
        .unwrap_or((false, None));

    if game_rate || text.contains("One read every") || text.contains("rate_limited") {
        let text_wait = text
            .split("wait ")
            .nth(1)
            .and_then(|s| s.split(|c: char| !c.is_ascii_digit() && c != '.').next())
            .and_then(|s| s.parse::<f64>().ok());
        let secs = data_wait.or(text_wait).unwrap_or(2.0).clamp(0.01, 5.0);
        return Some(Duration::from_secs_f64(secs + 0.15));
    }
    None
}

/// Time until a connection has room for one more request, when it refused one because it had taken too many. It
/// takes 20 a second and up to 40 at once, and the refusal tells the rate.
pub(crate) fn room_wait(error: &anyhow::Error) -> Option<Duration> {
    let rate_per_s = error.downcast_ref::<GameError>()?.data["detail"]["rate_per_s"].as_f64()?;
    Duration::try_from_secs_f64(1.0 / rate_per_s).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_throttle_generic_in_units_of_100_ns() {
        let err = anyhow!(GameError::new(
            -32000,
            "game_error",
            "ThrottleGeneric: remainingTime 7500000"
        ));
        let wait = rate_limit_wait(&err).expect("should parse throttle delay");
        assert_eq!(wait, Duration::from_millis(800));
    }

    #[test]
    fn parses_rate_limited_from_data_and_text() {
        let err = anyhow!(GameError {
            code: -32005,
            reason: "rate_limited".into(),
            message: "One read every 2.0 s: wait 1.4 s".into(),
            data: json!({"code": "rate_limited", "wait_seconds": 1.4}),
        });
        let wait = rate_limit_wait(&err).expect("should parse rate_limited delay");
        assert!((wait.as_secs_f64() - 1.55).abs() < 1e-6);

        let text_only = anyhow!("One read every 2.0 s: wait 0.8 s");
        let wait2 = rate_limit_wait(&text_only).expect("should parse text wait");
        assert!((wait2.as_secs_f64() - 0.95).abs() < 1e-6);

        // As the live game refuses the 41st request at once.
        let too_many = anyhow!(GameError::from_rpc_error(&json!({
            "code": -32002,
            "message": "Too many requests on this connection",
            "data": {"code": "rate_limited", "detail": {"rate_per_s": 20.0, "burst": 40}}
        })));
        assert_eq!(rate_limit_wait(&too_many), Some(Duration::from_millis(50)));
    }

    #[test]
    fn ignores_non_throttle_errors() {
        let err = anyhow!(GameError::new(-32001, "not_paired", "Not paired"));
        assert!(rate_limit_wait(&err).is_none());
    }
}
