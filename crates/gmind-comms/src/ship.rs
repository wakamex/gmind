//! A ship that its owner shows to others on the roster.
//!
//! The owner names each of them, and until when, in `[[shares]]` of the local `comms.toml`. From then on the process of
//! `gmind daemon run` hands them the newest records of its log, as they stand there, and their `gmind comms watch` writes
//! these into one log for each ship. A relay keeps only the newest report, and does not learn whose ship it tells of.

use crate::config::{CommsConfig, Share, now_unix_secs};
use crate::missed::relay_lists;
use crate::{
    RELAY_ANSWERS_WITHIN, Relays, connect_client, find_active_peer_for_pubkey, listed_relays, load_nostr_keys,
    load_roster, parse_nostr_pubkey, parse_relays, pubkey_to_npub, with_reasons,
};
use anyhow::{Context, Result, anyhow, bail};
use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use gmind_mission::telemetry::{DayLog, civil_date};
use gmind_mission::when::LogLines;
use gmind_mission::{PeerEntry, Right, TribeRoster, sanitize_pack_name};
use nostr::nips::nip44;
use nostr::prelude::{
    Event, EventBuilder, Filter, FinalizeEvent, Keys, Kind, PublicKey, RelayUrl, SecretKey, Tag, Timestamp,
};
use nostr_sdk::prelude::{Client, RelayStatus};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::time::{Instant, MissedTickBehavior};

/// How often a report goes out.
pub const REPORT_EVERY: Duration = Duration::from_secs(20);
/// How long after one report of a list the next one waits, in reports.
const LIST_WAITS: u32 = 3;
/// How many of the last events and decisions each report repeats, so that a lost one takes none with it.
const REPEATS: usize = 40;
/// How long a relay keeps a report.
const KEPT_S: u64 = 86_400;
/// How long a relay keeps an order, and how long it counts.
pub(crate) const ORDER_HOLDS_S: u64 = 600;
/// How long the relay lists of those who see the ship count as known.
const LISTS_HOLD: Duration = Duration::from_secs(3_600);
/// The most that a report may hold.
const MAX_REPORT_BYTES: u64 = 4 << 20;
/// A relay keeps the newest event of this kind for each author and topic.
pub(crate) const REPORT: Kind = Kind::ApplicationSpecificData;

/// Lists are long, so each is a report of its own and goes out only when it has changed.
const LISTS: [&str; 3] = ["list_cargo", "list_modules", "list_sections"];
/// Everything else comes together in one report.
pub(crate) const NOW: &str = "now";
const START: &str = "start";
/// What somebody who may fly the ship wants it to do goes the other way.
pub(crate) const ORDER: &str = "order";
const STATE: [&str; 6] =
    ["get_flight_input", "get_shell_status", "get_ship_state", "get_temperature", "get_vitals", "list_ships"];
/// What happens to the ship, and what gmind decides. Messages of the game's chat are not among it.
const NEWS: [&str; 45] = [
    "arbiter",
    "attacked_by",
    "cast_arrived",
    "cast_completed",
    "cast_way_blocked",
    "collision",
    "contact",
    "copilot_order",
    "craft_refused",
    "crafted",
    "death_screen",
    "dock_changed",
    "fuel_low",
    "game_message",
    "gate_jump",
    "goal_error",
    "goal_failed",
    "goal_removed",
    "group_fire",
    "heat_guard",
    "held",
    "hull_critical",
    "hull_low",
    "jumped",
    "leap_ends_elsewhere",
    "locked_by",
    "lookout_left",
    "mission_done",
    "mode",
    "module_empty",
    "not_emptied",
    "not_home",
    "raid",
    "repair",
    "reserve_low",
    "rock_left_out",
    "round_done",
    "scan_event",
    "server_shutdown",
    "shell_injured",
    "ship_lost",
    "status_effect_armed",
    "status_effect_disarmed",
    "status_effect_triggered",
    "wrecks_opened",
];

/// Somebody who sees the ship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Viewer {
    pub alias: String,
    pub key: PublicKey,
    /// Until when, in seconds since 1970.
    pub until_s: u64,
    /// Whether they may fly it as well, and what their missions may do besides that.
    pub fly: Option<Vec<Right>>,
}

impl Viewer {
    /// The day (UTC) on which that ends.
    pub fn until(&self) -> String {
        civil_date(self.until_s / 86_400)
    }

    /// Whether they may fly the ship, and with missions that do this.
    pub(crate) fn has(&self, right: Right) -> bool {
        self.fly.as_ref().is_some_and(|granted| granted.contains(&right))
    }
}

impl fmt::Display for Viewer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} until {}", self.alias, self.until())?;
        let Some(rights) = &self.fly else { return Ok(()) };
        let rights: Vec<&str> = ["may fly it"].into_iter().chain(rights.iter().map(|right| right.as_str())).collect();
        write!(f, " ({})", rights.join(", "))
    }
}

/// Who sees the ship now: whom the owner has named for a time that is not over, and who is still on the roster.
fn viewers(cfg: &CommsConfig, roster: &TribeRoster) -> Vec<Viewer> {
    let now_s = now_unix_secs();
    let shares = cfg.shares.iter().filter(|share| share.until_s > now_s);
    let known = shares.filter_map(|share| {
        let key = parse_nostr_pubkey(&share.npub).ok()?;
        let alias = find_active_peer_for_pubkey(roster, &key)?.alias.clone();
        Some(Viewer { alias, key, until_s: share.until_s, fly: share.fly.clone() })
    });
    known.collect()
}

/// Who sees the ship now, by the files that say so.
pub fn ship_viewers(config: &Path, roster: &Path) -> Result<Vec<Viewer>> {
    if !config.exists() {
        return Ok(Vec::new());
    }
    Ok(viewers(&CommsConfig::load(config)?, &load_roster(roster)?))
}

/// Whom we call so, by their alias or their npub.
pub(crate) fn peer_called<'a>(roster: &'a TribeRoster, name: &str) -> Result<&'a PeerEntry> {
    let peer = roster.find_active_peer_by_alias(name).or_else(|| roster.find_active_peer_by_npub(name));
    peer.with_context(|| format!("nobody on your roster is called \"{name}\": add them with `gmind roster peer-add`"))
}

/// Shows the ship to somebody on the roster for so many days from now, and lets them fly it if `fly` says so, instead of
/// what was agreed with them before.
pub fn share_ship(config: &Path, roster: &Path, name: &str, days: u64, fly: Option<Vec<Right>>) -> Result<()> {
    let key = parse_nostr_pubkey(&peer_called(&load_roster(roster)?, name)?.npub)?;
    let mut cfg = CommsConfig::load(config)?;
    cfg.shares.retain(|other| parse_nostr_pubkey(&other.npub).ok() != Some(key));
    cfg.shares.push(Share { npub: pubkey_to_npub(&key)?, until_s: now_unix_secs() + days * 86_400, fly });
    cfg.save(config)
}

/// Shows the ship to them no longer. It also finds those who have since been revoked on the roster.
pub fn unshare_ship(config: &Path, roster: &Path, name: &str) -> Result<()> {
    let peers = load_roster(roster)?.peers;
    let called = peers.iter().filter(|peer| peer.alias.eq_ignore_ascii_case(name)).map(|peer| &*peer.npub).chain([name]);
    let called: Vec<PublicKey> = called.filter_map(|npub| parse_nostr_pubkey(npub).ok()).collect();
    let mut cfg = CommsConfig::load(config)?;
    let before = cfg.shares.len();
    cfg.shares.retain(|share| !parse_nostr_pubkey(&share.npub).is_ok_and(|key| called.contains(&key)));
    if cfg.shares.len() == before {
        bail!("you do not show your ship to anybody called \"{name}\"");
    }
    cfg.save(config)
}

/// A record of the daemon's log that others may get.
struct Record {
    topic: &'static str,
    name: String,
    /// Its time and its number, by which a later one is told from an earlier one.
    at: (u64, u64),
    /// Tells it from one that says something else.
    content: u64,
    line: String,
}

impl Record {
    /// `None` for one that stays with the owner.
    fn of(line: &str) -> Option<Self> {
        let record: Value = serde_json::from_str(line).ok()?;
        let name = record["name"].as_str()?;
        let topic = match record["kind"].as_str()? {
            "meta" if name == START => START,
            "poll" if record.get("result").is_none() => return None,
            "poll" if STATE.contains(&name) => NOW,
            "poll" => LISTS.into_iter().find(|list| *list == name)?,
            "event" | "decision" if NEWS.contains(&name) => NOW,
            _ => return None,
        };
        let at = (record["ts_ms"].as_u64()?, record["seq"].as_u64()?);
        let mut content = DefaultHasher::new();
        record["result"].to_string().hash(&mut content);
        Some(Self { topic, name: name.to_owned(), at, content: content.finish(), line: line.trim_end().to_owned() })
    }
}

/// The newest records of the daemon's log.
#[derive(Default)]
struct Ship {
    latest: BTreeMap<String, Record>,
    news: VecDeque<Record>,
}

impl Ship {
    fn take(&mut self, record: Record) {
        if NEWS.contains(&&*record.name) {
            self.news.push_back(record);
            if self.news.len() > REPEATS {
                self.news.pop_front();
            }
        } else {
            self.latest.insert(record.name.clone(), record);
        }
    }

    /// What there is to say on a topic, after a number that is another one when there is something new.
    fn report(&self, topic: &str) -> Option<(u64, String)> {
        if topic != NOW {
            return self.latest.get(topic).map(|list| (list.content, list.line.clone()));
        }
        let state = self.latest.values().filter(|record| [START, NOW].contains(&record.topic));
        let mut records: Vec<&Record> = state.chain(&self.news).collect();
        records.sort_by_key(|record| record.at);
        let lines: Vec<&str> = records.iter().map(|record| &*record.line).collect();
        Some((records.last()?.at.0, lines.join("\n")))
    }
}

/// The author of what goes to somebody: always the same one, so that a relay keeps only the newest, but one that nobody
/// can tie to us.
pub(crate) fn author(ours: &Keys, receiver: &PublicKey) -> Result<Keys> {
    let secret = Sha256::new().chain_update("gmind ship report").chain_update(ours.secret_key().as_secret_bytes());
    let secret = secret.chain_update(receiver.as_bytes()).finalize();
    Ok(Keys::new(SecretKey::from_slice(&secret).context("making a key for ship reports")?))
}

/// Only we and the receiver can seal and open it, so it needs no signature of ours. Whose it is stands in front, because
/// a relay could hand our own report back.
pub(crate) fn sealed_text(ours: &Keys, receiver: &PublicKey, text: &str) -> Result<String> {
    let mut packed = DeflateEncoder::new(ours.public_key().as_bytes().to_vec(), Compression::default());
    packed.write_all(text.as_bytes())?;
    Ok(nip44::encrypt(ours.secret_key(), receiver, packed.finish()?, nip44::Version::V2)?)
}

/// The text in it, if the one with this key has sealed it for us.
pub(crate) fn unsealed(ours: &Keys, sender: &PublicKey, sealed: &str) -> Option<String> {
    let opened = nip44::decrypt_to_bytes(ours.secret_key(), sender, sealed).ok()?;
    let packed = opened.strip_prefix(sender.as_bytes())?;
    let mut text = String::new();
    DeflateDecoder::new(packed).take(MAX_REPORT_BYTES).read_to_string(&mut text).ok()?;
    Some(text)
}

/// An event that a relay hands only to the receiver's gmind, and keeps for so long.
pub(crate) fn addressed(
    author: &Keys,
    receiver: &PublicKey,
    topic: &str,
    content: String,
    at_s: u64,
    kept_s: u64,
) -> Result<Event> {
    let tags = [
        Tag::identifier(topic),
        Tag::public_key(*receiver),
        Tag::expiration(Timestamp::from(at_s + kept_s)),
    ];
    Ok(EventBuilder::new(REPORT, content).tags(tags).custom_created_at(Timestamp::from(at_s)).finalize(author)?)
}

pub(crate) fn seal(ours: &Keys, receiver: &PublicKey, topic: &str, text: &str) -> Result<Event> {
    let kept_s = if topic == ORDER { ORDER_HOLDS_S } else { KEPT_S };
    let content = sealed_text(ours, receiver, text)?;
    addressed(&author(ours, receiver)?, receiver, topic, content, now_unix_secs(), kept_s)
}

/// What relays have for us on these topics.
pub(crate) fn sealed_for(us: PublicKey, topics: &[&str]) -> Filter {
    Filter::new().kind(REPORT).pubkey(us).identifiers(topics.iter().copied())
}

/// The reports of ships that relays have for us.
pub(crate) fn reports_for(us: PublicKey) -> Filter {
    sealed_for(us, &[&[NOW], &LISTS[..]].concat())
}

/// Who on the roster sealed this for us, and its text.
pub(crate) fn open<'a>(ours: &Keys, roster: &'a TribeRoster, event: &Event) -> Option<(&'a PeerEntry, String)> {
    roster.active_peers().find_map(|peer| {
        Some((peer, unsealed(ours, &parse_nostr_pubkey(&peer.npub).ok()?, &event.content)?))
    })
}

/// The way to some of those on the roster.
pub(crate) struct Post {
    keys: Keys,
    client: Client,
    relays: HashMap<PublicKey, Vec<RelayUrl>>,
    opened: Instant,
}

impl Post {
    /// Asks our relays where each of them gets messages, and connects to those relays.
    pub(crate) async fn open(cfg: &CommsConfig, receivers: Vec<PublicKey>) -> Result<Self> {
        let (keys, ours) = (load_nostr_keys(&cfg.key_path)?, parse_relays(&cfg.relays)?);
        // A relay that wants to know who calls gets a key that says nothing.
        let nobody = Keys::generate();
        let reached = Relays::reach(&nobody, &ours).await?;
        let (lists, _) = relay_lists(cfg, &reached, &receivers).await?;
        reached.client.shutdown().await;
        let listed = lists.iter().map(|list| list.as_ref().map(|list| listed_relays(list, &ours)).unwrap_or_default());
        let relays: HashMap<PublicKey, Vec<RelayUrl>> = receivers.into_iter().zip(listed).collect();
        let all: BTreeSet<String> = relays.values().flatten().map(ToString::to_string).collect();
        let client = connect_client(&nobody, &Vec::from_iter(all)).await?;
        client.connect().and_wait(RELAY_ANSWERS_WITHIN).await;
        Ok(Self { keys, client, relays, opened: Instant::now() })
    }

    /// Whether it leads to all of these. The list of somebody who had none is looked for again sooner.
    fn leads_to(&self, viewers: &[Viewer]) -> bool {
        let is_whole = self.relays.values().all(|relays| !relays.is_empty());
        self.opened.elapsed() < if is_whole { LISTS_HOLD } else { LISTS_HOLD / 12 }
            && viewers.iter().all(|viewer| self.relays.contains_key(&viewer.key))
    }

    pub(crate) async fn send(&self, alias: &str, key: &PublicKey, topic: &str, text: &str) -> Result<()> {
        let theirs = &self.relays[key];
        if theirs.is_empty() {
            bail!("your relays have no relay list of {alias}");
        }
        let known = self.client.relays().await;
        let is_up = |url: &&RelayUrl| known.get(url).is_some_and(|relay| relay.status() == RelayStatus::Connected);
        let up: Vec<&RelayUrl> = theirs.iter().filter(is_up).collect();
        if up.is_empty() {
            bail!("none of the relays of {alias} can be reached");
        }
        let sealed = seal(&self.keys, key, topic, text)?;
        let sent = self.client.send_event(&sealed).to(up).save_into_database(false).await?;
        if sent.success.is_empty() {
            bail!("no relay took it: {}", with_reasons(&sent.failed.into_iter().collect()));
        }
        Ok(())
    }

    pub(crate) async fn close(self) {
        self.client.shutdown().await;
    }
}

/// Hands the ship's news to those who see it.
#[derive(Default)]
struct Sender {
    post: Option<Post>,
    /// What each of them has got of each topic, if it went well, and when.
    sent: HashMap<(PublicKey, &'static str), (Option<u64>, Instant)>,
}

impl Sender {
    /// Sends each of them what is new for them, and tells how that went. A list waits for `list_waits` after its last
    /// report.
    async fn send(
        &mut self,
        cfg: &CommsConfig,
        viewers: &[Viewer],
        ship: &Ship,
        list_waits: Duration,
    ) -> Vec<(String, Result<()>)> {
        self.sent.retain(|(key, _), _| viewers.iter().any(|viewer| viewer.key == *key));
        if viewers.is_empty() || !self.post.as_ref().is_some_and(|post| post.leads_to(viewers)) {
            if let Some(old) = self.post.take() {
                old.close().await;
            }
            if viewers.is_empty() {
                return Vec::new();
            }
        }
        let post = match self.post.take() {
            Some(post) => Ok(post),
            None => Post::open(cfg, viewers.iter().map(|viewer| viewer.key).collect()).await,
        };
        let post = match post {
            Ok(post) => self.post.insert(post),
            Err(why) => return viewers.iter().map(|viewer| (viewer.alias.clone(), Err(anyhow!("{why:#}")))).collect(),
        };
        let mut went = Vec::new();
        for viewer in viewers {
            let mut all = Ok(());
            for topic in [NOW].into_iter().chain(LISTS) {
                let Some((content, text)) = ship.report(topic) else { continue };
                let waits = if topic == NOW { Duration::ZERO } else { list_waits };
                let last = self.sent.get(&(viewer.key, topic));
                if last.is_some_and(|(told, when)| *told == Some(content) || when.elapsed() < waits) {
                    continue;
                }
                let went = post.send(&viewer.alias, &viewer.key, topic, &text).await;
                self.sent.insert((viewer.key, topic), (went.is_ok().then_some(content), Instant::now()));
                all = all.and(went);
            }
            went.push((viewer.alias.clone(), all));
        }
        went
    }
}

/// Follows the daemon's log and hands what is new in it to everybody who sees the ship. `tell` hears for each of them
/// how that goes, the first time and whenever it changes.
pub async fn show_ship(
    config: PathBuf,
    roster: PathBuf,
    log: PathBuf,
    every: Duration,
    tell: impl Fn(&str, Option<&str>),
) {
    let (mut lines, mut ship, mut sender) = (LogLines::from_now_on(&log), Ship::default(), Sender::default());
    let mut told: HashMap<String, Option<String>> = HashMap::new();
    let mut ticks = tokio::time::interval(every);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        ticks.tick().await;
        lines.by_ref().filter_map(|line| Record::of(&line)).for_each(|record| ship.take(record));
        let known = || {
            let cfg = CommsConfig::load(&config)?;
            Ok((viewers(&cfg, &load_roster(&roster)?), cfg))
        };
        let went = match known() {
            Ok((viewers, cfg)) => sender.send(&cfg, &viewers, &ship, every * LIST_WAITS).await,
            // Without settings there is nobody to show it to.
            Err(_) if !config.exists() => continue,
            Err(why) => vec![("everybody".to_owned(), Err(why))],
        };
        told.retain(|who, _| went.iter().any(|(name, _)| name == who));
        for (who, went) in went {
            let why = went.err().map(|why| format!("{why:#}"));
            if told.get(&who) != Some(&why) {
                tell(&who, why.as_deref());
                told.insert(who, why);
            }
        }
    }
}

/// The logs of the ships that others show us, one for each of them.
pub(crate) struct ShipLogs {
    dir: PathBuf,
    logs: HashMap<String, ShipLog>,
}

struct ShipLog {
    log: DayLog,
    /// How far each topic is written down.
    newest: HashMap<&'static str, (u64, u64)>,
}

impl ShipLogs {
    /// The logs in the folder `ships` beside the inbox.
    pub(crate) fn beside(inbox: &Path) -> Self {
        Self { dir: inbox.with_file_name("ships"), logs: HashMap::new() }
    }

    /// Writes down what a report has that those before it did not.
    pub(crate) fn take(&mut self, alias: &str, report: &str) -> Result<()> {
        let ship = match self.logs.entry(alias.to_owned()) {
            Entry::Occupied(ship) => ship.into_mut(),
            Entry::Vacant(free) => {
                let path = self.dir.join(format!("{}.ndjson", sanitize_pack_name(alias)?));
                eprintln!("gmind comms watch: what {alias}'s ship reports goes into {}", path.display());
                free.insert(ShipLog::open(path)?)
            }
        };
        for record in report.lines().filter_map(Record::of) {
            let newest = ship.newest.entry(record.topic).or_default();
            if record.at > *newest {
                ship.log.write(&record.line, record.at.0, record.topic == START)?;
                *newest = record.at;
            }
        }
        Ok(())
    }
}

impl ShipLog {
    /// Goes on in a log that is there already.
    fn open(path: PathBuf) -> Result<Self> {
        let log = DayLog::open(path.clone()).with_context(|| format!("opening the log {}", path.display()))?;
        let mut newest = HashMap::new();
        for record in LogLines::new(&path).filter_map(|line| Record::of(&line)) {
            let at: &mut (u64, u64) = newest.entry(record.topic).or_default();
            *at = record.at.max(*at);
        }
        Ok(Self { log, newest })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Member, relay};
    use crate::{WatchOptions, watch_inbox};
    use gmind_mission::load_roster_from;
    use nostr_sdk::local_relay::{LocalRelayBuilder, WritePolicy, WritePolicyResult};
    use serde_json::json;
    use std::net::SocketAddr;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use tokio::task::JoinHandle;

    /// Well over a second, because a relay may keep either of two reports from the same second, and on a busy computer
    /// one goes out late.
    const EVERY: Duration = Duration::from_millis(1_800);
    const DAY_S: u64 = 86_400;

    #[tokio::test]
    async fn a_report_finds_its_way_also_while_no_relay_tells_it() {
        let dir = tempfile::tempdir().unwrap();
        let (told, told_url) = relay(LocalRelayBuilder::default).await;
        let (_other, other_url) = relay(LocalRelayBuilder::default).await;
        let (_own, own_url) = relay(LocalRelayBuilder::default).await;
        let alice = Member::new(dir.path(), "alice", &[&told_url, &other_url]).await;
        let bob = Member::new(dir.path(), "bob", &[&told_url, &own_url]).await;
        bob.publishes(&[], &[]).await;
        let (cfg, key) = (CommsConfig::load(&alice.config).unwrap(), bob.keys().public_key());
        let known = async || Post::open(&cfg, vec![key]).await.unwrap().relays[&key].len();
        assert_eq!(known().await, 2);
        told.shutdown();
        assert_eq!(known().await, 2);
    }

    /// Notes the topic of each report that a relay gets.
    #[derive(Debug, Clone, Default)]
    struct Notes(Arc<Mutex<Vec<String>>>);

    impl WritePolicy for Notes {
        fn admit_event<'a>(
            &'a self,
            event: &'a Event,
            _: &'a SocketAddr,
        ) -> Pin<Box<dyn Future<Output = WritePolicyResult> + Send + 'a>> {
            if event.kind == REPORT {
                self.0.lock().unwrap().push(event.tags.identifier().unwrap().to_owned());
            }
            Box::pin(async { WritePolicyResult::Accept })
        }
    }

    impl Notes {
        fn count(&self, topic: &str) -> usize {
            self.0.lock().unwrap().iter().filter(|noted| *noted == topic).count()
        }
    }

    /// The record of the daemon's log that it writes `n` seconds after some moment.
    fn record(n: u64, kind: &str, name: &str, says: &str) -> String {
        let says = json!({"says": says});
        let mut record = json!({"v": 1, "seq": n, "ts_ms": 1_800_000_000_000 + 1_000 * n, "kind": kind, "name": name});
        record[if kind == "poll" { "result" } else { "payload" }] = says;
        record.to_string()
    }

    /// The daemon of a member, which shows the ship while it writes its log.
    struct Daemon {
        log: PathBuf,
        told: Arc<Mutex<Vec<String>>>,
        shows: JoinHandle<()>,
    }

    impl Daemon {
        async fn of(owner: &Member) -> Self {
            let log = owner.config.with_file_name("watch.ndjson");
            std::fs::write(&log, record(0, "poll", "get_vitals", "before the start") + "\n").unwrap();
            let told = Arc::new(Mutex::new(Vec::new()));
            let hears = Arc::clone(&told);
            let tell = move |who: &str, why: Option<&str>| {
                hears.lock().unwrap().push(format!("{who}: {}", why.unwrap_or("sees it")));
            };
            let shows = tokio::spawn(show_ship(owner.config.clone(), owner.roster.clone(), log.clone(), EVERY, tell));
            // It begins with what comes after this.
            tokio::task::yield_now().await;
            Self { log, told, shows }
        }

        fn logs(&self, records: &[String]) {
            let mut log = std::fs::OpenOptions::new().append(true).open(&self.log).unwrap();
            log.write_all((records.join("\n") + "\n").as_bytes()).unwrap();
        }

        fn told(&self) -> Vec<String> {
            self.told.lock().unwrap().clone()
        }
    }

    fn watches(member: &Member) -> JoinHandle<Result<()>> {
        tokio::spawn(watch_inbox(WatchOptions {
            roster_path: member.roster.clone(),
            config_path: member.config.clone(),
            inbox_override: None,
            hook_cmd: None,
            hook_timeout: Duration::from_secs(5),
            wake_on_backfill: false,
            max_duration: None,
        }))
    }

    /// Waits until this is so.
    async fn until(what: &str, is_so: impl Fn() -> bool) {
        for _ in 0..1_000 {
            if is_so() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("{what}: not within 20 s");
    }

    #[tokio::test]
    async fn whoever_the_owner_names_gets_a_log_of_the_ship_like_the_daemons_own() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Notes::default();
        let (_relay, url) = relay(|| LocalRelayBuilder::default().write_policy(notes.clone())).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        alice.knows(&[("bob", &bob)]);
        bob.knows(&[("Alice", &alice)]);
        bob.publishes(&[], &[]).await;
        let seen = CommsConfig::load(&bob.config).unwrap().inbox_path.with_file_name("ships").join("Alice.ndjson");
        let has = |records: &[String]| std::fs::read_to_string(&seen).is_ok_and(|log| log.lines().eq(records));

        let watcher = watches(&bob);
        let daemon = Daemon::of(&alice).await;
        let start = record(1, "meta", "start", "a daemon");
        let hit = record(6, "event", "attacked_by", "somebody");
        daemon.logs(&[
            start.clone(),
            record(2, "poll", "get_ship_state", "there"),
            record(3, "poll", "get_ship_state", "here"),
            record(4, "event", "chat_message", "private"),
            record(5, "poll", "get_wallet", "rich"),
            hit.clone(),
            record(7, "poll", "list_cargo", "ore"),
        ]);
        tokio::time::sleep(2 * EVERY).await;
        assert_eq!((notes.count("now"), daemon.told()), (0, vec![]), "nobody has been named");

        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
        let ore = record(7, "poll", "list_cargo", "ore");
        let mut expected = vec![start, record(3, "poll", "get_ship_state", "here"), hit, ore];
        until("the first report", || has(&expected)).await;
        assert_eq!(daemon.told(), ["bob: sees it"]);

        // The hold is told of only when it holds something else, the state each time.
        for n in 0..4 {
            daemon.logs(&[record(10 + n, "poll", "get_ship_state", "here"), record(20 + n, "poll", "list_cargo", "ore")]);
            tokio::time::sleep(EVERY).await;
        }
        assert_eq!(notes.count("list_cargo"), 1);
        daemon.logs(&[record(30, "poll", "list_cargo", "more ore")]);
        until("another report of the hold", || notes.count("list_cargo") == 2).await;
        let last = record(30, "poll", "list_cargo", "more ore") + "\n";
        until("its last line", || std::fs::read_to_string(&seen).unwrap().ends_with(&last)).await;

        // One that changes all the time does not go out all the time, and nothing goes out when there is nothing new.
        let before = notes.count("now");
        daemon.logs(&[record(31, "poll", "list_cargo", "most ore")]);
        tokio::time::sleep(EVERY).await;
        assert_eq!((notes.count("list_cargo"), notes.count("now")), (2, before));
        until("the next report of the hold", || notes.count("list_cargo") == 3).await;
        let last = record(31, "poll", "list_cargo", "most ore") + "\n";
        until("the last line of that", || std::fs::read_to_string(&seen).unwrap().ends_with(&last)).await;

        // A watcher that starts again gets the last reports again, and writes down only what is new.
        watcher.abort();
        expected = std::fs::read_to_string(&seen).unwrap().lines().map(str::to_owned).collect();
        let watcher = watches(&bob);
        daemon.logs(&[record(32, "poll", "get_ship_state", "gone")]);
        expected.push(record(32, "poll", "get_ship_state", "gone"));
        until("what came after that", || has(&expected)).await;

        unshare_ship(&alice.config, &alice.roster, "bob").unwrap();
        tokio::time::sleep(EVERY).await;
        let reports = notes.0.lock().unwrap().len();
        daemon.logs(&[record(33, "poll", "get_ship_state", "secret")]);
        tokio::time::sleep(2 * EVERY).await;
        assert_eq!(notes.0.lock().unwrap().len(), reports, "bob sees the ship no longer");
        assert!(has(&expected));
        assert_eq!(daemon.told(), ["bob: sees it"], "it tells only what changes");
        assert!(!daemon.shows.is_finished() && !watcher.is_finished());
    }

    #[tokio::test]
    async fn somebody_who_is_named_later_sees_the_ship_as_well() {
        let dir = tempfile::tempdir().unwrap();
        let (_relay, url) = relay(LocalRelayBuilder::default).await;
        let alice = Member::new(dir.path(), "alice", &[&url]).await;
        let (bob, eve) = (Member::new(dir.path(), "bob", &[&url]).await, Member::new(dir.path(), "eve", &[&url]).await);
        alice.knows(&[("bob", &bob), ("eve", &eve)]);
        for viewer in [&bob, &eve] {
            viewer.publishes(&[], &[]).await;
        }
        let daemon = Daemon::of(&alice).await;
        daemon.logs(&[record(1, "poll", "get_ship_state", "here")]);
        let mut told = Vec::new();
        for name in ["bob", "eve"] {
            share_ship(&alice.config, &alice.roster, name, 1, None).unwrap();
            told.push(format!("{name}: sees it"));
            until(name, || daemon.told() == told).await;
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_owner_hears_once_that_a_report_does_not_get_through_and_once_that_it_does_again() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Notes::default();
        let (_relay, url) = relay(|| LocalRelayBuilder::default().write_policy(notes.clone())).await;
        let line = crate::tests::Line::to(&url).await;
        let alice = Member::new(dir.path(), "alice", &[&line.url]).await;
        let bob = Member::new(dir.path(), "bob", &[&url]).await;
        alice.knows(&[("bob", &bob)]);
        share_ship(&alice.config, &alice.roster, "bob", 1, None).unwrap();
        let daemon = Daemon::of(&alice).await;
        daemon.logs(&[record(1, "poll", "get_ship_state", "here")]);
        until("a word of it", || daemon.told().len() == 1).await;
        assert_eq!(daemon.told(), ["bob: your relays have no relay list of bob"]);
        daemon.shows.abort();

        bob.publishes(&[&line.url], &[&url]).await;
        let daemon = Daemon::of(&alice).await;
        daemon.logs(&[record(1, "poll", "get_ship_state", "here"), record(2, "poll", "list_cargo", "ore")]);
        // Both are out then, and the relay has answered.
        until("the first report", || daemon.told() == ["bob: sees it"]).await;
        line.cut();
        for n in 3..6 {
            daemon.logs(&[record(n, "poll", "get_ship_state", "here")]);
            tokio::time::sleep(EVERY).await;
        }
        let before = notes.count("now");
        daemon.logs(&[record(6, "poll", "list_cargo", "more ore")]);
        tokio::time::sleep(2 * EVERY).await;
        line.mend();
        until("the next report", || notes.count("now") > before).await;
        until("three words of it", || daemon.told().len() == 3).await;
        let told = daemon.told();
        assert_eq!((&*told[0], &*told[2]), ("bob: sees it", "bob: sees it"), "{told:?}");
        assert!(told[1].contains("none of the relays of bob can be reached"), "{told:?}");
        until("what has changed meanwhile", || notes.count("list_cargo") == 2).await;
    }

    #[tokio::test(start_paused = true)]
    async fn the_relay_lists_are_read_again_and_sooner_when_somebody_had_none() {
        let [alice, bob, eve] = [(); 3].map(|()| Keys::generate());
        let viewer = |keys: &Keys| Viewer { alias: String::new(), key: keys.public_key(), until_s: 0, fly: None };
        let listed = [RelayUrl::parse("ws://127.0.0.1:1").unwrap()];
        for (relays, minutes, holds) in [(&listed[..], 59, true), (&listed, 61, false), (&[], 4, true), (&[], 6, false)] {
            let relays = HashMap::from([(bob.public_key(), relays.to_vec())]);
            let post = Post { keys: alice.clone(), client: Client::default(), relays, opened: Instant::now() };
            tokio::time::advance(Duration::from_secs(60 * minutes)).await;
            assert_eq!(post.leads_to(&[viewer(&bob)]), holds, "after {minutes} min");
            assert!(!post.leads_to(&[viewer(&bob), viewer(&eve)]), "eve has been named since");
        }
    }

    #[tokio::test]
    async fn only_somebody_on_the_roster_sees_a_ship_and_only_until_the_day_that_was_agreed() {
        let dir = tempfile::tempdir().unwrap();
        let alice = Member::new(dir.path(), "alice", &["ws://127.0.0.1:1"]).await;
        let bob = Member::new(dir.path(), "bob", &["ws://127.0.0.1:1"]).await;
        let (config, roster) = (&*alice.config, &*alice.roster);
        let see = || ship_viewers(config, roster).unwrap().into_iter().map(|viewer| viewer.alias).collect::<Vec<_>>();
        alice.knows(&[]);
        assert!(share_ship(config, roster, "bob", 1, None).unwrap_err().to_string().contains("nobody on your roster"));
        alice.knows(&[("bob", &bob)]);
        assert!(unshare_ship(config, roster, "bob").is_err() && see().is_empty());

        // The days count from now on, and what was agreed before no longer does.
        for days in [30, 2] {
            share_ship(config, roster, "BOB", days, None).unwrap();
            let left_s = CommsConfig::load(config).unwrap().shares[0].until_s - now_unix_secs();
            assert!((days * DAY_S - 5..=days * DAY_S).contains(&left_s), "{left_s} s left");
        }
        assert_eq!((see(), CommsConfig::load(config).unwrap().shares.len()), (vec!["bob".to_owned()], 1));

        let mut cfg = CommsConfig::load(config).unwrap();
        cfg.shares[0].until_s = now_unix_secs();
        cfg.save(config).unwrap();
        assert!(see().is_empty(), "the time is over");

        // Somebody else who is called bob now does not see it, and neither does the one who has been revoked.
        share_ship(config, roster, &bob.npub, 1, None).unwrap();
        let other = Member::new(dir.path(), "other", &["ws://127.0.0.1:1"]).await;
        alice.knows(&[("bob", &other)]);
        assert!(see().is_empty());
        alice.knows(&[("bob", &bob)]);
        assert_eq!(see(), ["bob"]);
        let mut peers = load_roster_from(roster).unwrap();
        peers.revoke_peer("bob");
        gmind_mission::save_roster_to(roster, &peers).unwrap();
        assert!(see().is_empty());
        unshare_ship(config, roster, "bob").unwrap();
        assert!(CommsConfig::load(config).unwrap().shares.is_empty());
    }

    #[tokio::test]
    async fn a_report_opens_only_for_whom_it_is_meant_and_does_not_tell_others_whose_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let [alice, bob, eve] = ["alice", "bob", "eve"].map(|name| Member::new(dir.path(), name, &["ws://127.0.0.1:1"]));
        let (alice, bob, eve) = (alice.await, bob.await, eve.await);
        let all = [("alice", &alice), ("bob", &bob), ("eve", &eve)];
        for member in [&alice, &bob, &eve] {
            member.knows(&all);
        }
        let opens = |member: &Member, event: &Event| {
            let roster = load_roster_from(&member.roster).unwrap();
            open(&member.keys(), &roster, event).map(|(owner, report)| (owner.alias.clone(), report))
        };
        let text = record(1, "poll", "get_ship_state", "here");
        let seals = |viewer: &Member, topic: &str| {
            seal(&alice.keys(), &viewer.keys().public_key(), topic, &text).unwrap()
        };
        let report = seals(&bob, NOW);
        assert_eq!(opens(&bob, &report), Some(("alice".to_owned(), text.clone())));
        assert_eq!((opens(&eve, &report), opens(&alice, &report)), (None, None));
        let huge = "x".repeat(MAX_REPORT_BYTES as usize + 9);
        let huge = seal(&alice.keys(), &bob.keys().public_key(), NOW, &huge).unwrap();
        assert_eq!(opens(&bob, &huge).unwrap().1.len() as u64, MAX_REPORT_BYTES);
        // Handed back to its owner by the one who got it, it is not that one's ship.
        let back = EventBuilder::new(REPORT, report.content.clone()).finalize(&bob.keys()).unwrap();
        assert_eq!(opens(&alice, &back), None);
        let mut peers = load_roster_from(&bob.roster).unwrap();
        peers.revoke_peer("alice");
        gmind_mission::save_roster_to(&bob.roster, &peers).unwrap();
        assert_eq!(opens(&bob, &report), None, "he has revoked alice");

        let authors = [&report, &seals(&bob, "list_cargo"), &seals(&eve, NOW)].map(|event| event.pubkey);
        assert_eq!(authors[0], authors[1], "a relay keeps the newest of each topic");
        assert_ne!(authors[0], authors[2], "nobody can tell that both see the same ship");
        assert!(authors.iter().all(|author| *author != alice.keys().public_key()));
        assert!(!format!("{report:?}").contains(&alice.keys().public_key().to_hex()));
        let ends = report.tags.expiration().unwrap().as_secs();
        assert_eq!(ends - report.created_at.as_secs(), DAY_S);
    }

    #[test]
    fn a_log_of_a_ship_goes_on_where_it_was_and_takes_only_what_may_be_told() {
        let dir = tempfile::tempdir().unwrap();
        let logs = || ShipLogs::beside(&dir.path().join("inbox.ndjson"));
        let file = |name: &str| std::fs::read_to_string(dir.path().join("ships").join(name)).unwrap_or_default();
        let next_day = DAY_S + 5;
        let failed = r#"{"v":1,"seq":4,"ts_ms":1800000004000,"kind":"poll","name":"get_vitals","error":"no answer"}"#;
        let report = [
            record(1, "meta", "start", "a daemon"),
            record(2, "event", "chat_message", "hello"),
            record(3, "poll", "get_vitals", "whole"),
            failed.to_owned(),
            "no record".to_owned(),
        ];
        let mut first = logs();
        first.take("al/ice", &report.join("\n")).unwrap();
        first.take("al/ice", &report.join("\n")).unwrap();
        logs().take("al/ice", &report.join("\n")).unwrap();
        let written = [report[0].clone(), report[2].clone()].join("\n") + "\n";
        assert_eq!(file("al-ice.ndjson"), written);
        // An older list that comes late is new all the same, and an older state is not.
        let late = [record(2, "poll", "list_cargo", "ore"), record(2, "poll", "get_vitals", "older")];
        first.take("al/ice", &late.join("\n")).unwrap();
        assert_eq!(file("al-ice.ndjson"), written.clone() + &late[0] + "\n");

        // It begins a new file each day, like the daemon's.
        let tomorrow = record(next_day, "poll", "get_vitals", "whole");
        first.take("al/ice", &tomorrow).unwrap();
        assert_eq!(file("al-ice-2027-01-15.ndjson"), written.clone() + &late[0] + "\n");
        assert_eq!(file("al-ice.ndjson"), report[0].clone() + "\n" + &tomorrow + "\n");
        first.take("bob", &report[0]).unwrap();
        assert_eq!(file("bob.ndjson"), report[0].clone() + "\n");
    }

    #[test]
    fn a_report_repeats_the_last_news_and_holds_the_newest_of_each_answer() {
        let mut ship = Ship::default();
        assert_eq!(ship.report(NOW), None);
        for n in 0..100 {
            ship.take(Record::of(&record(2 * n, "poll", "get_vitals", "whole")).unwrap());
            ship.take(Record::of(&record(2 * n + 1, "event", "game_message", &format!("{n}"))).unwrap());
        }
        let (number, text) = ship.report(NOW).unwrap();
        let records: Vec<_> = text.lines().filter_map(Record::of).collect();
        assert_eq!((number, records.len()), (1_800_000_199_000, REPEATS + 1));
        assert!(records.is_sorted_by_key(|record| record.at));
        assert_eq!(records.iter().filter(|record| record.name == "get_vitals").count(), 1);
        assert_eq!(ship.report("list_cargo"), None);
    }
}
