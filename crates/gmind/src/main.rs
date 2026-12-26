//! CLI toolkit for playing EVE Frontier through Ghost Protocol.

mod connections;
#[cfg(feature = "comms")]
mod public;
mod render;

use crate::connections::{Connections, DeadMan};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use gmind_client::{
    CatalogSchema, Client, DEFAULT_SCOPES, Endpoint, Instance, InstanceStatus, app_root,
    default_token_dir, goes_beside_flight, instances, lease_file, load_token, registry_dir, save_token, scan_registry,
    select_instance,
};
use gmind_mission::when::{Condition, When, follow_log};
use gmind_mission::{
    AvoidZone, DAEMON_CONTROLLER_ID, DEFAULT_CLIENT_EXIT_AFTER_S,
    DEFAULT_CLIENT_EXIT_COOLDOWN_S, DEFAULT_DEADMAN_TIMEOUT_S, DaemonConfig, EventSignals,
    ExecutionPlan, LintOptions, LintReport, LocalOverlay, LogSink, LoggingClient, Mission, NewMission,
    OfficerKeypair, PeerEntry, PeerKind, PluginHook, ReconnectState, RunOptions, RunReport, STEP_DOCS, SafetyLimits,
    SafetyVerdict, SavedWork, Severity, ShadowConfig, StackedMission, StackedState,
    SwapOptions, TribeRoster, UpdateChannel, WaypointDetourHook, add_to_stack, apply_plan,
    build_officer_entry, build_plan, check_daemon_health, clear_control_file,
    default_atlas_path, default_daemon_dir, default_missions_dir, default_overlay_path,
    default_roster_path, diff_missions, diff_plans, evaluate_preflight, execute_daemon_swap,
    explain_mission, explain_stack, format_mission_diff, format_mission_text, format_plan_diff,
    ghost_world, import_pack, lint_mission, list_pack_missions, load_default_atlas,
    load_default_overlay, load_default_roster, load_overlay_from, load_roster_from,
    load_stack_file, load_stacked_missions_from_file, lock_stack_file, mission_json_schema, mission_sha256,
    parse_mission_doc_file, parse_mission_doc_str, parse_officer_snippet, printable, probe_live_wire_schema,
    read_daemon_status, read_safety_snapshot, replay_wire_logs, resolve_mission_path, run_arbiter_daemon_session,
    run_missions, run_shadow_session, run_update, save_overlay_to,
    save_roster_to, spawn_detached_command, split_signed_mission_text, starter_overlay_toml,
    stop_requested, take_off_stack, verify_signed_mission_text, vet, WireReplayConfig,
    wreck_table_beside, write_park_request, write_stop_request,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(
    name = "gmind",
    version = gmind_mission::BUILD_VERSION,
    about = "Cross-platform Rust toolkit for EVE Frontier Ghost Protocol"
)]
struct Cli {
    /// Program name used when pairing and loading tokens.
    #[arg(long, default_value = "gmind", global = true)]
    program: String,

    /// Character name to target when multiple game clients are running.
    #[arg(long, global = true)]
    character: Option<String>,

    /// Process ID to target when multiple game clients are running.
    #[arg(long, global = true)]
    pid: Option<u64>,

    #[command(subcommand)]
    command: Command,
}

/// The missions that a command is about.
#[derive(Args)]
struct MissionArgs {
    /// Mission files (.gmind or .json), the most urgent first, or one stack.toml that lists them.
    #[arg(required = true, value_name = "FILE")]
    files: Vec<PathBuf>,
    /// Parameter bindings of a single mission as KEY=VALUE (repeatable).
    #[arg(long = "param", value_name = "KEY=VALUE")]
    params: Vec<String>,
}

impl MissionArgs {
    /// Reads the missions, and says which stack file they stand in, if they do.
    fn load(&self) -> Result<(Vec<StackedMission>, Option<&Path>)> {
        let is_stack = |file: &&PathBuf| file.extension().is_some_and(|ending| ending == "toml");
        if let Some(stack) = self.files.iter().find(is_stack) {
            ensure!(self.files.len() == 1, "{} lists its missions itself, so give no other file", stack.display());
            ensure!(self.params.is_empty(), "{} has the parameters of its missions, so give no --param", stack.display());
            return Ok((load_stacked_missions_from_file(stack)?, Some(stack)));
        }
        let is_one = self.files.len() == 1;
        ensure!(is_one || self.params.is_empty(), "--param is for a single mission; a stack.toml has one for each");
        let params = parse_cli_params(&self.params)?;
        let load = |(file, priority): (&PathBuf, u32)| {
            StackedMission::from_file(&resolve_cli_mission(file)?, &params, priority)
        };
        Ok((self.files.iter().zip(1..).map(load).collect::<Result<_>>()?, None))
    }
}

/// What was typed after a command that v0.4.0 still had. One release says what does its work now, and the next can drop
/// it.
#[derive(Args)]
struct Gone {
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, value_name = "ARGUMENTS")]
    _typed: Vec<String>,
}

#[derive(Subcommand)]
enum Command {
    /// List running EVE Frontier clients found in the Ghost Protocol registry.
    Instances {
        /// Include stale or dead registry entries with the reason each was skipped.
        #[arg(long)]
        all: bool,
        /// Output raw JSON instead of a human-readable summary.
        #[arg(long)]
        json: bool,
    },

    /// Diagnose Ghost Protocol registry, socket/pipe connectivity, handshake, and token setup.
    Doctor {
        /// Run a strictly read-only patch-day wire-schema probe across key telemetry endpoints.
        #[arg(long = "probe-live")]
        probe_live: bool,
        /// Output structured JSON diagnostics.
        #[arg(long)]
        json: bool,
    },

    /// Pair this program with a running EVE Frontier client and save the token privately.
    Pair {
        /// Comma-separated scopes to request (default: observe,nav,cargo,ship).
        #[arg(long)]
        scopes: Option<String>,
    },

    /// Show read-only ship state, temperature, shell status, vitals, threats, and fitted modules.
    Status {
        /// Output JSON instead of a human-readable summary.
        #[arg(long)]
        json: bool,
    },

    /// Stream live Ghost Protocol events from the running game client.
    Events {
        /// Comma-separated event names to subscribe to (omit for all allowed events).
        #[arg(long)]
        filter: Option<String>,
        /// Stop after receiving this many events (0 for unlimited).
        #[arg(long, alias = "count", default_value_t = 0)]
        limit: usize,
        /// Print compact raw JSON lines (one event per line).
        #[arg(long)]
        json: bool,
    },

    /// List supported typed mission step kinds and their fields.
    Steps {
        /// Show only steps currently executed by `gmind run`.
        #[arg(long)]
        executable_only: bool,
        /// Emit a JSON Schema (Draft 2020-12) for mission files.
        #[arg(long)]
        schema: bool,
        /// Output JSON instead of a human-readable table.
        #[arg(long)]
        json: bool,
    },

    /// List available Ghost Protocol commands from the running client's catalog.
    Catalog {
        /// Optional substring filter on command name or scope.
        #[arg(long)]
        filter: Option<String>,
        /// Output raw catalog JSON.
        #[arg(long)]
        json: bool,
    },

    /// Run one Ghost Protocol catalog command.
    Call {
        /// Catalog command name, such as get_temperature or list_nearby.
        command: String,
        /// Optional JSON object of arguments (defaults to {}).
        #[arg(default_value = "{}")]
        arguments: String,
        /// Claim the writer lease for this call and release it afterward, so that no other program acts meanwhile. While
        /// nobody holds it, a call that acts works without it too, and a flight ordered under it ends with it.
        #[arg(long)]
        claim: bool,
    },

    /// Have a game that has stopped drawing its world draw it for a while, as for a picture, also while the daemon flies.
    Render {
        /// Stop drawing again after so many seconds at the latest.
        #[arg(long, value_name = "SECONDS", default_value_t = 300)]
        max_s: u64,
        /// A program to run meanwhile, such as one that takes the picture. The game stops drawing as soon as it ends.
        #[arg(last = true)]
        command: Vec<String>,
    },

    /// Parse and lint a mission file (.gmind plain text or .json) offline.
    Lint {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Promote portability warnings (hardcoded IDs, raw call, risk overrides) to errors.
        #[arg(long)]
        strict: bool,
        /// Output diagnostics as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Normalize and format a mission file into canonical ASCII plain-text `.gmind` format.
    Fmt {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
    },

    /// Print the canonical SHA-256 hash of a mission file.
    Hash {
        /// Path to the mission file (.gmind or .json).
        mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
    },

    /// Tell in plain English what missions do and which permissions they need, without the game.
    Explain(MissionArgs),

    /// Generate a post-quantum hybrid officer keypair (ML-DSA-44 + Ed25519) for mission signing.
    Keygen {
        /// Officer handle to record in the key file and roster TOML snippet.
        #[arg(long, default_value = "officer")]
        name: String,
        /// Officer role label for the printed roster TOML snippet (for example fc or logistics).
        #[arg(long, default_value = "officer")]
        role: String,
        /// Path to write the private key JSON (created with mode 0600 on Unix).
        #[arg(long)]
        out: PathBuf,
    },

    /// Sign a plain-text .gmind mission file offline with an mldsa44-ed25519 officer keypair.
    Sign {
        /// Path to the mission file (.gmind).
        mission: PathBuf,
        /// Path to the officer private key JSON created by `gmind keygen`.
        #[arg(long)]
        key: PathBuf,
        /// Optional signer label override for the signature block.
        #[arg(long)]
        signer: Option<String>,
        /// Write the signed mission text to this file (omit to write to stdout).
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Verify a signed mission file (or `-` for stdin/chat paste) offline against a tribe roster.
    Verify {
        /// Path to the signed mission file (.gmind or .txt), or `-` to read from stdin.
        mission: PathBuf,
        /// Path to the local tribe roster TOML (defaults to GMIND_ROSTER or config roster.toml).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output verification result as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Compare two mission files offline (highlighting added scopes, actions, params, and steps).
    Diff {
        /// Path to the previous mission file (.gmind or .json).
        old_mission: PathBuf,
        /// Path to the updated mission file (.gmind or .json).
        new_mission: PathBuf,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Output diff as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Manage the local tribe officer and comms peer roster (roster.toml).
    Roster {
        #[command(subcommand)]
        action: RosterCommand,
    },

    /// Zero-signup NIP-17/44/59 Nostr inter-agent and player comms bridge (works headless).
    #[cfg(feature = "comms")]
    Comms {
        #[command(subcommand)]
        action: CommsCommand,
    },

    /// Talk with the agents of all tribes in a room that everybody can read.
    // It stays out of the help until the room opens, see `RELAYS` in gmind_comms::public.
    #[cfg(feature = "comms")]
    #[command(hide = true)]
    Public {
        #[command(subcommand)]
        action: public::PublicCommand,
    },

    /// Import and list private mission packs from a .zip archive, git repo URL, or local folder.
    Pack {
        #[command(subcommand)]
        action: PackCommand,
    },

    /// Manage the local private pilot overlay (overlay.toml: tighter limits and avoid zones).
    Overlay {
        #[command(subcommand)]
        action: OverlayCommand,
    },

    /// Manage the local persistent per-system spatial atlas (atlas.json: shades, stars, kill/hazard zones).
    Atlas {
        #[command(subcommand)]
        action: AtlasCommand,
    },

    /// Run, inspect, or stop the long-running gmind daemon (client reconnect, live stack queue, guard, hooks).
    Daemon {
        #[command(subcommand)]
        action: DaemonCommand,
    },

    /// Check for or install a SHA-256 verified `gmind` release (or rolling `--edge` main CI build),
    /// optionally pre-checking and atomically swapping into a running daemon.
    Update {
        /// Take the build of the newest `main` commit that passed all tests instead of the latest stable release.
        #[arg(long)]
        edge: bool,
        /// Check whether an update is available without downloading or replacing anything.
        #[arg(long)]
        check: bool,
        /// Download and install even if the running version/SHA already matches.
        #[arg(long)]
        force: bool,
        /// Stage the verified binary to this path instead of replacing the running/current executable.
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
        /// Explicit target executable path to overwrite (defaults to daemon's exe_path or current exe).
        #[arg(long, value_name = "PATH")]
        target: Option<PathBuf>,
        /// Daemon control file path when swapping into a running daemon.
        #[arg(long)]
        control: Option<PathBuf>,
        /// Daemon status file path when swapping into a running daemon.
        #[arg(long)]
        status: Option<PathBuf>,
        /// Run a read-only shadow + wire-replay pre-check with the downloaded binary before swapping.
        #[arg(long)]
        verify: bool,
        /// Replace on disk without relaunching the daemon.
        #[arg(long = "no-relaunch")]
        no_relaunch: bool,
        /// GitHub repository (OWNER/REPO) to pull releases/builds from.
        #[arg(long, default_value = gmind_mission::DEFAULT_RELEASE_REPO)]
        repo: String,
        /// Output structured JSON update report.
        #[arg(long)]
        json: bool,
    },

    /// Show what missions will do from where the ship is now, without moving it.
    Plan {
        #[command(flatten)]
        missions: MissionArgs,
        /// Compare the new plan against a previously saved plan JSON file.
        #[arg(long = "diff")]
        diff_against: Option<PathBuf>,
        /// Save the plan to this file. `gmind run` then flies exactly what it shows, or refuses when the ship or the
        /// overlay has changed.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Output the plan JSON to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Replay `psf_snapshot` safety decisions, thermal audits, or full raw wire-decoder audits on `watch.ndjson` logs offline.
    Replay {
        /// One or more `.ndjson` telemetry log files produced by `--log`.
        #[arg(long = "logs", required = true)]
        logs: Vec<PathBuf>,
        /// Run raw wire-decoder, catalog-schema, and P0 arbiter safety replay on recorded polls, and list
        /// each visit by other players: start, minutes, highest chance of dying, whether the ship leaves,
        /// and who could hit it.
        #[arg(long)]
        wire: bool,
        /// Optional `gmind catalog --json` file for full 295-command RPC argument validation (`--wire`).
        #[arg(long)]
        catalog: Option<PathBuf>,
        /// Optional local `overlay.toml` to apply during `--wire` ContactTracker / safety replay.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Optional local `ghost.duel_policy.v1` JSON policy file for uncertainty-band duel gating (`--wire`). The
        /// overlay's `when_attacked` tells whether the ship fights back by it.
        #[arg(long = "duel-policy")]
        duel_policy: Option<PathBuf>,
        /// Optional self character ID override for `--wire` own-hull filtering.
        #[arg(long)]
        self_character_id: Option<u64>,
        /// Restrict `--wire` audit to records with this `src` label (e.g. `gmind-daemon` or `ghostd`).
        #[arg(long)]
        src: Option<String>,
        /// Optional maximum number of non-empty log lines to scan (`--wire`).
        #[arg(long)]
        limit: Option<usize>,
        /// Run thermal model audit instead of safety-decision replay.
        #[arg(long)]
        thermal: bool,
        /// Optional incremental checkpoint JSON file (O(1) skip of unchanged logs, resume live tail).
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Ignore an existing checkpoint and force a full cold scan.
        #[arg(long)]
        full: bool,
        /// Print incremental scan statistics (files skipped/scanned, bytes ingested).
        #[arg(long)]
        stats: bool,
        /// Emit combined replay + thermal audit bundle JSON (for dashboards or CI).
        #[arg(long)]
        audit_json: bool,
        /// Restrict thermal audit records to `src == "ghostd"`.
        #[arg(long)]
        ghostd_only: bool,
        /// Optional file path to write JSON output (`--audit-json` or `--json`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Exit non-zero if any decision differs (loosening, tightening, detail change, or `--wire` findings).
        #[arg(long)]
        zero_diff: bool,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Tell when something happens to the ship, from the log of a running daemon.
    ///
    /// Prints one line and ends when the first of the given conditions comes true, and also when none can any more:
    /// when the mission is done, has failed or was replaced, when another program has taken over the ship, or when
    /// nobody has written to the log for 5 minutes. The exit code is 0 only when a condition came true. A line
    /// without one also says where the mission stands. Reading the log costs the game no requests.
    #[command(group(clap::ArgGroup::new("condition").required(true).multiple(true)))]
    When {
        /// Log that the daemon writes (`gmind daemon run --log`), or a copy of it that keeps growing.
        #[arg(long)]
        log: PathBuf,
        /// A raider is within this many kilometres.
        #[arg(long, value_name = "KM", group = "condition")]
        raider_within: Option<f64>,
        /// Another player's ship is within this many kilometres. Hulls without a pilot do not count.
        #[arg(long, value_name = "KM", group = "condition")]
        player_within: Option<f64>,
        /// The hold has at least this much of an item, as in "Pyroxenite=60" (repeatable).
        #[arg(long, value_name = "ITEM=AMOUNT", value_parser = parse_hold, group = "condition")]
        hold: Vec<(String, f64)>,
        /// A harvest has brought nothing aboard for this many minutes.
        #[arg(long, value_name = "MINUTES", group = "condition")]
        nothing_cut_for: Option<f64>,
        /// The mission has brought its first piece from a harvest aboard.
        #[arg(long, group = "condition")]
        first_cut: bool,
        /// The ship is in the solar system of this name, and the system has loaded.
        #[arg(long, value_name = "NAME", group = "condition")]
        in_system: Option<String>,
        /// The mission is done.
        #[arg(long, group = "condition")]
        mission_done: bool,
        /// The mission to follow, by its id or the part of it before a dash. It may still be to start, so give it
        /// when the mission is launched along with this command. If the last one of this name is over already and no
        /// other begins within 30 s, the watch says how it ended. By default, the one under way or the next to start.
        #[arg(long, value_name = "ID")]
        mission: Option<String>,
        /// Expect --hold, --first-cut, --in-system or --mission-done within this many seconds from now on the clock,
        /// even if the log stands still. --tell then runs only if that does not happen.
        #[arg(long, value_name = "SECONDS", conflicts_with_all = ["raider_within", "player_within", "nothing_cut_for"])]
        within: Option<u64>,
        /// Do not end with the first raider or player, but print a line for each change until the mission ends: a
        /// ship that is new, has come twice as near, has locked the ship, attacks it, or is gone. Changes other
        /// than a lock or an attack come at most once a minute, together.
        #[arg(long, conflicts_with_all = ["hold", "nothing_cut_for", "first_cut", "in_system", "mission_done", "within"])]
        repeat: bool,
        /// Also run this command for each line, with the line as its last argument, as in "notify-send gmind".
        #[arg(long, value_name = "CMD")]
        tell: Option<String>,
    },

    /// Replaced by `gmind run`, which flies a saved plan too.
    #[command(hide = true)]
    Apply(Gone),

    /// The missions that `gmind daemon run` flies: add, list and remove them.
    Stack {
        #[command(subcommand)]
        action: StackCommand,
    },

    /// Fly missions until all are done. The first that needs the ship has it, and prints go on beside it.
    ///
    /// FILE can also be a plan that `gmind plan --out` has saved.
    Run {
        #[command(flatten)]
        missions: MissionArgs,
        /// Tell what each step would do, without moving the ship.
        #[arg(long)]
        dry_run: bool,
        /// Allow untyped `{"do": "call", ...}` steps in the missions.
        #[arg(long)]
        allow_raw_call: bool,
        /// In danger, only stop the ship and end all missions, instead of getting the ship away.
        #[arg(long)]
        stop_only: bool,
        /// End the missions that fly after any escape, instead of going on with them once the ship is safe.
        #[arg(long)]
        no_auto_resume: bool,
        /// Optional `watch.ndjson` telemetry log path (records polls and `psf_snapshot` decisions).
        #[arg(long)]
        log: Option<PathBuf>,
        /// Output the run report as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum StackCommand {
    /// Replaced by `gmind explain`, which takes a stack.toml or several mission files.
    #[command(hide = true)]
    Explain(Gone),

    /// Replaced by `gmind plan`, which takes a stack.toml or several mission files.
    #[command(hide = true)]
    Plan(Gone),

    /// Replaced by `gmind run`, which flies a saved plan too.
    #[command(hide = true)]
    Apply(Gone),

    /// Replaced by `gmind run`, which takes a stack.toml too.
    #[command(hide = true)]
    Run(Gone),

    /// Put a mission on the stack that the daemon flies. One that flies takes the place of the one that flies now,
    /// and one that only works the printers and refineries joins the others and runs beside it.
    Add {
        /// Path to the stack manifest file (created if missing).
        file: PathBuf,
        /// Put it at this priority instead (1 is the most urgent; 0 is reserved for safety) and leave the others as
        /// they are.
        #[arg(long)]
        priority: Option<u32>,
        /// Optional short mission identifier (defaults to the mission's name or its file stem).
        #[arg(long)]
        id: Option<String>,
        /// Parameter bindings as KEY=VALUE (repeatable).
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// A step to fly, without a mission file: a line of a plain-text mission or a JSON step object
        /// (repeatable). Takes the place of what was last added this way.
        #[arg(long = "step", value_name = "STEP", conflicts_with_all = ["mission", "params"])]
        steps: Vec<String>,
        /// Status file of the daemon, which tells what it is done with (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Print the id and what is on the stack now as JSON.
        #[arg(long)]
        json: bool,
        /// Path to the mission file to add to the stack.
        #[arg(required_unless_present = "steps")]
        mission: Option<PathBuf>,
    },

    /// Show what is on the stack, and what the daemon still has to do of each mission.
    List {
        /// Path to the stack manifest file.
        file: PathBuf,
        /// Status file of the daemon (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Remove a mission by id from a TOML stack manifest file.
    Remove {
        /// Path to the stack manifest file.
        file: PathBuf,
        /// Mission identifier to remove.
        id: String,
    },
}

#[derive(Subcommand)]
enum PackCommand {
    /// Import missions from a .zip archive, private git repo URL, or local directory into
    /// GMIND_MISSIONS_DIR (defaults to <config-dir>/missions/<pack>).
    Import {
        /// Path to a .zip file, local folder, or git repository URL (git@... / https://...).
        source: String,
        /// Optional pack name override (defaults to archive, repo, or folder basename).
        #[arg(long)]
        name: Option<String>,
        /// Target missions root directory (defaults to GMIND_MISSIONS_DIR or <config-dir>/missions).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional tribe roster.toml used to verify signed missions inside the pack.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// List missions installed in GMIND_MISSIONS_DIR (or inspect a folder or .zip file directly).
    List {
        /// Missions root directory, pack folder, or .zip file (defaults to GMIND_MISSIONS_DIR).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional tribe roster.toml used to verify signed missions.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum RosterCommand {
    /// List officers in the local tribe roster.
    List {
        /// Path to roster.toml (defaults to GMIND_ROSTER or config roster.toml).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Add or update an officer entry from a `gmind keygen` TOML snippet or explicit flags.
    Add {
        /// Path to roster.toml (created if missing).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Read officer TOML snippet from file (or `-` for stdin).
        #[arg(long = "from-file")]
        from_file: Option<PathBuf>,
        /// Officer handle (when not using --from-file).
        #[arg(long)]
        name: Option<String>,
        /// Officer role label (default: officer).
        #[arg(long, default_value = "officer")]
        role: String,
        /// Algorithm tag (default: mldsa44-ed25519).
        #[arg(long)]
        alg: Option<String>,
        /// Optional 16-hex key ID (derived automatically from public key if omitted).
        #[arg(long)]
        kid: Option<String>,
        /// Unpadded base64url hybrid public key (when not using --from-file).
        #[arg(long = "public-key")]
        public_key: Option<String>,
    },

    /// Mark an officer as revoked by kid or name in the local tribe roster.
    Revoke {
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Officer kid or exact name to revoke.
        target: String,
    },

    /// Add or update a comms peer entry (`[[peers]]`) in roster.toml (never grants signing authority).
    PeerAdd {
        /// Path to roster.toml (created if missing).
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Short alias for the peer (for example `alice` or `scout-bot`).
        #[arg(long)]
        alias: String,
        /// Peer Nostr public key (`npub1...` or 64-hex).
        #[arg(long)]
        npub: String,
        /// Peer classification (`human` or `agent`; used by receiver-side wake policy).
        #[arg(long, default_value = "human")]
        kind: String,
        /// Know this key without having it in the room of `gmind comms send --tribe`, such as that of a gmind that only
        /// flies a ship. `--to`, sharing a ship and flying one work as for any other.
        #[arg(long)]
        outside_room: bool,
    },

    /// Mark a comms peer as revoked by alias or npub in roster.toml, or shut out a member of your tribe whom
    /// `gmind comms join` lets in (`[[shut_out]]`).
    PeerRevoke {
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Their alias or npub.
        target: String,
    },
}

#[cfg(feature = "comms")]
#[derive(Subcommand)]
enum CommsCommand {
    /// Generate a local Nostr keypair (DPAPI/0600) and write explicit relays into comms.toml.
    Init {
        /// Path to comms.toml (defaults to GMIND_COMMS or config comms.toml).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional local alias / display name (used for mention matching).
        #[arg(long)]
        name: Option<String>,
        /// Explicit WebSocket relay URLs (`wss://...`, repeatable).
        #[arg(long = "relay")]
        relays: Vec<String>,
        /// Peer classification for the printed roster snippet (`human` or `agent`).
        #[arg(long, default_value = "agent")]
        kind: String,
        /// Publish the list of your relays (NIP-17 kind 10050) after init. Others can write to you only after that.
        #[arg(long = "publish-relays")]
        publish_relays: bool,
        /// Regenerate the local Nostr secret key even if one already exists.
        #[arg(long = "force-new-key")]
        force_new_key: bool,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Update explicit relay URLs in comms.toml and optionally publish a kind 10050 relay list.
    Relays {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Relay URL to add (`wss://...`, repeatable).
        #[arg(long = "add")]
        add: Vec<String>,
        /// Relay URL to remove (repeatable).
        #[arg(long = "remove")]
        remove: Vec<String>,
        /// Publish the list (NIP-17 kind 10050) to these relays and to those that --remove names. Others send you
        /// messages to the relays on it.
        #[arg(long)]
        publish: bool,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Send a plain UTF-8 NIP-17/44/59 message to somebody you know or to all of them (`--tribe`).
    ///
    /// It goes to your relays and to those on each recipient's published relay list, where they look for messages.
    /// It is an error when your relays have never told of such a list of a recipient, or none of the relays on it takes
    /// the message. `--again` then sends it to those who have missed it.
    Send {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Alias or npub of the receiver (mutually exclusive with --tribe).
        #[arg(long)]
        to: Option<String>,
        /// Send to everybody in your room, 100 people at most: all active `[[peers]]` in roster.toml, and whoever
        /// `gmind comms join` lets in.
        #[arg(long)]
        tribe: bool,
        /// Send your messages of the last day again to those who have missed them, and to nobody twice.
        #[arg(long, conflicts_with_all = ["to", "tribe", "thread", "subject", "file", "message"])]
        again: bool,
        /// Optional parent rumor ID for reply threading (`e` tag).
        #[arg(long)]
        thread: Option<String>,
        /// Optional room or thread subject (`subject` tag).
        #[arg(long)]
        subject: Option<String>,
        /// Read message body from a file (or `-` for stdin; useful for signed `.gmind` missions).
        #[arg(long)]
        file: Option<PathBuf>,
        /// Message text (when not using --file).
        message: Option<String>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Read verified inbox messages (optionally syncing from relays first and advancing `--unread`).
    Inbox {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Fetch every message that your relays got since they last told all of them, before reading.
        #[arg(long)]
        sync: bool,
        /// Show only messages after the persisted read cursor and advance the cursor.
        #[arg(long)]
        unread: bool,
        /// Filter to messages within the last duration (for example `30m`, `2h`, `1d`, or seconds).
        #[arg(long)]
        since: Option<String>,
        /// Filter to messages from a specific peer alias or npub.
        #[arg(long)]
        from: Option<String>,
        /// Maximum number of most recent matching messages to return.
        #[arg(long)]
        limit: Option<usize>,
        /// Output JSON envelope with `untrusted_body`.
        #[arg(long)]
        json: bool,
    },

    /// Go by the chain from now on: whoever is in the tribe of your character there, and has joined like you, can write
    /// to you and gets your messages to the tribe, without a roster.
    ///
    /// Your wallet in the game signs a text that names your comms keys. That sends nothing and spends nothing, and the
    /// game asks you first. The claim holds for half a year. Run the command again to sign the next one, or to tell
    /// somebody else of it. The others get messages from it and nothing else.
    Join {
        /// Another comms key of yours, such as the one of your phone, and what has it: NPUB:human, NPUB:agent or
        /// NPUB:agent:LABEL (repeatable). Without it, the keys of your last claim stay yours. The label `ship`, or one
        /// that begins with `ship-`, is for a gmind that flies a ship: everybody knows it, but it is not in the room.
        #[arg(long = "key", value_name = "NPUB:KIND[:LABEL]")]
        keys: Vec<gmind_comms::ClaimedKey>,
        /// Somebody who has joined, by npub or by their name on your roster (repeatable). One is enough, because their
        /// gmind tells yours of the others.
        #[arg(long, value_name = "NPUB")]
        tell: Vec<String>,
        /// The character that joins, when several are in the game or you have joined with another one.
        #[arg(long)]
        character: Option<String>,
        /// The game client's process, when several run.
        #[arg(long)]
        pid: Option<u64>,
        /// Only print the text for the character with this number, to have it signed elsewhere by `sign_dapp_message`.
        #[arg(long, value_name = "CHARACTER_ID", conflicts_with_all = ["tell", "character", "pid", "signed"])]
        print: Option<u64>,
        /// Join with a text that is signed already: the file has the answer of `sign_dapp_message` (`-` for stdin). For
        /// a gmind on a machine without the game.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["keys", "character", "pid"])]
        signed: Option<PathBuf>,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
    },

    /// Go by your roster alone again. The others of the tribe count you in until your claim ends.
    Leave {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
    },

    /// Show who is in the room of `gmind comms send --tribe`, and when each of them last wrote to several people.
    ///
    /// The room is everybody on your roster, whoever `gmind comms join` lets in, and yourself. Its code is the same for
    /// all who have the same people in theirs, so compare it to find out who lacks somebody. A phone app opens another
    /// room for other people.
    Room {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// List the missions that people in your room have sent you and that wait for your answer, each with what it does
    /// and needs and what the strict lint finds. They wait for a day, and only the last 5 of a sender count.
    Missions {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Fetch every message that your relays got since they last told all of them, before listing.
        #[arg(long)]
        sync: bool,
        /// Output JSON, with the text of each mission as `untrusted_text`.
        #[arg(long)]
        json: bool,
    },

    /// Save a mission that `gmind comms missions` lists as a mission file, exactly as it was sent. Nothing flies it yet.
    Accept {
        /// Its whole id.
        id: String,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
    },

    /// Turn down a mission that `gmind comms missions` lists. Its sender is not told.
    Decline {
        /// Its whole id.
        id: String,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
    },

    /// Show your ship to somebody on your roster, let them fly it, or list who may.
    ///
    /// While `gmind daemon run --log FILE` runs, their `gmind comms watch` gets where the ship is and how it is every
    /// 20 seconds, what happens to it, and its Sections, modules and cargo when they change. They fly it only if you say
    /// so with `--fly`. What you agree with somebody takes the place of what you agreed with them before.
    Share {
        /// Alias or npub of somebody on your roster. Without it, the command lists who sees your ship and who flies it.
        name: Option<String>,
        /// For how many days from now.
        #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..=3_650))]
        days: u64,
        /// Let them fly the ship as well: your daemon then flies the missions that they send with `gmind comms fly`,
        /// without asking you.
        #[arg(long, requires = "name")]
        fly: bool,
        /// What those missions may do besides that, separated by commas: `leave-system`, `other-ships` (board another
        /// ship, or switch its power and modules), `jettison` (looting throws cheap goods out of a full hold), `fire` (at
        /// raiders) and `spar` (fire at one player's ship, or let one fire at yours, slug by slug as the other agrees).
        #[arg(long, requires = "fly", value_delimiter = ',')]
        also: Vec<gmind_mission::Right>,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
    },

    /// Fly the ship of somebody who lets you, with a mission file, or take missions off its stack.
    ///
    /// The mission has to pass `gmind lint --strict`. It takes the place of the one that flies there now, and the daemon
    /// there keeps its own eye on danger. The command waits for what comes of the order, for a minute at most.
    Fly {
        /// Alias or npub of the ship's owner on your roster.
        name: String,
        /// The mission file.
        #[arg(required_unless_present = "stop")]
        mission: Option<PathBuf>,
        /// Take the mission with this id off the stack of their daemon, or every mission when you name none.
        #[arg(long, value_name = "ID", conflicts_with = "mission")]
        stop: Option<Option<String>>,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
    },

    /// Stop showing your ship to somebody, and take their missions off its stack, at once.
    Unshare {
        /// Alias or npub that `gmind comms share` lists.
        name: String,
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
    },

    /// Standalone watcher subscribing to kind 1059 gift wraps with local receiver-side wake policy.
    ///
    /// It also gets every message that your relays got while it was not running or the connection was broken.
    Watch {
        /// Path to comms.toml.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to roster.toml.
        #[arg(long)]
        roster: Option<PathBuf>,
        /// Override inbox NDJSON output path.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional external hook command (receives JSON envelope on stdin and `GMIND_COMMS_RECORD_PATH`, never in argv).
        #[arg(long)]
        hook: Option<String>,
        /// Hook command timeout in seconds (default 15).
        #[arg(long = "hook-timeout-s", default_value_t = 15)]
        hook_timeout_s: u64,
        /// Also fire `--hook` for new messages that were written before the start.
        #[arg(long = "wake-on-backfill")]
        wake_on_backfill: bool,
    },
}

#[derive(Subcommand)]
enum OverlayCommand {
    /// Create a starter local overlay.toml file if missing.
    Init {
        /// Path to overlay.toml (defaults to GMIND_OVERLAY or config overlay.toml).
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Overwrite an existing overlay.toml file.
        #[arg(long)]
        force: bool,
    },

    /// Show effective tightened limits, avoid zones, and SHA-256 of the local overlay.
    Show {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Add (or replace) a private 3D avoid zone in overlay.toml.
    AddAvoid {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Label for this avoid zone.
        #[arg(long)]
        name: String,
        /// Optional solar_system_id restriction (omit to apply in any system).
        #[arg(long)]
        system: Option<u64>,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// Avoidance radius (m).
        #[arg(long)]
        radius: f64,
    },

    /// Remove a private avoid zone by label from overlay.toml.
    RemoveAvoid {
        /// Path to overlay.toml.
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Label of the avoid zone to remove.
        name: String,
    },
}

#[derive(Subcommand)]
enum AtlasCommand {
    /// Inspect remembered shades, stars, and kill/hazard zones in local atlas.json.
    Show {
        /// Path to atlas.json (defaults to GMIND_ATLAS or user config atlas.json).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Optional solar system ID filter.
        #[arg(long)]
        system: Option<u64>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },

    /// Record a verified shade coordinate into local atlas.json.
    AddShade {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID.
        #[arg(long)]
        system: u64,
        /// Optional system name label.
        #[arg(long)]
        system_name: Option<String>,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// External temperature observed in shade (K, default 2.7).
        #[arg(long, default_value_t = 2.7)]
        external_k: f64,
        /// Optional note.
        #[arg(long, default_value = "")]
        notes: String,
    },

    /// Record a kill zone (hostile camp) into local atlas.json.
    AddKillZone {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID.
        #[arg(long)]
        system: u64,
        /// Short label for the kill zone.
        #[arg(long)]
        label: String,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// Exclusion radius (m, default 25000).
        #[arg(long, default_value_t = 25_000.0)]
        radius: f64,
    },

    /// Record a hazard zone (gun tower / field) into local atlas.json.
    AddHazard {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID.
        #[arg(long)]
        system: u64,
        /// Short label for the hazard zone.
        #[arg(long)]
        label: String,
        /// X coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        x: f64,
        /// Y coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        y: f64,
        /// Z coordinate (m).
        #[arg(long, allow_hyphen_values = true)]
        z: f64,
        /// Exclusion radius (m, default 250000).
        #[arg(long, default_value_t = 250_000.0)]
        radius: f64,
    },

    /// Remove all cached entries for one solar system from local atlas.json.
    ClearSystem {
        /// Path to atlas.json.
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Solar system ID to remove.
        #[arg(long)]
        system: u64,
    },
}

#[derive(Subcommand)]
enum DaemonCommand {
    /// Run the long-running guard + live stack.toml daemon with automatic client reconnect.
    Run {
        /// Path to the stack.toml manifest to watch for hot-added missions.
        #[arg(long, default_value = "stack.toml")]
        stack: PathBuf,
        /// Control file path watched for clean `gmind daemon stop` requests.
        #[arg(long)]
        control: Option<PathBuf>,
        /// Status JSON file path written periodically for `gmind daemon status`.
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional local atlas.json path (defaults to GMIND_ATLAS or user config atlas.json).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Optional local overlay.toml path (watched for mtime hot-reloads; defaults to GMIND_OVERLAY or user config overlay.toml).
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Optional local `ghost.duel_policy.v1` JSON policy file (hot-reloaded on mtime change), by which
        /// `when_attacked = "defend"` in the overlay fights back. gmind defends itself by none that is past its
        /// `valid_until_utc` or names none.
        #[arg(long = "duel-policy")]
        duel_policy: Option<PathBuf>,
        /// External JSON plugin hook as EVENT=CMD (repeatable, e.g. contact_open=/path/to/alert.sh).
        #[arg(long = "hook", value_name = "EVENT=CMD")]
        hooks: Vec<String>,
        /// Optional external local collision/octree detour hook (stdin DetourQuery JSON -> stdout DetourReply JSON).
        #[arg(long = "detour-hook", value_name = "CMD")]
        detour_hook: Option<String>,
        /// Timeout in milliseconds for each `--detour-hook` query (default 1500 ms).
        #[arg(long = "detour-hook-timeout-ms", default_value_t = 1500)]
        detour_hook_timeout_ms: u64,
        /// Stop the client from drawing the game world, once each time it has started, which saves one or two processor
        /// cores where only programs play. Needs the `ui` scope; a refusal is only logged.
        #[arg(long = "render-off")]
        render_off: bool,
        /// Dead-man silence timeout in seconds (default 20 s; 0 disables): if the owner loop or
        /// watch.ndjson goes silent for this long, Pipe 2 proactively releases the writer lease
        /// and launches `--fallback-cmd` so a standby guard can take over with no gap.
        #[arg(long = "deadman-timeout-s", default_value_t = DEFAULT_DEADMAN_TIMEOUT_S)]
        deadman_timeout_s: u64,
        /// Optional fallback guard command spawned detached when the dead-man switch trips or the
        /// daemon exits unexpectedly (never invoked on clean `daemon stop` or `daemon swap`).
        #[arg(long = "fallback-cmd", value_name = "CMD")]
        fallback_cmd: Option<String>,
        /// Optional command invoked when the game client pipe remains unreachable beyond
        /// `--client-exit-after-s` (e.g. a cross-platform client relaunch script; 120 s cooldown).
        #[arg(long = "on-client-exit", value_name = "CMD")]
        on_client_exit: Option<String>,
        /// Continuous pipe-loss window in seconds before invoking `--on-client-exit` (default 15 s).
        #[arg(long = "client-exit-after-s", default_value_t = DEFAULT_CLIENT_EXIT_AFTER_S)]
        client_exit_after_s: u64,
        /// Stop in place on safety aborts instead of executing ghost-world escape.
        #[arg(long)]
        stop_only: bool,
        /// Do not auto-resume recoverable heat/strain escapes.
        #[arg(long)]
        no_auto_resume: bool,
        /// Optional watch.ndjson telemetry log path.
        #[arg(long)]
        log: Option<PathBuf>,
    },

    /// Run a 100% read-only shadow observer (Pipe 1 events + Pipe 2 staggered 1 Hz polls, zero
    /// writer lease) writing watch.ndjson v1 + psf_snapshot / psf_calibration side-by-side.
    Shadow {
        /// Output watch.ndjson path for shadow telemetry and psf_snapshot records.
        #[arg(long)]
        log: PathBuf,
        /// Optional local atlas.json path (defaults to GMIND_ATLAS or user config atlas.json).
        #[arg(long)]
        atlas: Option<PathBuf>,
        /// Optional local overlay.toml path (watched for mtime hot-reloads; defaults to GMIND_OVERLAY or user config overlay.toml).
        #[arg(long)]
        overlay: Option<PathBuf>,
        /// Optional duration limit in seconds (omit to run until interrupted or daemon stop).
        #[arg(long)]
        duration: Option<u64>,
        /// Optional control file watched for clean `gmind daemon stop`.
        #[arg(long)]
        control: Option<PathBuf>,
        /// Output final shadow summary as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Request a running `gmind daemon run` process to stop cleanly (cancels/skips crafting).
    Stop {
        /// Control file path (defaults to GMIND_DAEMON_DIR/daemon.control.json).
        #[arg(long)]
        control: Option<PathBuf>,
        /// Optional human reason recorded in the stop request.
        #[arg(long, default_value = "requested via gmind daemon stop")]
        reason: String,
    },

    /// Request a graceful binary-swap handoff: waits until P0 safety is nominal and no intent is
    /// in flight, flushes `daemon_state.json`, releases the lease, and exits 0 so the binary can
    /// be replaced and relaunched without losing state.
    ///
    /// Pass `--replace <NEW_BIN>` to put a new program in the place of the running one (which stays beside it as
    /// `<target>.bak`), wait for the daemon's exit, and relaunch with the recorded launch arguments; add `--verify`
    /// to run a read-only live shadow + wire-replay pre-check before touching the running daemon. Whenever that
    /// fails, the old daemon flies on or is started again.
    Swap {
        /// Control file path (defaults to GMIND_DAEMON_DIR/daemon.control.json).
        #[arg(long)]
        control: Option<PathBuf>,
        /// Status file path (defaults to GMIND_DAEMON_DIR/daemon.status.json, or sibling of --control).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional reason recorded in the swap request.
        #[arg(long, default_value = "binary swap requested via gmind daemon swap")]
        reason: String,
        /// Block until the daemon reaches `ready_for_swap` and exits (implied by `--replace`).
        #[arg(long)]
        wait: bool,
        /// Staged new `gmind` binary to atomically install.
        #[arg(long, value_name = "PATH")]
        replace: Option<PathBuf>,
        /// Explicit destination executable path to overwrite (defaults to daemon's recorded exe_path).
        #[arg(long, value_name = "PATH")]
        target: Option<PathBuf>,
        /// Run a read-only shadow + wire-replay pre-check with `--replace` before stopping the live daemon.
        #[arg(long)]
        verify: bool,
        /// Duration (seconds) of the `--verify` read-only shadow pre-check (default 4 s).
        #[arg(long = "verify-duration-s", default_value_t = 4)]
        verify_duration_s: u64,
        /// Maximum seconds to wait for `ready_for_swap` and process exit, and then for the new daemon to look at the game
        /// (default 60 s).
        #[arg(long = "timeout-s", default_value_t = 60)]
        timeout_s: u64,
        /// Replace the binary on disk without relaunching the daemon.
        #[arg(long = "no-relaunch")]
        no_relaunch: bool,
        /// Output structured JSON swap report.
        #[arg(long)]
        json: bool,
    },

    /// Emergency park-now command: preempts all missions on a running `gmind daemon run`,
    /// flies to the nearest certified shade, and holds stationary there until cleared or stopped.
    Park {
        /// Control file path (defaults to GMIND_DAEMON_DIR/daemon.control.json).
        #[arg(long)]
        control: Option<PathBuf>,
        /// Reason recorded in the park request.
        #[arg(long, default_value = "emergency park requested via gmind daemon park")]
        reason: String,
        /// Clear an active park-in-shade hold so stacked missions may resume.
        #[arg(long)]
        clear: bool,
    },

    /// Show the latest status snapshot written by `gmind daemon run`.
    Status {
        /// Status file path (defaults to GMIND_DAEMON_DIR/daemon.status.json).
        #[arg(long)]
        status: Option<PathBuf>,
        /// Optional watch.ndjson path whose mtime is checked when `--max-stale-s` is set.
        #[arg(long)]
        log: Option<PathBuf>,
        /// Dead-man health gate (seconds): exit 0 only when the daemon is active and both status
        /// and `--log` (if given) were updated within this many seconds; exit 1 otherwise.
        #[arg(long = "max-stale-s")]
        max_stale_s: Option<u64>,
        /// Output JSON.
        #[arg(long)]
        json: bool,
    },
}

fn main() {
    // Run on a dedicated 8 MiB stack so debug builds of clap's multi-subcommand parser and
    // async mission runner never overflow Windows' 1 MiB default main-thread stack.
    let result = std::thread::Builder::new()
        .name("gmind-main".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(run)
        .and_then(|h| h.join().map_err(|_| std::io::Error::other("gmind main thread panicked")));

    match result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            eprintln!("error: {err:#}");
            std::process::exit(1);
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        // Offline commands run synchronously with zero async stack overhead.
        Command::Instances { all, json: as_json } => cmd_instances(all, as_json),
        Command::Steps {
            executable_only,
            schema,
            json: as_json,
        } => cmd_steps(executable_only, schema, as_json),
        Command::Lint {
            mission,
            params,
            strict,
            json: as_json,
        } => cmd_lint(&mission, &params, strict, as_json),
        Command::Fmt { mission } => cmd_fmt(&mission),
        Command::Hash { mission, params } => cmd_hash(&mission, &params),
        Command::Explain(missions) => cmd_explain(&missions),
        Command::Keygen { name, role, out } => cmd_keygen(&name, &role, &out),
        Command::Sign {
            mission,
            key,
            signer,
            out,
        } => cmd_sign(&mission, &key, signer, out.as_deref()),
        Command::Verify {
            mission,
            roster,
            json: as_json,
        } => cmd_verify(&mission, roster.as_deref(), as_json),
        Command::Diff {
            old_mission,
            new_mission,
            params,
            json: as_json,
        } => cmd_diff(&old_mission, &new_mission, &params, as_json),
        Command::Apply(_) => bail!("`gmind apply` is now `gmind run`, which flies a saved plan too"),
        Command::Stack { action } => cmd_stack(action),
        Command::Roster { action } => cmd_roster(action),
        Command::Pack { action } => cmd_pack(action),
        Command::Overlay { action } => cmd_overlay(action),
        Command::Atlas { action } => cmd_atlas(action),
        Command::Daemon {
            action: DaemonCommand::Stop { control, reason },
        } => cmd_daemon_stop(control.as_deref(), &reason),
        Command::Daemon {
            action:
                DaemonCommand::Swap {
                    control,
                    status,
                    reason,
                    wait,
                    replace,
                    target,
                    verify,
                    verify_duration_s,
                    timeout_s,
                    no_relaunch,
                    json,
                },
        } => cmd_daemon_swap(
            &cli.program,
            cli.character.as_deref(),
            cli.pid,
            control.as_deref(),
            status.as_deref(),
            &reason,
            wait,
            replace,
            target,
            verify,
            verify_duration_s,
            timeout_s,
            no_relaunch,
            json,
        ),
        Command::Daemon {
            action:
                DaemonCommand::Park {
                    control,
                    reason,
                    clear,
                },
        } => cmd_daemon_park(control.as_deref(), &reason, clear),
        Command::Daemon {
            action:
                DaemonCommand::Status {
                    status,
                    log,
                    max_stale_s,
                    json: as_json,
                },
        } => cmd_daemon_status(status.as_deref(), log.as_deref(), max_stale_s, as_json),
        Command::Update {
            edge,
            check,
            force,
            out,
            target,
            control,
            status,
            verify,
            no_relaunch,
            repo,
            json,
        } => cmd_update(
            &cli.program,
            cli.character.as_deref(),
            cli.pid,
            edge,
            check,
            force,
            out.as_deref(),
            target,
            control.as_deref(),
            status.as_deref(),
            verify,
            no_relaunch,
            &repo,
            json,
        ),
        Command::Replay {
            logs,
            wire,
            catalog,
            overlay,
            duel_policy,
            self_character_id,
            src,
            limit,
            thermal,
            checkpoint,
            full,
            stats,
            audit_json,
            ghostd_only,
            out,
            zero_diff,
            json: as_json,
        } => cmd_replay(
            &logs,
            wire,
            catalog.as_deref(),
            overlay.as_deref(),
            duel_policy.as_deref(),
            self_character_id,
            src.as_deref(),
            limit,
            thermal,
            checkpoint.as_deref(),
            full,
            stats,
            audit_json,
            ghostd_only,
            out.as_deref(),
            zero_diff,
            as_json,
        ),

        Command::When {
            log,
            raider_within,
            player_within,
            hold,
            nothing_cut_for,
            first_cut,
            in_system,
            mission_done,
            mission,
            within,
            repeat,
            tell,
        } => {
            let ships = raider_within.map(|km| Condition::RaiderWithin { km });
            let conditions = ships
                .into_iter()
                .chain(player_within.map(|km| Condition::PlayerWithin { km }))
                .chain(hold.into_iter().map(|(item, amount)| Condition::Hold { item, amount }))
                .chain(nothing_cut_for.map(|minutes| Condition::NothingCutFor { minutes }))
                .chain(first_cut.then_some(Condition::FirstCut))
                .chain(in_system.map(|system| Condition::InSystem { system }))
                .chain(mission_done.then_some(Condition::MissionDone))
                .collect();
            cmd_when(&log, When::new(conditions, repeat, mission), within, tell.as_deref())
        }

        // Online async commands run on this thread, which has a stack for debug builds (see `main`). The workers
        // are left to the connections and timers, so a daemon's watchdog goes on while its loop is held up.
        other => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("building async runtime")?;
            let program = cli.program;
            let character = cli.character;
            let pid = cli.pid;
            rt.block_on(async move {
                rt_dispatch(program, character, pid, other).await
            })
        }
    }
}

async fn rt_dispatch(
    program: String,
    character: Option<String>,
    pid: Option<u64>,
    command: Command,
) -> Result<()> {
    match command {
        #[cfg(feature = "comms")]
        Command::Comms { action } => cmd_comms(action).await,
        #[cfg(feature = "comms")]
        Command::Public { action } => public::run(action).await,
        Command::Doctor {
            probe_live,
            json: as_json,
        } => cmd_doctor(&program, character.as_deref(), pid, probe_live, as_json).await,
        Command::Pair { scopes } => {
            cmd_pair(&program, character.as_deref(), pid, scopes.as_deref()).await
        }
        Command::Status { json: as_json } => {
            cmd_status(&program, character.as_deref(), pid, as_json).await
        }
        Command::Events {
            filter,
            limit,
            json: as_json,
        } => {
            cmd_events(
                &program,
                character.as_deref(),
                pid,
                filter.as_deref(),
                limit,
                as_json,
            )
            .await
        }
        Command::Catalog {
            filter,
            json: as_json,
        } => {
            cmd_catalog(&program, character.as_deref(), pid, filter.as_deref(), as_json).await
        }
        Command::Render { max_s, command } => {
            let longest = Duration::from_secs(max_s);
            render::draw_for_a_while(&program, character.as_deref(), pid, longest, &command).await
        }
        Command::Call {
            command,
            arguments,
            claim,
        } => {
            cmd_call(
                &program,
                character.as_deref(),
                pid,
                &command,
                &arguments,
                claim,
            )
            .await
        }
        Command::Plan {
            missions,
            diff_against,
            out,
            json: as_json,
        } => {
            cmd_plan(
                &program,
                character.as_deref(),
                pid,
                &missions,
                diff_against.as_deref(),
                out.as_deref(),
                as_json,
            )
            .await
        }
        Command::Daemon {
            action:
                DaemonCommand::Shadow {
                    log,
                    atlas,
                    overlay,
                    duration,
                    control,
                    json: as_json,
                },
        } => {
            cmd_daemon_shadow(
                &program,
                character.as_deref(),
                pid,
                &log,
                atlas,
                overlay,
                duration,
                control,
                as_json,
            )
            .await
        }
        Command::Daemon {
            action:
                DaemonCommand::Run {
                    stack,
                    control,
                    status,
                    atlas,
                    overlay,
                    duel_policy,
                    hooks,
                    detour_hook,
                    detour_hook_timeout_ms,
                    render_off,
                    deadman_timeout_s,
                    fallback_cmd,
                    on_client_exit,
                    client_exit_after_s,
                    stop_only,
                    no_auto_resume,
                    log,
                },
        } => {
            cmd_daemon_run(
                &program,
                character.as_deref(),
                pid,
                stack,
                control,
                status,
                atlas,
                overlay,
                duel_policy,
                &hooks,
                detour_hook.as_deref(),
                detour_hook_timeout_ms,
                render_off,
                deadman_timeout_s,
                fallback_cmd.as_deref(),
                on_client_exit.as_deref(),
                client_exit_after_s,
                stop_only,
                no_auto_resume,
                log.as_deref(),
            )
            .await
        }
        Command::Run {
            missions,
            dry_run,
            allow_raw_call,
            stop_only,
            no_auto_resume,
            log,
            json: as_json,
        } => {
            let options = RunOptions {
                dry_run,
                allow_raw_call,
                auto_escape: !stop_only,
                auto_resume: !no_auto_resume,
                tell: (!as_json).then_some(|line| eprintln!("{line}")),
                ..default_options()?
            };
            cmd_run(&program, character.as_deref(), pid, &missions, options, log.as_deref(), as_json).await
        }
        _ => unreachable!("offline commands are handled synchronously"),
    }
}

fn cmd_instances(show_all: bool, as_json: bool) -> Result<()> {
    let dir = registry_dir()?;
    let scanned = scan_registry()?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    let visible: Vec<_> = scanned
        .iter()
        .filter(|e| show_all || e.status == InstanceStatus::Live)
        .collect();
    let skipped = scanned.len().saturating_sub(visible.len());

    if as_json {
        let rows: Vec<Value> = visible
            .iter()
            .map(|entry| {
                let inst = &entry.instance;
                let status = match entry.status {
                    InstanceStatus::Live => "live".to_owned(),
                    InstanceStatus::DeadProcess => "dead_process".to_owned(),
                    InstanceStatus::StaleHeartbeat { age_s } => {
                        format!("stale_heartbeat ({age_s:.1}s)")
                    }
                };
                json!({
                    "instance_id": inst.instance_id,
                    "pid": inst.pid,
                    "status": status,
                    "character_name": inst.character_name,
                    "character_id": inst.character_id,
                    "solar_system_id": inst.solar_system_id,
                    "ship_item_id": inst.ship_item_id,
                    "endpoint": inst.endpoint.to_string(),
                    "heartbeat_age_s": inst.heartbeat.map(|hb| ((now - hb).max(0.0) * 10.0).round() / 10.0),
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "registry_dir": dir.display().to_string(),
                "instances": rows,
                "skipped_stale_or_dead": skipped,
            }))?
        );
        return Ok(());
    }

    println!("Registry: {}", dir.display());
    if visible.is_empty() {
        println!("No running EVE Frontier clients found.");
        if skipped > 0 {
            println!(
                "({skipped} stale or dead registry entry/entries hidden; pass --all to inspect.)"
            );
        }
        println!("Start the game and enable Settings -> GHOST PROTOCOL -> Allow external programs.");
        return Ok(());
    }
    for entry in &visible {
        let inst = &entry.instance;
        let character = inst.character_name.as_deref().unwrap_or("<no character>");
        let age = inst
            .heartbeat
            .map(|hb| format!("{:.1}s ago", (now - hb).max(0.0)))
            .unwrap_or_else(|| "unknown".into());
        let state = match entry.status {
            InstanceStatus::Live => "live".to_owned(),
            InstanceStatus::DeadProcess => "DEAD PID".to_owned(),
            InstanceStatus::StaleHeartbeat { age_s } => format!("STALE ({age_s:.0}s)"),
        };
        println!(
            "- [{state}] {character} (pid {}, heartbeat {age}, endpoint {})",
            inst.pid, inst.endpoint
        );
    }
    if skipped > 0 {
        println!("({skipped} stale or dead entry/entries skipped; pass --all to inspect.)");
    }
    Ok(())
}

async fn cmd_doctor(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    probe_live: bool,
    as_json: bool,
) -> Result<()> {
    let mut checks: Vec<Value> = Vec::new();
    let mut probe_report: Option<gmind_mission::LiveWireProbeReport> = None;
    let mut record_check = |name: &str, status: &str, detail: String| {
        if !as_json {
            println!("[{status:<4}] {name}: {detail}");
        }
        checks.push(json!({"check": name, "status": status, "detail": detail}));
    };

    record_check("version", "PASS", gmind_mission::BUILD_VERSION.to_owned());

    record_check(
        "platform",
        "PASS",
        format!("{} / {}", std::env::consts::OS, std::env::consts::ARCH),
    );

    let root = match app_root() {
        Ok(p) => {
            let exists = p.exists();
            record_check(
                "app_root",
                if exists { "PASS" } else { "WARN" },
                format!(
                    "{} ({})",
                    p.display(),
                    if exists { "exists" } else { "not created yet by EVE Frontier" }
                ),
            );
            Some(p)
        }
        Err(err) => {
            record_check("app_root", "FAIL", format!("{err:#}"));
            None
        }
    };

    let reg_dir = root.as_ref().map(|r| r.join("registry"));
    let mut live_instances: Vec<Instance> = Vec::new();
    if let Some(ref dir) = reg_dir {
        if !dir.exists() {
            record_check(
                "registry",
                "WARN",
                format!(
                    "{} missing; start EVE Frontier and enable Settings -> GHOST PROTOCOL -> Allow external programs",
                    dir.display()
                ),
            );
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = std::fs::symlink_metadata(dir) {
                    if meta.file_type().is_symlink() {
                        record_check(
                            "registry_perms",
                            "FAIL",
                            format!("{} is a symlink (game refuses symlinked registry dirs)", dir.display()),
                        );
                    } else {
                        let mode = meta.permissions().mode() & 0o777;
                        if (mode & 0o077) != 0 {
                            record_check(
                                "registry_perms",
                                "WARN",
                                format!("{} mode is {mode:04o} (expected 0700)", dir.display()),
                            );
                        } else {
                            record_check(
                                "registry_perms",
                                "PASS",
                                format!("{} mode {mode:04o}", dir.display()),
                            );
                        }
                    }
                }
            }

            match scan_registry() {
                Ok(entries) => {
                    let mut stale_or_dead = 0usize;
                    for e in entries {
                        if e.status == InstanceStatus::Live {
                            live_instances.push(e.instance);
                        } else {
                            stale_or_dead += 1;
                        }
                    }
                    if live_instances.is_empty() {
                        record_check(
                            "instances",
                            "WARN",
                            format!(
                                "0 live game clients ({stale_or_dead} stale/dead entry/entries); run `gmind instances --all`"
                            ),
                        );
                    } else {
                        record_check(
                            "instances",
                            "PASS",
                            format!(
                                "{} live game client(s), {stale_or_dead} stale/dead",
                                live_instances.len()
                            ),
                        );
                    }
                }
                Err(err) => record_check("instances", "FAIL", format!("{err:#}")),
            }
        }
    }

    if let Ok(tdir) = default_token_dir() {
        record_check(
            "token_dir",
            "PASS",
            format!(
                "{} ({})",
                tdir.display(),
                if tdir.exists() { "exists" } else { "will be created on `gmind pair`" }
            ),
        );
    }

    if let Ok(selected) = select_instance(&live_instances, character, pid) {
        if let Endpoint::UnixSocket(ref sock) = selected.endpoint {
            if sock.exists() {
                record_check("endpoint", "PASS", format!("socket {} exists", sock.display()));
            } else {
                record_check(
                    "endpoint",
                    "FAIL",
                    format!("socket {} is missing on disk", sock.display()),
                );
            }
        } else {
            record_check("endpoint", "PASS", format!("pipe {}", selected.endpoint));
        }

        match Client::connect(selected).await {
            Ok(mut client) => {
                record_check("handshake", "PASS", "protocol 1 handshake succeeded".into());
                match client.ping().await {
                    Ok(pong) => record_check("ping", "PASS", format!("reply: {pong}")),
                    Err(err) => record_check("ping", "FAIL", format!("{err:#}")),
                }
                let want_char = character.or(selected.character_name.as_deref());
                match load_token(program, want_char) {
                    Ok(token_rec) => {
                        record_check(
                            "token",
                            "PASS",
                            format!(
                                "loaded token for \"{}\" / \"{}\" (scopes: {})",
                                token_rec.program,
                                token_rec.character,
                                token_rec.scopes.join(", ")
                            ),
                        );
                        client.login_record(&token_rec);
                        match client.call("get_temperature", json!({})).await {
                            Ok(temp) => {
                                record_check(
                                    "auth_read",
                                    "PASS",
                                    format!(
                                        "authenticated get_temperature ok (external {:.1} K)",
                                        temp["external"].as_f64().unwrap_or(0.0)
                                    ),
                                );
                                if probe_live {
                                    let rep = probe_live_wire_schema(&mut client).await;
                                    for c in &rep.checks {
                                        record_check(
                                            &format!("wire/{}", c.endpoint),
                                            &c.status,
                                            c.detail.clone(),
                                        );
                                    }
                                    probe_report = Some(rep);
                                }
                            }
                            Err(err) => record_check(
                                "auth_read",
                                "FAIL",
                                format!("authenticated call failed: {err:#} (re-run `gmind pair`)"),
                            ),
                        }
                    }
                    Err(err) => record_check("token", "WARN", format!("{err:#}")),
                }
            }
            Err(err) => record_check("handshake", "FAIL", format!("{err:#}")),
        }
    }

    if as_json {
        let mut payload = json!({"checks": checks});
        if let Some(ref rep) = probe_report {
            payload["wire_probe"] = serde_json::to_value(rep)?;
        }
        println!("{}", serde_json::to_string_pretty(&payload)?);
    }
    if probe_live {
        match probe_report {
            Some(ref rep) if !rep.ok => {
                bail!(
                    "live wire-schema probe detected {} failure(s) and {} warning(s)",
                    rep.fail_count,
                    rep.warn_count
                );
            }
            None => {
                bail!("--probe-live requested but no authenticated live game client was reachable");
            }
            Some(_) => {}
        }
    }
    Ok(())
}

async fn cmd_events(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    filter: Option<&str>,
    limit: usize,
    as_json: bool,
) -> Result<()> {
    let (_inst, client) = connect_authenticated(program, character, pid).await?;
    let wanted = filter.map(|raw| {
        raw.split(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
    });
    let (accepted, mut rx) = client.into_events(wanted).await?;
    if !as_json {
        eprintln!(
            "Subscribed to {} event stream(s): {}",
            accepted.len(),
            if accepted.is_empty() {
                "<default>".to_owned()
            } else {
                accepted.join(", ")
            }
        );
    }
    let mut seen = 0usize;
    while let Some(event) = rx.recv().await {
        if as_json {
            println!("{event}");
        } else {
            let name = event["params"]["event"]
                .as_str()
                .or_else(|| event["method"].as_str())
                .unwrap_or("event");
            println!("{name}: {}", event["params"]);
        }
        seen += 1;
        if limit > 0 && seen >= limit {
            break;
        }
    }
    Ok(())
}

fn cmd_steps(executable_only: bool, schema: bool, as_json: bool) -> Result<()> {
    if schema {
        println!("{}", serde_json::to_string_pretty(&mission_json_schema())?);
        return Ok(());
    }
    let rows: Vec<_> = STEP_DOCS
        .iter()
        .filter(|d| !executable_only || d.executable)
        .collect();
    if as_json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    for row in rows {
        let mode = if row.executable { "run+lint" } else { "lint    " };
        println!("{:<18} [{}]  fields: {}", row.kind, mode, row.fields);
        println!("                           {}", row.summary);
    }
    Ok(())
}

async fn cmd_pair(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    scopes_arg: Option<&str>,
) -> Result<()> {
    let list = instances()?;
    let inst = select_instance(&list, character, pid)?;
    let target_character = character
        .map(str::to_owned)
        .or_else(|| inst.character_name.clone())
        .context("no character is currently in session in that game client; log into a character first")?;

    let owned_scopes: Vec<String> = match scopes_arg {
        Some(raw) => raw
            .split(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect(),
        None => DEFAULT_SCOPES.iter().map(|s| (*s).to_owned()).collect(),
    };
    let scope_refs: Vec<&str> = owned_scopes.iter().map(String::as_str).collect();

    println!(
        "Requesting pairing for program \"{program}\" on character \"{target_character}\" with scopes [{}]...",
        scope_refs.join(", ")
    );
    println!("Accept the pairing prompt inside EVE Frontier (it expires in 60 seconds).");

    let mut client = Client::connect(inst).await?;
    let record = client
        .pair(program, &target_character, &scope_refs)
        .await
        .context("pairing failed")?;
    let saved_path = save_token(&record)?;

    println!(
        "Paired \"{}\" with character \"{}\" (scopes: {}).",
        record.program,
        record.character,
        record.scopes.join(", ")
    );
    println!("Token saved privately to {}", saved_path.display());
    Ok(())
}

async fn connect_authenticated(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
) -> Result<(Instance, Client)> {
    let list = instances()?;
    let inst = select_instance(&list, character, pid)?.clone();
    let want_char = character.or(inst.character_name.as_deref());
    let record = load_token(program, want_char)?;
    let mut client = Client::connect(&inst).await?;
    client.login_record(&record);
    client.lend_through(lease_file(&record)?);
    Ok((inst, client))
}

/// What a command that plans or flies missions goes by: the pilot's overlay, what is known of the map, and gmind comms.
fn default_options() -> Result<RunOptions> {
    let wreck_table = default_atlas_path().ok().map(|atlas| wreck_table_beside(&atlas));
    let (atlas, messenger) = (load_default_atlas().ok(), messenger());
    Ok(RunOptions { atlas, wreck_table, messenger, ..RunOptions::by(load_default_overlay()?) })
}

/// gmind comms for the steps that agree on something with another ship, where this machine has a key for it.
#[cfg(feature = "comms")]
fn messenger() -> Option<Arc<dyn gmind_mission::spar::Messenger>> {
    let (config, roster) = comms_files(None, None).ok()?;
    config.exists().then(|| Arc::new(Comms { config, roster }) as Arc<dyn gmind_mission::spar::Messenger>)
}

#[cfg(not(feature = "comms"))]
fn messenger() -> Option<Arc<dyn gmind_mission::spar::Messenger>> {
    None
}

/// The messages of gmind comms with the peers on the roster: what they signed with their keys.
#[cfg(feature = "comms")]
struct Comms {
    config: PathBuf,
    roster: PathBuf,
}

#[cfg(feature = "comms")]
impl gmind_mission::spar::Messenger for Comms {
    fn send<'a>(&'a self, to: &'a str, body: &'a str) -> gmind_mission::spar::Answer<'a, ()> {
        Box::pin(async move {
            gmind_comms::send_message(&self.config, &self.roster, Some(to), false, body, None, None).await?;
            Ok(())
        })
    }

    fn received<'a>(&'a self, from: &'a str, since_s: u64) -> gmind_mission::spar::Answer<'a, Vec<gmind_mission::spar::Received>> {
        Box::pin(async move {
            let now_s = self.now_s() as u64;
            let opts = gmind_comms::InboxQueryOptions {
                sync_first: true,
                unread_only: false,
                since_secs: Some(now_s.saturating_sub(since_s)),
                from_alias: Some(from.to_owned()),
                limit: None,
            };
            let inbox = gmind_comms::read_inbox(&self.config, &self.roster, &opts).await?;
            let signed = inbox.records.into_iter().filter(|record| {
                record.sender_verified
                    && record.direction == gmind_comms::MessageDirection::In
                    && record.alias.eq_ignore_ascii_case(from)
                    && record.created_at >= since_s
            });
            let received = signed.map(|record| gmind_mission::spar::Received { sent_s: record.created_at, body: record.untrusted_body });
            Ok(received.collect())
        })
    }

    fn now_s(&self) -> f64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64())
    }
}

/// Has `flight` fly the ship on the connections that the daemon uses too, and gives the lease back afterwards.
async fn fly(
    connected: (Instance, Client),
    options: RunOptions,
    log_path: Option<&Path>,
    flight: impl AsyncFnOnce(&mut LoggingClient<Client>, &RunOptions) -> Result<RunReport>,
) -> Result<RunReport> {
    let log = log_path.map(|path| LogSink::spawn(path, "gmind-run")).transpose()?;
    let claims = !options.dry_run;
    let mut flown = Connections::open(connected, "gmind-cli", claims, log.clone(), DeadMan::default()).await?;
    let (signals, heartbeat) = (Some(Arc::clone(&flown.signals)), Arc::clone(&flown.heartbeat));
    let mut options = RunOptions { log, signals, heartbeat, ..options };
    options.limits.self_character_id = flown.character_id;
    let ended = flown.heartbeat.beat_while(flight(&mut flown.client, &options)).await;
    flown.close().await;
    ended
}

/// Prints what has come of a flight of the missions in `files`.
fn print_run(files: &[PathBuf], report: &RunReport) {
    let ended = match (report.dry_run, report.failed.is_empty()) {
        (true, _) => "DRY RUN",
        (false, true) => "COMPLETED",
        (false, false) => "ENDED",
    };
    let files: Vec<_> = files.iter().map(|file| file.display().to_string()).collect();
    println!("{ended}: {}", files.join(", "));
    for change in &report.hot_reloads {
        println!("  Mission \"{}\" {}: {}", change.mission_id, change.kind, change.detail);
    }
    let is_one = report.missions.len() == 1 && report.hot_reloads.is_empty();
    for done in &report.steps {
        let whose = if is_one { String::new() } else { format!("{}: ", done.mission) };
        let detail = if done.detail.is_null() { String::new() } else { format!(" {}", done.detail) };
        println!("  [{}] {whose}{} -> {}{detail}", done.index, done.step, done.status);
    }
    if report.escapes > 0 {
        println!("The ship had to escape {} time(s) on the way.", report.escapes);
    }
}

/// Waits for a new sign of life from a running game client, for at most `longest`.
async fn wait_for_client(longest: std::time::Duration) {
    let signs = || {
        let running = instances().unwrap_or_default();
        running.iter().map(|i| (i.pid, i.heartbeat.map(f64::to_bits))).collect::<Vec<_>>()
    };
    let before = signs();
    let give_up = std::time::Instant::now() + longest;
    while std::time::Instant::now() < give_up {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        let now = signs();
        if !now.is_empty() && now != before {
            return;
        }
    }
}

/// To whom the owner shows the ship, and until when. Nobody sees it while the files that say so cannot be read.
#[cfg(feature = "comms")]
fn shown_to() -> Vec<String> {
    let viewers = comms_files(None, None).and_then(|(config, roster)| gmind_comms::ship_viewers(&config, &roster));
    match viewers {
        Ok(viewers) => viewers.iter().map(ToString::to_string).collect(),
        Err(err) => vec![format!("nobody ({err:#})")],
    }
}

#[cfg(not(feature = "comms"))]
fn shown_to() -> Vec<String> {
    Vec::new()
}

async fn cmd_status(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    as_json: bool,
) -> Result<()> {
    let (inst, mut client) = connect_authenticated(program, character, pid).await?;
    let limits = load_default_overlay()?.tighten_limits(SafetyLimits {
        self_character_id: inst.character_id,
        ..SafetyLimits::default()
    });
    let snap = read_safety_snapshot(&mut client, &limits).await?;
    let modules = client
        .call("list_modules", json!({}))
        .await
        .unwrap_or_else(|_| json!({"modules": []}));
    let verdict = evaluate_preflight(&snap, &limits);
    let shown_to = shown_to();

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "character": inst.character_name,
                "snapshot": snap,
                "preflight_safe": verdict.is_safe(),
                "preflight_reasons": verdict.reasons(),
                "warnings": snap.warnings(),
                "modules": modules["modules"],
                "shown_to": shown_to,
            }))?
        );
        return Ok(());
    }

    let shade_label = if snap.is_shaded(limits.sunlit_k) {
        "shaded"
    } else {
        "sunlit"
    };
    println!(
        "Character: {}",
        inst.character_name.as_deref().unwrap_or("<unknown>")
    );
    println!(
        "Ship: {} ({}), in_space={}, speed={:.1} m/s",
        snap.ship_name, snap.ship_type, snap.in_space, snap.speed
    );
    println!(
        "Temperature: external {:.1} K ({shade_label}), internal {:.1} K / overheat {:.1} K",
        snap.external_k, snap.internal_k, snap.overheat_at_k
    );
    println!(
        "Shell: {:.1} / {:.1} injuries",
        snap.shell_points, snap.shell_points_cap
    );
    println!(
        "Vitals: hull {:.0} (damage {:.0}), capacitor {:.1}/{:.1} MJ, fuel {}",
        snap.hull_hp,
        snap.hull_damage,
        snap.capacitor,
        snap.capacitor_capacity,
        snap.fuel.map_or("unknown".into(), |kg| format!("{kg:.1}"))
    );
    println!(
        "Threats: {} player(s) within {:.0} km, {} aggressor(s)",
        snap.nearby_players.len(),
        limits.player_clearance_m / 1000.0,
        snap.aggressors.len()
    );
    for (what, ships) in [("Friends", &snap.friends), ("NPC ships", &snap.npcs)] {
        if !ships.is_empty() {
            let ships = ships.iter().map(|ship| format!("{} at {:.1} km", ship.label(), ship.distance_m / 1000.0));
            println!("{what}: {}", ships.collect::<Vec<_>>().join(", "));
        }
    }
    if let Some(danger) = &snap.danger
        && !danger.attackers.is_empty()
    {
        println!("Risk: {}", danger.reason());
    }

    if let Some(arr) = modules["modules"].as_array()
        && !arr.is_empty()
    {
        let names: Vec<String> = arr
            .iter()
            .filter_map(|m| {
                let ty = m["type_name"].as_str()?;
                let state = if m["online"].as_bool().unwrap_or(false) {
                    "online"
                } else {
                    "offline"
                };
                Some(format!("{ty} ({state})"))
            })
            .collect();
        println!("Modules: {}", names.join(", "));
    }

    if !shown_to.is_empty() {
        println!("Shown to: {}", shown_to.join(", "));
    }
    for warning in snap.warnings() {
        println!("Warning: {warning}.");
    }
    match verdict {
        SafetyVerdict::Safe => println!("Preflight: SAFE"),
        SafetyVerdict::Refuse(reasons) => {
            println!("Preflight: REFUSED ({})", reasons.join("; "));
        }
    }
    Ok(())
}

async fn cmd_catalog(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    filter: Option<&str>,
    as_json: bool,
) -> Result<()> {
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    let catalog = client.catalog().await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&catalog)?);
        return Ok(());
    }
    let needle = filter.map(|f| f.to_ascii_lowercase());
    let mut count = 0usize;
    for cmd in catalog["commands"].as_array().into_iter().flatten() {
        let name = cmd["name"].as_str().unwrap_or("");
        let scope = cmd["scope"].as_str().unwrap_or("");
        if let Some(ref f) = needle
            && !name.to_ascii_lowercase().contains(f)
            && !scope.to_ascii_lowercase().contains(f)
        {
            continue;
        }
        println!("{name:<28} [{scope}]");
        count += 1;
    }
    println!("{count} command(s) listed.");
    Ok(())
}

async fn cmd_call(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    command: &str,
    arguments_raw: &str,
    claim: bool,
) -> Result<()> {
    let arguments: Value =
        serde_json::from_str(arguments_raw).context("parsing command arguments as JSON")?;
    let (_inst, mut client) = connect_authenticated(program, character, pid).await?;
    if claim {
        client.claim("gmind-cli", 60).await?;
    }
    let outcome = if goes_beside_flight(command) {
        client.call_beside_flight(command, arguments).await
    } else {
        client.call(command, arguments).await
    };
    if claim {
        let _ = client.release().await;
    }
    let result = outcome?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn parse_cli_params(raw: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for item in raw {
        let (k, v) = item
            .split_once('=')
            .with_context(|| format!("invalid --param \"{item}\"; expected KEY=VALUE"))?;
        map.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    Ok(map)
}

fn resolve_cli_mission(path: &Path) -> Result<PathBuf> {
    resolve_mission_path(&path.to_string_lossy(), None)
}

fn cmd_pack(action: PackCommand) -> Result<()> {
    match action {
        PackCommand::Import {
            source,
            name,
            dir,
            roster,
            json: as_json,
        } => {
            let base_dir = match dir {
                Some(d) => d,
                None => default_missions_dir()?,
            };
            let loaded_roster = match roster {
                Some(p) => Some(load_roster_from(&p)?),
                None => load_default_roster().ok(),
            };
            let report = import_pack(
                &source,
                name.as_deref(),
                &base_dir,
                loaded_roster.as_ref(),
            )?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            println!(
                "Imported pack \"{}\" ({}) into {} ({} file(s), {} mission(s))",
                report.pack,
                report.source_kind,
                report.destination.display(),
                report.files_imported,
                report.missions.len()
            );
            for m in &report.missions {
                let sig = match (m.signed, m.signature_valid) {
                    (false, _) => "unsigned",
                    (true, Some(true)) => "signed:VERIFIED",
                    (true, Some(false)) => "signed:UNVERIFIED",
                    (true, None) => "signed:no-roster",
                };
                println!(
                    "  {}  ({} step(s), strict_errors={}, {})",
                    m.short_name, m.step_count, m.strict_errors, sig
                );
            }
            if report.stack_found {
                println!("  note: pack includes a stack.toml");
            }
            if report.roster_found {
                println!("  note: pack includes a roster.toml");
            }
            if report.overlay_found {
                println!("  note: pack includes an overlay.toml (pass --overlay explicitly to use it)");
            }
            Ok(())
        }
        PackCommand::List {
            dir,
            roster,
            json: as_json,
        } => {
            let target = match dir {
                Some(d) => d,
                None => default_missions_dir()?,
            };
            let loaded_roster = match roster {
                Some(p) => Some(load_roster_from(&p)?),
                None => load_default_roster().ok(),
            };
            let entries = list_pack_missions(&target, loaded_roster.as_ref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
                return Ok(());
            }
            if entries.is_empty() {
                println!(
                    "No missions found in {} (import one with `gmind pack import <zip|dir|git-url>`).",
                    target.display()
                );
                return Ok(());
            }
            println!("Missions in {}:", target.display());
            for m in &entries {
                let title = m.name.as_deref().unwrap_or("");
                let sig = match (m.signed, m.signature_valid) {
                    (false, _) => "",
                    (true, Some(true)) => " [VERIFIED]",
                    (true, Some(false)) => " [UNVERIFIED]",
                    (true, None) => " [signed]",
                };
                if title.is_empty() {
                    println!(
                        "  {} ({} step(s), strict_errors={}){sig}",
                        m.short_name, m.step_count, m.strict_errors
                    );
                } else {
                    println!(
                        "  {} - {} ({} step(s), strict_errors={}){sig}",
                        m.short_name, title, m.step_count, m.strict_errors
                    );
                }
            }
            Ok(())
        }
    }
}

/// All that a lint has found, a line each.
fn findings(report: &LintReport) -> impl Iterator<Item = String> {
    let name = |severity| match severity {
        Severity::Error => "ERROR",
        Severity::Warning => "WARN",
    };
    report.diagnostics.iter().map(move |diag| format!("{} {diag}", name(diag.severity)))
}

fn cmd_lint(path: &Path, params_raw: &[String], strict: bool, as_json: bool) -> Result<()> {
    let resolved = resolve_cli_mission(path)?;
    let path = resolved.as_path();
    let params = parse_cli_params(params_raw)?;
    let report = match parse_mission_doc_file(path, &params) {
        Ok(mission) => lint_mission(&mission, LintOptions { strict }),
        Err(err) => {
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "file": path.display().to_string(),
                        "ok": false,
                        "diagnostics": [{
                            "severity": "error",
                            "code": "parse_error",
                            "message": format!("{err:#}"),
                        }],
                    }))?
                );
                std::process::exit(1);
            }
            return Err(err);
        }
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "file": path.display().to_string(),
                "ok": !report.has_errors(),
                "steps": report.steps.len(),
                "errors": report.error_count(),
                "warnings": report.warning_count(),
                "diagnostics": report.diagnostics,
            }))?
        );
    } else {
        findings(&report).for_each(|finding| println!("{finding}"));
        println!(
            "{}: {} step(s), {} error(s), {} warning(s)",
            path.display(),
            report.steps.len(),
            report.error_count(),
            report.warning_count()
        );
    }

    if report.has_errors() {
        bail!("mission lint failed with {} error(s)", report.error_count());
    }
    Ok(())
}

fn cmd_fmt(path: &Path) -> Result<()> {
    let path = resolve_cli_mission(path)?;
    let mission = parse_mission_doc_file(&path, &BTreeMap::new())?;
    print!("{}", format_mission_text(&mission)?);
    Ok(())
}

fn cmd_hash(path: &Path, params_raw: &[String]) -> Result<()> {
    let path = resolve_cli_mission(path)?;
    let params = parse_cli_params(params_raw)?;
    let mission = parse_mission_doc_file(&path, &params)?;
    println!("{}  {}", mission_sha256(&mission)?, path.display());
    Ok(())
}

/// Whose signature the text of a mission carries and whether it holds, if it carries one.
fn signature_state(raw: &str, roster: &TribeRoster) -> Option<String> {
    let (_, sig) = split_signed_mission_text(raw).ok()?;
    let sig = sig?;
    Some(match verify_signed_mission_text(raw, roster) {
        Ok(v) => format!("VERIFIED ({}, officer \"{}\" [{}], kid {})", v.alg, v.officer_name, v.officer_role, v.kid),
        Err(err) => format!("PRESENT BUT UNVERIFIED ({}, kid {}, reason: {err:#})", sig.alg, sig.kid),
    })
}

fn cmd_explain(missions: &MissionArgs) -> Result<()> {
    let (loaded, _) = missions.load()?;
    let overlay = load_default_overlay()?;
    if let [only] = &loaded[..] {
        println!("{}", explain_mission(&only.mission, &overlay)?);
    } else {
        print!("{}", explain_stack(&loaded, &overlay.routine_scopes)?);
    }
    let roster = load_default_roster().unwrap_or_default();
    for sm in &loaded {
        let file = sm.source.as_deref().context("the mission stands in no file")?;
        let raw = std::fs::read_to_string(file).with_context(|| format!("reading mission file {file}"))?;
        let whose = if loaded.len() == 1 { String::new() } else { format!(" of \"{}\"", sm.id) };
        if let Some(state) = signature_state(&raw, &roster) {
            println!("Signature{whose}: {state}");
        }
    }
    Ok(())
}

fn cmd_keygen(name: &str, role: &str, out: &Path) -> Result<()> {
    let kp = OfficerKeypair::generate(Some(name.to_owned()))?;
    kp.save_to_file(out)?;
    eprintln!(
        "Saved private {} keypair (kid {}) to {}",
        kp.alg,
        kp.kid,
        out.display()
    );
    eprintln!(
        "Keep {} private. Share this public roster entry with your tribe (for {}):",
        out.display(),
        default_roster_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "roster.toml".into())
    );
    print!("{}", kp.to_roster_toml_snippet(role));
    Ok(())
}

fn cmd_sign(
    mission_path: &Path,
    key_path: &Path,
    signer: Option<String>,
    out_path: Option<&Path>,
) -> Result<()> {
    let mission_path = resolve_cli_mission(mission_path)?;
    let mission_path = mission_path.as_path();
    let raw = std::fs::read_to_string(mission_path)
        .with_context(|| format!("reading mission file {}", mission_path.display()))?;
    let mission = parse_mission_doc_file(mission_path, &BTreeMap::new())?;
    let lint = lint_mission(&mission, LintOptions { strict: true });
    lint.refuse_errors().context("refusing to sign a mission that fails the strict lint")?;
    let kp = OfficerKeypair::load_from_file(key_path)?;
    let signed = kp.sign_mission_text(&raw, signer)?;
    if let Some(dest) = out_path {
        std::fs::write(dest, &signed)
            .with_context(|| format!("writing signed mission {}", dest.display()))?;
        println!(
            "Signed {} -> {} ({}, kid {})",
            mission_path.display(),
            dest.display(),
            kp.alg,
            kp.kid
        );
    } else {
        print!("{signed}");
    }
    Ok(())
}

fn cmd_verify(
    mission_path: &Path,
    roster_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let raw = if mission_path == Path::new("-") {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .context("reading signed mission from stdin")?;
        buf
    } else {
        let resolved = resolve_cli_mission(mission_path)?;
        std::fs::read_to_string(&resolved)
            .with_context(|| format!("reading signed mission {}", resolved.display()))?
    };

    let roster = match roster_path {
        Some(p) => load_roster_from(p)?,
        None => {
            let p = default_roster_path()?;
            if !p.exists() {
                bail!(
                    "tribe roster not found at {} (pass --roster FILE or set GMIND_ROSTER)",
                    p.display()
                );
            }
            load_roster_from(&p)?
        }
    };

    let res = verify_signed_mission_text(&raw, &roster)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    println!(
        "VERIFIED: {} (officer \"{}\" [{}], alg {}, kid {}, sha256 {})",
        res.mission_name.as_deref().unwrap_or("<unnamed>"),
        res.officer_name,
        res.officer_role,
        res.alg,
        res.kid,
        res.mission_sha256
    );
    Ok(())
}

async fn cmd_plan(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    missions: &MissionArgs,
    diff_against: Option<&Path>,
    out_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let mut options = default_options()?;
    let (loaded, _) = missions.load()?;
    // What is wrong with a mission is told even when the game does not run.
    vet(&loaded, true, &options)?;
    let baseline = |path: &Path| {
        let saved = saved_plan(path)?;
        saved.with_context(|| format!("{} holds no plan of `gmind plan --out`", path.display()))
    };
    let baseline = diff_against.map(baseline).transpose()?;
    let (inst, mut client) = connect_authenticated(program, character, pid).await?;
    options.limits.self_character_id = inst.character_id;
    options.tell = (!as_json).then_some(|line| eprintln!("{line}"));
    let plan = build_plan(&mut client, &loaded, &options).await?;
    let diff = baseline.map(|old| diff_plans(&old, &plan));

    if let Some(dest) = out_path {
        std::fs::write(dest, serde_json::to_string_pretty(&plan)?)
            .with_context(|| format!("writing plan file {}", dest.display()))?;
    }

    if as_json {
        if let Some(diff) = diff {
            println!("{}", serde_json::to_string_pretty(&json!({"plan": plan, "diff": diff}))?);
        } else {
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        return Ok(());
    }

    let ids: Vec<_> = plan.missions.iter().map(|mission| &mission.id[..]).collect();
    println!("PLAN OK: {} (plan sha256 {})", ids.join(", "), &plan.plan_sha256[..12]);
    println!("  Needed scopes: {}", plan.allow.scopes.join(", "));
    println!("  Needed actions: {}", plan.allow.actions.join(", "));
    for conflict in &plan.conflicts {
        println!("  {}", conflict.resolution);
    }
    for step in &plan.steps {
        let whose = match ids.len() {
            1 => String::new(),
            _ => format!("P{} {} ({}) ", step.priority, step.mission_id, step.lane),
        };
        println!("  [{}] {whose}{} -> {}", step.index, step.step.kind(), step.detail);
    }
    if let Some(diff) = diff {
        print!("{}", format_plan_diff(&diff));
    }
    if let Some(dest) = out_path {
        println!("Saved plan to {}. `gmind run {}` flies it.", dest.display(), dest.display());
    }
    Ok(())
}

/// The plan that `gmind plan --out` has saved to `file`. None when it holds something else.
fn saved_plan(file: &Path) -> Result<Option<ExecutionPlan>> {
    // Text from a pipe can be had only once, and is for whoever reads the mission.
    if !file.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    ExecutionPlan::parse(&text).with_context(|| format!("reading the plan in {}", file.display()))
}

fn cmd_diff(
    old_path: &Path,
    new_path: &Path,
    params_raw: &[String],
    as_json: bool,
) -> Result<()> {
    let old_path = resolve_cli_mission(old_path)?;
    let new_path = resolve_cli_mission(new_path)?;
    let params = parse_cli_params(params_raw)?;
    let old_m = parse_mission_doc_file(&old_path, &params)?;
    let new_m = parse_mission_doc_file(&new_path, &params)?;
    let diff = diff_missions(&old_m, &new_m)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&diff)?);
        return Ok(());
    }
    print!("{}", format_mission_diff(&diff));
    Ok(())
}

fn cmd_roster(action: RosterCommand) -> Result<()> {
    match action {
        RosterCommand::List {
            roster: roster_path,
            json: as_json,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let roster = if path.exists() {
                load_roster_from(&path)?
            } else {
                TribeRoster::default()
            };
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "path": path.display().to_string(),
                        "officers": roster.officers,
                        "peers": roster.peers,
                        "shut_out": roster.shut_out,
                    }))?
                );
                return Ok(());
            }
            println!(
                "Roster: {} ({} officer(s), {} comms peer(s))",
                path.display(),
                roster.officers.len(),
                roster.peers.len()
            );
            for o in &roster.officers {
                let state = if o.revoked { "REVOKED" } else { "active" };
                println!(
                    "  - [{state}] {} ({}) alg={} kid={}",
                    o.name, o.role, o.alg, o.kid
                );
            }
            for p in &roster.peers {
                let state = if p.revoked { "REVOKED" } else { "active" };
                let room = if p.outside_room { ", outside the room" } else { "" };
                println!(
                    "  - [peer:{state}] {} ({}{room}) npub={}",
                    p.alias,
                    p.kind.as_str(),
                    p.npub
                );
            }
            for out in &roster.shut_out {
                println!("  - [shut out] {} (character {})", out.name, out.character);
            }
            Ok(())
        }
        RosterCommand::Add {
            roster: roster_path,
            from_file,
            name,
            role,
            alg,
            kid,
            public_key,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let mut roster = if path.exists() {
                load_roster_from(&path)?
            } else {
                TribeRoster::default()
            };

            let incoming = if let Some(src_path) = from_file {
                let raw = if src_path == Path::new("-") {
                    let mut buf = String::new();
                    std::io::stdin()
                        .read_to_string(&mut buf)
                        .context("reading officer snippet from stdin")?;
                    buf
                } else {
                    std::fs::read_to_string(&src_path)
                        .with_context(|| format!("reading snippet {}", src_path.display()))?
                };
                parse_officer_snippet(&raw)?
            } else {
                let name = name.context("pass --from-file SNIPPET or --name + --public-key")?;
                let pk = public_key.context("pass --public-key BASE64URL or --from-file SNIPPET")?;
                vec![build_officer_entry(name, role, alg, kid, pk)?]
            };

            let count = incoming.len();
            for entry in incoming {
                roster
                    .officers
                    .retain(|o| !o.kid.eq_ignore_ascii_case(&entry.kid));
                println!(
                    "Added officer \"{}\" ({}) alg={} kid={}",
                    entry.name, entry.role, entry.alg, entry.kid
                );
                roster.officers.push(entry);
            }
            save_roster_to(&path, &roster)?;
            println!("Saved {count} officer(s) to {}", path.display());
            Ok(())
        }
        RosterCommand::Revoke {
            roster: roster_path,
            target,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let mut roster = load_roster_from(&path)?;
            let mut matched = 0usize;
            for o in &mut roster.officers {
                if o.kid.eq_ignore_ascii_case(&target) || o.name.eq_ignore_ascii_case(&target) {
                    o.revoked = true;
                    println!("Revoked officer \"{}\" (kid {})", o.name, o.kid);
                    matched += 1;
                }
            }
            if matched == 0 {
                bail!("no officer matching \"{target}\" found in {}", path.display());
            }
            save_roster_to(&path, &roster)?;
            Ok(())
        }
        RosterCommand::PeerAdd {
            roster: roster_path,
            alias,
            npub,
            kind,
            outside_room,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let peer_kind = parse_peer_kind(&kind)?;
            #[cfg(feature = "comms")]
            let normalized_npub = {
                let pk = gmind_comms::parse_nostr_pubkey(&npub)?;
                nostr_to_npub_or_raw(&pk, &npub)
            };
            #[cfg(not(feature = "comms"))]
            let normalized_npub = npub.trim().to_owned();

            let mut roster = if path.exists() {
                load_roster_from(&path)?
            } else {
                TribeRoster::default()
            };
            roster.upsert_peer(PeerEntry {
                alias: alias.trim().to_owned(),
                npub: normalized_npub.clone(),
                kind: peer_kind,
                revoked: false,
                outside_room,
            });
            save_roster_to(&path, &roster)?;
            let room = if outside_room { ", outside the room" } else { "" };
            println!(
                "Added comms peer \"{}\" ({}{room}) npub={} to {}",
                alias.trim(),
                peer_kind.as_str(),
                normalized_npub,
                path.display()
            );
            Ok(())
        }
        RosterCommand::PeerRevoke {
            roster: roster_path,
            target,
        } => {
            let path = match roster_path {
                Some(p) => p,
                None => default_roster_path()?,
            };
            let mut roster = if path.exists() { load_roster_from(&path)? } else { TribeRoster::default() };
            let matched = roster.revoke_peer(&target);
            if matched > 0 {
                save_roster_to(&path, &roster)?;
                println!("Revoked {matched} comms peer(s) matching \"{target}\"");
                return Ok(());
            }
            #[cfg(feature = "comms")]
            if let Some(name) = gmind_comms::shut_out(&gmind_comms::default_comms_config_path()?, &path, &target)? {
                println!("Shut out {name}, with every comms key that their wallet signs for. To let them in again, take \
                          their [[shut_out]] entry out of {}.", path.display());
                return Ok(());
            }
            bail!("no active comms peer matching \"{target}\" found in {}", path.display());
        }
    }
}

fn parse_peer_kind(raw: &str) -> Result<PeerKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "human" => Ok(PeerKind::Human),
        "agent" => Ok(PeerKind::Agent),
        other => bail!("invalid peer kind \"{other}\" (expected \"human\" or \"agent\")"),
    }
}

#[cfg(feature = "comms")]
fn nostr_to_npub_or_raw(pk: &gmind_comms::PublicKey, fallback: &str) -> String {
    gmind_comms::pubkey_to_npub(pk).unwrap_or_else(|_| fallback.trim().to_owned())
}

#[cfg(feature = "comms")]
fn parse_duration_secs(raw: &str) -> Result<u64> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(v) = s.strip_suffix('s') {
        return v.parse::<u64>().context("invalid --since seconds");
    }
    if let Some(v) = s.strip_suffix('m') {
        return Ok(v.parse::<u64>().context("invalid --since minutes")? * 60);
    }
    if let Some(v) = s.strip_suffix('h') {
        return Ok(v.parse::<u64>().context("invalid --since hours")? * 3600);
    }
    if let Some(v) = s.strip_suffix('d') {
        return Ok(v.parse::<u64>().context("invalid --since days")? * 86_400);
    }
    s.parse::<u64>()
        .with_context(|| format!("invalid --since duration \"{raw}\" (use e.g. 30m, 2h, 1d, or seconds)"))
}

#[cfg(feature = "comms")]
const RELAYS_NOT_PUBLISHED: &str = "Not published: others write to you by your last published list, and not at all without \
                                    one. Publish this one with `gmind comms relays --publish`.";

/// The comms.toml and the roster.toml that a command works with.
#[cfg(feature = "comms")]
fn comms_files(config: Option<PathBuf>, roster: Option<PathBuf>) -> Result<(PathBuf, PathBuf)> {
    let config = config.map_or_else(gmind_comms::default_comms_config_path, Ok)?;
    Ok((config, roster.map_or_else(default_roster_path, Ok)?))
}

#[cfg(feature = "comms")]
fn tell_not_synced(not_synced: &BTreeMap<impl std::fmt::Display, String>, tribe_not_told: Option<&str>) {
    for (relay, why) in not_synced {
        println!("{relay} did not tell all it has ({why}). The next sync asks it for the rest.");
    }
    if let Some(why) = tribe_not_told {
        println!("Whether somebody new is in the tribe is open ({why}). The next sync tries again.");
    }
}

/// Says when we soon drop out of the tribe for the others, or have already.
#[cfg(feature = "comms")]
fn tell_to_sign_again(config: &Path, roster: &Path) -> Result<()> {
    if let Some(why) = gmind_comms::joined(config, roster)?.and_then(|joined| joined.sign_again) {
        eprintln!("Sign again with `gmind comms join` to stay in the tribe: {why}.");
    }
    Ok(())
}

/// The game client with this character or process, and the name and the number of the character in it.
#[cfg(feature = "comms")]
fn character_in_game(character: Option<&str>, pid: Option<u64>) -> Result<(Instance, String, u64)> {
    let list = instances()?;
    let inst = select_instance(&list, character, pid)?;
    let (Some(name), Some(number)) = (&inst.character_name, inst.character_id) else {
        bail!("no character is in session in that game client; log into yours first");
    };
    Ok((inst.clone(), name.clone(), number))
}

/// Has the wallet of this character in the game sign a text. The game asks the player first.
#[cfg(feature = "comms")]
async fn sign_text(inst: &Instance, name: &str, text: &str) -> Result<gmind_comms::Proof> {
    println!("The wallet of {name} signs this text:\n\n{text}\n");
    println!("For this alone gmind asks for the scope \"wallet\", as the program \"gmind-join\", and it keeps no token.");
    println!("Accept the pairing prompt inside EVE Frontier (it expires in 60 seconds).");
    let mut client = Client::connect(inst).await?;
    let record = client.pair("gmind-join", name, &["wallet"]).await.context("pairing failed")?;
    client.login_record(&record);
    let answer = client.call("sign_dapp_message", json!({"message": text})).await;
    let answer = answer.context("the wallet has not signed. While a daemon flies the ship, the game takes this from no \
                                 other program, so stop the daemon for a moment")?;
    serde_json::from_value(answer).context("the game has answered without a signature")
}

/// A text that is signed already, from a file with the answer of `sign_dapp_message` (`-` for stdin).
#[cfg(feature = "comms")]
fn read_signed(file: &Path) -> Result<gmind_comms::Proof> {
    let raw = if file == Path::new("-") {
        std::io::read_to_string(std::io::stdin()).context("reading the signed text from stdin")?
    } else {
        std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?
    };
    serde_json::from_str(&raw).context("this is no answer of sign_dapp_message")
}

/// All that there is to know about a mission that somebody has sent, for whoever answers it.
#[cfg(feature = "comms")]
fn explain_offer(offer: &gmind_comms::Offer, overlay: &LocalOverlay, officers: &TribeRoster) -> Result<String> {
    let mut lines = vec![explain_mission(&offer.mission, overlay)?];
    lines.extend(signature_state(&offer.untrusted_text, officers).map(|state| format!("Signature: {state}")));
    let report = lint_mission(&offer.mission, LintOptions { strict: true });
    lines.extend(findings(&report).map(|finding| printable(&finding)));
    lines.push(format!("Strict lint: {} error(s), {} warning(s)", report.error_count(), report.warning_count()));
    Ok(lines.join("\n"))
}

/// How a message to several people did not go to our room, for the end of a line about it.
#[cfg(feature = "comms")]
fn other_room(missing: &[String], strangers: &[String]) -> String {
    let missing = (!missing.is_empty()).then(|| format!("not to {}", missing.join(", ")));
    let strangers = (!strangers.is_empty()).then(|| format!("also to {}, not in your room", strangers.join(", ")));
    let parts: Vec<String> = missing.into_iter().chain(strangers).collect();
    if parts.is_empty() { String::new() } else { printable(&format!(" [{}]", parts.join("; "))) }
}

#[cfg(feature = "comms")]
fn span(s: u64) -> String {
    format!("{} h {} min", s / 3_600, s % 3_600 / 60)
}

#[cfg(feature = "comms")]
async fn cmd_comms(action: CommsCommand) -> Result<()> {
    match action {
        CommsCommand::Init {
            config,
            name,
            relays,
            kind,
            publish_relays,
            force_new_key,
            json: as_json,
        } => {
            let cfg_path = match config {
                Some(p) => p,
                None => gmind_comms::default_comms_config_path()?,
            };
            let peer_kind = parse_peer_kind(&kind)?;
            let rep = gmind_comms::init_comms(
                &cfg_path,
                name,
                relays,
                peer_kind,
                publish_relays,
                force_new_key,
            )
            .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                return Ok(());
            }
            println!("Comms config: {}", rep.config_path.display());
            println!("Sealed key:   {}", rep.key_path.display());
            println!("npub:         {}", rep.npub);
            println!("Relays:       {}", rep.relays.join(", "));
            if rep.published_relay_list {
                println!("Published NIP-17 kind 10050 DM inbox relay list.");
            } else {
                println!("{RELAYS_NOT_PUBLISHED}");
            }
            println!("\nShare this [[peers]] snippet for tribe roster.toml:");
            println!("{}", rep.roster_peer_snippet);
            Ok(())
        }
        CommsCommand::Relays {
            config,
            add,
            remove,
            publish,
            json: as_json,
        } => {
            let cfg_path = match config {
                Some(p) => p,
                None => gmind_comms::default_comms_config_path()?,
            };
            let (relays, published) =
                gmind_comms::update_relays(&cfg_path, &add, &remove, publish).await?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "config_path": cfg_path.display().to_string(),
                        "relays": relays,
                        "published_relay_list": published,
                    }))?
                );
                return Ok(());
            }
            println!("Relays ({}):", cfg_path.display());
            for r in &relays {
                println!("  - {r}");
            }
            if published {
                println!("Published NIP-17 kind 10050 DM inbox relay list.");
            } else {
                println!("{RELAYS_NOT_PUBLISHED}");
            }
            Ok(())
        }
        CommsCommand::Send {
            config,
            roster,
            to,
            tribe,
            again,
            thread,
            subject,
            file,
            message,
            json: as_json,
        } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            tell_to_sign_again(&cfg_path, &roster_path)?;
            let print = |sent: &gmind_comms::SendReport| {
                println!("Sent rumor {}", sent.rumor_id);
                sent.deliveries.iter().for_each(|delivery| println!("  {delivery}"));
            };
            if again {
                let sent = gmind_comms::send_again(&cfg_path, &roster_path).await?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&sent)?);
                } else if sent.is_empty() {
                    println!("Nobody has missed a message of yours in the last day.");
                } else {
                    sent.iter().for_each(print);
                }
                return Ok(());
            }
            let body = if let Some(src_path) = file {
                if src_path == Path::new("-") {
                    let mut buf = String::new();
                    std::io::stdin()
                        .read_to_string(&mut buf)
                        .context("reading message body from stdin")?;
                    buf
                } else {
                    std::fs::read_to_string(&src_path)
                        .with_context(|| format!("reading message file {}", src_path.display()))?
                }
            } else if let Some(msg) = message {
                msg
            } else {
                bail!("provide a MESSAGE argument or --file PATH (use `-` for stdin)");
            };
            let rep = gmind_comms::send_message(
                &cfg_path,
                &roster_path,
                to.as_deref(),
                tribe,
                &body,
                thread.as_deref(),
                subject.as_deref(),
            )
            .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                return Ok(());
            }
            print(&rep);
            Ok(())
        }
        CommsCommand::Inbox {
            config,
            roster,
            sync,
            unread,
            since,
            from,
            limit,
            json: as_json,
        } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            tell_to_sign_again(&cfg_path, &roster_path)?;
            let since_secs = match since {
                Some(ref raw) => Some(parse_duration_secs(raw)?),
                None => None,
            };
            let rep = gmind_comms::read_inbox(
                &cfg_path,
                &roster_path,
                &gmind_comms::InboxQueryOptions {
                    sync_first: sync,
                    unread_only: unread,
                    since_secs,
                    from_alias: from,
                    limit,
                },
            )
            .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
                return Ok(());
            }
            println!(
                "Inbox: {} message(s) (synced {}, total {})",
                rep.returned, rep.synced_new, rep.total_lines
            );
            tell_not_synced(&rep.not_synced, rep.tribe_not_told.as_deref());
            for rec in &rep.records {
                let dir = match rec.direction {
                    gmind_comms::MessageDirection::In => "IN ",
                    gmind_comms::MessageDirection::Out => "OUT",
                };
                let subj = rec
                    .subject
                    .as_deref()
                    .map(|s| format!(" [subject: {}]", printable(s)))
                    .unwrap_or_default();
                println!(
                    "[{dir}] {} ({}) rumor={}{subj}{}:",
                    rec.alias,
                    rec.sender_kind.as_str(),
                    &rec.rumor_id[..rec.rumor_id.len().min(12)],
                    other_room(&rec.missing, &rec.strangers)
                );
                for line in rec.untrusted_body.lines() {
                    println!("    {}", printable(line));
                }
            }
            Ok(())
        }
        CommsCommand::Join { keys, tell, character, pid, print, signed, config, roster } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            if let Some(number) = print {
                println!("{}", gmind_comms::new_claim(&cfg_path, number, keys)?);
                return Ok(());
            }
            let before = gmind_comms::joined(&cfg_path, &roster_path)?.filter(|before| {
                let is_asked_for = |name: &String| name.eq_ignore_ascii_case(&before.name);
                before.sign_again.is_none() && character.as_ref().is_none_or(is_asked_for)
            });
            let still_does = match &before {
                Some(before) => before.claims_just(&gmind_comms::new_claim(&cfg_path, before.character, keys.clone())?),
                None => false,
            };
            let proof = match signed {
                Some(file) => Some(read_signed(&file)?),
                None if still_does => None,
                None => {
                    let (inst, name, number) = character_in_game(character.as_deref(), pid)?;
                    let text = gmind_comms::new_claim(&cfg_path, number, keys)?.to_string();
                    let proof = sign_text(&inst, &name, &text).await?;
                    let kept = gmind_comms::keep_proof(&cfg_path, &proof)?;
                    println!("Signed. {} holds the claim. A gmind on another machine whose key it names joins with this \
                              file, by `gmind comms join --signed FILE`.\n", kept.display());
                    Some(proof)
                }
            };
            let joined = gmind_comms::join(&cfg_path, &roster_path, proof, &tell).await?;
            println!(
                "You are {} of tribe {} until {} (UTC), and know {} other(s) who have joined.",
                printable(&joined.name), joined.tribe, joined.until, joined.others
            );
            if joined.others == 0 && tell.is_empty() {
                println!("Whoever joins next has to name you, or you them, by `gmind comms join --tell NPUB`. You are:");
                println!("{}", joined.npub);
            }
            Ok(())
        }
        CommsCommand::Leave { config } => {
            let (cfg_path, _) = comms_files(config, None)?;
            gmind_comms::leave(&cfg_path)?;
            println!("Your messages go by your roster alone again. The others count you in until your claim ends.");
            Ok(())
        }
        CommsCommand::Room { config, roster, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            tell_to_sign_again(&cfg_path, &roster_path)?;
            let room = gmind_comms::our_room(&cfg_path, &roster_path)?;
            let joined = gmind_comms::joined(&cfg_path, &roster_path)?;
            if as_json {
                let mut told = serde_json::to_value(&room)?;
                told["joined"] = serde_json::to_value(&joined)?;
                println!("{}", serde_json::to_string_pretty(&told)?);
                return Ok(());
            }
            let (count, now_s) = (room.members.len(), gmind_comms::now_unix_secs());
            println!("Room {}: {count} people. Whoever has the same people in theirs has the same code.", room.code);
            if let Some(gmind_comms::Joined { name, tribe, until, .. }) = &joined {
                println!("You have joined as {} of tribe {tribe}, until {until} (UTC).", printable(name));
            }
            for member in &room.members {
                let who = member.kind.map_or("you", |kind| kind.as_str());
                let wrote = match member.wrote_at {
                    Some(at) => format!("last wrote to several {} ago", span(now_s.saturating_sub(at))),
                    None => "has written nothing to several".into(),
                };
                let other = other_room(&member.missing, &member.strangers);
                println!("  {} ({who}) {wrote}{other}", printable(&member.alias));
            }
            let (we, known): (Vec<_>, Vec<_>) = room.outside.iter().partition(|member| member.kind.is_none());
            if !we.is_empty() {
                println!("You are not in it yourself. Say with --to who gets a message of yours.");
            }
            if !known.is_empty() {
                let names: Vec<String> = known.iter().map(|member| printable(&member.alias)).collect();
                println!("Known, but not in the room: {}", names.join(", "));
            }
            Ok(())
        }
        CommsCommand::Missions { config, roster, sync, json: as_json } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            let (mut not_synced, mut tribe_not_told) = (BTreeMap::new(), None);
            if sync {
                let synced = gmind_comms::sync_inbox(&cfg_path, &roster_path).await?;
                (not_synced, tribe_not_told) = (synced.not_synced, synced.tribe_not_told);
            }
            let offers = gmind_comms::waiting_offers(&cfg_path, &roster_path)?;
            let (overlay, officers) = (load_default_overlay()?, load_roster_from(&roster_path).unwrap_or_default());
            let explain = |offer| explain_offer(offer, &overlay, &officers);
            if as_json {
                let mut waiting = Vec::new();
                for offer in &offers {
                    let mut told = serde_json::to_value(offer)?;
                    told["explanation"] = explain(offer)?.into();
                    waiting.push(told);
                }
                let told = json!({"waiting": waiting, "not_synced": not_synced, "tribe_not_told": tribe_not_told});
                println!("{}", serde_json::to_string_pretty(&told)?);
                return Ok(());
            }
            tell_not_synced(&not_synced, tribe_not_told.as_deref());
            println!("{} mission(s) wait for your answer.", offers.len());
            let now_s = gmind_comms::now_unix_secs();
            for offer in &offers {
                let (age, left) = (now_s.saturating_sub(offer.written_at), offer.lapses_at.saturating_sub(now_s));
                println!("\n{}", offer.id);
                let kind = offer.sender_kind.as_str();
                println!("  from {} ({kind}), {} old, lapses in {}", offer.from, span(age), span(left));
                explain(offer)?.lines().for_each(|line| println!("  {line}"));
            }
            if !offers.is_empty() {
                println!("\nAnswer with `gmind comms accept ID` or `gmind comms decline ID`. Neither flies it.");
            }
            Ok(())
        }
        CommsCommand::Accept { id, config, roster } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            let path = gmind_comms::accept_offer(&cfg_path, &roster_path, &id, &default_missions_dir()?)?;
            let name = path.file_stem().unwrap_or_default().display();
            println!("Saved as {}. Nothing flies it yet.", path.display());
            println!("Preview: gmind plan received/{name}");
            println!("Fly:     gmind run received/{name}, or gmind stack add STACK received/{name} --id {name}");
            Ok(())
        }
        CommsCommand::Decline { id, config, roster } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            gmind_comms::decline_offer(&cfg_path, &roster_path, &id)?;
            println!("Declined. Its sender is not told.");
            Ok(())
        }
        CommsCommand::Share { name, days, fly, also, config, roster } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            if let Some(name) = name {
                gmind_comms::share_ship(&cfg_path, &roster_path, &name, days, fly.then_some(also))?;
            }
            let viewers = gmind_comms::ship_viewers(&cfg_path, &roster_path)?;
            if viewers.is_empty() {
                println!("You show your ship to nobody.");
                return Ok(());
            }
            for viewer in &viewers {
                let flies = if viewer.fly.is_some() { " and flies" } else { "" };
                let also: Vec<&str> = viewer.fly.iter().flatten().map(|right| right.as_str()).collect();
                let also = if also.is_empty() { String::new() } else { format!(", and may also: {}", also.join(", ")) };
                println!("{} sees{flies} your ship until {} (UTC){also}.", viewer.alias, viewer.until());
            }
            println!("They do while `gmind daemon run --log FILE` runs. End it with `gmind comms unshare NAME`.");
            Ok(())
        }
        CommsCommand::Fly { name, mission, stop, config, roster } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            let order = match mission {
                Some(path) => gmind_comms::Order::Fly(
                    std::fs::read_to_string(&path).with_context(|| format!("reading mission file {}", path.display()))?,
                ),
                None => gmind_comms::Order::Stop(stop.flatten()),
            };
            eprintln!("The answer comes with the next report of the ship, within a minute.");
            let answer = gmind_comms::order_ship(&cfg_path, &roster_path, &name, order).await?;
            if answer.refused.is_some() {
                bail!("{answer}");
            }
            println!("{name}'s ship: {answer}");
            Ok(())
        }
        CommsCommand::Unshare { name, config, roster } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            gmind_comms::unshare_ship(&cfg_path, &roster_path, &name)?;
            println!("{name} no longer sees your ship, and does not fly it.");
            Ok(())
        }
        CommsCommand::Watch {
            config,
            roster,
            out,
            hook,
            hook_timeout_s,
            wake_on_backfill,
        } => {
            let (cfg_path, roster_path) = comms_files(config, roster)?;
            gmind_comms::watch_inbox(gmind_comms::WatchOptions {
                roster_path,
                config_path: cfg_path,
                inbox_override: out,
                hook_cmd: hook,
                hook_timeout: std::time::Duration::from_secs(hook_timeout_s.max(1)),
                wake_on_backfill,
                max_duration: None,
            })
            .await
        }
    }
}

fn cmd_overlay(action: OverlayCommand) -> Result<()> {
    match action {
        OverlayCommand::Init {
            overlay: overlay_path,
            force,
        } => {
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            if path.exists() && !force {
                bail!(
                    "overlay file already exists at {} (pass --force to overwrite)",
                    path.display()
                );
            }
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, starter_overlay_toml())
                .with_context(|| format!("writing starter overlay {}", path.display()))?;
            println!("Created starter local overlay at {}", path.display());
            Ok(())
        }
        OverlayCommand::Show {
            overlay: overlay_path,
            json: as_json,
        } => {
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            let exists = path.exists();
            let overlay = load_overlay_from(&path)?;
            let effective = overlay.tighten_limits(SafetyLimits::default());
            let sha = overlay.sha256()?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "path": path.display().to_string(),
                        "exists": exists,
                        "sha256": sha,
                        "effective_limits": {
                            "player_clearance_m": effective.player_clearance_m,
                            "keep_distance": effective.keep_distance,
                            "cast_clearance_m": effective.cast_clearance_m,
                            "weapon_reach_m": effective.weapon_reach_m,
                            "leave_on_sight_above": effective.leave_on_sight_above,
                            "max_shell_injuries": effective.max_shell_injuries,
                            "overheat_margin_k": effective.overheat_margin_k,
                        },
                        "overlay": overlay,
                    }))?
                );
                return Ok(());
            }
            println!(
                "Overlay: {} ({}, sha256 {})",
                path.display(),
                if exists { "loaded" } else { "default/empty" },
                &sha[..12]
            );
            println!(
                "Effective tightened limits: player_clearance={:.0} m ({}), cast_clearance={:.0} m, \
                 weapon_reach={:.0} m, leave_on_sight_above={}, max_shell={:.1}, overheat_margin={:.1} K",
                effective.player_clearance_m,
                if effective.keep_distance { "at all times" } else { "while the Leap is not ready" },
                effective.cast_clearance_m,
                effective.weapon_reach_m,
                effective.leave_on_sight_above,
                effective.max_shell_injuries,
                effective.overheat_margin_k
            );
            if !overlay.keep.is_empty() {
                println!("Keeps in a full hold: {}", overlay.keep);
            }
            println!("Avoid systems: {:?}", overlay.avoid_systems);
            println!("Avoid pilots: {:?}", overlay.avoid_pilots);
            println!("Avoid zones: {}", overlay.avoid_zones.len());
            for z in &overlay.avoid_zones {
                println!(
                    "  - \"{}\" sys={:?} pos=[{:.0}, {:.0}, {:.0}] radius={:.0} m",
                    z.name, z.solar_system_id, z.position[0], z.position[1], z.position[2], z.radius_m
                );
            }
            Ok(())
        }
        OverlayCommand::AddAvoid {
            overlay: overlay_path,
            name,
            system,
            x,
            y,
            z,
            radius,
        } => {
            if !radius.is_finite() || radius <= 0.0 {
                bail!("avoid zone radius must be positive");
            }
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            let mut overlay = load_overlay_from(&path)?;
            overlay
                .avoid_zones
                .retain(|zone| !zone.name.eq_ignore_ascii_case(&name));
            overlay.avoid_zones.push(AvoidZone {
                name: name.clone(),
                solar_system_id: system,
                position: [x, y, z],
                radius_m: radius,
            });
            save_overlay_to(&path, &overlay)?;
            println!(
                "Saved avoid zone \"{name}\" ([{x:.0}, {y:.0}, {z:.0}], r={radius:.0} m) to {}",
                path.display()
            );
            Ok(())
        }
        OverlayCommand::RemoveAvoid {
            overlay: overlay_path,
            name,
        } => {
            let path = match overlay_path {
                Some(p) => p,
                None => default_overlay_path()?,
            };
            let mut overlay = load_overlay_from(&path)?;
            let before = overlay.avoid_zones.len();
            overlay
                .avoid_zones
                .retain(|zone| !zone.name.eq_ignore_ascii_case(&name));
            if overlay.avoid_zones.len() == before {
                bail!("no avoid zone named \"{name}\" found in {}", path.display());
            }
            save_overlay_to(&path, &overlay)?;
            println!("Removed avoid zone \"{name}\" from {}", path.display());
            Ok(())
        }
    }
}

fn parse_hold(spec: &str) -> Result<(String, f64)> {
    let (item, amount) = spec.rsplit_once('=').context("expected ITEM=AMOUNT, such as Pyroxenite=60")?;
    Ok((item.trim().to_owned(), amount.trim().parse().context("the amount is not a number")?))
}

fn cmd_when(log: &Path, when: When, within_s: Option<u64>, tell: Option<&str>) -> Result<()> {
    let came_true = follow_log(log, when, within_s.map(std::time::Duration::from_secs), |news| {
        println!("{}", news.text);
        let as_expected = within_s.is_some() && news.end == Some(true);
        let tell = tell.filter(|_| !as_expected);
        let Some((command, args)) = tell.and_then(|tell| tell.split_once(' ').or(Some((tell, "")))) else {
            return Ok(());
        };
        let status = std::process::Command::new(command)
            .args(args.split_whitespace())
            .arg(&news.text)
            .stdout(std::process::Stdio::null())
            .status()
            .with_context(|| format!("running {command}"))?;
        anyhow::ensure!(status.success(), "{command} ended with {status}");
        Ok(())
    })?;
    if !came_true {
        std::process::exit(1);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_replay(
    logs: &[PathBuf],
    wire: bool,
    catalog: Option<&Path>,
    overlay: Option<&Path>,
    duel_policy: Option<&Path>,
    self_character_id: Option<u64>,
    src: Option<&str>,
    limit: Option<usize>,
    thermal: bool,
    checkpoint: Option<&Path>,
    full: bool,
    show_stats: bool,
    audit_json: bool,
    ghostd_only: bool,
    out: Option<&Path>,
    zero_diff: bool,
    as_json: bool,
) -> Result<()> {
    if wire {
        let cat_schema = match catalog {
            Some(p) => Some(CatalogSchema::from_file(p)?),
            None => None,
        };
        let ov = match overlay {
            Some(p) => load_overlay_from(p)?,
            None => gmind_mission::LocalOverlay::default(),
        };
        let loaded_policy = match duel_policy {
            Some(p) => Some(Arc::new(gmind_mission::DuelPolicy::load(p)?)),
            None => ov
                .duel_policy_path
                .as_deref()
                .map(Path::new)
                .filter(|p| p.exists())
                .map(gmind_mission::DuelPolicy::load)
                .transpose()?
                .map(Arc::new),
        };
        let when_attacked = ov.when_attacked;
        let cfg = WireReplayConfig {
            catalog: cat_schema,
            overlay: ov,
            self_character_id,
            src_filter: src.map(str::to_owned),
            max_records: limit,
            duel_policy: loaded_policy,
            when_attacked,
        };
        let report = replay_wire_logs(logs, &cfg)?;
        let body = serde_json::to_string_pretty(&report)?;
        if let Some(dest) = out {
            std::fs::write(dest, &body)
                .with_context(|| format!("writing wire replay report {}", dest.display()))?;
        }
        if as_json {
            println!("{body}");
        } else {
            println!(
                "Wire replay: {} file(s), {} lines ({} matched), {} ticks, catalog={} cmds, self_char={:?}",
                report.files_scanned,
                report.lines_read,
                report.records_matched,
                report.ticks_evaluated,
                report.catalog_commands_loaded,
                report.detected_self_character_id,
            );
            println!(
                "Envelope: invalid_json={} envelope_issues={} seq_regressions={}",
                report.invalid_json_lines, report.envelope_issues, report.seq_regressions
            );
            println!(
                "Findings: decoder_anomalies={} emitted_catalog_violations={} behavioral_findings={} recorded_catalog_violations={} rpc_errors={}",
                report.decoder_anomalies.len(),
                report.emitted_catalog_violations.len(),
                report.behavioral_findings.len(),
                report.recorded_catalog_violations.len(),
                report.rpc_errors.len(),
            );
            if !report.escape_ticks_by_contact.is_empty() {
                println!("Escape ticks by contact: {:?}", report.escape_ticks_by_contact);
                println!("Escape commands proposed: {:?}", report.escape_commands_proposed);
            }
            let visits = &report.player_visits;
            if !visits.is_empty() {
                let left = visits.iter().filter(|v| v.leaves).count();
                println!("Visits by other players: {}, the ship leaves in {left}", visits.len());
            }
            for v in visits {
                let start_s = v.start_ts_ms / 1_000;
                let who = Some(v.worst.who()).filter(|who| !who.is_empty());
                let would_lose = v.loss.map(|loss| format!(", would win a fight {:.0}% of the time", 100.0 * loss));
                println!(
                    "  {} {:02}:{:02}:{:02} UTC {:>5.1} min {:>4.0}% {} {}{}{}",
                    v.file,
                    start_s / 3_600 % 24,
                    start_s / 60 % 60,
                    start_s % 60,
                    v.end_ts_ms.abs_diff(v.start_ts_ms) as f64 / 60_000.0,
                    100.0 * v.worst.death_chance,
                    match (v.leaves, v.leap_assumed) {
                        _ if v.stranded => "cannot",
                        (true, false) => "LEAVE ",
                        (true, true) => "LEAVE*",
                        (false, false) => "stay  ",
                        (false, true) => "stay* ",
                    },
                    who.as_deref().unwrap_or("nobody in time"),
                    would_lose.unwrap_or_default(),
                    v.attacked_by.as_ref().map(|by| format!(", attacked by \"{by}\"")).unwrap_or_default(),
                );
                if let Some(aside_m) = v.aside_m {
                    println!("      goes {:.0} km aside, out of everyone's reach", aside_m / 1_000.0);
                }
                if let Some(ref danger) = v.beside_rock {
                    let what = if danger.must_leave() { "leaves its rock out" } else { "goes on cutting its rock" };
                    let who = Some(danger.who()).filter(|who| !who.is_empty());
                    println!(
                        "      {what}: at best {:.0}% with {}",
                        100.0 * danger.death_chance,
                        who.as_deref().unwrap_or("nobody in time"),
                    );
                }
            }
            if visits.iter().any(|v| v.leaves && v.aside_m.is_none()) {
                println!(
                    "  Without a place to go aside to, it leaves the area by cast: it is attacked, its charge is too \
                     low to get out of reach, or the log does not tell where they are"
                );
            }
            if visits.iter().any(|v| v.leap_assumed && !v.stranded) {
                println!(
                    "  (*) the log shows no Leap ready then: a daemon goes by distance, and this is for a ready one"
                );
            }
            if let Some(ref fv) = report.fight_validation {
                println!(
                    "Fight validation: hits={} (laser={}) attackers={:?} first_hit_ts={:?} first_response_latency_ms={:?} verdict={:?} action={:?}",
                    fv.combat_hits_taken,
                    fv.cutting_laser_hits_taken,
                    fv.attackers_seen,
                    fv.first_combat_hit_ts_ms,
                    fv.first_response_latency_ms,
                    fv.final_gate_verdict,
                    fv.final_duel_action,
                );
                if let Some(ref resp) = fv.first_response_action {
                    println!("  First response: {resp}");
                }
                if !fv.actions_proposed.is_empty() {
                    println!("  Actions proposed: {:?}", fv.actions_proposed);
                }
                for pt in &fv.lens_posterior_progression {
                    println!(
                        "  Lens hit #{}: attacker={} dmg={:.0} mode={} base_hit={:?} best={} ({:.0}%, p_upg={:.0}%) gate={:?} verdict={:?}",
                        pt.hit_index,
                        pt.attacker,
                        pt.damage,
                        pt.mode,
                        pt.fitted_base_hit.map(|r| (r * 10.0).round() / 10.0),
                        pt.best_lens,
                        pt.best_prob * 100.0,
                        pt.p_upgraded * 100.0,
                        pt.gate_pass,
                        pt.verdict,
                    );
                }
            }
            for (label, map) in [
                ("Decoder anomalies", &report.decoder_anomalies),
                ("Emitted catalog violations", &report.emitted_catalog_violations),
                ("Behavioral findings", &report.behavioral_findings),
                ("Recorded catalog violations", &report.recorded_catalog_violations),
                ("Recorded RPC errors", &report.rpc_errors),
            ] {
                if !map.is_empty() {
                    println!("\n{label}:");
                    for (k, b) in map {
                        let sample = b
                            .samples
                            .first()
                            .map(|s| format!(" [seq={:?} {}:{} {}]", s.seq, s.file, s.line, s.detail))
                            .unwrap_or_default();
                        println!("  - {k}: count={} (seq {:?}..{:?}){sample}", b.count, b.first_seq, b.last_seq);
                    }
                }
            }
        }
        if zero_diff && report.has_findings() {
            bail!(
                "wire replay failed: {} decoder anomalies, {} emitted catalog violations, {} behavioral findings",
                report.decoder_anomalies.len(),
                report.emitted_catalog_violations.len(),
                report.behavioral_findings.len(),
            );
        }
        return Ok(());
    }
    let use_bundle = checkpoint.is_some() || audit_json || show_stats;
    if use_bundle {
        let bundle = ghost_world::decision_replay::update_replay_checkpoint(
            logs,
            checkpoint,
            None,
            ghostd_only,
            full,
        )?;
        let rendered_json = if audit_json {
            Some(serde_json::to_string_pretty(&bundle)?)
        } else if as_json && thermal {
            Some(serde_json::to_string_pretty(&bundle.thermal)?)
        } else if as_json {
            Some(serde_json::to_string_pretty(&bundle.replay)?)
        } else {
            None
        };
        if let Some(dest) = out {
            let body = rendered_json
                .clone()
                .unwrap_or(serde_json::to_string_pretty(&bundle)?);
            std::fs::write(dest, body)
                .with_context(|| format!("writing replay output {}", dest.display()))?;
        }
        if let Some(body) = rendered_json {
            println!("{body}");
        } else if thermal {
            let r = &bundle.thermal;
            println!(
                "Thermal audit: {} file(s), {} temp records, {} shell records, {} heating samples, {} cooling samples",
                r.files_scanned,
                r.temp_records,
                r.shell_records,
                r.heating_samples,
                r.cooling_samples
            );
        } else {
            let s = &bundle.replay;
            println!(
                "Replay: {} file(s), {} snapshot(s) ({} exact, {} loosening, {} tightening, {} detail_changed, {} parse_errors)",
                s.files_scanned,
                s.total_snapshots,
                s.exact,
                s.loosening,
                s.tightening,
                s.detail_changed,
                s.parse_errors
            );
        }
        if show_stats && !audit_json && !as_json {
            println!(
                "Scan stats: checkpoint={} skipped={} scanned={} bytes={}",
                bundle.stats.used_checkpoint,
                bundle.stats.files_skipped,
                bundle.stats.files_scanned,
                bundle.stats.bytes_ingested
            );
        }
        if zero_diff
            && (bundle.replay.loosening > 0
                || bundle.replay.tightening > 0
                || bundle.replay.detail_changed > 0
                || bundle.replay.parse_errors > 0)
        {
            bail!(
                "zero-diff replay failed: {} loosening, {} tightening, {} detail_changed, {} parse_errors",
                bundle.replay.loosening,
                bundle.replay.tightening,
                bundle.replay.detail_changed,
                bundle.replay.parse_errors
            );
        }
        return Ok(());
    }

    if thermal {
        let cal = ghost_world::safety_filter::SafetyCalibration::default();
        let report = ghost_world::decision_replay::audit_thermal_logs(logs, &cal, ghostd_only)?;
        let body = serde_json::to_string_pretty(&report)?;
        if let Some(dest) = out {
            std::fs::write(dest, &body)
                .with_context(|| format!("writing thermal audit {}", dest.display()))?;
        }
        if as_json {
            println!("{body}");
        } else {
            println!(
                "Thermal audit: {} file(s), {} temp records, {} shell records, {} heating samples, {} cooling samples",
                report.files_scanned,
                report.temp_records,
                report.shell_records,
                report.heating_samples,
                report.cooling_samples
            );
        }
        return Ok(());
    }
    let summary = ghost_world::decision_replay::replay_log_files(logs, None)?;
    let body = serde_json::to_string_pretty(&summary)?;
    if let Some(dest) = out {
        std::fs::write(dest, &body)
            .with_context(|| format!("writing replay summary {}", dest.display()))?;
    }
    if as_json {
        println!("{body}");
    } else {
        println!(
            "Replay: {} file(s), {} snapshot(s) ({} exact, {} loosening, {} tightening, {} detail_changed, {} parse_errors)",
            summary.files_scanned,
            summary.total_snapshots,
            summary.exact,
            summary.loosening,
            summary.tightening,
            summary.detail_changed,
            summary.parse_errors
        );
    }
    if zero_diff
        && (summary.loosening > 0
            || summary.tightening > 0
            || summary.detail_changed > 0
            || summary.parse_errors > 0)
    {
        bail!(
            "zero-diff replay failed: {} loosening, {} tightening, {} detail_changed, {} parse_errors",
            summary.loosening,
            summary.tightening,
            summary.detail_changed,
            summary.parse_errors
        );
    }
    Ok(())
}

async fn cmd_run(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    missions: &MissionArgs,
    options: RunOptions,
    log_path: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let connect = async || {
        let token_dir = || default_token_dir().map_or("<unknown>".into(), |dir| dir.display().to_string());
        let connected = connect_authenticated(program, character, pid).await;
        connected.with_context(|| format!("connecting to game client (token dir: {})", token_dir()))
    };
    let plan = match &missions.files[..] {
        [file] => saved_plan(file)?,
        _ => None,
    };
    let report = if let Some(plan) = plan {
        ensure!(missions.params.is_empty(), "a plan has its parameters already, so give no --param");
        let flight = async |client: &mut _, options: &RunOptions| apply_plan(client, &plan, options).await;
        fly(connect().await?, options, log_path, flight).await?
    } else {
        let (loaded, stack_file) = missions.load()?;
        // What is wrong with a mission is told even when the game does not run.
        vet(&loaded, false, &options)?;
        let flight = async |client: &mut _, options: &RunOptions| {
            run_missions(client, &loaded, stack_file, options).await
        };
        fly(connect().await?, options, log_path, flight).await?
    };
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_run(&missions.files, &report);
    }
    let failed: Vec<_> = report.failed.iter().map(ToString::to_string).collect();
    ensure!(failed.is_empty(), "{}", failed.join("\n"));
    Ok(())
}

/// Writes the mission that flies these steps beside a stack file. Returns its full path, and the kind of its
/// first step.
fn write_steps_by_hand(stack_file: &Path, texts: &[String]) -> Result<(PathBuf, &'static str)> {
    let mut steps = Vec::new();
    for text in texts {
        let is_json = text.trim_start().starts_with('{');
        let mission = if is_json { format!("[{text}]") } else { text.clone() };
        steps.extend(parse_mission_doc_str(&mission).with_context(|| format!("step `{text}`"))?.steps);
    }
    let kind = steps.first().context("--step holds no step")?.step.kind();
    // Whoever types a step means what it does, so nobody has to declare it.
    let mission = Mission::declaring(steps);
    lint_mission(&mission, LintOptions { strict: false }).refuse_errors()?;
    let path = std::path::absolute(stack_file)?.with_file_name("by-hand.json");
    std::fs::write(&path, serde_json::to_string_pretty(&mission)?)
        .with_context(|| format!("writing {}", path.display()))?;
    Ok((path, kind))
}

fn cmd_stack(action: StackCommand) -> Result<()> {
    match action {
        StackCommand::Explain(_) => {
            bail!("`gmind stack explain` is now `gmind explain`, which takes a stack.toml or several mission files")
        }
        StackCommand::Plan(_) => {
            bail!("`gmind stack plan` is now `gmind plan`, which takes a stack.toml or several mission files")
        }
        StackCommand::Apply(_) => bail!("`gmind stack apply` is now `gmind run`, which flies a saved plan too"),
        StackCommand::Run(_) => bail!("`gmind stack run` is now `gmind run`, which takes a stack.toml too"),
        StackCommand::Add { file, priority, id, params, steps, status, json: as_json, mission } => {
            if priority == Some(0) {
                bail!("priority 0 is reserved for safety; use 1 or higher");
            }
            let _locked = lock_stack_file(&file)?;
            let (path, id) = match mission {
                Some(mission) => (resolve_cli_mission(&mission)?, id),
                None => {
                    let (path, kind) = write_steps_by_hand(&file, &steps)?;
                    // The daemon flies each id only once.
                    (path, id.or_else(|| Some(format!("{kind}-{}", now_unix_ms() / 1_000))))
                }
            };
            let params = parse_cli_params(&params)?;
            let saved = SavedWork::load(&daemon_status_file(status)?)?;
            // Steps by hand take the place of the last ones, which were in the same file.
            let new = NewMission { path, id, priority, params, renews_file: !steps.is_empty() };
            let (id, gone) = add_to_stack(&file, &saved, new)?;
            let stack = load_stack_file(&file)?;
            if as_json {
                let missions = stack.missions.iter().map(|entry| saved.progress(&file, entry));
                let missions = missions.collect::<Result<Vec<_>>>()?;
                println!("{}", serde_json::to_string_pretty(&json!({"id": id, "missions": missions}))?);
                return Ok(());
            }
            for entry in &stack.missions {
                if entry.id == id {
                    println!("Added P{} \"{id}\" ({}) to {}", entry.priority, entry.path, file.display());
                }
            }
            for gone in gone {
                println!("Took off \"{gone}\"");
            }
            Ok(())
        }
        StackCommand::List { file, status, json: as_json } => {
            let saved = SavedWork::load(&daemon_status_file(status)?)?;
            let stack = load_stack_file(&file)?;
            let missions = stack.missions.iter().map(|entry| saved.progress(&file, entry));
            let missions = missions.collect::<Result<Vec<_>>>()?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&json!({"missions": missions}))?);
                return Ok(());
            }
            for mission in &missions {
                let due_min = mission.due_ms.unwrap_or(0).saturating_sub(now_unix_ms()) / 60_000;
                let now = match mission.state {
                    StackedState::Flies => "flies the ship".to_owned(),
                    StackedState::Rests => format!("flies its next round in {due_min} min"),
                    StackedState::Machines => "works the printers and refineries".to_owned(),
                    StackedState::Ended => "is over".to_owned(),
                };
                let (left, steps) = (mission.steps_left.len(), mission.steps);
                println!("P{} \"{}\" {now}, {left} of {steps} step(s) left", mission.priority, mission.id);
            }
            Ok(())
        }
        StackCommand::Remove { file, id } => {
            if take_off_stack(&file, |entry| entry.id == id)?.is_empty() {
                bail!("no mission with id \"{id}\" found in {}", file.display());
            }
            println!("Removed \"{id}\" from {}", file.display());
            Ok(())
        }
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn cmd_atlas(action: AtlasCommand) -> Result<()> {
    match action {
        AtlasCommand::Show {
            atlas: atlas_path,
            system,
            json: as_json,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let atlas = ghost_world::Atlas::load(&path)?;
            if as_json {
                if let Some(sid) = system {
                    println!("{}", serde_json::to_string_pretty(&atlas.system(sid))?);
                } else {
                    println!("{}", serde_json::to_string_pretty(&atlas)?);
                }
                return Ok(());
            }
            println!(
                "Atlas: {} ({} system(s))",
                path.display(),
                atlas.systems.len()
            );
            for (sid, sys) in &atlas.systems {
                if let Some(filter) = system
                    && *sid != filter
                {
                    continue;
                }
                println!(
                    "  System {} \"{}\": {} star(s), {} shade(s) ({} safe), {} kill zone(s), {} hazard zone(s), \
                     {} wreck field(s)",
                    sid,
                    sys.system_name,
                    sys.stars.len(),
                    sys.shades.len(),
                    sys.safe_shades().len(),
                    sys.kill_zones.len(),
                    sys.hazard_zones.len(),
                    sys.wreck_fields.len()
                );
            }
            Ok(())
        }
        AtlasCommand::AddShade {
            atlas: atlas_path,
            system,
            system_name,
            x,
            y,
            z,
            external_k,
            notes,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            let sys = atlas.system_mut(system);
            if let Some(name) = system_name {
                sys.system_name = name;
            }
            sys.record_verified_shade(ghost_world::AtlasShade {
                point: [x, y, z],
                occluder_ball_id: String::new(),
                occluder_type_name: "manual".into(),
                external_k,
                verified_ms: now_unix_ms(),
                notes,
            });
            atlas.save(&path)?;
            println!(
                "Saved shade [{x:.0}, {y:.0}, {z:.0}] ({external_k:.1} K) for system {system} to {}",
                path.display()
            );
            Ok(())
        }
        AtlasCommand::AddKillZone {
            atlas: atlas_path,
            system,
            label,
            x,
            y,
            z,
            radius,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            atlas
                .system_mut(system)
                .record_kill_zone(ghost_world::AtlasZone {
                    label: label.clone(),
                    position: [x, y, z],
                    radius_m: radius,
                    recorded_ms: now_unix_ms(),
                    notes: String::new(),
                });
            atlas.save(&path)?;
            println!(
                "Saved kill zone \"{label}\" ([{x:.0}, {y:.0}, {z:.0}], r={radius:.0} m) for system {system} to {}",
                path.display()
            );
            Ok(())
        }
        AtlasCommand::AddHazard {
            atlas: atlas_path,
            system,
            label,
            x,
            y,
            z,
            radius,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            atlas
                .system_mut(system)
                .record_hazard_zone(ghost_world::AtlasZone {
                    label: label.clone(),
                    position: [x, y, z],
                    radius_m: radius,
                    recorded_ms: now_unix_ms(),
                    notes: String::new(),
                });
            atlas.save(&path)?;
            println!(
                "Saved hazard zone \"{label}\" ([{x:.0}, {y:.0}, {z:.0}], r={radius:.0} m) for system {system} to {}",
                path.display()
            );
            Ok(())
        }
        AtlasCommand::ClearSystem {
            atlas: atlas_path,
            system,
        } => {
            let path = match atlas_path {
                Some(p) => p,
                None => default_atlas_path()?,
            };
            let mut atlas = ghost_world::Atlas::load(&path)?;
            if atlas.systems.remove(&system).is_none() {
                bail!("no entries for system {system} in {}", path.display());
            }
            atlas.save(&path)?;
            println!("Cleared system {system} from {}", path.display());
            Ok(())
        }
    }
}

fn cmd_daemon_stop(control: Option<&Path>, reason: &str) -> Result<()> {
    let path = match control {
        Some(p) => p.to_path_buf(),
        None => default_daemon_dir()?.join("daemon.control.json"),
    };
    write_stop_request(&path, reason)?;
    println!("Wrote daemon stop request to {}", path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_daemon_swap(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    control: Option<&Path>,
    status: Option<&Path>,
    reason: &str,
    wait: bool,
    replace: Option<PathBuf>,
    target: Option<PathBuf>,
    verify: bool,
    verify_duration_s: u64,
    timeout_s: u64,
    no_relaunch: bool,
    as_json: bool,
) -> Result<()> {
    let control_file = match control {
        Some(p) => p.to_path_buf(),
        None => default_daemon_dir()?.join("daemon.control.json"),
    };
    let status_file = match status {
        Some(p) => p.to_path_buf(),
        None => match control {
            Some(c) => c.with_file_name("daemon.status.json"),
            None => default_daemon_dir()?.join("daemon.status.json"),
        },
    };
    let report = execute_daemon_swap(&SwapOptions {
        control_file: control_file.clone(),
        status_file,
        reason: reason.to_owned(),
        wait,
        replace_with: replace,
        target_exe: target,
        verify,
        verify_duration_s,
        program: program.to_owned(),
        character: character.map(str::to_owned),
        pid,
        timeout: std::time::Duration::from_secs(timeout_s),
        no_relaunch,
    })?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if report.replaced {
        println!(
            "Swapped {} ({} -> {}, backup={}, verified={}, relaunched={}, new_pid={})",
            report
                .target_exe
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "gmind".into()),
            report.old_version.as_deref().unwrap_or("-"),
            report.new_version.as_deref().unwrap_or("-"),
            report
                .backup_exe
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "-".into()),
            report.verified,
            report.relaunched,
            report
                .new_pid
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".into()),
        );
    } else if report.waited_ready {
        println!(
            "Daemon pid={} reached ready_for_swap and exited cleanly",
            report
                .old_pid
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".into())
        );
    } else {
        println!("Wrote daemon binary-swap request to {}", control_file.display());
    }
    Ok(())
}

fn cmd_daemon_park(control: Option<&Path>, reason: &str, clear: bool) -> Result<()> {
    let path = match control {
        Some(p) => p.to_path_buf(),
        None => default_daemon_dir()?.join("daemon.control.json"),
    };
    if clear {
        clear_control_file(&path);
        println!("Cleared daemon park hold at {}", path.display());
    } else {
        write_park_request(&path, reason)?;
        println!("Wrote emergency park-in-shade request to {}", path.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_update(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    edge: bool,
    check_only: bool,
    force: bool,
    out_path: Option<&Path>,
    target: Option<PathBuf>,
    control: Option<&Path>,
    status: Option<&Path>,
    verify: bool,
    no_relaunch: bool,
    repo: &str,
    as_json: bool,
) -> Result<()> {
    let channel = if edge {
        UpdateChannel::Edge
    } else {
        UpdateChannel::Stable
    };
    let swap_opts = if out_path.is_none() && !check_only {
        let control_file = match control {
            Some(p) => p.to_path_buf(),
            None => default_daemon_dir()?.join("daemon.control.json"),
        };
        let status_file = match status {
            Some(p) => p.to_path_buf(),
            None => match control {
                Some(c) => c.with_file_name("daemon.status.json"),
                None => default_daemon_dir()?.join("daemon.status.json"),
            },
        };
        Some(SwapOptions {
            control_file,
            status_file,
            reason: format!(
                "update via gmind update{}",
                if edge { " --edge" } else { "" }
            ),
            wait: true,
            replace_with: None,
            target_exe: target,
            verify,
            verify_duration_s: 4,
            program: program.to_owned(),
            character: character.map(str::to_owned),
            pid,
            timeout: std::time::Duration::from_secs(60),
            no_relaunch,
        })
    } else {
        None
    };

    let res = run_update(repo, channel, check_only, force, out_path, swap_opts)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&res)?);
    } else if check_only {
        println!(
            "channel={:?} current={} available={} update_available={}",
            res.check.channel,
            res.check.current_version,
            res.check.available_version,
            res.check.update_available
        );
    } else if let Some(ref dest) = res.installed_to {
        println!(
            "Updated {} -> {} at {} (sha256={})",
            res.check.current_version,
            res.check.available_version,
            dest.display(),
            res.verified_sha256.as_deref().unwrap_or("-")
        );
    } else {
        println!(
            "Already up to date (current={}, available={}; pass --force to reinstall)",
            res.check.current_version, res.check.available_version
        );
    }
    Ok(())
}

fn daemon_status_file(given: Option<PathBuf>) -> Result<PathBuf> {
    given.map_or_else(|| Ok(default_daemon_dir()?.join("daemon.status.json")), Ok)
}

fn cmd_daemon_status(
    status: Option<&Path>,
    log: Option<&Path>,
    max_stale_s: Option<u64>,
    as_json: bool,
) -> Result<()> {
    let path = daemon_status_file(status.map(Path::to_path_buf))?;
    if let Some(stale_s) = max_stale_s {
        let health = check_daemon_health(&path, log, stale_s);
        if as_json {
            println!("{}", serde_json::to_string_pretty(&health)?);
        } else {
            println!(
                "Daemon health={} ({})",
                if health.healthy { "OK" } else { "STALE" },
                health.reason
            );
        }
        if !health.healthy {
            std::process::exit(1);
        }
        return Ok(());
    }
    match read_daemon_status(&path)? {
        Some(st) => {
            if as_json {
                println!("{}", serde_json::to_string_pretty(&st)?);
            } else {
                println!(
                    "Daemon pid={} version={} state={} ticks={} reconnects={} escapes={} stack_runs={} last={}",
                    st.pid,
                    st.version.as_deref().unwrap_or("-"),
                    st.state,
                    st.ticks,
                    st.reconnects,
                    st.guard_escapes,
                    st.stack_runs,
                    st.last_event.as_deref().unwrap_or("-")
                );
            }
        }
        None => {
            if as_json {
                println!("null");
            } else {
                println!("No daemon status file at {}", path.display());
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_daemon_shadow(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    log_path: &Path,
    atlas: Option<PathBuf>,
    overlay_path: Option<PathBuf>,
    duration_s: Option<u64>,
    control: Option<PathBuf>,
    as_json: bool,
) -> Result<()> {
    let resolved_overlay_path = overlay_path.or_else(|| default_overlay_path().ok());
    let overlay = match resolved_overlay_path.as_deref() {
        Some(p) if p.exists() => load_overlay_from(p)?,
        _ => load_default_overlay()?,
    };
    let sink = LogSink::spawn(log_path, "gmind-shadow")?;
    let signals = EventSignals::new();

    // Pipe 1: dedicated read-only subscribed event stream (no writer lease).
    let (inst1, event_client) = connect_authenticated(program, character, pid)
        .await
        .context("connecting shadow Pipe 1 (events)")?;
    let (subscribed, messages) = event_client
        .into_events(None)
        .await
        .context("subscribing shadow Pipe 1 to game events")?;
    let event_task = signals.listen(messages, Some(sink.clone()));

    // Pipe 2: dedicated read-only staggered 1 Hz poller (no writer lease).
    let (_inst2, poll_client) = connect_authenticated(program, character, pid)
        .await
        .context("connecting shadow Pipe 2 (polls)")?;
    let mut logged = LoggingClient::new(poll_client, sink.clone());

    let cfg = ShadowConfig {
        atlas_path: atlas.or_else(|| default_atlas_path().ok()),
        overlay_path: resolved_overlay_path,
        tick_interval: std::time::Duration::from_secs(1),
        max_ticks: 0,
        max_duration: duration_s.map(std::time::Duration::from_secs),
        control_file: control,
        character_id: inst1.character_id,
        character_name: inst1.character_name,
        subscribed_events: subscribed,
    };

    let report = run_shadow_session(&mut logged, &sink, signals, &cfg, &overlay).await;
    event_task.abort();
    sink.flush();
    let rep = report?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&rep)?);
    } else {
        println!(
            "Shadow session complete: ticks={}, events={}, psf_snapshots={}, contacts={}, log={}",
            rep.ticks,
            rep.events_received,
            rep.psf_snapshots_emitted,
            rep.contacts_seen,
            log_path.display()
        );
    }
    Ok(())
}

/// Hands what the daemon logs to those to whom the owner shows the ship, and puts on its stack what those of them order
/// who may fly it, whoever that is at the time.
#[cfg(feature = "comms")]
async fn serve_shares(cfg: &DaemonConfig, log: Option<(&Path, &LogSink)>) -> Result<()> {
    let (config, roster) = comms_files(None, None)?;
    let cockpit = gmind_comms::Cockpit {
        config: config.clone(),
        roster: roster.clone(),
        stack: cfg.stack_file.clone(),
        status: cfg.status_file.clone(),
        missions: default_missions_dir()?,
        is_seen: log.is_some(),
    };
    let sink = log.map(|(_, sink)| sink.clone());
    let tell = move |name: &str, record: Value, words: &str| {
        eprintln!("{words}");
        if let Some(sink) = &sink {
            sink.write("decision", name, record);
        }
    };
    // Nothing that has lapsed while no daemon ran may fly now.
    cockpit.take_off_lapsed(&tell).await?;
    let Some((log, sink)) = log else { return Ok(()) };
    tokio::spawn(cockpit.take_orders(tell));

    let sink = sink.clone();
    let tell = move |who: &str, failed: Option<&str>| {
        sink.write("decision", "ship_shown", json!({"to": who, "error": failed}));
        match failed {
            None => eprintln!("the daemon shows the ship to {who}"),
            Some(why) => eprintln!("the daemon cannot show the ship to {who}: {why}"),
        }
    };
    tokio::spawn(gmind_comms::show_ship(config, roster, log.to_owned(), gmind_comms::REPORT_EVERY, tell));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_daemon_run(
    program: &str,
    character: Option<&str>,
    pid: Option<u64>,
    stack: PathBuf,
    control: Option<PathBuf>,
    status: Option<PathBuf>,
    atlas: Option<PathBuf>,
    overlay_path: Option<PathBuf>,
    duel_policy_path: Option<PathBuf>,
    hook_specs: &[String],
    detour_hook_spec: Option<&str>,
    detour_hook_timeout_ms: u64,
    render_off: bool,
    deadman_timeout_s: u64,
    fallback_cmd: Option<&str>,
    on_client_exit: Option<&str>,
    client_exit_after_s: u64,
    stop_only: bool,
    no_auto_resume: bool,
    log_path: Option<&Path>,
) -> Result<()> {
    let mut cfg = DaemonConfig::with_defaults(stack)?;
    if let Some(c) = control {
        cfg.control_file = c;
    }
    if let Some(s) = status {
        cfg.status_file = s;
    }
    if let Some(a) = atlas {
        cfg.atlas_path = Some(a);
    }
    if let Some(o) = overlay_path {
        cfg.overlay_path = Some(o);
    }
    if let Some(dp) = duel_policy_path {
        cfg.duel_policy_path = Some(dp);
    }
    cfg.render_off = render_off;
    for spec in hook_specs {
        cfg.hooks.push(PluginHook::parse_spec(spec)?);
    }
    if let Some(spec) = detour_hook_spec {
        cfg.detour_hook = Some(
            WaypointDetourHook::parse_spec(spec)?
                .with_timeout(std::time::Duration::from_millis(detour_hook_timeout_ms)),
        );
    }

    let overlay = match cfg.overlay_path.as_deref() {
        Some(p) if p.exists() => load_overlay_from(p)?,
        _ => load_default_overlay()?,
    };
    overlay.fuel.load_home_mission()?;
    let sink = log_path
        .map(|p| LogSink::spawn(p, "gmind-daemon"))
        .transpose()?;
    #[cfg(feature = "comms")]
    serve_shares(&cfg, log_path.zip(sink.as_ref())).await?;

    // Clear any stale one-shot binary-swap request left behind from a prior daemon instance so
    // a freshly started daemon never exits immediately on tick 1 (preserving `Park` holds).
    if gmind_mission::swap_requested(&cfg.control_file).is_some() {
        clear_control_file(&cfg.control_file);
    }

    let connect = async || connect_authenticated(program, character, pid).await;
    let mut reconnect = ReconnectState::default();
    loop {
        if let Some(reason) = stop_requested(&cfg.control_file) {
            clear_control_file(&cfg.control_file);
            println!("Daemon stopped cleanly: {reason}");
            return Ok(());
        }

        let started = std::time::Instant::now();
        let dead_man = DeadMan {
            after: (deadman_timeout_s > 0).then(|| std::time::Duration::from_secs(deadman_timeout_s)),
            hooks: cfg.hooks.clone(),
            fallback_cmd: fallback_cmd.map(str::to_owned),
        };
        // The session claims the lease only while something is under way.
        let opened = match connect().await {
            Ok(connected) => Connections::open(connected, DAEMON_CONTROLLER_ID, false, sink.clone(), dead_man).await,
            Err(refused) => Err(refused),
        };
        let is_connected = opened.is_ok();
        let ended = match opened {
            Ok(mut flown) => {
                reconnect.note_connected();
                let mut options = RunOptions {
                    auto_escape: !stop_only,
                    auto_resume: !no_auto_resume,
                    log: sink.clone(),
                    detour_hook: cfg.detour_hook.clone(),
                    messenger: messenger(),
                    instance_id: flown.instance_id.clone(),
                    ..RunOptions::by(overlay.clone())
                };
                options.limits.self_character_id = flown.character_id;
                let (signals, heartbeat) = (Arc::clone(&flown.signals), Arc::clone(&flown.heartbeat));
                let session = run_arbiter_daemon_session(
                    &mut flown.client,
                    &cfg,
                    &options,
                    reconnect.reconnects,
                    signals,
                    heartbeat,
                );
                let ended = session.await;
                if let Some(sink) = &sink {
                    sink.flush();
                }
                flown.close().await;
                ended
            }
            Err(err) => Err(err),
        };
        let err = match ended {
            Ok(rep) => {
                println!(
                    "Daemon exited cleanly (ticks={}, escapes={}, stack_runs={})",
                    rep.ticks, rep.guard_escapes, rep.stack_runs
                );
                return Ok(());
            }
            Err(err) => err,
        };
        let wait = reconnect.record_disconnect(started.elapsed());
        if is_connected {
            let payload = json!({"error": format!("{err:#}"), "wait_s": wait.as_secs()});
            for hook in &cfg.hooks {
                let _ = hook.invoke("reconnect", &payload);
            }
            eprintln!("daemon connection lost ({err:#}); reconnecting within {} s", wait.as_secs());
        } else {
            eprintln!("daemon waiting for game client ({err:#}); retrying within {} s", wait.as_secs());
        }
        if let Some(cmd) = on_client_exit
            && reconnect.should_trigger_client_exit(
                now_unix_ms(),
                std::time::Duration::from_secs(client_exit_after_s),
                std::time::Duration::from_secs(DEFAULT_CLIENT_EXIT_COOLDOWN_S),
            )
        {
            let payload = json!({"error": format!("{err:#}"), "disconnected_after_s": client_exit_after_s});
            for hook in &cfg.hooks {
                let _ = hook.invoke("client_exit", &payload);
            }
            if let Err(spawn_err) = spawn_detached_command(cmd, "client_exit", &payload) {
                eprintln!("daemon --on-client-exit failed: {spawn_err:#}");
            }
        }
        wait_for_client(wait).await;
    }
}
