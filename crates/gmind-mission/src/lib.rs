//! Typed Ghost Protocol mission parser, linter, target resolver, safety check, and runner.

/// Package version combined with short git SHA when built from a git checkout (e.g. `0.2.1+9e41fc3`).
pub const BUILD_VERSION: &str = env!("GMIND_BUILD_VERSION");
/// Short git SHA at compile time (with `-dirty` suffix if tracked files were modified), or `"unknown"`.
pub const GIT_SHA: &str = env!("GMIND_GIT_SHA");
/// Rust target triple this binary was compiled for (e.g. `x86_64-pc-windows-msvc`).
pub const BUILD_TARGET: &str = env!("GMIND_TARGET");

pub mod arbiter;
pub mod daemon;
mod dry_run;
pub mod duel;
pub mod exec;
mod friends;
pub mod fuel;
pub mod group_fire;
pub mod guard;
pub mod lint;
mod machines;
pub mod mission;
pub mod overlay;
pub mod pack;
pub mod plan;
pub mod raid;
mod refine;
pub mod spar;
pub mod resolve;
pub mod runner;
pub mod safety;
mod session;
pub mod signature;
pub mod stack;
pub mod step;
pub mod telemetry;
mod under_way;
pub mod update;
pub mod when;
pub mod wire_replay;
#[cfg(test)]
mod wire_contract_tests;

pub use arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CommandProposal, EscapeMode, EscapeTick, GoalKind,
    GoalTick, IndustryJobState, IndustrySlot, ResourceSlot, ShipCommand, arbitrate,
    mission_to_active_goal,
};
pub use daemon::{
    CHARACTER_SHEET_POLL_INTERVAL, CharacterSheetTracker, DAEMON_CONTROLLER_ID, DAEMON_LEASE_RENEW_S, DAEMON_LEASE_TTL_S,
    DEFAULT_CLIENT_EXIT_AFTER_S, DEFAULT_CLIENT_EXIT_COOLDOWN_S, DEFAULT_DEADMAN_TIMEOUT_S,
    DaemonConfig, DaemonControl, DaemonHealth, DaemonReport, DaemonStatus, EventSignals,
    LEASE_HEARTBEAT_MAX_AGE, LIGHT_SECOND_M, LIGHT_YEAR_M, LeaseHeartbeat, MissionCheckpoint,
    PluginHook, ReconnectState, ShadowConfig, ShadowReport, SwapOptions, SwapReport,
    check_daemon_health, classify_skills_pipe_event, clear_control_file, default_daemon_dir, execute_daemon_swap,
    extract_system_security, is_incoming_combat_hit, park_requested, parse_combat_game_message, read_daemon_status,
    run_shadow_session, spawn_detached_command, stop_requested, summarize_scan_signatures, swap_requested,
    verify_staged_binary, write_park_request, write_stop_request, write_swap_request,
};
pub use duel::{
    CuttingLens, DEFAULT_LENS_RATIO_SPREAD, DEFAULT_RETREAT_HP_FRAC, DUEL_POLICY_SCHEMA,
    DuelAction, DuelAssessment, DuelPolicy, IN_FIGHT_HIT_WINDOW_S, InFightLensTracker,
    LensDistribution, LensGateOutcome, LensHitUpdate, LensModelConfig, PilotDuelPolicy,
    RangePolicyEntry, RecordedCombatHit, WhenAttacked, evaluate_duel_gate, fit_laser_base_hit,
    is_unknown_attacker_label, normalize_attacker_name, update_lens_from_hits,
};
pub use exec::ExecContext;
pub use exec::jump::most_casts;
pub use exec::wreck_fields::wreck_table_beside;
pub use exec::nav::{
    DEFAULT_DETOUR_HOOK_TIMEOUT, DetourQuery, DetourReply, WaypointDetourHook, leap_resume_cap_mj,
};
pub use fuel::{
    DEFAULT_ESCAPE_CAST_RESERVE_KG, DEFAULT_HOME_RETURN_CASTS_AWAY,
    DEFAULT_HOME_RETURN_CASTS_IN_HOME, DEFAULT_PER_CAST_FUEL_KG,
    FIELD_FUEL_COMBUSTIBLE_KG_PER_RUN, FIELD_FUEL_MAX_RUNS_PER_JOB, FIELD_FUEL_OUTPUT_KG_PER_RUN,
    FIELD_FUEL_OXIDISER_PER_RUN, FUEL_HEADROOM_LOG_INTERVAL, FuelHeadroom, FuelPolicy,
    HOME_ARRIVAL_RADIUS_M, OXIDISER_ELECTROLYSIS_KG_PER_RUN, OXIDISER_MAX_RUNS_PER_JOB,
    OXIDISER_OUTPUT_UNITS_PER_RUN, PREEMPTIVE_PRINT_TRIGGER_FACTOR, PreemptivePrintAction,
    RECIPE_FIELD_FUEL_ID, RECIPE_OXIDISER_ID, check_bingo_fuel_for_cast, compute_fuel_headroom,
};
pub use ghost_world;
pub use guard::{
    COLD_SPACE_CAST_DIST_M, FCU_LEAP_CLEAR_RANGE_M, LASER_KILL_RANGE_M, MAX_ESCAPE_LEAP_M,
    MAX_UNPROVEN_HEAT_SHADE_M, MIN_AWAY_ESCAPE_REPEAT_M, MIN_COLD_ESCAPE_REPEAT_M, cast_away,
    cast_to_cold_space, close_armed_attacker_needs_leap_first,
    cold_space_cast_candidates, ensure_leap_reachable, evaluate_guard_chain,
    next_escape_seed, open_range_escape_point, point_within_a_leap, recent_escape_points,
    record_recent_escape_point, seed_recent_escape_points, shade_within_a_leap,
    should_cast_out_of_heat, vary_away_escape_point,
};
pub use lint::{Diagnostic, LintOptions, LintReport, Severity, lint_mission, lint_steps};
pub use mission::{
    Mission, MissionDiff, ParamSpec, ParamType, PermissionBlock, Requirements,
    check_mission_permissions, derive_mission_permissions, diff_missions, explain_mission,
    format_mission_diff, format_mission_text, mission_sha256, parse_mission_doc_file,
    parse_mission_doc_str, parse_mission_with_params, printable, step_required_scopes, verify_safe_ascii,
};
pub use overlay::{
    AvoidZone, CastCapability, DEFAULT_ARMED_UNKNOWN_RADIUS_M, DEFAULT_OPPORTUNIST_PARKED_RADIUS_M,
    LocalOverlay, PilotProfile, PilotThreatAction, PilotThreatTier, default_atlas_path,
    default_overlay_path, load_default_atlas, load_default_overlay, load_overlay_from,
    save_overlay_to, starter_overlay_toml,
};
pub use pack::{
    PackImportReport, PackMissionEntry, default_missions_dir, derive_pack_name, import_pack,
    is_git_source, list_pack_missions, resolve_mission_path, sanitize_pack_name,
};
pub use plan::{
    ExecutionPlan, MAX_APPLY_DRIFT_M, PlanDiff, StepPlanDiff, apply_plan, build_plan, diff_plans, format_plan_diff,
};
pub use resolve::{
    ResolvedAbility, ResolvedAssembly, ResolvedGate, ResolvedModule, ResolvedTarget, ShadeGeometry,
    anti_sun_point, ball_id_json_value, compute_anti_sun_shade_point, resolve_ability,
    resolve_assembly, resolve_mining_module, resolve_module, resolve_stargate, resolve_target,
};
pub use runner::{FailedMission, RunOptions, RunReport, StepOutcome, run_missions};
pub use safety::{
    CRAFT_CLEAR_M, CRAFT_PARKED_SHADE_CLEAR_M, CRAFT_PARKED_SPEED_MPS, CRAFT_VERIFIED_SHADE_K,
    LiveTickExtras, NearbyShipSummary, PARKED_OK_CLOSE_FLOOR_M, SafetyLimits, SafetySnapshot,
    SafetyVerdict, StaggeredPollCache, build_live_world_state,
    build_live_world_state_from_tick, certify_jump_live, certify_start_mining_live,
    craft_player_hold, ensure_certified, evaluate_backup_decision, evaluate_inflight,
    evaluate_preflight, player_refusal_reason, read_live_tick_batch, read_safety_snapshot,
};
pub use session::run_arbiter_daemon_session;
pub use telemetry::{LogSink, LoggingClient};
pub use update::{
    DEFAULT_RELEASE_REPO, UpdateChannel, UpdateCheck, UpdateResult, check_for_update,
    extract_binary_from_archive, parse_sha256sums, release_target_for_current_host, run_update,
    select_release_assets, sha256_file_hex, stable_tag_is_newer, verify_archive_checksum,
};
pub use wire_replay::{
    FightReplayValidation, LensProgressionPoint, LiveWireProbeReport, PlayerVisit, WireBucket,
    WireProbeCheck, WireReplayConfig, WireReplayReport, WireSample, probe_live_wire_schema,
    replay_wire_logs,
};
pub use signature::{
    ALG_MLDSA44_ED25519, MISSION_SIG_CONTEXT, MissionSignature, OfficerEntry, OfficerKeypair,
    PeerEntry, PeerKind, SIG_BLOCK_END, SIG_BLOCK_START, ShutOut, TribeRoster, VerificationResult,
    build_officer_entry, compute_kid, default_roster_path, format_signature_block,
    load_default_roster, load_roster_from, parse_officer_snippet, save_roster_to,
    split_signed_mission_text, validate_officer_entry, verify_signed_mission_text,
};
pub use stack::{
    HotReloadEvent, MergedStep, NewMission, ResourceClaim, ResourceConflict, SavedWork, StackFile, StackFileEntry,
    StackProgress, StackedMission, StackedMissionSummary, StackedState, StepLane, add_to_stack, explain_stack,
    load_stack_file, load_stacked_missions_from_file, lock_stack_file, save_stack_file, take_off_stack, vet,
};
pub use step::{
    AssemblyTarget, MissionStep, ModuleTarget, Right, RiskOverrides, STEP_DOCS, ShipItemIdTarget, Step,
    StepDoc, Target, WreckLookout, mission_json_schema, parse_mission_str, parse_mission_values,
};
