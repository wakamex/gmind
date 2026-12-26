//! Where an escape goes: by cast into cold space or away from an attacker, by Leap out of the reach of others, and
//! neither to where the ship has just been nor to a place without shade. `arbiter.rs` decides when, and which of them.

use crate::exec::cast::CAST_WAY_BLOCKED;
use crate::exec::dock::{FuelWanted, execute_refuel};
use crate::exec::escape::Interrupted;
use crate::exec::nav::NoWay;
use crate::exec::pace::{Patience, up_to};
use crate::exec::unseen::seen_lately;
use crate::group_fire::{Company, all_round};
use crate::resolve::parse_vec3;
use crate::runner::RunOptions;
use crate::safety::{SafetySnapshot, build_live_world_state, is_mild_sunlight, mark_group_fire};
use anyhow::{Result, bail};
pub use ghost_world::cast::{
    ESCAPE_LEAP_MIN_CAP_MJ, FCU_LEAP_CLEAR_RANGE_M, LASER_KILL_RANGE_M, MAX_UNPROVEN_HEAT_SHADE_M, can_cast_away,
    close_armed_attacker_needs_leap_first, leaps_from_a_player, point_within_a_leap, shade_within_a_leap,
    should_cast_for_escape, should_cast_out_of_heat,
};
use ghost_world::leap::simulate_leap_leg;
use ghost_world::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, ChainState, PLAYER_HUNTER_CLEAR_M, RiskEnvelope, SafetyCalibration, WorldState, chain,
    point_in_hazard_zone, point_in_kill_zone,
};
use ghost_world::shapes::{Vec3, add, cross, dot, norm, normalize, scale, sub};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::time::Instant;

/// Minimum distance (m) considered safely off-grid for fallback `cast_away` destinations.
const FAR_M: f64 = 1.0e9;
const MIN_OFFGRID_CAST_M: f64 = 100_000_000.0;
/// Primary outward cast distance (m) into cold open space away from every star.
pub const COLD_SPACE_CAST_DIST_M: f64 = 300_000_000_000.0;
/// Shorter cold-space fallback distance (m) if the 300 Gm quote has high spread or low arrival.
const COLD_SPACE_FALLBACK_DIST_M: f64 = 200_000_000_000.0;
/// Inner cold-space rings tried when 300/200 Gm cross a small system's edge (Sigils 0.8.3.0+)
/// or exceed fit accuracy without entering the Caustics.
const COLD_SPACE_RING_DISTANCES_M: [f64; 5] = [
    COLD_SPACE_CAST_DIST_M,
    COLD_SPACE_FALLBACK_DIST_M,
    100_000_000_000.0,
    50_000_000_000.0,
    15_000_000_000.0,
];
/// How far a cast takes the ship away from raiders where the sun hardly heats it. It charges for 3.7 s then, and for
/// 14.4 s to a place 300 million km away. That is farther than a Leap gets before the ship could be gone again, and than
/// a step flies back by Leap.
pub(crate) const HOP_M: f64 = 2_500_000.0;
/// Hard ceiling (m) on any single escape Leap target to reject stale cross-system coordinates.
pub const MAX_ESCAPE_LEAP_M: f64 = 2_000_000.0;
/// Minimum separation (m) from recent cold-space/atlas escape points so repeated escapes do not
/// revisit predictable coordinates.
pub const MIN_COLD_ESCAPE_REPEAT_M: f64 = 20_000_000_000.0;
/// Minimum separation (m) from recent `AwayThenShade` sublight/Leap escape points.
pub const MIN_AWAY_ESCAPE_REPEAT_M: f64 = 25_000.0;
/// Maximum number of recent escape points remembered in-process for anti-repeat filtering.
const MAX_RECENT_ESCAPE_POINTS: usize = 12;
/// Golden angle (rad) for well-distributed azimuth sampling around an escape cone.
const GOLDEN_ANGLE_RAD: f64 = 2.399_963_229_728_653;

static ESCAPE_RNG_COUNTER: AtomicU64 = AtomicU64::new(1);
static RECENT_ESCAPE_POINTS: OnceLock<Mutex<VecDeque<Vec3>>> = OnceLock::new();

fn recent_escape_store() -> &'static Mutex<VecDeque<Vec3>> {
    RECENT_ESCAPE_POINTS.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_RECENT_ESCAPE_POINTS)))
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn u64_unit_f64(x: u64) -> f64 {
    ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Returns a fresh per-escape entropy seed from wall clock, process ID, and monotonic counter.
pub fn next_escape_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    let seq = ESCAPE_RNG_COUNTER.fetch_add(1, Ordering::Relaxed);
    splitmix64(
        nanos
            ^ pid.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ seq.wrapping_mul(0xbf58_476d_1ce4_e5b9),
    )
}

/// Records an escape destination in the process-wide anti-repeat ring buffer.
pub fn record_recent_escape_point(point: Vec3) {
    if !point.iter().all(|c| c.is_finite()) {
        return;
    }
    if let Ok(mut guard) = recent_escape_store().lock() {
        guard.push_back(point);
        while guard.len() > MAX_RECENT_ESCAPE_POINTS {
            guard.pop_front();
        }
    }
}

/// Returns the most recently used escape points (oldest to newest).
pub fn recent_escape_points() -> Vec<Vec3> {
    recent_escape_store()
        .lock()
        .map(|g| g.iter().copied().collect())
        .unwrap_or_default()
}

/// Seeds the process-wide recent-escape ring buffer from persisted state (e.g. `daemon_state.json`).
pub fn seed_recent_escape_points(points: &[Vec3]) {
    if points.is_empty() {
        return;
    }
    if let Ok(mut guard) = recent_escape_store().lock() {
        for &pt in points {
            if !pt.iter().all(|c| c.is_finite()) {
                continue;
            }
            if guard.iter().all(|&existing| norm(sub(existing, pt)) > 1.0) {
                guard.push_back(pt);
            }
        }
        while guard.len() > MAX_RECENT_ESCAPE_POINTS {
            guard.pop_front();
        }
    }
}

fn threat_origin(state: &WorldState) -> Option<Vec3> {
    state
        .threats
        .attacker_pos
        .or(state.threats.known_hostile_pos)
        .or_else(|| {
            state
                .nearby_players
                .iter()
                .min_by(|a, b| norm(sub(a.pos, state.pos)).total_cmp(&norm(sub(b.pos, state.pos))))
                .map(|p| p.pos)
        })
        .or(state.threats.hazard_source_pos)
}

/// Computes an open-range emergency Leap destination 60 km away from the closest active threat
/// (or outward anti-sun when no threat position is known) so the ship rapidly clears the 12 km
/// Cutting Laser kill envelope before plotting a Cast.
pub fn open_range_escape_point(state: &WorldState, from: Vec3) -> Vec3 {
    straight_away(state, from, PLAYER_HUNTER_CLEAR_M.max(60_000.0))
}

/// Where a Leap that goes on until the escape lets go of it leads: as far as one may, but for what the ship still moves
/// before its order goes out.
pub(crate) fn far_escape_point(state: &WorldState, from: Vec3) -> Vec3 {
    straight_away(state, from, 0.95 * MAX_ESCAPE_LEAP_M)
}

fn straight_away(state: &WorldState, from: Vec3, far_m: f64) -> Vec3 {
    let dir = threat_origin(state)
        .and_then(|t| normalize(sub(from, t)))
        .or_else(|| normalize(sub(from, state.nearest_sun(from))))
        .unwrap_or([1.0, 0.0, 0.0]);
    add(from, scale(dir, far_m))
}

/// Guards a single escape Leap target against cross-system stale coordinates or capacitor infeasibility.
pub fn ensure_leap_reachable(point: Vec3, from: Vec3, state: &WorldState) -> Result<()> {
    let dist = norm(sub(point, from));
    if !dist.is_finite() || dist > MAX_ESCAPE_LEAP_M {
        bail!(
            "escape target {dist:.0} m away exceeds max Leap reach ({MAX_ESCAPE_LEAP_M:.0} m); replanning"
        );
    }
    if dist >= BACKUP_LEAP_MIN_DISTANCE_M {
        let leg = simulate_leap_leg(&state.ship_params, dist, 1_500.0, 0.8, false);
        let max_cap = state
            .cap_max_mj
            .max(state.cap_mj)
            .max(state.ship_params.cap_max_mj);
        if max_cap > 0.0 && leg.cap_used_mj > max_cap * 1.25 + 1.0 {
            bail!(
                "escape target {dist:.0} m away needs {:.1} MJ (exceeds full capacitor {max_cap:.1} MJ)",
                leg.cap_used_mj
            );
        }
    }
    Ok(())
}

/// Candidate cold open-space cast destinations 300 Gm (and 200 Gm fallback) outward away from
/// every star in the system, maximizing clearance from all stars while avoiding kill/hazard zones.
pub fn cold_space_cast_candidates(state: &WorldState) -> Vec<Vec3> {
    let suns = state.effective_suns();
    let nearest = state.nearest_sun(state.pos);
    let centroid = if suns.is_empty() {
        [0.0; 3]
    } else {
        let inv = 1.0 / (suns.len() as f64);
        let mut c = [0.0; 3];
        for s in &suns {
            c[0] += s[0] * inv;
            c[1] += s[1] * inv;
            c[2] += s[2] * inv;
        }
        c
    };
    let primary = normalize(sub(state.pos, nearest)).unwrap_or([1.0, 0.0, 0.0]);
    let ref_up = if primary[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize(cross(primary, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
    let v = normalize(cross(primary, u)).unwrap_or([0.0, 0.0, 1.0]);
    let non_threat_goal = if threat_origin(state).is_none()
        && !state.threats.under_active_fire
        && !state.threats.known_hostile_evade
    {
        state.mission_goal
    } else {
        None
    };

    let mut dirs = vec![primary];
    if let Some(goal) = non_threat_goal
        && let Some(to_goal) = normalize(sub(goal, state.pos))
    {
        dirs.push(to_goal);
    }
    if let Some(from_center) = normalize(sub(state.pos, centroid))
        && dot(from_center, primary) < 0.99
    {
        dirs.push(from_center);
    }
    dirs.extend([u, scale(u, -1.0), v, scale(v, -1.0)]);

    let min_star_dist = |pt: Vec3| -> f64 {
        suns.iter()
            .map(|&s| norm(sub(pt, s)))
            .fold(f64::INFINITY, f64::min)
    };
    let mut out = Vec::new();
    for dist_m in COLD_SPACE_RING_DISTANCES_M {
        let mut ring: Vec<(Vec3, f64, bool)> = dirs
            .iter()
            .enumerate()
            .map(|(idx, &d)| {
                let pt = add(state.pos, scale(d, dist_m));
                let msd = min_star_dist(pt);
                let direct_ok = if non_threat_goal.is_some() {
                    msd >= dist_m * 0.8
                } else {
                    idx == 0 && msd >= dist_m * 0.8
                };
                (pt, msd, direct_ok)
            })
            .filter(|(pt, _, _)| {
                !point_in_kill_zone(*pt, &state.kill_zones)
                    && !point_in_hazard_zone(*pt, &state.hazard_zones)
            })
            .collect();
        if let Some(goal) = non_threat_goal {
            ring.sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| norm(sub(a.0, goal)).total_cmp(&norm(sub(b.0, goal))))
                    .then_with(|| b.1.total_cmp(&a.1))
            });
        } else {
            ring.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.total_cmp(&a.1)));
        }
        let limit = if dist_m >= COLD_SPACE_FALLBACK_DIST_M {
            ring.len()
        } else {
            2
        };
        out.extend(ring.into_iter().take(limit).map(|(pt, _, _)| pt));
    }
    out
}

fn cold_space_cast_candidates_varied_ringed(
    state: &WorldState,
    recent: &[Vec3],
    seed: u64,
) -> Vec<(usize, Vec3)> {
    let suns = state.effective_suns();
    let nearest = state.nearest_sun(state.pos);
    let primary = normalize(sub(state.pos, nearest)).unwrap_or([1.0, 0.0, 0.0]);
    let ref_up = if primary[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize(cross(primary, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
    let v = normalize(cross(primary, u)).unwrap_or([0.0, 0.0, 1.0]);
    let min_star_dist = |pt: Vec3| -> f64 {
        suns.iter()
            .map(|&s| norm(sub(pt, s)))
            .fold(f64::INFINITY, f64::min)
    };

    let mut rng = splitmix64(seed);
    let mut fresh_out: Vec<(usize, Vec3)> = Vec::new();
    let mut stale_fallback: Vec<(usize, Vec3)> = Vec::new();

    for (ring_idx, &base_dist) in COLD_SPACE_RING_DISTANCES_M.iter().enumerate() {
        rng = splitmix64(rng ^ (ring_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let base_phi = u64_unit_f64(rng) * std::f64::consts::TAU;
        let mut ring_fresh: Vec<Vec3> = Vec::new();
        let mut ring_stale: Vec<Vec3> = Vec::new();

        for k in 0..8usize {
            rng = splitmix64(rng);
            let u_theta = u64_unit_f64(rng);
            rng = splitmix64(rng);
            let u_dist = u64_unit_f64(rng);

            let phi = base_phi + (k as f64) * GOLDEN_ANGLE_RAD;
            // Stay in the outward anti-sun hemisphere (20 to 72 deg off primary) while spreading
            // broadly across 3D bearings so repeated escapes from the same gate/hideout never
            // converge on a predictable straight-line ray.
            let theta = 0.35 + u_theta * 0.90;
            let dist_m = (base_dist * (0.72 + u_dist * 0.46)).max(10_000_000_000.0);

            let lateral = add(scale(u, phi.cos()), scale(v, phi.sin()));
            let dir = normalize(add(
                scale(primary, theta.cos()),
                scale(lateral, theta.sin()),
            ))
            .unwrap_or(primary);
            let pt = add(state.pos, scale(dir, dist_m));

            if min_star_dist(pt) < dist_m * 0.75
                || point_in_kill_zone(pt, &state.kill_zones)
                || point_in_hazard_zone(pt, &state.hazard_zones)
            {
                continue;
            }
            let far_from_recent = recent
                .iter()
                .all(|&r| norm(sub(pt, r)) >= MIN_COLD_ESCAPE_REPEAT_M);
            let far_from_picked = ring_fresh
                .iter()
                .all(|&p| norm(sub(pt, p)) >= MIN_COLD_ESCAPE_REPEAT_M);
            if far_from_recent && far_from_picked {
                ring_fresh.push(pt);
                if ring_fresh.len() >= 2 {
                    break;
                }
            } else if ring_stale.len() < 2 {
                ring_stale.push(pt);
            }
        }

        for pt in ring_fresh {
            fresh_out.push((ring_idx, pt));
        }
        for pt in ring_stale {
            stale_fallback.push((ring_idx, pt));
        }
    }

    fresh_out.extend(stale_fallback);
    // Append deterministic fallback candidates last so escape never fails solely because every
    // varied sample was excluded.
    for pt in cold_space_cast_candidates(state) {
        let d = norm(sub(pt, state.pos));
        let ring_idx = COLD_SPACE_RING_DISTANCES_M
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (d - *a).abs().total_cmp(&(d - *b).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        fresh_out.push((ring_idx, pt));
    }
    fresh_out
}

/// Places [`HOP_M`] away: straight ahead first, because the ship does not have to turn for that, and then to its sides
/// and behind it.
fn places_close_by(state: &WorldState, ahead: Vec3) -> impl Iterator<Item = Vec3> {
    let aside = normalize(cross(ahead, [0.0, 1.0, 0.0])).unwrap_or([1.0, 0.0, 0.0]);
    let up = cross(aside, ahead);
    let ways = [ahead, aside, scale(aside, -1.0), up, scale(up, -1.0), scale(ahead, -1.0)];
    ways.into_iter().map(|way| add(state.pos, scale(way, HOP_M))).filter(|place| {
        !point_in_kill_zone(*place, &state.kill_zones) && !point_in_hazard_zone(*place, &state.hazard_zones)
    })
}

/// Varies an `AwayThenShade` escape point's bearing (14 to 34 deg off the baseline vector, keeping
/// `dot >= 0.82` so motion remains strictly away from threats) and distance (90% to 120% within
/// Leap reach) while avoiding kill zones, hazard zones, close threat re-entry, and recent escape
/// points within `MIN_AWAY_ESCAPE_REPEAT_M` (25 km). Falls back to `escape_point` unchanged if no
/// varied point passes every safety check.
pub fn vary_away_escape_point(
    escape_point: Vec3,
    from: Vec3,
    state: &WorldState,
    recent: &[Vec3],
    seed: u64,
) -> Vec3 {
    let orig_vec = sub(escape_point, from);
    let orig_dist = norm(orig_vec);
    if !orig_dist.is_finite() || orig_dist < 1_000.0 {
        return escape_point;
    }
    let orig_dir = scale(orig_vec, 1.0 / orig_dist);
    let ref_up = if orig_dir[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize(cross(orig_dir, ref_up)).unwrap_or([0.0, 1.0, 0.0]);
    let v = normalize(cross(orig_dir, u)).unwrap_or([0.0, 0.0, 1.0]);

    let threat = threat_origin(state);
    let orig_threat_dist = threat.map(|t| norm(sub(escape_point, t)));
    let from_threat_dist = threat.map(|t| norm(sub(from, t)));
    let orig_clears_hunter = orig_threat_dist.is_some_and(|d| d >= PLAYER_HUNTER_CLEAR_M);
    let orig_moves_away = match (orig_threat_dist, from_threat_dist) {
        (Some(od), Some(fd)) => od > fd + 1_000.0,
        _ => false,
    };

    let mut rng = splitmix64(seed);
    let base_phi = u64_unit_f64(rng) * std::f64::consts::TAU;
    let mut fallback_varied: Option<Vec3> = None;

    for k in 0..12usize {
        rng = splitmix64(rng);
        let u_theta = u64_unit_f64(rng);
        rng = splitmix64(rng);
        let u_dist = u64_unit_f64(rng);

        let phi = base_phi + (k as f64) * GOLDEN_ANGLE_RAD;
        let theta = 0.24 + u_theta * 0.35; // ~14 to 34 deg -> cos(theta) >= 0.829
        let dist_m = (orig_dist * (0.90 + u_dist * 0.30)).min(MAX_ESCAPE_LEAP_M);
        let lateral = add(scale(u, phi.cos()), scale(v, phi.sin()));
        let dir = normalize(add(
            scale(orig_dir, theta.cos()),
            scale(lateral, theta.sin()),
        ))
        .unwrap_or(orig_dir);
        let cand = add(from, scale(dir, dist_m));

        if point_in_kill_zone(cand, &state.kill_zones)
            || point_in_hazard_zone(cand, &state.hazard_zones)
            || ensure_leap_reachable(cand, from, state).is_err()
        {
            continue;
        }
        if let Some(t) = threat {
            let cand_td = norm(sub(cand, t));
            if orig_clears_hunter && cand_td < PLAYER_HUNTER_CLEAR_M {
                continue;
            }
            if orig_moves_away
                && let Some(fd) = from_threat_dist
                && cand_td < fd + orig_dist * 0.5
            {
                continue;
            }
        }
        let far_from_recent = recent
            .iter()
            .all(|&r| norm(sub(cand, r)) >= MIN_AWAY_ESCAPE_REPEAT_M);
        if far_from_recent {
            return cand;
        }
        if fallback_varied.is_none() {
            fallback_varied = Some(cand);
        }
    }

    fallback_varied.unwrap_or(escape_point)
}

/// Evaluates `ghost_world::safety_filter::chain` against live telemetry and logs a replayable
/// `psf_snapshot` (`SnapshotKind::Chain`) when `options.log` is configured.
pub async fn evaluate_guard_chain(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    baseline_hull_damage: f64,
    step_index: Option<usize>,
    options: &RunOptions,
) -> (WorldState, ChainState) {
    let mut ws = build_live_world_state(client, snap, &options.overlay.avoid_zones).await;
    options.add_known_shade(snap.solar_system_id, &mut ws);
    if snap.hull_damage > baseline_hull_damage + 0.5 && !snap.stands_raiders {
        ws.threats.hull_damage_rose = true;
    }
    mark_group_fire(client, &mut ws, snap);
    let env = RiskEnvelope::default();
    let cal = SafetyCalibration::default();
    let state = chain(&ws, &env, &cal);
    if let Some(ref sink) = options.log {
        sink.write_chain_snapshot("guard_chain", step_index, &ws, &env, &state);
    }
    (ws, state)
}

/// Executes a Cast hop to a concrete 3D point or `target_id` during emergency escape.
async fn execute_escape_cast(
    client: &mut impl GhostClient,
    args: Value,
    options: &RunOptions,
) -> Result<()> {
    Box::pin(crate::exec::cast::execute_cast_escape_sequence(
        client,
        args,
        "escape_cast",
        options,
    ))
    .await
}

/// Checks whether a parsed cast quote is clean and safe to commit (ready verdict under
/// `evaluate_hop_quote` / `evaluate_cast_quote`, no miss/Caustics/system-edge risk, and landing
/// spread <= 500 km).
fn quote_is_clean(quote: &Value, is_point_hop: bool) -> bool {
    let Some(parsed) = ghost_world::cast::parse_cast_quote(quote) else {
        return false;
    };
    let verdict = if is_point_hop {
        ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false)
    } else {
        ghost_world::cast::evaluate_cast_quote(&parsed, 0.95)
    };
    verdict == ghost_world::cast::CastQuoteVerdict::Ready && parsed.landing_spread_m <= 500_000.0
}

/// Casts 300 Gm (falling back through 200 / 100 / 50 / 15 Gm rings when a smaller system's edge
/// or fit accuracy would otherwise risk the Caustics) outward into cold open space away from every
/// star. From raiders, who do not follow it, the ship casts only [`HOP_M`] away where the sun hardly heats it.
///
/// If a cold open-space quote reports `castable == false` solely because post-cast cooldown or
/// settle is still running (`cooldown_s > 0` / `settle_left_s > 0`), waits out up to 25 s of
/// cooldown and re-quotes before falling back to system sites (preventing fallback onto a sunlit
/// site right as cooldown expires).
pub async fn cast_to_cold_space(
    client: &mut impl GhostClient,
    state: &WorldState,
    options: &RunOptions,
) -> Result<Vec3> {
    let mut refueled = false;
    let mut cooldown = Patience::new(25, up_to(Duration::from_secs(2), options.poll_interval));
    let mut tried_per_ring: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut skipped_rings: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let recent = recent_escape_points();
    let seed = next_escape_seed();
    let mut ahead = None;
    if options.is_fleeing
        && state.threats.npc_fire_only
        && is_mild_sunlight(state.sunlit_external_k, options.limits.sunlit_k)
        && let Ok(input) = client.call("get_flight_input", json!({})).await
    {
        ahead = parse_vec3(&input["forward"]);
    }
    let close_by = ahead.into_iter().flat_map(|ahead| places_close_by(state, ahead));
    // Each of these counts as a ring of its own, because what is in the way of one may not be in the way of the next.
    let close_by = (COLD_SPACE_RING_DISTANCES_M.len()..).zip(close_by);

    for (ring_idx, pt) in close_by.chain(cold_space_cast_candidates_varied_ringed(state, &recent, seed)) {
        let distance = norm(sub(pt, state.pos));
        if skipped_rings.contains(&ring_idx) {
            continue;
        }
        let count = tried_per_ring.entry(ring_idx).or_insert(0);
        if *count >= 2 {
            continue;
        }
        *count += 1;

        let req = json!({
            "target_id": 0,
            "x": pt[0],
            "y": pt[1],
            "z": pt[2],
            "distance": distance,
        });
        let mut quote = client
            .call("get_cast_quote", req.clone())
            .await
            .unwrap_or_default();

        // Wait out brief post-cast cooldown/settle on cold open-space candidates instead of
        // burning through candidates during cooldown and landing on a sunlit fallback site.
        while !quote_is_clean(&quote, true) {
            if let Some(ref ctrl) = options.control_file
                && crate::daemon::stop_requested(ctrl).is_some()
            {
                break;
            }
            let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote) else {
                break;
            };
            if parsed.shielded {
                bail!("cannot cast to cold space while Displacement Shield is active");
            }
            let wait_s = match ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false) {
                ghost_world::cast::CastQuoteVerdict::WaitCooldown { seconds }
                | ghost_world::cast::CastQuoteVerdict::WaitSettle { seconds } => seconds,
                _ => break,
            };
            let wait = up_to(Duration::from_secs_f64(wait_s.clamp(0.1, 2.0)), options.poll_interval);
            if !cooldown.wait(client, &[], wait).await {
                break;
            }
            quote = client
                .call("get_cast_quote", req.clone())
                .await
                .unwrap_or_default();
        }
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote) {
            if parsed.shielded {
                bail!("cannot cast to cold space while Displacement Shield is active");
            }
            if matches!(
                ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false),
                ghost_world::cast::CastQuoteVerdict::Refuel { .. }
            ) && !refueled
            {
                refueled = true;
                let _ = execute_refuel(client, FuelWanted::default(), options, None).await;
                quote = client.call("get_cast_quote", req.clone()).await.unwrap_or_default();
            }
        }
        if quote_is_clean(&quote, true) {
            let begins = Instant::now();
            match execute_escape_cast(client, req, options).await {
                Err(err) if err.to_string().contains(CAST_WAY_BLOCKED) => continue,
                cast => cast?,
            }
            record_recent_escape_point(pt);
            if ring_idx < COLD_SPACE_RING_DISTANCES_M.len()
                && let Some(kept) = client.kept()
            {
                // Somebody who sees the ship vanish needs as long for the same cast as it did itself.
                kept.empty_place = Some((Instant::now(), Instant::now() + begins.elapsed()));
            }
            return Ok(pt);
        }
        // If this distance ring crosses the system edge or carries miss/Caustics risk, skip the
        // rest of this ring and step down to a closer ring immediately. A cast that breaks within
        // the ship's reach has something in its way, which another direction may not have.
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote)
            && match ghost_world::cast::evaluate_hop_quote(&parsed, 0.95, false) {
                ghost_world::cast::CastQuoteVerdict::LeavesSystem { .. }
                | ghost_world::cast::CastQuoteVerdict::MissRisk { .. } => true,
                ghost_world::cast::CastQuoteVerdict::LowArrivalRisk { .. } => {
                    parsed.min_reach_m.is_some_and(|reach| distance >= reach)
                }
                _ => false,
            }
        {
            skipped_rings.insert(ring_idx);
        }
    }
    bail!(NoWay("no cold open-space cast destination quoted clean".into()))
}

/// Casts away from danger: tries cold open space first (stepping inward from 300 Gm to 15 Gm so
/// small systems stay inside the system edge), then safe remembered `atlas_shades` (> 1 Gm), then
/// `list_cast_targets` preferring non-sites (stargates/celestials) before sites.
pub async fn cast_away(
    client: &mut impl GhostClient,
    state: &WorldState,
    options: &RunOptions,
) -> Result<String> {
    let casts_anyway = state.cap_mj < ESCAPE_LEAP_MIN_CAP_MJ;
    let options = &RunOptions { is_fleeing: true, casts_anyway, ..options.clone() };
    match cast_to_cold_space(client, state, options).await {
        Ok(pt) => {
            return Ok(format!(
                "CastToColdSpace [{:.0}, {:.0}, {:.0}]",
                pt[0], pt[1], pt[2]
            ));
        }
        Err(err)
            if err.is::<Interrupted>()
                || err.to_string().contains("Displacement Shield")
                || err.to_string().contains("held_still") =>
        {
            return Err(err);
        }
        Err(_) => {}
    }

    let mut refueled = false;

    // 2. Remembered safe atlas shades (> 1 Gm), preferring shades not recently used.
    let recent = recent_escape_points();
    let mut fresh_shades: Vec<Vec3> = Vec::new();
    let mut stale_shades: Vec<Vec3> = Vec::new();
    for &pt in &state.atlas_shades {
        if point_in_kill_zone(pt, &state.kill_zones)
            || point_in_hazard_zone(pt, &state.hazard_zones)
            || norm(sub(pt, state.pos)) <= FAR_M
        {
            continue;
        }
        if recent
            .iter()
            .all(|&r| norm(sub(pt, r)) >= MIN_COLD_ESCAPE_REPEAT_M)
        {
            fresh_shades.push(pt);
        } else {
            stale_shades.push(pt);
        }
    }
    // Rotate fresh shades using escape entropy so multiple safe shades are varied instead of
    // always picking the single farthest entry.
    if fresh_shades.len() > 1 {
        let rot = (next_escape_seed() as usize) % fresh_shades.len();
        fresh_shades.rotate_left(rot);
    }
    stale_shades.sort_by(|a, b| norm(sub(*b, state.pos)).total_cmp(&norm(sub(*a, state.pos))));
    fresh_shades.extend(stale_shades);
    if seen_lately(client).is_some() {
        // Home comes last, since somebody could follow the ship there.
        fresh_shades.sort_by_key(|shade| options.overlay.fuel.is_at_home_point(0, Some(*shade)));
    }
    for pt in fresh_shades.into_iter().take(10) {
        let distance = norm(sub(pt, state.pos));
        let req = json!({"target_id": 0, "x": pt[0], "y": pt[1], "z": pt[2], "distance": distance});
        let mut quote = client
            .call("get_cast_quote", req.clone())
            .await
            .unwrap_or_default();
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote)
            && parsed.shielded
        {
            bail!("cannot cast away while Displacement Shield is active");
        }
        if quote["fuel_short"] == true && !refueled {
            refueled = true;
            let _ = execute_refuel(client, FuelWanted::default(), options, None).await;
            quote = client.call("get_cast_quote", req.clone()).await.unwrap_or_default();
        }
        if quote_is_clean(&quote, true) {
            execute_escape_cast(client, req, options).await?;
            record_recent_escape_point(pt);
            return Ok(format!("CastToShade [{:.0}, {:.0}, {:.0}]", pt[0], pt[1], pt[2]));
        }
    }

    // 3. Fallback: list_cast_targets, non-sites before sites.
    let listed = client.call("list_cast_targets", json!({})).await?;
    let mut candidates: Vec<(u8, f64, u64, String)> = listed["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let d = t["distance"].as_f64()?;
            if d < MIN_OFFGRID_CAST_M {
                return None;
            }
            let id = t["target_id"]
                .as_u64()
                .or_else(|| t["target_id"].as_str()?.parse().ok())?;
            let name = t["name"].as_str().unwrap_or("target").to_owned();
            let is_site = t["kind"] == "site";
            let tier = match (is_site, d > FAR_M) {
                (false, true) => 0,
                (false, false) => 1,
                (true, true) => 2,
                (true, false) => 3,
            };
            Some((tier, d, id, name))
        })
        .collect();
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    let mut sunlit_fallback: Option<(u64, String)> = None;
    for (_, _, id, name) in candidates {
        let req = json!({"target_id": id});
        let mut quote = client
            .call("get_cast_quote", req.clone())
            .await
            .unwrap_or_default();
        if let Some(parsed) = ghost_world::cast::parse_cast_quote(&quote)
            && parsed.shielded
        {
            bail!("cannot cast away while Displacement Shield is active");
        }
        if quote["fuel_short"] == true && !refueled {
            refueled = true;
            let _ = execute_refuel(client, FuelWanted::default(), options, None).await;
            quote = client.call("get_cast_quote", req.clone()).await.unwrap_or_default();
        }
        if quote_is_clean(&quote, false) {
            let dest_temp = quote["external_k"]
                .as_f64()
                .or_else(|| quote["destination_external_k"].as_f64())
                .or_else(|| quote["temperature_k"].as_f64());
            if dest_temp.is_some_and(|t| t >= ghost_world::SHADOW_TEMP_K) {
                if sunlit_fallback.is_none() {
                    sunlit_fallback = Some((id, name));
                }
                continue;
            }
            execute_escape_cast(client, req, options).await?;
            return Ok(format!("CastAway to \"{name}\" (target_id {id})"));
        }
    }
    if let Some((id, name)) = sunlit_fallback {
        execute_escape_cast(client, json!({"target_id": id}), options).await?;
        return Ok(format!("CastAway to \"{name}\" (target_id {id})"));
    }
    bail!("no safe destination available for cast_away")
}

/// How near to its goal a Leap away comes to rest. It ends 2 to 4 km short, and up to 4 km beside its line because it
/// engages while the ship still turns.
const ENDS_WITHIN_M: f64 = 5_000.0;

/// A place that one Leap from `here` takes the ship to where nobody could hit it before it got away from
/// there as well: `away`, or one in another direction or a few times as far.
pub(crate) fn place_aside(company: &Company, ws: &WorldState, here: Vec3, away: Vec3) -> Option<Vec3> {
    let cap_left_mj =
        |way_m: f64| ws.cap_mj - simulate_leap_leg(&ws.ship_params, way_m, 0.0, 0.8, false).cap_used_mj;
    let away = sub(away, here);
    let far_m = (1..=4).map(|times| f64::from(times) * norm(away));
    let far_m = far_m.take_while(|way_m| cap_left_mj(*way_m) >= ESCAPE_LEAP_MIN_CAP_MJ);
    let ways: Vec<Vec3> = normalize(away).into_iter().chain(all_round()).collect();
    let mut places = far_m.flat_map(|way_m| ways.iter().map(move |way| add(here, scale(*way, way_m))));
    places.find(|place| {
        !point_in_kill_zone(*place, &ws.kill_zones)
            && !point_in_hazard_zone(*place, &ws.hazard_zones)
            && company.is_out_of_reach(*place, ENDS_WITHIN_M)
    })
}

/// Places in the system of the ship where it was to find shade and stood in the sun, or to which it found no
/// way.
#[derive(Debug, Default)]
pub struct NoShade(Mutex<(u64, Vec<Vec3>)>);

impl NoShade {
    /// The places in this system. Those in any other are forgotten.
    fn known_in(&self, solar_system_id: u64) -> MutexGuard<'_, (u64, Vec<Vec3>)> {
        let mut known = self.0.lock().expect("nothing panics while holding it");
        if known.0 != solar_system_id {
            *known = (solar_system_id, Vec::new());
        }
        known
    }

    /// Has `ws` look for shade elsewhere.
    pub(crate) fn leave_out(&self, solar_system_id: u64, ws: &mut WorldState) {
        let known = self.known_in(solar_system_id);
        ws.no_shade.clone_from(&known.1);
        ws.failed_shades_in_system = known.1.len() as u32;
    }

    /// Adds a place after a flight there is over, which has ended with `end`.
    pub(crate) fn add(
        &self,
        client: &mut impl GhostClient,
        goal_id: Option<&str>,
        snap: &SafetySnapshot,
        point: Vec3,
        end: &str,
    ) {
        self.known_in(snap.solar_system_id).1.push(point);
        let what = json!({
            "goal_id": goal_id, "point": point, "end": end, "external_k": snap.external_k,
            "position": snap.position,
        });
        client.log_change("no_shade", &format!("{point:?}"), what);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::LeapGame;
    use crate::safety::read_safety_snapshot;
    use gmind_client::MockClient;

    #[tokio::test(start_paused = true)]
    async fn a_place_without_shade_is_forgotten_once_the_ship_is_in_another_system() {
        let (known, mut game) = (NoShade::default(), LeapGame::with_small_rock());
        let mut snap = read_safety_snapshot(&mut game, &RunOptions::default().limits).await.unwrap();
        for system in [1, 2] {
            snap.solar_system_id = system;
            known.add(&mut game, None, &snap, [1.0; 3], "arrived");
        }
        let left_out = [2, 1, 2].map(|system| {
            let mut ws = WorldState::default();
            known.leave_out(system, &mut ws);
            ws.no_shade.len()
        });
        assert_eq!(left_out, [1, 0, 0]);
    }

    #[tokio::test]
    async fn a_cast_away_tries_other_directions_where_something_is_in_its_way() {
        // First to every side close by, where a ship may go that flees raiders in weak sunlight.
        for (reach_m, raiders, quotes) in
            [(400.0e9, false, 10), (10.0e9, false, 5), (400.0e9, true, 16), (10.0e9, true, 11)]
        {
            let mut client = gmind_client::MockClient::new();
            client.set_default("get_cast_quote", json!({
                "castable": true, "within_system": true, "arrival": 0.12, "break_chance": 0.88,
                "break_warning": true, "reaches": {"charge": reach_m},
            }));
            client.set_default("get_flight_input", json!({"forward": [0.0, 0.0, 1.0]}));
            let mut ship = WorldState { pos: [500.0e9, 0.0, 0.0], sunlit_external_k: 100.0, ..Default::default() };
            ship.threats.npc_fire_only = raiders;
            let options = RunOptions { is_fleeing: true, ..Default::default() };
            cast_to_cold_space(&mut client, &ship, &options).await.unwrap_err();
            let asked = client.history().iter().filter(|call| call.command == "get_cast_quote").count();
            assert_eq!(asked, quotes, "with a reach of {reach_m:.0} m");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_ship_that_flees_raiders_in_weak_sunlight_casts_a_short_way() {
        for (is_fleeing, npc_fire_only, sunlit_external_k, goes_far) in [
            (true, true, 100.0, false),
            (false, true, 100.0, true),
            (true, false, 100.0, true),
            (true, true, 480.0, true),
        ] {
            let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
            let mut state = WorldState { pos: game.position, sunlit_external_k, ..Default::default() };
            state.threats.npc_fire_only = npc_fire_only;
            let options = RunOptions { is_fleeing, ..Default::default() };
            let place = cast_to_cold_space(&mut game, &state, &options).await.unwrap();
            let far_m = norm(sub(place, state.pos));
            assert_eq!(far_m > 1.0e10, goes_far, "{:.0} km", far_m / 1_000.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_cast_that_is_broken_off_leaves_the_rest_to_a_leap() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.players = vec![("Stranger", add(here, [0.0, 8_000.0, 0.0]), [0.0; 3])];
        game.hits = vec![(7.0, 26.0)];
        let ws = WorldState { pos: here, atlas_shades: vec![[5.0e9, 0.0, 0.0]], ..Default::default() };
        let error = cast_away(&mut game, &ws, &RunOptions::default()).await.unwrap_err();
        assert!(error.is::<Interrupted>() && game.plots.len() == 1, "{error:#}");
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_cast_goes_although_it_takes_somebody_along() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        game.players = vec![("Stranger", add(here, [0.0, 38.0, 0.0]), [0.0; 3])];
        let ws = WorldState { pos: here, ..Default::default() };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&path, "gmind-test").unwrap();
        cast_away(&mut game, &ws, &RunOptions { log: Some(sink.clone()), ..Default::default() }).await.unwrap();
        assert_eq!((game.carried, game.plots.len()), (vec!["Stranger"], 1));
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let records = log.lines().map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap());
        let told: Vec<_> = records.filter(|r| r["name"] == "cast_would_carry").map(|r| r["payload"].clone()).collect();
        let who = json!({"ship": "Stranger", "distance_m": 38.0, "payload_kg": 4_350_000.0, "own_kg": 1_750_000.0,
            "goes": true});
        assert_eq!(told, [who]);
    }

    #[test]
    fn the_ship_steps_aside_to_a_place_out_of_everyones_reach() {
        let players = |players: &[(&str, Vec3)]| -> Company {
            let player = |(name, km): &(&str, Vec3)| crate::safety::NearbyShipSummary {
                name: (*name).into(),
                distance_m: 1_000.0 * norm(*km),
                position: Some(scale(*km, 1_000.0)),
                ..Default::default()
            };
            let players: Vec<_> = players.iter().map(player).collect();
            let arms: crate::group_fire::Arms = serde_json::from_str(
                r#"{"pilots": {"Sniper": {"Long Gun": 1}},
                    "weapons": {"Long Gun": {"range_m": 90000, "speed_mps": null, "damage_by_s": [900]}}}"#,
            )
            .unwrap();
            let danger = crate::group_fire::Exposure::new(&players, &arms, 2_100.0, 4_000.0);
            Company::new([0.0; 3], players, std::sync::Arc::new(arms), &danger)
        };
        let mut ws = WorldState { cap_mj: 250.0, ..Default::default() };
        ws.ship_params.leap_speed_mps = 6_500.0;
        let away = [-60_000.0, 0.0, 0.0];
        let one = players(&[("Someone", [3.0, 0.0, 0.0])]);
        assert_eq!(place_aside(&one, &ws, [0.0; 3], away), Some(away));
        // Someone else is there.
        let two = players(&[("Someone", [3.0, 0.0, 0.0]), ("Someone", [-70.0, 0.0, 0.0])]);
        let place = place_aside(&two, &ws, [0.0; 3], away).unwrap();
        let clear_m = [3_000.0, -70_000.0].map(|x| norm(sub(place, [x, 0.0, 0.0])));
        assert!(clear_m[0].min(clear_m[1]) > 34_000.0 && (norm(place) - 60_000.0).abs() < 1.0, "{place:?}");
        // They have the ship in reach from 34 km, and it can end up 5 km from the place.
        let beside = |km: f64| players(&[("Someone", [3.0, 0.0, 0.0]), ("Someone", [-60.0, 0.0, km])]);
        assert_eq!(place_aside(&beside(39.0), &ws, [0.0; 3], away), Some(away));
        assert_ne!(place_aside(&beside(38.0), &ws, [0.0; 3], away), Some(away));
        // They reach farther.
        let sniper = players(&[("Sniper", [3.0, 0.0, 0.0])]);
        assert_eq!(place_aside(&sniper, &ws, [0.0; 3], away), Some([-120_000.0, 0.0, 0.0]));
        // Not into a place to keep out of.
        ws.hazard_zones = vec![(away, 5_000.0)];
        let place = place_aside(&one, &ws, [0.0; 3], away).unwrap();
        assert!(norm(sub(place, away)) > 5_000.0, "{place:?}");
        // The charge has to last for the Leap back out, too.
        ws.cap_mj = 41.0;
        assert_eq!(place_aside(&one, &ws, [0.0; 3], away), None);
    }

    #[test]
    fn cold_space_candidates_avoid_stars_and_kill_zones() {
        let ws = WorldState {
            pos: [10_000.0, 0.0, 0.0],
            sun_pos: [0.0, 0.0, 0.0],
            suns: vec![[0.0, 0.0, 0.0], [0.0, 50_000_000.0, 0.0]],
            ..WorldState::default()
        };
        let cands = cold_space_cast_candidates(&ws);
        assert!(cands.len() >= 5);
        for pt in cands.iter().take(5) {
            assert!(norm(sub(*pt, ws.pos)) >= COLD_SPACE_FALLBACK_DIST_M - 1.0);
        }
    }

    #[test]
    fn cold_space_candidates_varied_differ_across_seeds_and_avoid_recent_points() {
        let ws = WorldState {
            pos: [-8_000_000_000_000.0, 15_000.0, -4_000_000_000_000.0],
            sun_pos: [0.0, 0.0, 0.0],
            suns: vec![[0.0, 0.0, 0.0]],
            ..WorldState::default()
        };
        let mut chosen: Vec<Vec3> = Vec::new();
        for seed in [101u64, 202, 303, 404, 505, 606] {
            let cands = cold_space_cast_candidates_varied_ringed(&ws, &chosen, seed);
            assert!(cands.len() >= 8);
            let (_, first) = cands[0];
            // Distance varies within the 300 Gm ring band (0.72..=1.18 * 300 Gm).
            let dist = norm(sub(first, ws.pos));
            assert!(
                (215_000_000_000.0..=355_000_000_000.0).contains(&dist),
                "unexpected ring distance {dist}"
            );
            // Must stay clear of every previously chosen point by at least 20 Gm.
            for prev in &chosen {
                assert!(
                    norm(sub(first, *prev)) >= MIN_COLD_ESCAPE_REPEAT_M,
                    "repeated escape point too close: {} m",
                    norm(sub(first, *prev))
                );
            }
            // Must stay in the outward anti-sun hemisphere.
            let outward = normalize(sub(ws.pos, ws.sun_pos)).unwrap();
            let dir = normalize(sub(first, ws.pos)).unwrap();
            assert!(dot(dir, outward) > 0.25, "bearing not outward: {}", dot(dir, outward));
            chosen.push(first);
        }
        // Distances and bearings should genuinely vary, not lock onto one fixed radius.
        let dists: Vec<f64> = chosen.iter().map(|&p| norm(sub(p, ws.pos))).collect();
        let min_d = dists.iter().copied().fold(f64::INFINITY, f64::min);
        let max_d = dists.iter().copied().fold(0.0_f64, f64::max);
        assert!(max_d - min_d > 10_000_000_000.0, "distances did not vary: {dists:?}");
    }

    #[tokio::test]
    async fn consecutive_cast_to_cold_space_calls_pick_distinct_destinations() {
        let mut client = MockClient::new();
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 5000.0, "fuel_short": false}),
        );
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("list_ships", json!({"ships": []}));
        for _ in 0..3 {
            client.push_reply(
                "get_cast_status",
                json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
            );
            client.push_reply(
                "get_cast_status",
                json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
            );
        }
        client.set_default("cast_commit", json!({"ok": true}));

        let ws = WorldState {
            pos: [-8_000_000_000_000.0, 15_000.0, -4_000_000_000_000.0],
            sun_pos: [0.0, 0.0, 0.0],
            ..WorldState::default()
        };
        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let p1 = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        let p2 = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        let p3 = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        assert!(norm(sub(p1, p2)) >= MIN_COLD_ESCAPE_REPEAT_M);
        assert!(norm(sub(p2, p3)) >= MIN_COLD_ESCAPE_REPEAT_M);
        assert!(norm(sub(p1, p3)) >= MIN_COLD_ESCAPE_REPEAT_M);
    }

    #[tokio::test]
    async fn an_escape_cast_that_would_break_gives_way_to_the_next_candidate() {
        let mut client = MockClient::new();
        // The first one would break from where the ship is once it has turned.
        let quote = |arrival: f64| json!({"castable": true, "arrival": arrival, "landing_spread": 5000.0, "fuel_short": false});
        client.push_reply("get_cast_quote", quote(1.0));
        client.push_reply("get_cast_quote", quote(0.0));
        client.set_default("get_cast_quote", quote(1.0));
        for command in ["cast_plot", "cast_abort", "cast_commit"] {
            client.set_default(command, json!({"ok": true}));
        }
        client.set_default("list_ships", json!({"ships": []}));
        for _ in 0..2 {
            client.push_reply(
                "get_cast_status",
                json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
            );
        }
        client.push_reply(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        let ws = WorldState {
            pos: [-8_000_000_000_000.0, 15_000.0, -4_000_000_000_000.0],
            ..WorldState::default()
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let landed = cast_to_cold_space(&mut client, &ws, &opts).await.unwrap();
        let named = |name: &str| {
            client.history().iter().filter(|c| c.command == name).collect::<Vec<_>>()
        };
        let plots = named("cast_plot");
        assert_eq!((plots.len(), named("cast_commit").len()), (2, 1));
        assert_ne!(plots[0].arguments["x"], landed[0]);
        assert_eq!(plots[1].arguments["x"], landed[0]);
    }

    #[test]
    fn vary_away_escape_point_varies_safely_away_from_threat_and_recent_points() {
        let from = [0.0, 0.0, 0.0];
        let attacker = [-5_000.0, 0.0, 0.0];
        let base_escape = [150_000.0, 0.0, 0.0];
        let mut ws = WorldState {
            pos: from,
            ..WorldState::default()
        };
        ws.threats.under_active_fire = true;
        ws.threats.attacker_pos = Some(attacker);

        let mut recent: Vec<Vec3> = Vec::new();
        let orig_dir = normalize(sub(base_escape, from)).unwrap();
        for seed in [11u64, 22, 33, 44, 55] {
            let varied = vary_away_escape_point(base_escape, from, &ws, &recent, seed);
            let dir = normalize(sub(varied, from)).unwrap();
            assert!(
                dot(dir, orig_dir) >= 0.80,
                "varied away escape deflected too far: dot={}",
                dot(dir, orig_dir)
            );
            assert!(
                norm(sub(varied, attacker)) >= PLAYER_HUNTER_CLEAR_M,
                "varied away escape too close to threat"
            );
            assert!(ensure_leap_reachable(varied, from, &ws).is_ok());
            for prev in &recent {
                assert!(
                    norm(sub(varied, *prev)) >= MIN_AWAY_ESCAPE_REPEAT_M,
                    "varied away escape repeated within 25 km: {} m",
                    norm(sub(varied, *prev))
                );
            }
            recent.push(varied);
        }
    }
}
