//! Local private pilot overlay (never shared or touched by mission import).
//!
//! Holds personal tighter safety bounds, private avoid/kill zones, hostile pilot names, and
//! forbidden solar systems. The overlay can only tighten compiled safety limits; it can never
//! loosen them, except that the pilots it calls friends are no danger until they attack.

use crate::duel::WhenAttacked;
use crate::exec::dock::Keep;
use crate::fuel::FuelPolicy;
use crate::group_fire::Arms;
use crate::resolve::{norm, sub};
use crate::safety::{NearbyShipSummary, SafetyLimits, SafetySnapshot};
use anyhow::{Context, Result};
use ghost_world::safety_filter::point_to_segment_distance;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

/// File beside the overlay file that says what other players shoot with. See [`Arms`].
pub const WEAPONS_FILE: &str = "gmind-weapons.json";

/// One private avoid zone (for example a known hostile camp or kill zone), or a place that stops slugs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AvoidZone {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar_system_id: Option<u64>,
    pub position: [f64; 3],
    pub radius_m: f64,
}

/// Default parked clearance radius (m) for `opportunist` pilot profiles.
pub const DEFAULT_OPPORTUNIST_PARKED_RADIUS_M: f64 = 40_000.0;
/// Default clearance radius (m) for `armed_unknown` pilot profiles.
pub const DEFAULT_ARMED_UNKNOWN_RADIUS_M: f64 = 100_000.0;

/// Threat classification tier for a pilot listed in `LocalOverlay::pilot_profiles`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PilotThreatTier {
    /// Evade on sight at any range.
    Hunter,
    /// Evade at any range when closing; cap parked clearance at `parked_radius_m` (default 40 km),
    /// or watch-only when parked and `cast_ability == NonCaster` beyond close range.
    Opportunist,
    /// Evade within 100 km (or at any range when closing).
    ArmedUnknown,
    /// Explicitly marked neutral (no extra evasion beyond standard clearance).
    Neutral,
    /// No danger until they lock or hit the ship.
    Friend,
}

impl PilotThreatTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            PilotThreatTier::Hunter => "hunter",
            PilotThreatTier::Opportunist => "opportunist",
            PilotThreatTier::ArmedUnknown => "armed_unknown",
            PilotThreatTier::Neutral => "neutral",
            PilotThreatTier::Friend => "friend",
        }
    }
}

/// Observed casting capability for a pilot profile (guides escape primitive preference).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CastCapability {
    Casts,
    NonCaster,
    #[default]
    Unknown,
}

impl CastCapability {
    pub fn as_str(&self) -> &'static str {
        match self {
            CastCapability::Casts => "casts",
            CastCapability::NonCaster => "non_caster",
            CastCapability::Unknown => "unknown",
        }
    }
}

/// Generic tiered pilot threat entry stored in local private `overlay.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PilotProfile {
    pub name: String,
    pub tier: PilotThreatTier,
    #[serde(default)]
    pub cast_ability: CastCapability,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked_radius_m: Option<f64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// Decision produced by `LocalOverlay::evaluate_pilot_threat` for one observed player ship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PilotThreatAction {
    Evade {
        /// True when the threat is known not to carry casting gear so casting away beats a Leap.
        prefer_cast: bool,
        reason: String,
    },
    Watch {
        reason: String,
    },
    Ignore,
}

/// Where to fly inside one type of creche, for the `creche_exit` step. All places are in one frame of any
/// kind, and `hull` tells how the copy around the ship lies in it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrechePlan {
    /// Three boxes of its collision hull that lie far apart and not on one line.
    pub hull: [HullBox; 3],
    /// Points to fly by until one of the Keeper's Assemblies is in sight.
    pub way_in: Vec<[f64; 3]>,
    /// Points to fly by from there out of the creche.
    pub way_out: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HullBox {
    /// Its number, from 0, in the `boxes` that `get_collision_shapes` lists.
    pub number: usize,
    pub centre: [f64; 3],
}

/// Private per-pilot overlay stored locally in `~/.config/gmind/overlay.toml` (or `GMIND_OVERLAY`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalOverlay {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_player_clearance_m: Option<f64>,
    /// A larger distance than the default at which a cast starts from ships that it does not take along.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_cast_clearance_m: Option<f64>,
    /// A larger distance than the default from which an attacker counts, before any shot has hit the ship.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_weapon_reach_m: Option<f64>,
    /// The chance of losing the ship in a whole fight, by the `ships` of the duel policy, above which it leaves another
    /// ship as soon as it sees it: 0.1 by default, and at 1 it leaves none for that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leave_on_sight_above: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shell_injuries: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_overheat_margin_k: Option<f64>,
    /// While the Leap is not ready to get the ship away, distance decides about other players. When
    /// `true`, flights, casts, and jumps then watch parked non-hostile pilots beyond 5 km instead of
    /// aborting (matching `ContactTracker` tiered company rules for parked gate traffic). Setting
    /// `false` keeps strict 25 km refusal on all players at all times, as does a
    /// `min_player_clearance_m` above 25 km with that distance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_ship_name: Option<String>,
    /// Optional local path to a `ghost.duel_policy.v1` JSON file, by whose odds `when_attacked = "defend"` fights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duel_policy_path: Option<String>,
    /// What the ship does when a player locks or hits it: `"leave"` (the default), `"defend"` or `"fight"`.
    #[serde(default, skip_serializing_if = "is_leave")]
    pub when_attacked: WhenAttacked,
    /// Optional bingo-fuel, home-return, and pre-emptive D-Fuel/Oxidiser printing policy (`[fuel]`).
    #[serde(default, skip_serializing_if = "is_default_fuel_policy")]
    pub fuel: FuelPolicy,
    /// How much of which goods stays aboard when the ship throws some out to make room (`[keep]`).
    #[serde(default, skip_serializing_if = "Keep::is_empty")]
    pub keep: Keep,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_zones: Vec<AvoidZone>,
    /// Places at rest that stop slugs although no look shows them, each a sphere in a system, until
    /// `slug_blockers_until_s`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slug_blockers: Vec<AvoidZone>,
    /// The Unix time in seconds from which `slug_blockers` no longer hold, such as that of the next server restart,
    /// after which they may be gone. Without it they hold until the file drops them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slug_blockers_until_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_pilots: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pilot_profiles: Vec<PilotProfile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_systems: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routine_scopes: Vec<String>,
    /// Ways through the creches, by the type name of their structure (`[creches."Old Creche"]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub creches: BTreeMap<String, CrechePlan>,
    /// From the [`WEAPONS_FILE`] beside the overlay file.
    #[serde(skip)]
    pub arms: Arc<Arms>,
    /// When the two files were last written as of loading them, so that a later change is seen.
    #[serde(skip)]
    pub written: Option<(SystemTime, Option<SystemTime>)>,
}

fn is_leave(rule: &WhenAttacked) -> bool {
    *rule == WhenAttacked::Leave
}

fn is_default_fuel_policy(p: &FuelPolicy) -> bool {
    *p == FuelPolicy::default()
}

/// Which of these zones a place lies in, in words. `None` when it is in none.
pub(crate) fn avoided(zones: &[AvoidZone], solar_system_id: u64, point: [f64; 3]) -> Option<String> {
    for zone in zones {
        let off_m = norm(sub(point, zone.position));
        if zone.solar_system_id.is_none_or(|id| id == solar_system_id) && off_m <= zone.radius_m {
            return Some(format!(
                "destination is {:.1} km from local avoid zone \"{}\" (radius {:.1} km)",
                off_m / 1000.0,
                zone.name,
                zone.radius_m / 1000.0
            ));
        }
    }
    None
}

impl LocalOverlay {
    /// The first of the `slug_blockers` in the system `solar_system_id` that the line from `from` to `to` passes
    /// through, while they hold at `now_ms`.
    pub(crate) fn slug_blocker(&self, solar_system_id: u64, from: [f64; 3], to: [f64; 3], now_ms: u64) -> Option<&AvoidZone> {
        if self.slug_blockers_until_s.is_some_and(|until_s| now_ms / 1_000 >= until_s) {
            return None;
        }
        self.slug_blockers.iter().find(|zone| {
            zone.solar_system_id.is_none_or(|id| id == solar_system_id) && point_to_segment_distance(zone.position, from, to) <= zone.radius_m
        })
    }

    /// Applies the overlay to `base` limits. Can only tighten limits, never loosen them, but for the pilots it calls
    /// friends and `leave_on_sight_above`.
    pub fn tighten_limits(&self, mut base: SafetyLimits) -> SafetyLimits {
        if let Some(clearance) = self.min_player_clearance_m
            && clearance.is_finite()
        {
            base.keep_distance |= clearance > base.player_clearance_m;
            base.player_clearance_m = base.player_clearance_m.max(clearance);
        }
        if let Some(clearance) = self.min_cast_clearance_m
            && clearance.is_finite()
        {
            base.cast_clearance_m = base.cast_clearance_m.max(clearance);
        }
        if let Some(reach) = self.min_weapon_reach_m
            && reach.is_finite()
        {
            base.weapon_reach_m = base.weapon_reach_m.max(reach);
        }
        if let Some(chance) = self.leave_on_sight_above
            && (0.0..=1.0).contains(&chance)
        {
            base.leave_on_sight_above = chance;
        }
        if let Some(shell) = self.max_shell_injuries
            && shell.is_finite()
            && shell >= 0.0
        {
            base.max_shell_injuries = base.max_shell_injuries.min(shell);
        }
        if let Some(margin) = self.min_overheat_margin_k
            && margin.is_finite()
        {
            base.overheat_margin_k = base.overheat_margin_k.max(margin);
        }
        if let Some(parked_ok) = self.parked_ok {
            base.keep_distance |= !parked_ok;
            base.parked_ok = parked_ok;
        }
        base.arms = Arc::clone(&self.arms);
        base.avoid_pilots = self.avoid_pilots.clone();
        base.pilot_profiles = self.pilot_profiles.clone();
        base
    }

    /// Checks whether a candidate 3D destination falls inside a forbidden system or avoid zone.
    pub fn check_destination(&self, solar_system_id: u64, point: [f64; 3]) -> Option<String> {
        if self.avoid_systems.contains(&solar_system_id) {
            return Some(format!(
                "solar system {solar_system_id} is listed in local overlay avoid_systems"
            ));
        }
        avoided(&self.avoid_zones, solar_system_id, point)
    }

    /// Checks a live safety snapshot against forbidden systems and avoid zones. Pilots to avoid are part of
    /// the tightened limits.
    pub fn check_snapshot(&self, snap: &SafetySnapshot) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.avoid_systems.contains(&snap.solar_system_id) {
            reasons.push(format!(
                "current solar system {} is in local overlay avoid_systems",
                snap.solar_system_id
            ));
        }
        if let Some(pos) = snap.position
            && let Some(msg) = self.check_destination(snap.solar_system_id, pos)
        {
            reasons.push(msg);
        }
        reasons
    }

    /// Looks up a configured `PilotProfile` by case-insensitive pilot name.
    pub fn find_pilot_profile(&self, name: &str) -> Option<&PilotProfile> {
        if name.trim().is_empty() {
            return None;
        }
        self.pilot_profiles
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    /// Returns true if `name` is listed in `avoid_pilots` or has a `pilot_profiles` entry that is neither
    /// neutral nor a friend (used to decide whether a player beyond 25 km still needs 3D position resolution).
    pub fn is_tracked_pilot(&self, name: &str) -> bool {
        if name.trim().is_empty() {
            return false;
        }
        if let Some(p) = self.find_pilot_profile(name) {
            return !matches!(p.tier, PilotThreatTier::Neutral | PilotThreatTier::Friend);
        }
        self.avoid_pilots
            .iter()
            .any(|h| h.eq_ignore_ascii_case(name))
    }

    /// Evaluates one observed player ship against `avoid_pilots` and tiered `pilot_profiles`.
    pub fn evaluate_pilot_threat(
        &self,
        ship: &NearbyShipSummary,
        closing: bool,
    ) -> PilotThreatAction {
        if ship.npc || ship.name.trim().is_empty() {
            return PilotThreatAction::Ignore;
        }
        let parked = ship.speed_mps < crate::safety::CRAFT_PARKED_SPEED_MPS && !closing;

        if let Some(profile) = self
            .pilot_profiles
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(&ship.name))
        {
            let prefer_cast = profile.cast_ability == CastCapability::NonCaster;
            return match profile.tier {
                PilotThreatTier::Hunter => PilotThreatAction::Evade {
                    prefer_cast,
                    reason: format!(
                        "hunter \"{}\" detected {:.1} km away",
                        ship.name,
                        ship.distance_m / 1000.0
                    ),
                },
                PilotThreatTier::Opportunist => {
                    let cap_m = profile
                        .parked_radius_m
                        .unwrap_or(DEFAULT_OPPORTUNIST_PARKED_RADIUS_M);
                    if closing {
                        PilotThreatAction::Evade {
                            prefer_cast,
                            reason: format!(
                                "closing opportunist \"{}\" at {:.1} km",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                        }
                    } else if parked && profile.cast_ability == CastCapability::NonCaster {
                        if ship.distance_m <= crate::safety::CRAFT_PARKED_SHADE_CLEAR_M {
                            PilotThreatAction::Evade {
                                prefer_cast: true,
                                reason: format!(
                                    "parked non-caster opportunist \"{}\" within {:.1} km",
                                    ship.name,
                                    ship.distance_m / 1000.0
                                ),
                            }
                        } else {
                            PilotThreatAction::Watch {
                                reason: format!(
                                    "watching parked non-caster opportunist \"{}\" at {:.1} km",
                                    ship.name,
                                    ship.distance_m / 1000.0
                                ),
                            }
                        }
                    } else if ship.distance_m <= cap_m {
                        PilotThreatAction::Evade {
                            prefer_cast,
                            reason: format!(
                                "opportunist \"{}\" within {:.1} km (cap {:.0} km)",
                                ship.name,
                                ship.distance_m / 1000.0,
                                cap_m / 1000.0
                            ),
                        }
                    } else {
                        PilotThreatAction::Watch {
                            reason: format!(
                                "opportunist \"{}\" parked beyond {:.0} km ({:.1} km)",
                                ship.name,
                                cap_m / 1000.0,
                                ship.distance_m / 1000.0
                            ),
                        }
                    }
                }
                PilotThreatTier::ArmedUnknown => {
                    let cap_m = profile
                        .parked_radius_m
                        .unwrap_or(DEFAULT_ARMED_UNKNOWN_RADIUS_M);
                    if closing || ship.distance_m <= cap_m {
                        PilotThreatAction::Evade {
                            prefer_cast,
                            reason: format!(
                                "armed_unknown \"{}\" at {:.1} km",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                        }
                    } else {
                        PilotThreatAction::Watch {
                            reason: format!(
                                "watching armed_unknown \"{}\" at {:.1} km",
                                ship.name,
                                ship.distance_m / 1000.0
                            ),
                        }
                    }
                }
                PilotThreatTier::Neutral | PilotThreatTier::Friend => PilotThreatAction::Ignore,
            };
        }

        if self
            .avoid_pilots
            .iter()
            .any(|bad| bad.eq_ignore_ascii_case(&ship.name))
        {
            return PilotThreatAction::Evade {
                prefer_cast: false,
                reason: format!(
                    "avoided pilot \"{}\" detected {:.1} km away",
                    ship.name,
                    ship.distance_m / 1000.0
                ),
            };
        }
        PilotThreatAction::Ignore
    }

    /// Deterministic SHA-256 hex digest of this overlay so saved plans detect intel updates.
    pub fn sha256(&self) -> Result<String> {
        let bytes = serde_json::to_vec(self)?;
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        Ok(format!("{:x}", hasher.finalize()))
    }
}

/// Returns the default local overlay file path (`GMIND_OVERLAY` if set).
pub fn default_overlay_path() -> Result<PathBuf> {
    if let Some(override_path) = std::env::var_os("GMIND_OVERLAY").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(override_path));
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("gmind")
            .join("overlay.toml"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(xdg).join("gmind").join("overlay.toml"));
        }
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("gmind")
            .join("overlay.toml"))
    }
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA")
            .context("LOCALAPPDATA environment variable is not set")?;
        Ok(PathBuf::from(local).join("gmind").join("overlay.toml"))
    }
}

/// When the overlay at `path` and the [`WEAPONS_FILE`] beside it were last written, or `None` without an
/// overlay.
pub(crate) fn overlay_written(path: &Path) -> Option<(SystemTime, Option<SystemTime>)> {
    let written = |path: &Path| std::fs::metadata(path).ok()?.modified().ok();
    Some((written(path)?, written(&path.with_file_name(WEAPONS_FILE))))
}

/// Loads the local overlay from `path` (TOML or JSON) and the [`WEAPONS_FILE`] beside it. Returns
/// `Default` when missing.
pub fn load_overlay_from(path: &Path) -> Result<LocalOverlay> {
    if !path.exists() {
        return Ok(LocalOverlay::default());
    }
    let written = overlay_written(path);
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading local overlay {}", path.display()))?;
    let mut overlay: LocalOverlay = if path.extension().and_then(|e| e.to_str()) == Some("json") {
        serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON overlay {}", path.display()))?
    } else {
        toml::from_str(&text).with_context(|| format!("parsing TOML overlay {}", path.display()))?
    };
    overlay.arms = Arc::new(Arms::load(&path.with_file_name(WEAPONS_FILE))?);
    overlay.written = written;
    Ok(overlay)
}

/// Loads the default local overlay if present, else returns an empty default overlay.
pub fn load_default_overlay() -> Result<LocalOverlay> {
    let path = default_overlay_path()?;
    load_overlay_from(&path)
}

/// Returns the default local persistent spatial atlas path (`GMIND_ATLAS` if set).
pub fn default_atlas_path() -> Result<PathBuf> {
    if let Some(override_path) = std::env::var_os("GMIND_ATLAS").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(override_path));
    }
    let overlay = default_overlay_path()?;
    Ok(overlay
        .parent()
        .map(|p| p.join("atlas.json"))
        .unwrap_or_else(|| PathBuf::from("atlas.json")))
}

/// Loads the default local persistent `Atlas` if present, else returns an empty `Atlas`.
pub fn load_default_atlas() -> Result<ghost_world::Atlas> {
    let path = default_atlas_path()?;
    ghost_world::Atlas::load(&path)
}

/// Saves `overlay` to `path` as TOML, creating parent directories if needed.
pub fn save_overlay_to(path: &Path, overlay: &LocalOverlay) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating overlay directory {}", parent.display()))?;
    }
    let text = toml::to_string_pretty(overlay).context("serializing local overlay")?;
    std::fs::write(path, text)
        .with_context(|| format!("writing local overlay {}", path.display()))
}

/// Returns a commented starter `overlay.toml` template that pilots can customize locally.
pub fn starter_overlay_toml() -> &'static str {
    "# Local private gmind overlay (never shared or touched by mission import).\n\
     # This file can only tighten compiled safety limits, never loosen them, except that the pilots\n\
     # it calls friends are no danger until they attack, and for leave_on_sight_above.\n\
     \n\
     # A larger distance than this also counts while the Leap could get the ship away.\n\
     # min_player_clearance_m = 25000.0\n\
     # min_cast_clearance_m = 2500.0\n\
     # min_weapon_reach_m = 100000.0\n\
     # leave_on_sight_above = 0.1\n\
     # max_shell_injuries = 30.0\n\
     # min_overheat_margin_k = 50.0\n\
     \n\
     # Scopes considered routine by `gmind explain` (higher scopes are highlighted).\n\
     routine_scopes = [\"observe\", \"nav\"]\n\
     \n\
     # avoid_pilots = []\n\
     # avoid_systems = []\n\
     \n\
     # How much of a good stays aboard at least when a full hold throws some out.\n\
     # [keep]\n\
     # Nickel-iron = 94000\n\
     # \"Iron sulfide\" = 5000\n\
     \n\
     # The daemon tells `reserve_low` once when the ship has less fuel than this, with what it can make of its hold.\n\
     # [fuel]\n\
     # reserve_kg = 2000.0\n\
     \n\
     # [[pilot_profiles]]\n\
     # name = \"Example Pilot\"\n\
     # tier = \"friend\"\n\
     \n\
     # [[avoid_zones]]\n\
     # name = \"Example Hazard\"\n\
     # solar_system_id = 30000001\n\
     # position = [0.0, 0.0, 0.0]\n\
     # radius_m = 25000.0\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_overlay_names_goods_to_keep_by_their_amounts() {
        let text = "[keep]\nNickel-iron = 94000\n\"Iron sulfide\" = 5000.5\nDebris = 1e9\n";
        let read: LocalOverlay = toml::from_str(text).unwrap();
        assert_eq!(read.keep.to_string(), "Debris:1000000000,Iron sulfide:5000.5,Nickel-iron:94000");
        assert_eq!(toml::from_str::<LocalOverlay>(&toml::to_string(&read).unwrap()).unwrap(), read);
        // One that a slip in a name would leave without what its pilot wants to keep.
        let slip = toml::from_str::<LocalOverlay>("[keep]\n\"Nickel iron\" = 94000\n").unwrap_err().to_string();
        assert!(slip.contains("`keep` names \"Nickel iron\", which no ship throws out"), "{slip}");
        let starter = starter_overlay_toml().replace("# [keep]\n# Nickel-iron", "[keep]\nNickel-iron");
        assert_eq!(toml::from_str::<LocalOverlay>(&starter).unwrap().keep.to_string(), "Nickel-iron:94000");
    }

    #[test]
    fn a_slug_blocker_stands_in_the_lines_through_it_in_its_system_until_its_time() {
        let text = "slug_blockers_until_s = 2000\n[[slug_blockers]]\nname = \"Wall\"\nsolar_system_id = 7\nposition = [0, 7000, 0]\nradius_m = 1000\n";
        let read: LocalOverlay = toml::from_str(text).unwrap();
        assert_eq!(toml::from_str::<LocalOverlay>(&toml::to_string(&read).unwrap()).unwrap(), read);
        let stops = |system: u64, to: [f64; 3], now_s: u64| read.slug_blocker(system, [0.0; 3], to, now_s * 1_000).map(|zone| zone.name.as_str());
        assert_eq!(stops(7, [0.0, 14_000.0, 0.0], 1_999), Some("Wall"));
        // Past its edge, short of it, in another system, and once its time is over.
        assert_eq!(stops(7, [2_100.0, 14_000.0, 0.0], 1_999), None);
        assert_eq!(stops(7, [0.0, 5_900.0, 0.0], 1_999), None);
        assert_eq!(stops(8, [0.0, 14_000.0, 0.0], 1_999), None);
        assert_eq!(stops(7, [0.0, 14_000.0, 0.0], 2_000), None);
    }

    #[test]
    fn a_creche_plan_needs_three_boxes_of_the_hull() {
        let plan = |hull: &str| {
            let text = format!(
                "[creches.\"Old Creche\"]\nhull = [{hull}]\n\
                 way_in = [[0.0, 0.0, 800.0]]\nway_out = [[2500, -1500, 800], [6000, -1500, 800]]\n"
            );
            toml::from_str::<LocalOverlay>(&text)
        };
        let boxes = |count: usize| vec!["{ number = 7, centre = [1200, 0, 0] }"; count].join(", ");
        let read = plan(&boxes(3)).unwrap();
        let creche = &read.creches["Old Creche"];
        assert_eq!((creche.hull[2].number, creche.hull[2].centre), (7, [1_200.0, 0.0, 0.0]));
        assert_eq!((creche.way_in.len(), creche.way_out.len()), (1, 2));
        assert_eq!(toml::from_str::<LocalOverlay>(&toml::to_string(&read).unwrap()).unwrap(), read);
        assert!(plan(&boxes(2)).is_err());
    }

    #[test]
    fn overlay_only_tightens_safety_limits_and_blocks_avoid_zones() {
        let toml_text = r#"
min_player_clearance_m = 40000.0
max_shell_injuries = 15.0
min_overheat_margin_k = 10.0

[[avoid_zones]]
name = "Known Camp"
solar_system_id = 30000001
position = [12000.0, 0.0, 0.0]
radius_m = 25000.0
"#;
        let overlay: LocalOverlay = toml::from_str(toml_text).unwrap();
        let tightened = overlay.tighten_limits(SafetyLimits::default());
        assert_eq!(tightened.player_clearance_m, 40_000.0);
        assert_eq!(tightened.max_shell_injuries, 15.0);
        // 10 K is looser than default 50 K margin, so default 50 K must be preserved.
        assert_eq!(tightened.overheat_margin_k, 50.0);
        assert_eq!(tightened.cast_clearance_m, 2_500.0);
        for (asked, clearance_m) in [("4000.0", 4_000.0), ("1000.0", 2_500.0), ("inf", 2_500.0), ("nan", 2_500.0)] {
            let overlay: LocalOverlay = toml::from_str(&format!("min_cast_clearance_m = {asked}")).unwrap();
            assert_eq!(overlay.tighten_limits(SafetyLimits::default()).cast_clearance_m, clearance_m, "{asked}");
        }
        for (asked, reach_m) in [("150e3", 150_000.0), ("50e3", 100_000.0), ("inf", 100_000.0), ("nan", 100_000.0)] {
            let overlay: LocalOverlay = toml::from_str(&format!("min_weapon_reach_m = {asked}")).unwrap();
            assert_eq!(overlay.tighten_limits(SafetyLimits::default()).weapon_reach_m, reach_m, "{asked}");
        }
        for (asked, above) in [("0.25", 0.25), ("0.0", 0.0), ("1", 1.0), ("25", 0.1), ("-1", 0.1), ("nan", 0.1)] {
            let overlay: LocalOverlay = toml::from_str(&format!("leave_on_sight_above = {asked}")).unwrap();
            assert_eq!(overlay.tighten_limits(SafetyLimits::default()).leave_on_sight_above, above, "{asked}");
        }

        let hit = overlay.check_destination(30000001, [12_200.0, 0.0, 0.0]);
        assert!(hit.unwrap().contains("Known Camp"));
        assert!(overlay.check_destination(30000002, [12_200.0, 0.0, 0.0]).is_none());
    }

    #[test]
    fn an_overlay_brings_the_weapons_file_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let (path, weapons) = (dir.path().join("overlay.toml"), dir.path().join(WEAPONS_FILE));
        assert_eq!(overlay_written(&path), None);
        std::fs::write(&path, "avoid_pilots = []\n").unwrap();
        let alone = overlay_written(&path);
        assert_eq!(load_overlay_from(&path).unwrap().arms, Arc::default());

        std::fs::write(&weapons, r#"{"pilots": {"Someone": {"Cutting Laser": 2}}}"#).unwrap();
        assert_ne!(overlay_written(&path), alone);
        let overlay = load_overlay_from(&path).unwrap();
        assert_eq!(overlay.arms.known_pilots(), 1);
        assert_eq!(overlay.tighten_limits(SafetyLimits::default()).arms, overlay.arms);

        std::fs::write(&weapons, r#"{"pilots": "#).unwrap();
        let refused = format!("{:#}", load_overlay_from(&path).unwrap_err());
        assert!(refused.contains(WEAPONS_FILE), "{refused}");
    }

    #[test]
    fn tiered_pilot_profiles_distinguish_hunter_opportunist_and_non_caster() {
        let toml_text = r#"
[[pilot_profiles]]
name = "AlphaHunter"
tier = "hunter"
cast_ability = "casts"

[[pilot_profiles]]
name = "BetaOpp"
tier = "opportunist"
cast_ability = "non_caster"

[[pilot_profiles]]
name = "GammaOpp"
tier = "opportunist"
cast_ability = "casts"
"#;
        let overlay: LocalOverlay = toml::from_str(toml_text).unwrap();
        let make_ship = |name: &str, dist: f64, speed: f64| NearbyShipSummary {
            pilot_id: None,
            ball_id: "p".into(),
            name: name.into(),
            ship_name: String::new(),
            type_name: "Reflex".into(),
            npc: false,
            distance_m: dist,
            speed_mps: speed,
            speed_known: true,
            targeting_me: false,
            attacking_me: false,
            attacks_from_afar: false,
            position: None,
            friend: false,
        };

        // Hunter evades on sight at 200 km.
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("AlphaHunter", 200_000.0, 0.0), false),
            PilotThreatAction::Evade { prefer_cast: false, .. }
        ));
        // Parked non-caster opportunist at 35 km -> watch only.
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("BetaOpp", 35_000.0, 0.0), false),
            PilotThreatAction::Watch { .. }
        ));
        // Closing non-caster opportunist at 150 km -> evade preferring cast!
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("BetaOpp", 150_000.0, 60.0), true),
            PilotThreatAction::Evade { prefer_cast: true, .. }
        ));
        // Parked casting opportunist at 35 km (<= 40 km cap) -> evade; at 50 km -> watch.
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("GammaOpp", 35_000.0, 0.0), false),
            PilotThreatAction::Evade { .. }
        ));
        assert!(matches!(
            overlay.evaluate_pilot_threat(&make_ship("GammaOpp", 50_000.0, 0.0), false),
            PilotThreatAction::Watch { .. }
        ));
    }
}
