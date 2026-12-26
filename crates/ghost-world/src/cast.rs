//! Shared Ghost Protocol self-cast quote/status parsing, state machine, chance of a laid cast,
//! solar-scatter dogleg geometry, Stargate prompt classification, and escape-cast policy.
//!
//! Used by both `gmind-mission` and external consumers so live `get_cast_quote`, `get_cast_status`,
//! `cast_plot`, `cast_commit`, and combat/thermal escape-cast decisions share one tested source of
//! truth.

use crate::leap::simulate_leap_leg;
use crate::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, BackupPlan, BackupPrimitive, WorldState, cast_is_sooner,
    triggering_company_raider,
};
use crate::shapes::{Vec3, norm, sub};
use crate::thermal::CAST_HEAT_LIMIT_K;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Minimum in-system hop-cast distance in metres.
pub const HOP_MIN_M: f64 = 1_000.0;
/// Maximum distance (m) to trust an unproven live rock shadow in >= 500 K heat when casting gear
/// is fitted: farther than this, casting outward to cold open space beats a long sunlit Leap.
pub const MAX_UNPROVEN_HEAT_SHADE_M: f64 = 150_000.0;

/// How much wider casts from laid Torches scatter than the game quotes. Four landings lay 5.1e12 m (rms) off
/// the line between the stars, at a quote of 1.3e12 m. Fitted casts scatter as quoted.
const LAID_SCATTER_PER_QUOTED: f64 = 4.0;
/// The chance a cast from laid Torches has to give of arriving, and of coming down where it should.
pub const LAID_CAST_SURE: f64 = 0.95;

/// The chance that a cast from three laid Torches comes down within `room_m` of its aim, when the game quotes
/// `landing_spread_m` for it. Over 224 fitted casts, the distances followed this from the quoted spread, which
/// for casts from three Torches to other stars was 3 millionths of the way.
///
/// A cast to another star has as much room as the size of its system, the distance of the outermost Stargate
/// from the star. It aims before the star: four landings give 1.8 sizes, and the system ends at 2.5. The star
/// map shows the size of a system only once the pilot has been there, and guesses it until then.
pub fn laid_cast_chance(room_m: f64, landing_spread_m: f64) -> f64 {
    1.0 - (-(room_m / (LAID_SCATTER_PER_QUOTED * landing_spread_m)).powi(2)).exp()
}

/// Parsed live response from `get_cast_quote`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CastQuote {
    pub target_id: u64,
    pub castable: bool,
    pub limit: String,
    pub distance_m: f64,
    pub arrival: f64,
    pub charge_s: Option<f64>,
    pub transit_s: Option<f64>,
    pub landing_spread_m: f64,
    pub cooldown_s: f64,
    pub settle_left_s: f64,
    pub wait_after_s: f64,
    pub fuel_kg: Option<f64>,
    pub fuel_held_kg: Option<f64>,
    pub fuel_open_kg: Option<f64>,
    pub fuel_travel_kg: Option<f64>,
    pub fuel_short: bool,
    pub fuel_kind: Option<String>,
    pub heat_k: f64,
    pub temperature_k: Option<f64>,
    pub heat_limit_k: f64,
    pub walled: bool,
    pub wall_mw: Option<f64>,
    pub spare_mw: Option<f64>,
    pub no_generator: bool,
    pub over_capacity: bool,
    pub why_not: Option<String>,
    /// Whether the cast destination stays inside the current solar system (Sigils 0.8.3.0+).
    #[serde(default)]
    pub within_system: Option<bool>,
    /// True when the cast crosses the current system's edge (Sigils 0.8.3.0+).
    #[serde(default)]
    pub leaves_system: bool,
    /// True when the destination itself lies in the Caustics (Sigils 0.8.3.0+).
    #[serde(default)]
    pub caustics: bool,
    /// Probability `[0.0, 1.0]` of missing the destination (legacy alias).
    #[serde(default)]
    pub miss_chance: Option<f64>,
    /// Probability `[0.0, 1.0]` of a partial cast / Aperture breaking mid-transit (build 3871971
    /// exact wire field `break_chance`, with `partial_chance` kept as alias).
    #[serde(default)]
    pub break_chance: Option<f64>,
    /// True when the game's cast card flags `break_chance` in its warning colour (>10%, build
    /// 3871971 exact wire field `break_warning`).
    #[serde(default)]
    pub break_warning: bool,
    /// Alias of `break_chance` retained for backward compatibility.
    #[serde(default)]
    pub partial_chance: Option<f64>,
    /// Human-readable warning(s) from the game (build 3871971 sets `warning` in words when a cast
    /// is sure to break, e.g. `arrival: 0.0`).
    #[serde(default)]
    pub warning: Option<String>,
    /// Minimum positive reach (m) across `reaches.{charge,cistern,fathom,lantern_rating}` when
    /// reported by `get_cast_quote` (used to distinguish distance-limited casts from blocked
    /// destinations such as gate exclusion zones).
    #[serde(default)]
    pub min_reach_m: Option<f64>,
    /// True when an active Mass Displacement Shield (`held_still`) blocks plotting or charging.
    #[serde(default)]
    pub shielded: bool,
}

impl CastQuote {
    /// Whether the cast breaks on the way with a chance above 5%, too high to spend its fuel on.
    pub fn may_break(&self) -> bool {
        self.break_chance.unwrap_or(0.0).max(1.0 - self.arrival) > 0.05
    }
}

/// Parses a live `get_cast_quote` JSON response (either unwrapped result or `{"result": ...}`).
pub fn parse_cast_quote(v: &Value) -> Option<CastQuote> {
    let root = v.get("result").unwrap_or(v);
    if !root.is_object() {
        return None;
    }
    let f64_opt = |k: &str| {
        root.get(k)
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
    };
    let prob_opt = |k: &str| {
        f64_opt(k)
            .filter(|&x| x >= 0.0)
            .map(|x| if x > 1.0 && x <= 100.0 { x / 100.0 } else { x })
    };
    let bool_any = |keys: &[&str]| {
        keys.iter()
            .find_map(|k| root.get(*k).and_then(Value::as_bool))
    };
    let limit = root
        .get("limit")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let why_not = root
        .get("why_not")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let warning = root
        .get("warning")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            let joined: Vec<&str> = root
                .get("warnings")
                .and_then(Value::as_array)?
                .iter()
                .filter_map(Value::as_str)
                .filter(|s| !s.is_empty())
                .collect();
            (!joined.is_empty()).then(|| joined.join("; "))
        });

    let within_system = bool_any(&["within_system", "in_system"]);
    let dest_hint = [
        root.get("destination").and_then(Value::as_str),
        root.get("destination_name").and_then(Value::as_str),
        root.get("destination_kind").and_then(Value::as_str),
        root.get("where").and_then(Value::as_str),
        root.get("outcome").and_then(Value::as_str),
        Some(limit.as_str()),
    ]
    .into_iter()
    .flatten()
    .map(str::to_ascii_lowercase)
    .collect::<Vec<_>>()
    .join(" ");
    let text_hint = [
        why_not.as_deref(),
        warning.as_deref(),
        Some(limit.as_str()),
    ]
    .into_iter()
    .flatten()
    .map(str::to_ascii_lowercase)
    .collect::<Vec<_>>()
    .join(" ");

    let leaves_system = bool_any(&[
        "leaves_system",
        "exits_system",
        "past_system_edge",
        "beyond_edge",
        "outside_system",
    ])
    .unwrap_or(false)
        || dest_hint.contains("outside_system")
        || dest_hint.contains("system_edge")
        || text_hint.contains("system edge")
        || text_hint.contains("system's edge")
        || text_hint.contains("beyond the edge")
        || text_hint.contains("leaves system")
        || text_hint.contains("leave the system");

    let miss_chance = prob_opt("miss_chance")
        .or_else(|| prob_opt("miss"))
        .or_else(|| prob_opt("miss_prob"))
        .or_else(|| prob_opt("miss_probability"))
        .or_else(|| prob_opt("caustics_chance"));
    let break_chance = prob_opt("break_chance")
        .or_else(|| prob_opt("partial_chance"))
        .or_else(|| prob_opt("partial"))
        .or_else(|| prob_opt("partial_prob"))
        .or_else(|| prob_opt("partial_probability"));
    let break_warning = root.get("break_warning").is_some_and(|v| {
        v.as_bool().unwrap_or(false) || v.as_str().is_some_and(|s| !s.trim().is_empty())
    });
    let warning = warning.or_else(|| {
        root.get("break_warning")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToOwned::to_owned)
    });

    let caustics = bool_any(&[
        "caustics",
        "lands_in_caustics",
        "in_caustics",
        "destination_caustics",
    ])
    .unwrap_or(false)
        || dest_hint.contains("caustic")
        || (miss_chance.is_none()
            && break_chance.is_none()
            && (text_hint.contains("lands in the caustic")
                || text_hint.contains("land in the caustic")
                || text_hint.contains("into the caustic")));

    let min_reach_m = root.get("reaches").and_then(Value::as_object).and_then(|r| {
        ["charge", "cistern", "fathom", "lantern_rating"]
            .iter()
            .filter_map(|k| r.get(*k).and_then(Value::as_f64))
            .filter(|v| v.is_finite() && *v > 0.0)
            .reduce(f64::min)
    });

    let shielded = bool_any(&["shielded", "displacement_shield", "held_still"]).unwrap_or(false)
        || text_hint.contains("held_still")
        || text_hint.contains("not_held_still")
        || text_hint.contains("displacement shield")
        || text_hint.contains("shielded");

    Some(CastQuote {
        target_id: root
            .get("target_id")
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
            })
            .unwrap_or(0),
        castable: root
            .get("castable")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        limit,
        distance_m: f64_opt("distance")
            .or_else(|| f64_opt("distance_m"))
            .unwrap_or(0.0),
        arrival: f64_opt("arrival").unwrap_or(1.0),
        charge_s: f64_opt("charge_s"),
        transit_s: f64_opt("transit_s"),
        landing_spread_m: f64_opt("landing_spread")
            .or_else(|| f64_opt("landing_spread_m"))
            .unwrap_or(0.0),
        cooldown_s: f64_opt("cooldown_s").unwrap_or(0.0),
        settle_left_s: f64_opt("settle_left_s").unwrap_or(0.0),
        wait_after_s: f64_opt("wait_after_s").unwrap_or(0.0),
        fuel_kg: f64_opt("fuel_kg"),
        fuel_held_kg: f64_opt("fuel_held_kg"),
        fuel_open_kg: f64_opt("fuel_open_kg"),
        fuel_travel_kg: f64_opt("fuel_travel_kg"),
        fuel_short: root
            .get("fuel_short")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        fuel_kind: root
            .get("fuel_kind")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        heat_k: f64_opt("heat_k").unwrap_or(0.0),
        temperature_k: f64_opt("temperature_k"),
        heat_limit_k: f64_opt("heat_limit_k").unwrap_or(CAST_HEAT_LIMIT_K),
        walled: root
            .get("walled")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        wall_mw: f64_opt("wall_mw"),
        spare_mw: f64_opt("spare_mw"),
        no_generator: root
            .get("no_generator")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        over_capacity: root
            .get("over_capacity")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        why_not,
        within_system,
        leaves_system,
        caustics,
        miss_chance,
        break_chance,
        break_warning,
        partial_chance: break_chance,
        warning,
        min_reach_m,
        shielded,
    })
}

/// Actionable preflight verdict for a `get_cast_quote` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CastQuoteVerdict {
    /// Quote is castable and arrival probability meets the safety floor.
    Ready,
    /// Emitters are still settling from a previous cast; wait `seconds`.
    WaitSettle { seconds: f64 },
    /// Ship is on cast cooldown or cooling down; wait `seconds`.
    WaitCooldown { seconds: f64 },
    /// Peak post-cast temperature exceeds `heat_limit_k` and ship cannot cool here; seek shade.
    CoolInShade {
        temperature_k: f64,
        heat_k: f64,
        heat_limit_k: f64,
    },
    /// Generator fuel bays lack required fuel for this cast.
    Refuel {
        fuel_kind: String,
        need_kg: f64,
        held_kg: f64,
    },
    /// Game reports `castable: true`, but `arrival` is below `min_arrival_prob` (or `partial_chance`
    /// exceeds `1.0 - min_arrival_prob`).
    LowArrivalRisk { arrival: f64, min_arrival_prob: f64 },
    /// Material miss/Caustics risk or sure-to-break warning (Sigils 0.8.3.0+): refuse or split
    /// long point hops into shorter legs instead of risking a Caustics landing.
    MissRisk {
        miss_chance: f64,
        max_miss_prob: f64,
        caustics: bool,
        detail: String,
    },
    /// In-system hop crosses the current system's edge (Sigils 0.8.3.0+), which would leave the
    /// system or drop into the Caustics.
    LeavesSystem { reason: String },
    /// Non-transient refusal (power wall, shielded, no generator, over capacity, out of range, etc.).
    Refused { reason: String },
}

/// Evaluates a live `CastQuote` before calling `cast_plot` / `cast_commit`.
///
/// Explicitly guards the case where `castable: true` ignores `arrival`, `partial_chance`,
/// `miss_chance`, `caustics`, or sure-to-break warnings (so a cast that would break mid-transit
/// or miss into the Caustics is refused or split instead of committed).
pub fn evaluate_cast_quote(quote: &CastQuote, min_arrival_prob: f64) -> CastQuoteVerdict {
    let max_miss_prob = (1.0 - min_arrival_prob).clamp(0.0, 1.0);
    if quote.settle_left_s > 0.0 {
        return CastQuoteVerdict::WaitSettle {
            seconds: quote.settle_left_s,
        };
    }
    if quote.shielded {
        return CastQuoteVerdict::Refused {
            reason: quote
                .why_not
                .clone()
                .or_else(|| quote.warning.clone())
                .unwrap_or_else(|| "ship is held still by an active Displacement Shield".to_owned()),
        };
    }
    if quote.no_generator {
        return CastQuoteVerdict::Refused {
            reason: "no fuelled generator online".to_owned(),
        };
    }
    if quote.walled {
        return CastQuoteVerdict::Refused {
            reason: format!(
                "interstellar power wall: need {:.1} MW spare, have {:.1} MW",
                quote.wall_mw.unwrap_or(0.0),
                quote.spare_mw.unwrap_or(0.0)
            ),
        };
    }
    if quote.over_capacity {
        return CastQuoteVerdict::Refused {
            reason: "bubble over payload capacity (carry less or fit more Cast Torches)".to_owned(),
        };
    }
    if quote.caustics {
        return CastQuoteVerdict::MissRisk {
            miss_chance: quote.miss_chance.unwrap_or(1.0),
            max_miss_prob,
            caustics: true,
            detail: quote
                .warning
                .clone()
                .or_else(|| quote.why_not.clone())
                .unwrap_or_else(|| "cast destination lands in the Caustics".to_owned()),
        };
    }
    if quote.fuel_short {
        return CastQuoteVerdict::Refuel {
            fuel_kind: quote
                .fuel_kind
                .clone()
                .unwrap_or_else(|| "field".to_owned()),
            need_kg: quote.fuel_kg.unwrap_or(0.0),
            held_kg: quote.fuel_held_kg.unwrap_or(0.0),
        };
    }
    if !quote.castable {
        let wait_s = quote.cooldown_s.max(quote.wait_after_s);
        if wait_s > 0.0 {
            return CastQuoteVerdict::WaitCooldown { seconds: wait_s };
        }
        if let Some(t) = quote.temperature_k
            && t + quote.heat_k > quote.heat_limit_k
        {
            return CastQuoteVerdict::CoolInShade {
                temperature_k: t,
                heat_k: quote.heat_k,
                heat_limit_k: quote.heat_limit_k,
            };
        }
        return CastQuoteVerdict::Refused {
            reason: quote
                .why_not
                .clone()
                .or_else(|| quote.warning.clone())
                .unwrap_or_else(|| format!("not castable (limit={})", quote.limit)),
        };
    }
    let effective_break = quote.break_chance.or(quote.partial_chance);
    if quote.arrival < min_arrival_prob {
        return CastQuoteVerdict::LowArrivalRisk {
            arrival: quote.arrival,
            min_arrival_prob,
        };
    }
    if let Some(bc) = effective_break
        && bc > max_miss_prob + 1e-9
    {
        return CastQuoteVerdict::LowArrivalRisk {
            arrival: (1.0 - bc).min(quote.arrival).max(0.0),
            min_arrival_prob,
        };
    }
    if quote.break_warning {
        let implied_arrival = effective_break
            .map_or(quote.arrival.min(0.89), |bc| (1.0 - bc).min(quote.arrival))
            .max(0.0);
        return CastQuoteVerdict::LowArrivalRisk {
            arrival: implied_arrival,
            min_arrival_prob,
        };
    }
    if let Some(miss) = quote.miss_chance
        && miss > max_miss_prob + 1e-9
    {
        return CastQuoteVerdict::MissRisk {
            miss_chance: miss,
            max_miss_prob,
            caustics: false,
            detail: quote.warning.clone().unwrap_or_else(|| {
                format!(
                    "cast miss chance {:.1}% exceeds {:.1}% safety floor",
                    miss * 100.0,
                    max_miss_prob * 100.0
                )
            }),
        };
    }
    if let Some(ref warn) = quote.warning {
        let low = warn.to_ascii_lowercase();
        return CastQuoteVerdict::MissRisk {
            miss_chance: quote
                .miss_chance
                .or(effective_break)
                .unwrap_or(1.0),
            max_miss_prob,
            caustics: low.contains("lands in the caustic") || low.contains("land in the caustic"),
            detail: warn.clone(),
        };
    }
    CastQuoteVerdict::Ready
}

/// Evaluates an in-system point-hop quote, refusing casts that cross the current system's edge
/// (`leaves_system == true` or `within_system == Some(false)`) when `allow_leave_system` is
/// `false` so hops and emergency cold-space casts never land in the Caustics.
pub fn evaluate_hop_quote(
    quote: &CastQuote,
    min_arrival_prob: f64,
    allow_leave_system: bool,
) -> CastQuoteVerdict {
    if !allow_leave_system && (quote.leaves_system || quote.within_system == Some(false)) {
        return CastQuoteVerdict::LeavesSystem {
            reason: quote
                .warning
                .clone()
                .or_else(|| quote.why_not.clone())
                .unwrap_or_else(|| "hop crosses the current solar system's edge".to_owned()),
        };
    }
    evaluate_cast_quote(quote, min_arrival_prob)
}

/// Parsed live response from `get_cast_status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CastStatus {
    pub plotted: bool,
    pub charging: bool,
    pub committed: bool,
    pub aligned: Option<bool>,
    /// Whether the ship is actively turning/aligning onto the plot vector (Sigils 0.8.3.0+).
    #[serde(default)]
    pub aligning: Option<bool>,
    /// True when the status reports an active Displacement Shield blocking cast alignment/charge.
    #[serde(default)]
    pub shielded: bool,
    pub off_rad: Option<f64>,
    pub circle_rad: Option<f64>,
    pub phase_name: Option<String>,
    pub phase_left_s: Option<f64>,
    pub within_system: Option<bool>,
    pub arrival_present: bool,
    pub arrival_outcome: Option<String>,
    pub arrival_where: Option<String>,
    pub arrival_off_m: Option<f64>,
    /// Build 3871971: `"locus"` when an active Locus or gate Speculum caught the cast.
    #[serde(default)]
    pub arrival_caught_by: Option<String>,
    /// Build 3871971: share `[0.0, 1.0]` of distance left untravelled when `outcome == "broke"`.
    #[serde(default)]
    pub arrival_short: Option<f64>,
    /// Build 3871971: HUD arrival banner wording (`text`).
    #[serde(default)]
    pub arrival_text: Option<String>,
}

impl CastStatus {
    /// Whether a committed cast is charging or flying. The game drops the plot when it commits a cast,
    /// so a phase beside a plot is left over from an earlier cast. It normally reads `landing`, but it
    /// stays at `formation` when the client loses the server during that cast, and at `stopped` when its charge
    /// was broken off.
    pub fn under_way(&self) -> bool {
        let phase = self.phase_name.as_deref().unwrap_or("");
        self.charging || (!self.plotted && matches!(phase, "charge" | "formation" | "transit"))
    }

    /// Whether the last charge was broken off. The game says so until the next cast charges, so it tells nothing of
    /// a cast that has not charged yet.
    pub fn was_stopped(&self) -> bool {
        !self.charging && self.phase_name.as_deref() == Some("stopped")
    }

    /// Whether a Locus, or the Speculum of a gate, caught the last cast.
    pub fn caught(&self) -> bool {
        self.arrival_caught_by.is_some()
            || self.arrival_outcome.as_deref().is_some_and(|outcome| outcome.eq_ignore_ascii_case("locus"))
    }
}

/// Parses a live `get_cast_status` JSON response (unwrapped or `{"result": ...}`).
///
/// Handles real live responses where `plot` is an object (`{"aligned": true, "off_rad": ...}`) or
/// `null` with no top-level `"plotted"` boolean, as well as legacy flat `"plotted"` / `"aligned"` /
/// `"ready"` shapes.
pub fn parse_cast_status(v: &Value) -> Option<CastStatus> {
    let root = v.get("result").unwrap_or(v);
    if !root.is_object() {
        return None;
    }
    let plot = root.get("plot").and_then(Value::as_object);
    let phase = root.get("phase").and_then(Value::as_object);
    let arrival_val = root.get("arrival");
    let arrival = arrival_val.and_then(Value::as_object);
    let plotted = plot.is_some()
        || root
            .get("plotted")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let aligned = plot
        .and_then(|p| p.get("aligned"))
        .and_then(Value::as_bool)
        .or_else(|| root.get("aligned").and_then(Value::as_bool))
        .or_else(|| root.get("ready").and_then(Value::as_bool));
    let aligning = plot
        .and_then(|p| p.get("aligning"))
        .and_then(Value::as_bool)
        .or_else(|| root.get("aligning").and_then(Value::as_bool));
    let phase_name = phase
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let shielded = root
        .get("shielded")
        .and_then(Value::as_bool)
        .or_else(|| plot.and_then(|p| p.get("shielded")).and_then(Value::as_bool))
        .unwrap_or(false)
        || phase_name
            .as_deref()
            .is_some_and(|n| n.eq_ignore_ascii_case("shielded"));
    let off_rad = plot
        .and_then(|p| p.get("off_rad"))
        .and_then(Value::as_f64)
        .or_else(|| root.get("off_rad").and_then(Value::as_f64));
    Some(CastStatus {
        plotted,
        charging: root
            .get("charging")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        committed: root
            .get("committed")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        aligned,
        aligning,
        shielded,
        off_rad,
        circle_rad: plot
            .and_then(|p| p.get("circle_rad"))
            .and_then(Value::as_f64),
        phase_name,
        phase_left_s: phase.and_then(|p| p.get("left_s")).and_then(Value::as_f64),
        within_system: phase
            .and_then(|p| p.get("within_system"))
            .and_then(Value::as_bool),
        arrival_present: arrival_val.is_some_and(|a| !a.is_null()),
        arrival_outcome: arrival
            .and_then(|a| a.get("outcome"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        arrival_where: arrival
            .and_then(|a| a.get("where"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        arrival_off_m: arrival.and_then(|a| a.get("off_m")).and_then(Value::as_f64),
        arrival_caught_by: arrival
            .and_then(|a| a.get("caught_by"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
        arrival_short: arrival.and_then(|a| a.get("short")).and_then(Value::as_f64),
        arrival_text: arrival
            .and_then(|a| a.get("text"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
    })
}

/// Returns `Some(reason)` when a landed `CastStatus` represents a failed/interrupted arrival
/// (`outcome == "locus"` / `caught_by` set by a Locus or gate Speculum, or `outcome == "broke"`
/// where the Aperture broke short of destination). `"arrived"` and `"off_target"` return `None`.
pub fn cast_arrival_failure_reason(status: &CastStatus) -> Option<String> {
    let outcome = status.arrival_outcome.as_deref().unwrap_or("");
    if status.caught() {
        let catcher = status.arrival_caught_by.as_deref().unwrap_or("locus");
        let where_ = status.arrival_where.as_deref().unwrap_or("unknown");
        let mut msg = format!("cast caught by {catcher} (outcome=locus, where={where_})");
        if let Some(ref txt) = status.arrival_text {
            msg.push_str(&format!(": {txt}"));
        }
        return Some(msg);
    }
    if outcome.eq_ignore_ascii_case("broke") {
        let short_pct = status.arrival_short.unwrap_or(0.0) * 100.0;
        let where_ = status.arrival_where.as_deref().unwrap_or("unknown");
        let mut msg = format!(
            "cast aperture broke mid-transit ({short_pct:.0}% short, where={where_})"
        );
        if let Some(ref txt) = status.arrival_text {
            msg.push_str(&format!(": {txt}"));
        }
        return Some(msg);
    }
    None
}

/// Next step for an automated self-cast loop (`cast_plot` -> align -> `cast_commit` -> transit -> land).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CastProgress {
    /// No active plot or cast; call `cast_plot`.
    NeedPlot,
    /// Plot exists and onboard computer is turning the ship onto the vector; keep polling.
    WaitAlign,
    /// Aligned inside `circle_rad` and not charging yet; safe to call `cast_commit` once.
    ReadyToCommit,
    /// `cast_commit` returned `pending: true` or server is charging/forming/transiting; wait, never re-commit.
    WaitTransit,
    /// Cast landed (`phase = landing, left_s = 0` or `arrival` updated).
    Landed { outcome: String },
    /// The last charge was [broken off](CastStatus::was_stopped), and there is no newer plot.
    Stopped,
}

/// Determines the next action in a self-cast state machine without double-committing during the
/// 5-18 s on-chain fuel-bay read window (`cast_commit` returning `pending: true`).
pub fn next_cast_action(
    status: &CastStatus,
    commit_pending: bool,
    prior_arrival_outcome: Option<&str>,
) -> CastProgress {
    let phase = status.phase_name.as_deref().unwrap_or("");
    if status.under_way() {
        return CastProgress::WaitTransit;
    }
    if status.was_stopped() && !status.plotted {
        return CastProgress::Stopped;
    }
    if phase == "landing" && status.phase_left_s.unwrap_or(1.0) <= 0.0 && !status.plotted {
        let out = status
            .arrival_outcome
            .clone()
            .unwrap_or_else(|| "arrived".to_owned());
        return CastProgress::Landed { outcome: out };
    }
    if commit_pending {
        if let Some(out) = status.arrival_outcome.as_deref()
            && prior_arrival_outcome != Some(out)
            && !status.plotted
        {
            return CastProgress::Landed {
                outcome: out.to_owned(),
            };
        }
        return CastProgress::WaitTransit;
    }
    if !status.plotted {
        return CastProgress::NeedPlot;
    }
    if status.aligned == Some(true) {
        CastProgress::ReadyToCommit
    } else {
        CastProgress::WaitAlign
    }
}

/// Builds exact `cast_plot` arguments for an in-system point-to-point hop (`target_id: 0`) from
/// `ship_pos` to `target_pos`. Returns `None` if `target_pos` is closer than `HOP_MIN_M` (1,000 m).
pub fn hop_cast_plot_args(ship_pos: Vec3, target_pos: Vec3, align: bool) -> Option<Value> {
    let dist = norm(sub(target_pos, ship_pos));
    if !dist.is_finite() || dist < HOP_MIN_M {
        return None;
    }
    Some(json!({
        "target_id": 0,
        "align": align,
        "distance": dist,
        "x": target_pos[0],
        "y": target_pos[1],
        "z": target_pos[2],
    }))
}

/// Checks whether the Sun at `[0, 0, 0]` lies inside the Gabriel sphere of a cast from
/// `ship_pos` to `target_pos` (`dot(ship_pos, target_pos) < 0`), which widens solar landing scatter.
pub fn sun_in_cast_gabriel_sphere(ship_pos: Vec3, target_pos: Vec3) -> bool {
    ship_pos[0] * target_pos[0] + ship_pos[1] * target_pos[1] + ship_pos[2] * target_pos[2] < 0.0
}

/// Computes a single cold-space dogleg waypoint around the Sun (`[0, 0, 0]`) whenever
/// `sun_in_cast_gabriel_sphere(ship_pos, target_pos)` is true so both legs keep the Sun strictly
/// outside their Gabriel spheres.
pub fn sun_dogleg_waypoint(
    ship_pos: Vec3,
    target_pos: Vec3,
    min_sun_radius_m: f64,
) -> Option<Vec3> {
    if !sun_in_cast_gabriel_sphere(ship_pos, target_pos) {
        return None;
    }
    let ra = norm(ship_pos);
    let rb = norm(target_pos);
    if ra <= 1.0 || rb <= 1.0 {
        return None;
    }
    let ua = [ship_pos[0] / ra, ship_pos[1] / ra, ship_pos[2] / ra];
    let ub = [target_pos[0] / rb, target_pos[1] / rb, target_pos[2] / rb];
    let sum = [ua[0] + ub[0], ua[1] + ub[1], ua[2] + ub[2]];
    let s_norm = norm(sum);
    if s_norm < 1e-6 {
        return None;
    }
    let bis = [sum[0] / s_norm, sum[1] / s_norm, sum[2] / s_norm];
    let r = ra.min(rb).max(min_sun_radius_m);
    let p = [bis[0] * r, bis[1] * r, bis[2] * r];
    if sun_in_cast_gabriel_sphere(ship_pos, p) || sun_in_cast_gabriel_sphere(p, target_pos) {
        None
    } else {
        Some(p)
    }
}

/// Safety classification for a Stargate `jump` confirmation prompt (`list_prompts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StargatePromptSafety {
    /// Destination gate is confirmed Dormant (ruined) or Unfueled -- do not auto-confirm.
    OneWayTrap,
    /// Destination gate state is Unknown (unvisited).
    UnknownDestination,
    /// Unrelated or non-blocking prompt.
    Other,
}

/// Classifies a `list_prompts` title/key/body string produced by `jump`.
pub fn classify_stargate_jump_prompt(prompt_text: &str) -> StargatePromptSafety {
    let low = prompt_text.to_ascii_lowercase();
    if low.contains("dormant")
        || low.contains("ruined")
        || low.contains("unfueled")
        || low.contains("unfuelled")
        || low.contains("no fuel")
    {
        StargatePromptSafety::OneWayTrap
    } else if low.contains("unknown")
        && (low.contains("stargate") || low.contains("jump") || low.contains("gate"))
    {
        StargatePromptSafety::UnknownDestination
    } else {
        StargatePromptSafety::Other
    }
}

/// Whether `point` can be reached in one Leap with the capacitor aboard (or sublight when close).
pub fn point_within_a_leap(point: Vec3, state: &WorldState) -> bool {
    let d = norm(sub(point, state.pos));
    if d < BACKUP_LEAP_MIN_DISTANCE_M {
        return true;
    }
    if !state.ship_params.has_online_leap
        || state.ship_params.leap_speed_mps <= state.ship_params.cruise_speed_mps * 2.0
    {
        return false;
    }
    let leg = simulate_leap_leg(&state.ship_params, d, 1_500.0, 0.8, false);
    leg.cap_used_mj <= state.cap_mj + 0.5
}

/// Whether a backup plan's shade destination can be reached in one Leap (or after its recharge).
pub fn shade_within_a_leap(plan: &BackupPlan, state: &WorldState) -> bool {
    if plan.recharge_to_mj.is_some() {
        return true;
    }
    match &plan.primitive {
        BackupPrimitive::Hold => false,
        BackupPrimitive::Shade { point, .. } => point_within_a_leap(*point, state),
        BackupPrimitive::AwayThenShade { shade_point, .. } => {
            point_within_a_leap(*shade_point, state)
        }
    }
}

/// True when the ship is in >= overheat heat, cool enough inside to cast (< 795 K), and has no
/// proven shade within a reasonable Leap so casting 300 Gm outward to cold open space is safer.
pub fn should_cast_out_of_heat(state: &WorldState, plan: &BackupPlan) -> bool {
    if state.external_k < state.overheat_at_k || state.internal_k >= CAST_HEAT_LIMIT_K - 5.0 {
        return false;
    }
    if state.external_k > crate::safety_filter::EXTREME_HEAT_EXTERNAL_K
        && state.internal_k > crate::safety_filter::EXTREME_HEAT_CAST_INTERNAL_K
    {
        return true;
    }
    match &plan.primitive {
        BackupPrimitive::Hold => true,
        BackupPrimitive::Shade {
            point,
            from_atlas_fallback,
            in_kill_zone,
            despawnable,
            ..
        } => {
            let may_be_none = !from_atlas_fallback
                && (*despawnable || norm(sub(*point, state.pos)) > MAX_UNPROVEN_HEAT_SHADE_M);
            *in_kill_zone
                || !shade_within_a_leap(plan, state)
                || may_be_none
                || (state.failed_shades_in_system > 0 && cast_is_sooner(state, plan))
        }
        BackupPrimitive::AwayThenShade { .. } => false,
    }
}

/// Cutting Laser weapon range ceiling (m) under EVE Frontier 0.8.3.1 where high-tier lenses
/// (Radiantium, Luminalis, Gravionite, Eclipsite) and Fire Control Unit (FCU) linked quad-laser
/// batteries (2x Handling Room + 1x FCU = 4 synchronized lasers, ~456 DPS M-Lens / ~1,260 DPS
/// Eclipsite -> ~4.6 s / ~1.7 s TTK on a 2,100 HP hull) are lethal inside 12 km.
pub const LASER_KILL_RANGE_M: f64 = 12_000.0;

/// Pre-hit FCU quad-laser Leap-clear standoff range (m). Waiting for a first combat hit inside
/// 12 km is fatal against an FCU 4x Cutting Laser battery (~1.7-4.6 s TTK); for any hostile,
/// hunter, or threatening unknown player inside 15 km (before first hit), Leap clear past 15 km
/// immediately (~2-3 s on Twin Boosters) BEFORE plotting a stationary Cast.
pub const FCU_LEAP_CLEAR_RANGE_M: f64 = 15_000.0;

/// Charge (MJ) an escape Leap starts with at least, enough for 20 km even at a starter ship's speed.
pub const ESCAPE_LEAP_MIN_CAP_MJ: f64 = 40.0;

/// Whether an online Leap has the charge to start and take the ship out of reach.
fn can_leap_away(ws: &WorldState) -> bool {
    ws.ship_params.has_online_leap && ws.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ
}

/// Whether somebody attacks the ship, has just done so, or is one that it has to leave before that.
fn is_threatened(ws: &WorldState, has_aggressors: bool) -> bool {
    has_aggressors
        || ws.threats.under_active_fire
        || ws.threats.attacking_me
        || ws.threats.targeting_me
        || ws.threats.hull_damage_rose
        || ws.threats.known_hostile_evade
}

/// Whether the ship has to get away from others than raiders, and has a Leap for it that can start.
pub fn leaps_from_a_player(ws: &WorldState, has_aggressors: bool) -> bool {
    is_threatened(ws, has_aggressors) && !ws.threats.npc_fire_only && can_leap_away(ws)
}

/// Whether a cast could take the ship away: it has the gear and the fuel, and is not too hot.
pub fn can_cast_away(ws: &WorldState, has_cast_gear: bool) -> bool {
    let lacks_fuel = ws.fuel_kg > 0.0 && ws.fuel_kg < 55.0;
    has_cast_gear && ws.internal_k < CAST_HEAT_LIMIT_K - 5.0 && !lacks_fuel
}

/// Returns `true` when an armed non-NPC attacker, known hostile, or threatening unknown player is
/// within `FCU_LEAP_CLEAR_RANGE_M` (15 km), or `leap_first` says that players farther away are as
/// dangerous, AND the ship has online Leap + >= 40 MJ capacitor to open range first (~2-3 s) instead
/// of sitting stationary through a ~12 s cast charge that FCU-linked Cutting Laser batteries kill in
/// 1.7-4.6 s. Where only raiders threaten the ship, `leap_first` alone decides.
pub fn close_armed_attacker_needs_leap_first(ws: &WorldState, has_aggressors: bool) -> bool {
    if ws.threats.npc_fire_only {
        return ws.threats.leap_first && can_leap_away(ws);
    }
    if !leaps_from_a_player(ws, has_aggressors) {
        return false;
    }
    let attacker_close = ws
        .threats
        .attacker_pos
        .is_some_and(|p| norm(sub(p, ws.pos)) <= FCU_LEAP_CLEAR_RANGE_M);
    let hostile_close = ws
        .threats
        .known_hostile_pos
        .is_some_and(|p| norm(sub(p, ws.pos)) <= FCU_LEAP_CLEAR_RANGE_M);
    let player_close = ws
        .threats
        .nearest_player_m
        .is_some_and(|d| d <= FCU_LEAP_CLEAR_RANGE_M)
        || ws
            .nearby_players
            .iter()
            .any(|p| norm(sub(p.pos, ws.pos)) <= FCU_LEAP_CLEAR_RANGE_M);
    attacker_close || hostile_close || player_close || ws.threats.leap_first
}

/// Shared combat/thermal/strain cast-escape decision.
///
/// When online casting gear (`Torchlighter` + `Cast Torch`) is fitted, internal heat is below
/// `CAST_HEAT_LIMIT_K`, and fuel bays are not below the minimum in-system cast opening cost (55 kg),
/// cast away immediately on raider lock/fire/company, active hostile fire/lock, known hostile evade,
/// extreme heat, rift strain, or whenever the nearest shade lies outside a single Leap, except
/// inside `LASER_KILL_RANGE_M` (12 km) of an armed non-NPC attacker when online Leap + >= 40 MJ
/// cap is available, where opening range by Leap first (~2.2 s) prevents dying to Eclipsite or
/// Radiantium Cutting Lasers during cast alignment/charge.
pub fn should_cast_for_escape(
    ws: &WorldState,
    plan: Option<&BackupPlan>,
    has_cast_gear: bool,
    has_aggressors: bool,
) -> bool {
    if !can_cast_away(ws, has_cast_gear) || close_armed_attacker_needs_leap_first(ws, has_aggressors) {
        return false;
    }
    let heat_cast = plan.is_some_and(|p| should_cast_out_of_heat(ws, p));
    let strain_cast = ws.strain_active();
    let raider_hit = (ws.threats.npc_fire_only
        && (ws.threats.hull_damage_rose
            || ws.threats.observed_dps > 0.0
            || ws.threats.attacking_me
            || ws.threats.targeting_me
            || ws.threats.under_active_fire))
        || triggering_company_raider(ws).is_some();
    let no_shade_in_a_leap = match plan.map(|p| &p.primitive) {
        None | Some(BackupPrimitive::Hold) => true,
        Some(BackupPrimitive::Shade { .. }) => {
            let p = plan.unwrap();
            p.outcome.in_kill_zone || !shade_within_a_leap(p, ws)
        }
        Some(BackupPrimitive::AwayThenShade { escape_point, .. }) => {
            !point_within_a_leap(*escape_point, ws)
        }
    };
    heat_cast || strain_cast || raider_hit || is_threatened(ws, has_aggressors) || no_shade_in_a_leap
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety_filter::{SafetyCalibration, enumerate_backups};

    #[test]
    fn a_quote_tells_by_its_arrival_or_its_break_chance_that_the_cast_may_break() {
        let may_break = |quote| parse_cast_quote(&quote).unwrap().may_break();
        assert!(may_break(json!({"castable": true, "arrival": 0.12})));
        assert!(may_break(json!({"castable": true, "arrival": 1.0, "break_chance": 0.88})));
        assert!(!may_break(json!({"castable": true, "arrival": 0.96, "break_chance": 0.04})));
        assert!(!may_break(json!({"castable": true})));
    }

    #[test]
    fn parse_cast_status_handles_real_nested_plot_without_top_level_plotted() {
        let aligning = json!({
            "arrival": null,
            "charging": false,
            "phase": null,
            "plot": {
                "aligned": false,
                "circle_rad": 0.2618,
                "off_rad": 1.124
            }
        });
        let st = parse_cast_status(&aligning).unwrap();
        assert!(st.plotted);
        assert_eq!(st.aligned, Some(false));
        assert!(!st.arrival_present);
        assert_eq!(next_cast_action(&st, false, None), CastProgress::WaitAlign);

        let aligned = json!({
            "arrival": null,
            "charging": false,
            "phase": null,
            "plot": {
                "aligned": true,
                "circle_rad": 0.2618,
                "off_rad": 5.7e-6
            }
        });
        let st2 = parse_cast_status(&aligned).unwrap();
        assert!(st2.plotted);
        assert_eq!(st2.aligned, Some(true));
        assert_eq!(
            next_cast_action(&st2, false, None),
            CastProgress::ReadyToCommit
        );

        let landed = json!({
            "arrival": {"outcome": "arrived", "off_m": 8.2},
            "charging": false,
            "phase": null,
            "plot": null
        });
        let st3 = parse_cast_status(&landed).unwrap();
        assert!(!st3.plotted);
        assert!(st3.arrival_present);
        assert_eq!(
            next_cast_action(&st3, true, None),
            CastProgress::Landed {
                outcome: "arrived".into()
            }
        );
    }

    #[test]
    fn a_phase_beside_a_plot_is_left_over_from_an_earlier_cast() {
        let action = |charging: bool, phase: &str, left_s: f64, plot: Value| {
            let status = json!({
                "arrival": {"outcome": "arrived"}, "charging": charging,
                "phase": {"name": phase, "left_s": left_s}, "plotted": !plot.is_null(), "plot": plot
            });
            next_cast_action(&parse_cast_status(&status).unwrap(), false, None)
        };
        let plot = |aligned: bool| json!({"aligned": aligned, "circle_rad": 0.2, "off_rad": 0.0});
        for phase in ["charge", "formation", "transit", "landing", "stopped"] {
            assert_eq!(action(false, phase, 0.0, plot(true)), CastProgress::ReadyToCommit, "{phase}");
            assert_eq!(action(false, phase, 0.0, plot(false)), CastProgress::WaitAlign, "{phase}");
        }
        // Without a plot it is that of this cast, but it can come later than the word that the ship charges.
        let under_way = [(true, "charge"), (true, "formation"), (true, "transit"), (false, "transit"), (true, "stopped")];
        for (charging, phase) in under_way {
            assert_eq!(action(charging, phase, 2.0, Value::Null), CastProgress::WaitTransit, "{phase}");
        }
        assert_eq!(action(false, "stopped", 0.0, Value::Null), CastProgress::Stopped);
    }

    #[test]
    fn evaluate_cast_quote_handles_cooldown_settle_fuel_and_arrival_floor() {
        let cd = parse_cast_quote(&json!({
            "castable": false,
            "arrival": 1.0,
            "cooldown_s": 14.5
        }))
        .unwrap();
        assert_eq!(
            evaluate_cast_quote(&cd, 0.95),
            CastQuoteVerdict::WaitCooldown { seconds: 14.5 }
        );

        let low = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 0.40
        }))
        .unwrap();
        assert!(matches!(
            evaluate_cast_quote(&low, 0.95),
            CastQuoteVerdict::LowArrivalRisk { .. }
        ));
    }

    #[test]
    fn evaluate_cast_quote_handles_sigils_miss_partial_caustics_edge_and_shield() {
        let miss = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 0.98,
            "miss_chance": 0.12
        }))
        .unwrap();
        assert!(matches!(
            evaluate_cast_quote(&miss, 0.95),
            CastQuoteVerdict::MissRisk {
                caustics: false,
                ..
            }
        ));

        let caustics = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 1.0,
            "caustics": true
        }))
        .unwrap();
        assert!(matches!(
            evaluate_cast_quote(&caustics, 0.95),
            CastQuoteVerdict::MissRisk { caustics: true, .. }
        ));

        let partial = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 0.99,
            "break_chance": 0.20,
            "break_warning": true
        }))
        .unwrap();
        assert_eq!(partial.break_chance, Some(0.20));
        assert!(partial.break_warning);
        assert!(matches!(
            evaluate_cast_quote(&partial, 0.95),
            CastQuoteVerdict::LowArrivalRisk { .. }
        ));

        let break_warn_only = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 1.0,
            "break_warning": true
        }))
        .unwrap();
        assert!(matches!(
            evaluate_cast_quote(&break_warn_only, 0.95),
            CastQuoteVerdict::LowArrivalRisk { .. }
        ));

        let break_warn_str = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 1.0,
            "break_warning": "High partial cast risk"
        }))
        .unwrap();
        assert!(break_warn_str.break_warning);
        assert!(matches!(
            evaluate_cast_quote(&break_warn_str, 0.95),
            CastQuoteVerdict::LowArrivalRisk { .. }
        ));

        let sure_to_break = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 0.0,
            "break_chance": 1.0,
            "break_warning": true,
            "warning": "This cast is sure to break on the way."
        }))
        .unwrap();
        assert!(matches!(
            evaluate_cast_quote(&sure_to_break, 0.95),
            CastQuoteVerdict::LowArrivalRisk { arrival, .. } if arrival == 0.0
        ));

        let warning = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 1.0,
            "warning": "This cast is sure to break on the way."
        }))
        .unwrap();
        assert!(matches!(
            evaluate_cast_quote(&warning, 0.95),
            CastQuoteVerdict::MissRisk { .. }
        ));

        let locus_status = parse_cast_status(&json!({
            "arrival": {
                "outcome": "locus",
                "caught_by": "locus",
                "where": "system",
                "solar_system_id": 30000001,
                "short": 0.0,
                "off_m": 0.0,
                "text": "Caught by Locus"
            },
            "charging": false,
            "phase": {"name": "landing", "left_s": 0.0},
            "plot": null
        }))
        .unwrap();
        assert_eq!(locus_status.arrival_caught_by.as_deref(), Some("locus"));
        assert!(
            cast_arrival_failure_reason(&locus_status)
                .expect("locus must be treated as failed landing")
                .contains("locus")
        );

        let broke_status = parse_cast_status(&json!({
            "arrival": {
                "outcome": "broke",
                "caught_by": null,
                "where": "deep_space",
                "short": 0.42,
                "off_m": 0.0,
                "text": "Lost in deep space"
            },
            "charging": false,
            "phase": null,
            "plot": null
        }))
        .unwrap();
        assert!(
            cast_arrival_failure_reason(&broke_status)
                .expect("broke must be treated as failed landing")
                .contains("42% short")
        );

        let edge = parse_cast_quote(&json!({
            "castable": true,
            "arrival": 1.0,
            "within_system": false
        }))
        .unwrap();
        assert!(matches!(
            evaluate_hop_quote(&edge, 0.95, false),
            CastQuoteVerdict::LeavesSystem { .. }
        ));
        assert_eq!(evaluate_hop_quote(&edge, 0.95, true), CastQuoteVerdict::Ready);

        let shielded = parse_cast_quote(&json!({
            "castable": false,
            "why_not": "Ship held still by Displacement Shield"
        }))
        .unwrap();
        assert!(shielded.shielded);
        assert!(matches!(
            evaluate_cast_quote(&shielded, 0.95),
            CastQuoteVerdict::Refused { .. }
        ));

        let hop_null_arrival = parse_cast_quote(&json!({
            "target_id": "9000000000000000074",
            "castable": true,
            "arrival": null,
            "landing_spread": 24.5,
            "hop": {"direction": null, "distance": 1.0e11}
        }))
        .unwrap();
        assert_eq!(hop_null_arrival.target_id, 9_000_000_000_000_000_074u64);
        assert_eq!(hop_null_arrival.arrival, 1.0);
        assert_eq!(
            evaluate_hop_quote(&hop_null_arrival, 0.95, false),
            CastQuoteVerdict::Ready
        );
    }

    #[test]
    fn classify_stargate_jump_prompt_blocks_one_way_traps() {
        assert_eq!(
            classify_stargate_jump_prompt("Warning: destination stargate is Dormant (ruined)"),
            StargatePromptSafety::OneWayTrap
        );
        assert_eq!(
            classify_stargate_jump_prompt("Destination stargate state is Unknown"),
            StargatePromptSafety::UnknownDestination
        );
        assert_eq!(
            classify_stargate_jump_prompt("Jump confirmed"),
            StargatePromptSafety::Other
        );
    }

    #[test]
    fn sun_dogleg_clears_gabriel_sphere_on_both_legs() {
        let a = [100_000_000_000.0, 10_000_000_000.0, 0.0];
        let b = [-100_000_000_000.0, 10_000_000_000.0, 0.0];
        assert!(sun_in_cast_gabriel_sphere(a, b));
        let mid = sun_dogleg_waypoint(a, b, 50_000_000_000.0).unwrap();
        assert!(!sun_in_cast_gabriel_sphere(a, mid));
        assert!(!sun_in_cast_gabriel_sphere(mid, b));
    }

    #[test]
    fn a_laid_cast_is_sure_only_of_a_system_much_wider_than_the_quoted_spread() {
        let chance = |light_seconds: f64| laid_cast_chance(light_seconds * 299_792_458.0, 1.3e12);
        assert_eq!(chance(0.0), 0.0);
        assert!((0.18..0.20).contains(&chance(8_000.0)), "{}", chance(8_000.0));
        assert!(chance(29_900.0) < LAID_CAST_SURE && chance(30_200.0) > LAID_CAST_SURE);
        assert!(chance(50_000.0) > 0.99);
    }

    #[test]
    fn after_a_place_without_shade_the_ship_casts_away_if_the_next_is_farther_than_a_cast() {
        let mut st = WorldState {
            sun_pos: [-1.0e10, 0.0, 0.0],
            external_k: 673.0,
            sunlit_external_k: 673.0,
            ..WorldState::default()
        };
        let casts = |st: &WorldState, internal_k: f64, shade_m: f64| {
            let mut st = st.clone();
            (st.internal_k, st.atlas_shades) = (internal_k, vec![[0.0, shade_m, 0.0]]);
            let plans = enumerate_backups(&st, &SafetyCalibration::default());
            let plan = plans.iter().find(|plan| matches!(plan.primitive, BackupPrimitive::Shade { .. }));
            should_cast_out_of_heat(&st, plan.unwrap())
        };
        // Cool enough inside to get to either unharmed, and too hot for that.
        for internal_k in [300.0, 600.0] {
            assert_eq!([7_000.0, 100_000.0].map(|shade_m| casts(&st, internal_k, shade_m)), [false; 2]);
        }
        st.failed_shades_in_system = 1;
        for internal_k in [300.0, 600.0] {
            let seen = [7_000.0, 100_000.0].map(|shade_m| casts(&st, internal_k, shade_m));
            assert_eq!(seen, [false, true], "{internal_k} K inside");
        }
        // Burning already, it would not live to see the end of a cast.
        (st.heat_grace, st.heat_triggered, st.shell_points) = (1.0, true, 93.0);
        assert!(!casts(&st, 600.0, 500.0));
    }

    #[test]
    fn close_armed_player_within_12km_requires_leap_first_then_casts_once_clear() {
        let mut ws = WorldState {
            pos: [0.0, 0.0, 0.0],
            cap_mj: 200.0,
            fuel_kg: 400.0,
            internal_k: 120.0,
            ..WorldState::default()
        };
        ws.threats.under_active_fire = true;
        ws.threats.attacking_me = true;
        ws.threats.npc_fire_only = false;
        ws.threats.attacker_pos = Some([6_000.0, 0.0, 0.0]);
        ws.threats.nearest_player_m = Some(6_000.0);

        // Inside 15 km FCU quad-laser range with online Leap + cap >= 40 MJ: must Leap clear
        // first, never stationary cast, even before first hit (14 km known_hostile_evade).
        assert!(close_armed_attacker_needs_leap_first(&ws, true));
        assert!(!should_cast_for_escape(&ws, None, true, true));

        let mut pre_hit = WorldState {
            pos: [0.0, 0.0, 0.0],
            cap_mj: 200.0,
            fuel_kg: 400.0,
            internal_k: 120.0,
            ..WorldState::default()
        };
        pre_hit.threats.known_hostile_evade = true;
        pre_hit.threats.known_hostile_pos = Some([14_000.0, 0.0, 0.0]);
        pre_hit.threats.nearest_player_m = Some(14_000.0);
        assert!(close_armed_attacker_needs_leap_first(&pre_hit, false));
        assert!(!should_cast_for_escape(&pre_hit, None, true, false));

        // Once Leaped past 15 km (e.g. 18 km): direct cast is immediately allowed.
        ws.pos = [-12_000.0, 0.0, 0.0];
        ws.threats.nearest_player_m = Some(18_000.0);
        assert!(!close_armed_attacker_needs_leap_first(&ws, true));
        assert!(should_cast_for_escape(&ws, None, true, true));

        // Weak/NPC-only fire (Frail Mycena at 800 m): direct cast remains allowed.
        ws.pos = [0.0, 0.0, 0.0];
        ws.threats.npc_fire_only = true;
        ws.threats.attacker_pos = Some([800.0, 0.0, 0.0]);
        ws.threats.nearest_player_m = None;
        assert!(!close_armed_attacker_needs_leap_first(&ws, true));
        assert!(should_cast_for_escape(&ws, None, true, true));
        // Raiders who are likelier to kill the ship while it stands still for a cast.
        ws.threats.leap_first = true;
        assert!(close_armed_attacker_needs_leap_first(&ws, true));
        assert!(!should_cast_for_escape(&ws, None, true, true));

        // Armed player at 6 km when Leap is offline: fall back to direct cast.
        (ws.threats.npc_fire_only, ws.threats.leap_first) = (false, false);
        ws.threats.attacker_pos = Some([6_000.0, 0.0, 0.0]);
        ws.threats.nearest_player_m = Some(6_000.0);
        ws.ship_params.has_online_leap = false;
        assert!(!close_armed_attacker_needs_leap_first(&ws, true));
        assert!(should_cast_for_escape(&ws, None, true, true));
    }
}
