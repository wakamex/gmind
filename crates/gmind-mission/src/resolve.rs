//! Live resolution of spatial targets, ship modules, abilities, what is in the hold, and anti-sun shade geometry.

use crate::step::{ModuleTarget, Target};
use anyhow::{Context, Result, bail};
use ghost_world::shadow::{ShadowCandidate, ShadowOptions, shadow_candidates_multi_sun};
use ghost_world::shapes::{Sphere, Vec3};
use gmind_client::GhostClient;
use serde_json::{Value, json};

/// Where a `get_direction` reply puts an object for a ship at `here`, and how large it is.
pub(crate) fn place_told(way: &Value, here: Vec3) -> Option<Sphere> {
    let (line, centre_m) = parse_vec3(&way["direction"]).zip(way["centre_distance"].as_f64())?;
    let radius = centre_m - way["distance"].as_f64().unwrap_or(centre_m);
    Some(Sphere { center: add(here, scale(line, centre_m)), radius })
}

/// Default search radius (300 km) for resolving spatial targets by type or category.
pub const DEFAULT_TARGET_SEARCH_M: f64 = 300_000.0;

/// Default clearance behind an occluder's surface when computing an anti-sun shade point.
pub const DEFAULT_SHADE_CLEARANCE_M: f64 = 300.0;

/// A spatial object resolved from live `list_nearby` or `list_overview` telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedTarget {
    pub ball_id: String,
    pub name: String,
    pub type_name: String,
    pub category_name: String,
    pub distance_m: f64,
}

/// A fitted ship module resolved from live `list_modules` telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModule {
    pub module_id: Value,
    pub type_name: String,
    pub group_name: String,
    pub online: bool,
}

/// A ship ability resolved by name (for example `"Leap"`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAbility {
    pub name: String,
    pub module_id: Option<Value>,
    pub available: bool,
}

/// Computed anti-sun shadow point behind a target object (exact mesh-hull umbra via
/// `ghost_world::shadow` when `get_collision_shapes` is available, else analytic sphere fallback).
#[derive(Debug, Clone, PartialEq)]
pub struct ShadeGeometry {
    pub target_ball_id: String,
    pub target_centre: [f64; 3],
    pub target_radius_m: f64,
    pub shade_point: [f64; 3],
    pub distance_from_ship_m: f64,
    /// True when `shade_point` came from exact collision-hull umbra geometry (`get_collision_shapes`
    /// + `ghost_world::shadow::shadow_candidates_multi_sun`); false for analytic sphere fallback.
    pub exact_hull: bool,
}

/// A live Assembly / ship resolved from `list_ships` (or `list_nearby` fallback) by stable ship
/// name or persistent `ship_item_id`, yielding the current session's live `ball_id` safely across
/// server restarts (which rotate space `ball_id`s).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAssembly {
    pub ball_id: String,
    pub name: String,
    pub type_name: String,
    pub ship_item_id: Option<u64>,
    pub distance_m: f64,
    pub piloted: bool,
}

/// Converts a canonical `ball_id` string into a JSON integer when parseable as `u64` (matching
/// strict Ghost Protocol `int` parameters like `dock`, `board_ship`, `get_assembly_panel`),
/// falling back to a JSON string for symbolic test IDs.
pub fn ball_id_json_value(ball_id: &str) -> Value {
    if let Ok(n) = ball_id.trim().parse::<u64>() {
        json!(n)
    } else {
        json!(ball_id)
    }
}

/// Resolves an Assembly / ship by stable ship `name` and/or persistent `ship_item_id` using live
/// `list_ships` (with `list_nearby` fallback for non-ship Creations/structures), handling both
/// string and integer `ball_id` / `ship_item_id` values and preferring the nearest match.
pub async fn resolve_assembly(
    client: &mut impl GhostClient,
    name: Option<&str>,
    ship_item_id: Option<u64>,
    max_distance_m: Option<f64>,
) -> Result<ResolvedAssembly> {
    let want_name = name.map(str::trim).filter(|s| !s.is_empty());
    if want_name.is_none() && ship_item_id.is_none() {
        bail!("resolve_assembly requires an assembly name or ship_item_id");
    }

    let self_ball = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| object_ball_id(&s));

    let extract_item_id = |entry: &Value| -> Option<u64> {
        entry["ship_item_id"]
            .as_u64()
            .or_else(|| entry["ship_item_id"].as_str().and_then(|s| s.parse().ok()))
            .or_else(|| entry["item_id"].as_u64())
            .or_else(|| entry["item_id"].as_str().and_then(|s| s.parse().ok()))
    };
    let matches_entry = |entry: &Value| -> Option<ResolvedAssembly> {
        let ball_id = object_ball_id(entry)?;
        if ball_id.is_empty() || Some(ball_id.as_str()) == self_ball.as_deref() {
            return None;
        }
        let distance_m = entry["distance"].as_f64().unwrap_or(0.0);
        if let Some(limit) = max_distance_m
            && distance_m > limit
        {
            return None;
        }
        let entry_name = entry["ship_name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| entry["name"].as_str().filter(|s| !s.trim().is_empty()))
            .unwrap_or("");
        let entry_item_id = extract_item_id(entry);
        if let Some(want_id) = ship_item_id
            && entry_item_id != Some(want_id)
        {
            return None;
        }
        if let Some(wn) = want_name
            && !entry_name.trim().eq_ignore_ascii_case(wn)
        {
            return None;
        }
        let piloted = entry
            .get("pilot_id")
            .is_some_and(|v| !v.is_null() && v.as_u64() != Some(0));
        Some(ResolvedAssembly {
            ball_id,
            name: entry_name.to_owned(),
            type_name: entry["type_name"].as_str().unwrap_or("").to_owned(),
            ship_item_id: entry_item_id,
            distance_m,
            piloted,
        })
    };

    let list_args = match max_distance_m {
        Some(d) => json!({"distance": d}),
        None => json!({}),
    };
    let mut candidates: Vec<ResolvedAssembly> = Vec::new();
    if let Ok(ships) = client.call("list_ships", list_args).await {
        for entry in ships["ships"].as_array().into_iter().flatten() {
            if let Some(hit) = matches_entry(entry) {
                candidates.push(hit);
            }
        }
    }

    if candidates.is_empty() {
        let nearby_dist = max_distance_m.unwrap_or(DEFAULT_TARGET_SEARCH_M);
        if let Ok(nearby) = client
            .call(
                "list_nearby",
                json!({"distance": nearby_dist, "skip_category_ids": [2]}),
            )
            .await
        {
            for entry in nearby["objects"].as_array().into_iter().flatten() {
                if let Some(hit) = matches_entry(entry) {
                    candidates.push(hit);
                }
            }
        }
    }

    candidates.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    candidates.into_iter().next().with_context(|| {
        let label = match (want_name, ship_item_id) {
            (Some(n), Some(id)) => format!("assembly \"{n}\" (ship_item_id {id})"),
            (Some(n), None) => format!("assembly \"{n}\""),
            (None, Some(id)) => format!("ship_item_id {id}"),
            (None, None) => "assembly".into(),
        };
        format!("no {label} in view. The game lists a ship only from near, so first travel to a point beside it")
    })
}

/// Resolves `target` against live space objects, preferring the nearest match.
pub async fn resolve_target(client: &mut impl GhostClient, target: &Target) -> Result<ResolvedTarget> {
    match target {
        Target::ByBallId(ball_id) => resolve_by_ball_id(client, ball_id).await,
        Target::ByAssembly(spec) => {
            let asm = resolve_assembly(
                client,
                Some(&spec.assembly),
                spec.ship_item_id,
                spec.max_distance,
            )
            .await?;
            Ok(ResolvedTarget {
                ball_id: asm.ball_id,
                name: asm.name,
                type_name: asm.type_name,
                category_name: "Ship".into(),
                distance_m: asm.distance_m,
            })
        }
        Target::ByShipItemId(spec) => {
            let asm =
                resolve_assembly(client, None, Some(spec.ship_item_id), spec.max_distance).await?;
            Ok(ResolvedTarget {
                ball_id: asm.ball_id,
                name: asm.name,
                type_name: asm.type_name,
                category_name: "Ship".into(),
                distance_m: asm.distance_m,
            })
        }
        Target::ByType(spec) => {
            let max_dist = spec.max_distance.unwrap_or(DEFAULT_TARGET_SEARCH_M);
            resolve_by_predicate(
                client,
                max_dist,
                Some(&spec.type_name),
                |obj| {
                    obj["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(&spec.type_name))
                        || obj["name"]
                            .as_str()
                            .is_some_and(|n| n.eq_ignore_ascii_case(&spec.type_name))
                },
                &format!("type \"{}\"", spec.type_name),
            )
            .await
        }
        Target::ByCategory(spec) => {
            let max_dist = spec.max_distance.unwrap_or(DEFAULT_TARGET_SEARCH_M);
            resolve_by_predicate(
                client,
                max_dist,
                None,
                |obj| {
                    obj["category_name"]
                        .as_str()
                        .is_some_and(|c| c.eq_ignore_ascii_case(&spec.category))
                },
                &format!("category \"{}\"", spec.category),
            )
            .await
        }
    }
}

/// Resolves a fitted module by type name (such as `"Emergency Printer"` or `"Leap Booster"`) or
/// numeric `module_id` from `list_modules`, an online one where several are fitted.
pub async fn resolve_module(
    client: &mut impl GhostClient,
    target: &ModuleTarget,
) -> Result<ResolvedModule> {
    Ok(resolve_modules(client, target).await?.remove(0))
}

/// Resolves every fitted module that `target` matches, the online ones first, each in the order of `list_modules`.
pub async fn resolve_modules(
    client: &mut impl GhostClient,
    target: &ModuleTarget,
) -> Result<Vec<ResolvedModule>> {
    let response = client.call("list_modules", json!({})).await?;
    let modules = response["modules"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut matches: Vec<ResolvedModule> = modules
        .iter()
        .filter_map(|m| {
            let module_id = m.get("module_id").filter(|v| !v.is_null())?.clone();
            let type_name = m["type_name"].as_str().unwrap_or("").to_owned();
            let group_name = m["group_name"].as_str().unwrap_or("").to_owned();
            let name = m["name"].as_str().unwrap_or("");
            let online = m["online"].as_bool().unwrap_or(false);

            let matched = match target {
                ModuleTarget::ById(id) => {
                    module_id.as_u64() == Some(*id)
                        || module_id.as_str().and_then(|s| s.parse::<u64>().ok()) == Some(*id)
                }
                ModuleTarget::ByName(want) => {
                    type_name.eq_ignore_ascii_case(want)
                        || group_name.eq_ignore_ascii_case(want)
                        || name.eq_ignore_ascii_case(want)
                }
                ModuleTarget::ByType(spec) => {
                    type_name.eq_ignore_ascii_case(&spec.type_name)
                        || group_name.eq_ignore_ascii_case(&spec.type_name)
                }
            };

            if matched {
                Some(ResolvedModule {
                    module_id,
                    type_name,
                    group_name,
                    online,
                })
            } else {
                None
            }
        })
        .collect();

    if matches.is_empty() {
        bail!("no fitted module matching {}", target.describe());
    }
    matches.sort_by_key(|m| !m.online);
    Ok(matches)
}

/// Resolves a ship ability by name (such as `"Leap"`), checking `list_abilities` and falling back
/// to fitted modules whose type or group name contains the ability name.
pub async fn resolve_ability(
    client: &mut impl GhostClient,
    name: &str,
) -> Result<ResolvedAbility> {
    if let Ok(abilities) = client.call("list_abilities", json!({})).await {
        let items = abilities["modules"]
            .as_array()
            .or_else(|| abilities["abilities"].as_array());
        for item in items.into_iter().flatten() {
            let label = item["name"]
                .as_str()
                .or_else(|| item["type_name"].as_str())
                .unwrap_or("");
            if label.eq_ignore_ascii_case(name) {
                return Ok(ResolvedAbility {
                    name: label.to_owned(),
                    module_id: item.get("module_id").filter(|v| !v.is_null()).cloned(),
                    available: item["online"]
                        .as_bool()
                        .or_else(|| item["available"].as_bool())
                        .unwrap_or(true),
                });
            }
        }
    }

    let modules = client.call("list_modules", json!({})).await?;
    let needle = name.to_ascii_lowercase();
    for m in modules["modules"].as_array().into_iter().flatten() {
        let ty = m["type_name"].as_str().unwrap_or("");
        let grp = m["group_name"].as_str().unwrap_or("");
        if ty.to_ascii_lowercase().contains(&needle) || grp.to_ascii_lowercase().contains(&needle) {
            return Ok(ResolvedAbility {
                name: ty.to_owned(),
                module_id: m.get("module_id").filter(|v| !v.is_null()).cloned(),
                available: m["online"].as_bool().unwrap_or(false),
            });
        }
    }

    bail!("no ship ability or fitted module matching \"{name}\"")
}

/// A resolved Stargate from live `list_overview` and/or `list_cast_targets`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedGate {
    pub ball_id: Option<String>,
    pub target_id: Option<u64>,
    pub name: String,
    pub distance_m: f64,
}

/// Resolves a Stargate leading to `dest_system` (case-insensitive, matching either `"SYS"` or
/// `"Stargate (SYS)"`) from `list_overview` and `list_cast_targets`.
pub async fn resolve_stargate(
    client: &mut impl GhostClient,
    dest_system: &str,
) -> Result<ResolvedGate> {
    let want = normalize_gate_name(dest_system);
    let mut ball_id: Option<String> = None;
    let mut target_id: Option<u64> = None;
    let mut name = String::new();
    let mut distance_m = f64::INFINITY;

    for query in ["Stargate", dest_system] {
        if ball_id.is_some() {
            break;
        }
        if let Ok(overview) = client
            .call("list_overview", json!({"query": query, "limit": 100}))
            .await
        {
            for obj in overview["objects"].as_array().into_iter().flatten() {
                let obj_name = obj["name"].as_str().unwrap_or("");
                if normalize_gate_name(obj_name) == want {
                    ball_id = object_ball_id(obj);
                    target_id = obj["item_id"]
                        .as_u64()
                        .or_else(|| obj["item_id"].as_str().and_then(|s| s.parse().ok()));
                    name = obj_name.to_owned();
                    distance_m = obj["distance"].as_f64().unwrap_or(f64::INFINITY);
                    break;
                }
            }
        }
    }

    if target_id.is_none() {
        let mut offset = 0usize;
        for _page in 0..10 {
            let Ok(targets) = client
                .call("list_cast_targets", json!({"offset": offset}))
                .await
            else {
                break;
            };
            let Some(arr) = targets["targets"].as_array() else {
                break;
            };
            for t in arr {
                // Build 3871971 lists bare-named Stargates (`kind: "site"`, `name: "SYS"`) after
                // the active route destination (`kind: "system"`, `name: "SYS"`). Skip `kind:
                // "system"` so `gate_to` always resolves the in-system Stargate site, never an
                // interstellar system cast.
                if t["kind"].as_str() == Some("system") {
                    continue;
                }
                let t_name = t["name"].as_str().unwrap_or("");
                if normalize_gate_name(t_name) == want {
                    target_id = t["target_id"]
                        .as_u64()
                        .or_else(|| t["target_id"].as_str().and_then(|s| s.parse().ok()));
                    if name.is_empty() {
                        name = t_name.to_owned();
                    }
                    break;
                }
            }
            if target_id.is_some()
                || !targets["truncated"].as_bool().unwrap_or(false)
                || arr.is_empty()
            {
                break;
            }
            offset += arr.len();
        }
    }

    if ball_id.is_none() && target_id.is_none() {
        bail!("no Stargate found for destination \"{dest_system}\"");
    }

    Ok(ResolvedGate {
        ball_id,
        target_id,
        name,
        distance_m,
    })
}

fn normalize_gate_name(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("stargate (")
        && let Some(inner) = rest.strip_suffix(')')
    {
        return inner.trim().to_owned();
    }
    lower
}

/// Resolves a fitted mining beam module (preferring online modules) without hardcoded module IDs.
pub async fn resolve_mining_module(client: &mut impl GhostClient) -> Result<ResolvedModule> {
    let response = client.call("list_modules", json!({})).await?;
    let mut matches: Vec<ResolvedModule> = response["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let module_id = m.get("module_id").filter(|v| !v.is_null())?.clone();
            let type_name = m["type_name"].as_str().unwrap_or("").to_owned();
            let group_name = m["group_name"].as_str().unwrap_or("").to_owned();
            let online = m["online"].as_bool().unwrap_or(false);
            let ty_low = type_name.to_ascii_lowercase();
            let grp_low = group_name.to_ascii_lowercase();
            let is_miner = ty_low.contains("mining")
                || ty_low.contains("cutting laser")
                || grp_low.contains("mining")
                || grp_low.contains("cutter");
            if is_miner {
                Some(ResolvedModule {
                    module_id,
                    type_name,
                    group_name,
                    online,
                })
            } else {
                None
            }
        })
        .collect();
    if matches.is_empty() {
        bail!("no fitted mining laser or cutter module found in list_modules");
    }
    matches.sort_by_key(|m| !m.online);
    Ok(matches.remove(0))
}

pub(crate) async fn count_cargo_qty(client: &mut impl GhostClient, type_name: &str) -> Result<f64> {
    Ok(cargo_qty(&client.call("list_cargo", json!({})).await?, type_name))
}

/// How much of an item a reply to `list_cargo` holds.
pub(crate) fn cargo_qty(cargo: &Value, type_name: &str) -> f64 {
    cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(type_name))
        })
        .map(|i| i["quantity"].as_f64().unwrap_or(0.0))
        .fold(0.0, |sum, quantity| sum + quantity) // `sum` makes -0 of nothing
}

pub(crate) async fn find_cargo_item(
    client: &mut impl GhostClient,
    type_name: &str,
) -> Result<Option<Value>> {
    let cargo = client.call("list_cargo", json!({})).await?;
    Ok(cargo["items"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|i| {
            i["type_name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(type_name))
        })
        .and_then(|i| i.get("item_id").cloned()))
}

/// Computes the anti-sun shade point behind `target_ball_id` from live ship position, direction,
/// and nearest star landmark.
pub async fn compute_anti_sun_shade_point(
    client: &mut impl GhostClient,
    target_ball_id: &str,
    clearance_m: f64,
) -> Result<ShadeGeometry> {
    let ship = client.call("get_ship_state", json!({})).await?;
    let here = parse_vec3(&ship["position"]).context("get_ship_state missing ship position")?;

    let landmarks = client.call("list_landmarks", json!({"kind": "sun"})).await?;
    let suns: Vec<[f64; 3]> = landmarks["landmarks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|l| {
            l["kind"]
                .as_str()
                .is_none_or(|k| k.eq_ignore_ascii_case("sun") || k.eq_ignore_ascii_case("star"))
        })
        .filter_map(|l| parse_vec3(&l["position"]))
        .collect();
    let nearest_sun = suns
        .iter()
        .copied()
        .min_by(|a, b| norm(sub(*a, here)).total_cmp(&norm(sub(*b, here))))
        .context("no Sun landmark returned by list_landmarks")?;

    let direction = client
        .call("get_direction", json!({"ball_id": target_ball_id}))
        .await?;
    let dir = parse_vec3(&direction["direction"]).context("get_direction missing direction")?;
    let centre_distance = direction["centre_distance"]
        .as_f64()
        .context("get_direction missing centre_distance")?;
    let surface_distance = direction["distance"].as_f64().unwrap_or(centre_distance);
    let target_radius_m = (centre_distance - surface_distance).max(0.0);
    let target_centre = add(here, scale(dir, centre_distance));

    // Prefer the real outline where the game has one.
    let shades = shades_behind(client, target_ball_id, target_radius_m, here, &suns, clearance_m).await;
    if let Some(shade) = shades.unwrap_or_default().first() {
        let shade_point = add(target_centre, shade.point);
        return Ok(ShadeGeometry {
            target_ball_id: target_ball_id.to_owned(),
            target_centre,
            target_radius_m,
            shade_point,
            distance_from_ship_m: norm(sub(shade_point, here)),
            exact_hull: true,
        });
    }

    let shade_point = anti_sun_point(target_centre, target_radius_m, nearest_sun, clearance_m)
        .context("target sits directly on the star position")?;
    let distance_from_ship_m = norm(sub(shade_point, here));

    Ok(ShadeGeometry {
        target_ball_id: target_ball_id.to_owned(),
        target_centre,
        target_radius_m,
        shade_point,
        distance_from_ship_m,
        exact_hull: false,
    })
}

/// How far a flight into shade may end from the point it goes to. A ship comes to rest within 3 m of it.
pub(crate) const SHADE_GAP_M: f64 = 1.0;
/// How far the shade reaches at least around a point in its deep umbra: past where the flight ends and what a
/// place read in flight is off.
const SHADE_MARGIN_M: f64 = 10.0;

/// The shades of a body by its real outline, each `point` from its centre and `clearance_m` behind it, the one
/// nearest to the body first. `None` when the game has no outline of it. The ship is at `here`, slow or at rest.
pub(crate) async fn shades_behind(
    client: &mut impl GhostClient,
    ball_id: &str,
    radius_m: f64,
    here: Vec3,
    suns: &[Vec3],
    clearance_m: f64,
) -> Option<Vec<ShadowCandidate>> {
    let args = json!({"ball_id": ball_id, "reach": 5_000.0});
    let raw = client.call("get_collision_shapes", args).await.ok()?;
    let hulls = ghost_world::shapes::parse_collision_shapes_world(&raw, here).ok()?;
    if hulls.is_empty() {
        return None;
    }
    // The outline came as seen from the ship, so the centre has to be read as soon after it as can be.
    let way = client.call("get_direction", json!({"ball_id": ball_id})).await.ok()?;
    let centre = place_told(&way, here)?.center;
    let sun = suns.iter().copied().min_by(|a, b| norm(sub(*a, centre)).total_cmp(&norm(sub(*b, centre))))?;
    // Seen from the sunny side, the nearest shade is the one right behind the body.
    let before = add(centre, scale(normalize(sub(sun, centre))?, radius_m + 10_000.0));
    let options = ShadowOptions {
        ship_radius_m: SHADE_MARGIN_M,
        measured_sunlit: true,
        ..ShadowOptions::new(clearance_m)
    };
    let shades = shadow_candidates_multi_sun(suns, before, &hulls, &options).into_iter();
    Some(shades.map(|shade| ShadowCandidate { point: sub(shade.point, centre), ..shade }).collect())
}

/// Pure geometry helper: returns the point `target_radius_m + clearance_m` behind `target_centre`
/// directly away from `sun`.
pub fn anti_sun_point(
    target_centre: [f64; 3],
    target_radius_m: f64,
    sun: [f64; 3],
    clearance_m: f64,
) -> Option<[f64; 3]> {
    let away = normalize(sub(target_centre, sun))?;
    Some(add(
        target_centre,
        scale(away, target_radius_m.max(0.0) + clearance_m.max(0.0)),
    ))
}

async fn resolve_by_ball_id(
    client: &mut impl GhostClient,
    ball_id: &str,
) -> Result<ResolvedTarget> {
    let nearby = client
        .call(
            "list_nearby",
            json!({"distance": DEFAULT_TARGET_SEARCH_M, "skip_category_ids": [2]}),
        )
        .await
        .unwrap_or_default();
    if let Some(obj) = nearby["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|o| object_ball_id(o).as_deref() == Some(ball_id))
    {
        return Ok(target_from_value(obj));
    }

    let dir = client
        .call("get_direction", json!({"ball_id": ball_id}))
        .await
        .with_context(|| format!("could not locate ball_id \"{ball_id}\""))?;
    Ok(ResolvedTarget {
        ball_id: ball_id.to_owned(),
        name: String::new(),
        type_name: String::new(),
        category_name: String::new(),
        distance_m: dir["distance"].as_f64().unwrap_or(0.0),
    })
}

async fn resolve_by_predicate<F>(
    client: &mut impl GhostClient,
    max_distance_m: f64,
    overview_query: Option<&str>,
    matches: F,
    label: &str,
) -> Result<ResolvedTarget>
where
    F: Fn(&Value) -> bool,
{
    let self_ball = client
        .call("get_ship_state", json!({}))
        .await
        .ok()
        .and_then(|s| object_ball_id(&s));

    let nearby = client
        .call(
            "list_nearby",
            json!({"distance": max_distance_m, "skip_category_ids": [2]}),
        )
        .await?;

    let mut candidates: Vec<ResolvedTarget> = nearby["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| object_ball_id(o) != self_ball)
        .filter(|o| matches(o))
        .filter(|o| o["distance"].as_f64().unwrap_or(0.0) <= max_distance_m)
        .map(target_from_value)
        .filter(|t| !t.ball_id.is_empty())
        .collect();

    if candidates.is_empty()
        && let Some(query) = overview_query
        && let Ok(overview) = client
            .call("list_overview", json!({"query": query, "limit": 100}))
            .await
    {
        candidates = overview["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|o| object_ball_id(o) != self_ball)
            .filter(|o| matches(o))
            .filter(|o| o["distance"].as_f64().unwrap_or(0.0) <= max_distance_m)
            .map(target_from_value)
            .filter(|t| !t.ball_id.is_empty())
            .collect();
    }

    candidates.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    candidates
        .into_iter()
        .next()
        .with_context(|| format!("no object matching {label} within {:.0} km", max_distance_m / 1000.0))
}

pub(crate) fn object_ball_id(value: &Value) -> Option<String> {
    value["ball_id"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| value["ball_id"].as_u64().map(|n| n.to_string()))
}

fn target_from_value(obj: &Value) -> ResolvedTarget {
    ResolvedTarget {
        ball_id: object_ball_id(obj).unwrap_or_default(),
        name: obj["name"].as_str().unwrap_or("").to_owned(),
        type_name: obj["type_name"].as_str().unwrap_or("").to_owned(),
        category_name: obj["category_name"].as_str().unwrap_or("").to_owned(),
        distance_m: obj["distance"].as_f64().unwrap_or(f64::INFINITY),
    }
}

pub fn parse_vec3(value: &Value) -> Option<[f64; 3]> {
    let arr = value.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let x = arr[0].as_f64()?;
    let y = arr[1].as_f64()?;
    let z = arr[2].as_f64()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

pub fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

pub fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

pub fn normalize(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm(v);
    if n <= 1e-9 || !n.is_finite() {
        return None;
    }
    Some([v[0] / n, v[1] / n, v[2] / n])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::CategoryTarget;
    use gmind_client::MockClient;

    #[test]
    fn anti_sun_point_sits_behind_asteroid_away_from_sun() {
        let sun = [0.0, 0.0, 0.0];
        let asteroid = [10_000.0, 0.0, 0.0];
        let pt = anti_sun_point(asteroid, 400.0, sun, 300.0).unwrap();
        assert!((pt[0] - 10_700.0).abs() < 1e-6);
        assert!(pt[1].abs() < 1e-6);
        assert!(pt[2].abs() < 1e-6);
    }

    #[tokio::test]
    async fn resolves_nearest_asteroid_and_module_by_type() {
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"ball_id": "self-1", "position": [0.0, 0.0, 0.0]}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "far-rock", "category_name": "Asteroid", "type_name": "Carbonaceous", "distance": 12_000.0},
                    {"ball_id": "near-rock", "category_name": "Asteroid", "type_name": "Silicate", "distance": 2_400.0}
                ]
            }),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 7, "type_name": "Emergency Printer", "group_name": "Printer", "online": true},
                    {"module_id": 9, "type_name": "Leap Booster", "group_name": "Propulsion", "online": true}
                ]
            }),
        );

        let target = resolve_target(
            &mut client,
            &Target::ByCategory(CategoryTarget {
                category: "Asteroid".into(),
                max_distance: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(target.ball_id, "near-rock");
        assert_eq!(target.distance_m, 2_400.0);

        let printer = resolve_module(&mut client, &ModuleTarget::ByName("Emergency Printer".into()))
            .await
            .unwrap();
        assert_eq!(printer.module_id, json!(7));

        let leap = resolve_ability(&mut client, "Leap").await.unwrap();
        assert_eq!(leap.name, "Leap Booster");
        assert!(leap.available);
    }

    #[tokio::test]
    async fn resolve_stargate_pages_truncated_cast_targets() {
        let mut client = MockClient::new();
        client.set_default("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": true,
                "targets": [
                    {"target_id": 1001, "name": "Site Alpha"},
                    {"target_id": 1002, "name": "Site Beta"}
                ]
            }),
        );
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"target_id": 2099, "name": "Stargate (SYS-FAR)"}
                ]
            }),
        );

        let gate = resolve_stargate(&mut client, "SYS-FAR").await.unwrap();
        assert_eq!(gate.target_id, Some(2099));
        let offsets: Vec<u64> = client
            .history()
            .iter()
            .filter(|c| c.command == "list_cast_targets")
            .filter_map(|c| c.arguments["offset"].as_u64())
            .collect();
        assert_eq!(offsets, vec![0, 2]);
    }

    #[tokio::test]
    async fn resolve_stargate_matches_bare_gate_name_skips_system_kind_and_parses_string_ids() {
        let mut client = MockClient::new();
        // First list_overview("Stargate") misses bare-named gate; second list_overview("SYS-NEXT") finds it.
        client.push_reply("list_overview", json!({"objects": []}));
        client.push_reply(
            "list_overview",
            json!({"objects": [{"ball_id": "9000000000000000501", "name": "SYS-NEXT", "distance": 420_000.0}]}),
        );
        client.push_reply(
            "list_cast_targets",
            json!({
                "truncated": false,
                "targets": [
                    {"kind": "system", "target_id": 30000099, "name": "SYS-NEXT"},
                    {"kind": "site", "target_id": "9000000000000000502", "name": "SYS-NEXT"}
                ]
            }),
        );

        let gate = resolve_stargate(&mut client, "SYS-NEXT").await.unwrap();
        assert_eq!(gate.ball_id.as_deref(), Some("9000000000000000501"));
        assert_eq!(gate.target_id, Some(9_000_000_000_000_000_502u64));
    }
}
