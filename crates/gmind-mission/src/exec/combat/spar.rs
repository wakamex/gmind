//! The drill of a spar, against the one manned ship whose pilot agrees to each slug (see [`crate::spar`]). It fires a
//! slug only on a consent for that slug, from that peer, for this ship, before the consent runs out, and ends for good
//! at the first sign that something is not well.

use super::*;
use crate::spar::{Message, Talk, new_session, refuses};

impl Drill<'_> {
    /// Asks the target's pilot for a spar and fires at their ship as they agree, until there is a reason to end, which it
    /// returns. The target hears of the end unless it ended the spar itself.
    pub(super) async fn spar(
        &mut self,
        client: &mut impl GhostClient,
        spar: &SparParams<'_>,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        let messenger = ctx.options.messenger.clone().context("a spar needs gmind comms")?;
        let state = client.call("get_ship_state", json!({})).await?;
        let shooter = state["ball_id"].as_str().context("the game does not tell the ship's ball id")?.to_owned();
        let session = new_session();
        let mut talk = Talk::new(messenger.as_ref(), spar.with, Some(session.clone()));
        talk.send(&Message::Ask { session: session.clone(), shooter: shooter.clone() }).await?;
        let mut stopped = false;
        let ended = self.spar_on(client, spar, &mut talk, (&session, &shooter), &mut stopped, ctx).await;
        if !stopped {
            let why = match &ended {
                Ok(why) => why.clone(),
                Err(err) => format!("{err:#}"),
            };
            let _ = talk.send(&Message::Stop { session, why }).await;
        }
        ended
    }

    async fn spar_on(
        &mut self,
        client: &mut impl GhostClient,
        spar: &SparParams<'_>,
        talk: &mut Talk<'_>,
        (session, shooter): (&str, &str),
        stopped: &mut bool,
        ctx: &mut ExecContext<'_>,
    ) -> Result<String> {
        let vitals = client.call("get_vitals", json!({})).await?;
        ctx.baseline_hull_damage = vitals["hull_damage"].as_f64().unwrap_or(0.0);
        let weapon = self.weapon.clone();
        let max_shots = u32::try_from(self.params.max_shots.max(1)).unwrap_or(u32::MAX);
        // The consent for the next slug, and the injuries that the target told of first.
        let (mut consent, mut injured) = (None, None);
        let mut fired = 0;
        // Until when what the target told last can be trusted. Before the first consent, as long as the drill watches.
        let mut trusted_until_s = talk.now_s() + self.params.watch.as_secs_f64();
        // What blocks the line to the target at the last look, which holds the next slug.
        let mut blocked_by = None;
        let mut pending = Vec::new();
        loop {
            let settled = self.settle(client, &mut pending, ctx).await;
            self.log_rest(client, &mut pending, settled.is_ok(), ctx).await;
            if let Some(why) = settled? {
                return Ok(format!("the {weapon} stays \"{why}\""));
            }
            // The target fires at nothing, so a hit on this ship ends the spar, also one that the look puts down to them.
            let took = self.snapshot.as_ref().map_or(0.0, |snap| snap.hull_damage - ctx.baseline_hull_damage);
            if took > 0.5 {
                return Ok(format!("this ship took {took:.0} damage"));
            }
            if self.misfires.len() >= MISFIRES {
                return Ok(format!("the {weapon} does not fire: {}", self.misfires.join("; ")));
            }
            if self.hardest > spar.max_slug_damage {
                return Ok(format!("a slug did {:.0} damage, more than {:.0}", self.hardest, spar.max_slug_damage));
            }
            if self.hits >= spar.max_hits {
                return Ok(format!("{} hits", self.hits));
            }
            if fired >= max_shots {
                return Ok("all shots fired".into());
            }
            if let Some(snap) = &self.snapshot {
                if let Some(stranger) = crate::exec::weave::stranger(snap, spar.pilot) {
                    return Ok(stranger);
                }
                if !snap.is_shaded(ctx.options.limits.sunlit_k) {
                    return Ok("the ship is in sunlight".into());
                }
            }
            for message in talk.new_messages().await? {
                match message {
                    Message::Stop { why, .. } => {
                        *stopped = true;
                        return Ok(format!("{} ended the spar: {why}", spar.with));
                    }
                    Message::Consent { slug, .. } if slug == fired + 1 => {
                        if let Some(ref sink) = ctx.options.log {
                            sink.write("decision", "spar_consent", serde_json::to_value(&message)?);
                        }
                        consent = Some(message);
                    }
                    _ => {}
                }
            }
            if let Some(Message::Consent { ship, until_s, hull, injuries, .. }) = &consent {
                let first = *injured.get_or_insert(*injuries);
                if *injuries > first {
                    return Ok(format!("{} tells of injuries, {injuries:.0} from {first:.0}", spar.with));
                }
                if *hull < spar.min_target_hull {
                    return Ok(format!("{} tells of {hull:.0} hull points left", spar.with));
                }
                // The ship that the target's pilot flies, by the latest look at the ships around.
                if !self.raiders.is_empty() && !self.raiders.iter().any(|listed| listed["ball_id"] == *ship) {
                    return Ok(format!("{} agreed for another ship than the one that {} flies", spar.with, spar.pilot));
                }
                trusted_until_s = *until_s;
                self.spar_ship = Some(json!(ship));
                // The target's ship is no armed company, and anyone else who hits this ship is somebody else. The loop
                // goes by that in its first look after the drill.
                ctx.limits.spars_with = Some(ship.clone());
                ctx.options.progress.set(&json!({"spars_with": ship}));
            }
            if talk.now_s() >= trusted_until_s {
                return Ok(match fired {
                    0 if consent.is_none() => format!("{} did not agree", spar.with),
                    _ => format!("what {} told last is too old to trust", spar.with),
                });
            }
            // Without a consent for the next slug, or while the ship that it is for is not in view or out of reach.
            let Some(given) = consent.as_ref().filter(|_| self.target.is_some()) else {
                wait_out(client, LOOK).await;
                continue;
            };
            let Some(sight) = self.sight(client).await else {
                continue;
            };
            if self.back_off(client, &sight, ctx).await {
                continue;
            }
            let Some(ways) = self.ways(&sight) else {
                return Ok("the target is too fast to hit".into());
            };
            if !line_is_clear(client, sight.ship, &ways, &self.others).await {
                return Ok("a player ship is near the line of fire".into());
            }
            if !line_is_clear(client, sight.ship, &ways, &self.friends).await {
                self.pass_over(client).await;
                continue;
            }
            let ball_id = self.target.as_ref().map_or(Value::Null, |target| target["ball_id"].clone());
            let in_the_way = blocker(client, &ball_id, norm(sub(sight.target, sight.ship))).await;
            if in_the_way != blocked_by {
                ctx.options.log_decision("spar_line", json!({"blocked_by": in_the_way}));
                blocked_by = in_the_way;
            }
            if blocked_by.is_some() {
                wait_out(client, LOOK).await;
                continue;
            }
            if let Some(why) = refuses(given, session, fired + 1, shooter, talk.now_s()) {
                return Ok(format!("no slug on {why}"));
            }
            let Some(shot) = self.fire(client).await else {
                wait_for(client, &[], SOON.min(ctx.options.poll_interval)).await;
                continue;
            };
            fired += 1;
            pending.push(Shot { slug: Some(fired), ..shot });
            consent = None;
            talk.send(&Message::Shot { session: session.into(), slug: fired }).await?;
        }
    }
}
