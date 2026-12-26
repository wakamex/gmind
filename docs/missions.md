# Missions

A mission is a list of steps, such as "travel to the nearest asteroid's shade, then wait". This page covers the file format, planning, signing, private packs and stacking, and how the larger steps behave. [Safety](safety.md) covers what the ship refuses and when it escapes, and [the daemon](daemon.md) flies missions unattended.

## Format

A mission is a strict ASCII plain-text `.gmind` file or a JSON object with the same parts. At its top it declares which of the game's permissions, called scopes, its steps need. It can take bounded parameters (`missions/nearest-asteroid-shade.gmind`):

```text
mission "Nearest Asteroid Shade"
description "Fly into the anti-sun shadow behind the nearest asteroid and hold"
format 1
allow scopes observe, nav, ship
allow actions travel, wait
param wait_s: seconds = 30 [5..180]
---
travel category:Asteroid shade
wait $wait_s
```

The same mission without the parameter in JSON:

```json
{
  "format": 1,
  "allow": {"scopes": ["observe", "nav", "ship"], "actions": ["travel", "wait"]},
  "steps": [
    {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
    {"do": "wait", "seconds": 30}
  ]
}
```

ghost-mind flies no mission that declares nothing or whose steps need more than it declares, whichever way it comes in: `plan`, `run`, a stack file, also one that you edit by hand while the daemon runs, or a home mission that your overlay names. `gmind lint` says which lines are missing, and `gmind fmt` prints a mission with them. The daemon gives up only the mission that it refuses, with the reason in its log, and flies the others. Without `allow actions`, a step of any kind may use the scopes. A raw `call` needs `observe` and the scope of its command, and `unknown` when this version of ghost-mind does not know the command. A step that you type yourself with [`gmind stack add --step`](#stacking) has to declare nothing.

Lines such as `require module "Cutting Laser"`, `require salves >= 5` and `require fuel >= 300` above the `---` name what the ship has to have before the mission begins (in JSON, `"requires": {"modules": ["Cutting Laser"], "min_salves": 5, "min_fuel": 300}`). `gmind plan` and a dry run refuse a mission when the ship lacks it now. In flight such a mission waits for the ones before it, which may load or make what it lacks, and is given up once it is the first.

Check, explain, hash, or format a mission offline before connecting to the game, list every supported step kind, or export a JSON Schema for editor validation:

```bash
gmind lint --strict missions/nearest-asteroid-shade.gmind
gmind explain missions/nearest-asteroid-shade.gmind
gmind hash missions/nearest-asteroid-shade.gmind
gmind fmt missions/nearest-asteroid-shade.gmind
gmind steps
gmind steps --schema > gmind-mission.schema.json
```

`lint` refuses unknown step kinds, unknown fields, non-ASCII or Unicode bidirectional override characters, a mission without an `allow` block, and any step whose required scopes or action exceed it. That counts what a step does on its way: a flight can Leap, and a cast can refuel or be broken off, so both need the `ship` scope besides `nav`. Only `undock` and `backtrack` move the ship without it. With `--strict`, it also rejects hardcoded ball or module IDs, raw `call` steps, and risk-override fields. It refuses a `kite_drill` field that the drill's other fields leave unused, such as a `move_up_m` without `hop_trigger_m` or `min_range_m`, and warns of a step that works with what is around the ship, such as a `kite_drill`, a `loot_nearby` or a travel to a type, right after a `wreck_round` or `extract` that ends at its `return_to`, as that step then starts at `return_to`.

## Local overlay and planning

Manage your private local overlay (`~/.config/gmind/overlay.toml` on Linux, `~/Library/Application Support/gmind/overlay.toml` on macOS, `%LOCALAPPDATA%\gmind\overlay.toml` on Windows) without hand-editing TOML, then preview (or diff) what a mission will do against live space telemetry without claiming a writer lease or moving the ship:

```bash
gmind overlay init
gmind overlay show
gmind overlay add-avoid --name "Hostile Camp" --x 12000 --y 0 --z 0 --radius 25000
gmind plan missions/nearest-asteroid-shade.gmind --param wait_s=20 --out run.plan.json
gmind plan missions/nearest-asteroid-shade.gmind --param wait_s=45 --diff run.plan.json
```

When `gmind status` reports `Preflight: SAFE` without a warning and the plan shows the asteroid and the shade point that you expect, fly it:

```bash
gmind run run.plan.json
```

`gmind run` then flies exactly what the plan has shown. It refuses when the plan or your overlay has been changed since, or when the ship is another one, has taken damage or is more than 5 km from where it was. `gmind plan` rejects missions that end sunlit with no certified shade or dock cover, that collect more than the hold has room for, or that need more Thermal Salves than are aboard, and `gmind run` checks this again for a plan.

`gmind run` takes a mission file as well. It finds each target when it comes to the step, so it can fly a mission whose later targets show only after a flight or a cast. For such a mission `gmind run --dry-run FILE` tells what each step would do from here, marks those that it cannot tell yet as `unseen`, and counts the casts.

`gmind run` claims the character's writer lease, flies the missions under continuous threat and heat monitoring until all are done, and gives the lease back. It lists the steps that are done. When a mission had to be given up, it says at which step and why, and ends with an error.

## Signatures

Optionally sign and verify tribe missions offline with post-quantum hybrid `mldsa44-ed25519` keys (finalized [FIPS 204](https://csrc.nist.gov/pubs/fips/204/final) ML-DSA-44 + [RFC 8032](https://www.rfc-editor.org/rfc/rfc8032) Ed25519, both halves required to verify, against a local `roster.toml` with no online certificate authority):

```bash
gmind keygen --name FleetLead --role fc --out ~/.config/gmind/officer.key.json | gmind roster add --from-file -
gmind roster list
gmind sign missions/nearest-asteroid-shade.gmind --key ~/.config/gmind/officer.key.json --out shade.signed.gmind
gmind verify shade.signed.gmind
gmind verify - < message.txt
gmind diff old.gmind new.gmind
```

Signatures prove authorship only; they never bypass strict lint, the top `allow` block, your local `overlay.toml`, or `ghost-world` safety checks.

## Private mission packs

Keep private tribe missions, personal routes, and overlays outside the public `ghost-mind` repository by importing a pack into your per-user missions directory (`~/.config/gmind/missions` on Linux, `~/Library/Application Support/gmind/missions` on macOS, `%LOCALAPPDATA%\gmind\missions` on Windows; override with `GMIND_MISSIONS_DIR`):

```bash
gmind pack import tribe-missions.zip
gmind pack import git@github.com:your-org/private-missions.git
gmind pack import /path/to/local-missions
gmind pack list
gmind pack list --dir tribe-missions.zip
```

`gmind pack import` rejects zip-slip path traversal, strips a single wrapper folder (such as GitHub's "Download ZIP" root directory), updates an already-imported git pack with `git pull --ff-only` using your existing git/SSH credentials, and prints strict lint plus officer signature status for every mission. Once imported, you can reference missions by short name (`<pack>/<mission>` or unique `<mission>`) in `explain`, `lint`, `plan`, `run`, `verify`, and `stack add`:

```bash
gmind explain tribe-missions/my-mission
gmind plan tribe-missions/my-mission --out run.plan.json
gmind run run.plan.json
```

A member of your tribe can also send you a single mission as a message. It [waits until you accept it](comms.md#missions-from-your-tribe), and then stands under `received/`.

## Stacking

`explain`, `plan` and `run` take several missions at once, the most urgent first, so that a batch of prints goes on beside a flight without a mission file that splices the two:

```bash
gmind explain missions/nearest-asteroid-shade.gmind missions/craft-salves.gmind
gmind plan missions/nearest-asteroid-shade.gmind missions/craft-salves.gmind --out run.plan.json
gmind run run.plan.json
```

The first mission is `P1` and goes before `P2`, and safety is `P0` and goes before all.

A `stack.toml` lists missions with a priority and parameters of their own. The daemon flies the missions of one, and takes up a change of it within a second, also in the middle of a long step. Only the mission that the step belongs to changes after it:

```bash
gmind stack add stack.toml missions/nearest-asteroid-shade.gmind
gmind stack add stack.toml missions/print-fuel.gmind
gmind stack list stack.toml
gmind stack remove stack.toml "Print Fuel"
```

`stack add` puts a mission where it belongs. One that flies the ship takes the place of the one that flies now, and one that only works the printers and refineries joins the others and runs beside it. The missions that stay go on where they were, and those that the daemon is done with go off the list. `stack list` shows what each one does and what the daemon still has to do of it. Both print JSON with `--json`, for a program that launches missions, and two programs that change the stack at the same time wait for each other. With `--priority` you order the missions yourself: 1 is the most urgent, and the others stay as they are. A mission that the daemon has done gets a new id when you add it again, because the daemon flies each id only once.

To fly one step by hand while the daemon runs, give `stack add` the step instead of a file, as in `gmind stack add stack.toml --priority 1 --step creche_exit`: a line of a plain-text mission or a JSON step object, and more than one `--step` for a sequence. The daemon flies it as soon as the step under way is done and before every mission with a larger number, and `gmind daemon status` shows how it ended. A `kite_drill` under way does not hold the ship that long: it ends at its next look, within a second while it fires, once a mission that needs the ship is put on the stack. What is added this way next takes its place.

One mission at a time has the ship: the one with the smallest number, until the last of its steps that needs the ship is done, also while it waits, prints or charges up in between. The ones after it only work the printers and refineries meanwhile, so give a mission that prints for a long time before it flies a larger number than one that can fly now. A mission of nothing but `craft`, `finish_orders`, `wait`, `recharge`, `refuel` and `use` never takes the ship. The printers and refineries go on also while a step of another mission is under way: ghost-mind collects each job when it is done and starts the next one. The game's client holds an order to fly back until one to a machine is answered, which takes seconds, so none goes out from the turn for a Leap until the ship has coasted down, during an escape, or once something has attacked the ship. An order that the game refuses during a step is tried again every 30 seconds, and only a refusal between two steps counts as a failed attempt. A `wreck_round` that repeats also stays on the stack beside the others and flies when it is due, as [below](#wreck-rounds). When two missions contend for the writer lease, hull, printer/refinery machine, capacitor, or material, the higher priority wins, and `explain` and `plan` say who waits for whom.

`gmind run stack.toml` flies the same list without the daemon, in the same way, until no mission is left. A change of the file counts within a second here too, a mission that joins has to pass the same checks as those that were there at the start, and the report also names the missions that came and went meanwhile. `gmind explain stack.toml` and `gmind plan stack.toml` show beforehand what it will do.

## Out of the Creche

A new ship wakes up inside a Creche, with one Section and no Leap. `missions/creche-exit.gmind` gets it out with one `creche_exit` step:

```bash
gmind run missions/creche-exit.gmind
```

The step turns on the ship's power and merges the ship with one of the Keeper's Assemblies after another, three at most, until it has a Thruster, a Leap and a Leap Booster. Once the ship has a Thruster, it also empties the Cargo Containers in sight. Then it fits the Leap, tries the boosters on one side of the ship after another until they work, refuels at a Fueling Dock when the tank is less than half full, and flies out into open space.

The terminal says each stage as it happens: where the ship flies, that it has docked, how many Sections and modules it has after a merge, or why the game refused. When a part is missing in the end, the step says which one. Get that part by hand and run the mission again, which goes on with what the ship has by then.

The way through Creche 01 comes with ghost-mind. The ship flies it straight from point to point, and checks first that three parts of the Creche's hull lie where they should. In any other creche the step goes by what the tutorial marks, unless your overlay has [the way through it](daemon.md#local-configuration-and-hooks), which also goes before the one that comes with ghost-mind.

So far `creche_exit` has flown only in a simulated game, not in the live one, so watch the ship while it runs. The mission ends in open space, where nobody looks after the ship any more: check the temperature with `gmind status`, and fly into shade if the sun heats it.

## Harvest

To fill in a `harvest` step, look up which asteroids carry the ore you want, and what it refines into, on the [chemistry page](https://ghost.waka.mx/chemistry/) or in [chemistry.json](https://ghost.waka.mx/chemistry.json), which holds the same data for scripts and agents. Name the asteroid type in the step, and let `yields` say how much one unit of each ore counts toward `stock`: `yields="Lampblack:863,Inkstone:49"` counts the kg of Carbon they refine into. A cut lasts `cut_s` seconds on rock: when the beam has bored through, it moves across the asteroid until it hits rock again, and later cuts start at that point. After each cut the ship takes the loose pieces of the ores that `yields` names aboard one after the other, the biggest first, because the game reels in one at a time, and counts only what the hold has gained. It leaves every other ore, so list a by-product you want as well, with worth 0 if it should not count toward `stock`. The step leaves an asteroid only when no aim at it hits, when a whole cut brought nothing you asked for, when the ship finds no way to it, when another ship does not leave the line of its beam, or when other players are too close to it. The game lists only what the ship has a clear line to, so when the asteroids it wants are no longer listed, the ship flies back to where it last saw them; one that is not listed from there either is gone. It ends early when no hold has room for another unit, and gives the reason as `hold_full`.

## Printing

A `craft` step takes out what the printer has made, or waits for the job it is still working on, then starts its recipe and collects the result. With `fit` at the end of its line it also fits what it made into the ship, which needs the `ship` scope; without a place for it, or when the generator cannot feed it, that stays in the hold. `keep="Platinoids,Salts"` names materials that the job must not use up: each input then takes the material aboard that is enough for the most runs, without those and without one that another input takes, and when nothing is left for an input, the step fails before the job starts. A printer takes one job at a time, and the game limits the runs of each, so a step with more runs than that goes on in the next job until all of them are made. `missions/print-fuel.gmind` prints two batches of D-Fuel:

```bash
gmind pair --scopes observe,nav,cargo,ship,industry
gmind run missions/print-fuel.gmind
gmind run missions/print-fuel.gmind --param "printer=Printer" --param runs=3
```

`printer` is the name of the machine, `Emergency Printer` unless you say otherwise. The fuel goes into the hold, and the ship stays where it is. When materials run out or the hold is full, the mission ends with the game's reason, and a batch that did not fit waits in the printer.

## Travel, casts and jumps

- A `travel` to a ship that the game lists, right before a `kite_drill`, is over as soon as no Leap drives our ship and the other is 500 m or more inside the drill's `max_range_m`, 43 km when unset. On the engines it goes no nearer than that, or than its `gap` where that is farther. The log gets a `travel_in_drill_reach` decision where it ended after its Leap.
- A Leap pushes the ship along its nose, so long travel and escapes first turn the ship toward the target, then hold one Leap and let it go in time to coast the rest. A ship that is to pass close by a wreck or a gate brakes with a second, short Leap back when that gets it there sooner. It does so only when it sees nothing within some 900 m of its line, from there to well behind that place, and when it keeps the charge that an escape needs. While it turns round it drifts up to 800 m off that line, and without the second Leap it would coast up to 10 km past the place. Right before a Leap starts, the ship looks along its nose as far as the leg goes, at most 50 km. On a longer leg it goes on looking while it flies, and lets the Leap go in time to stop 2 km before whatever shows up. When something is in the way, a ship that is to pass close by a wreck or a gate first tries the lines past its other sides. If those are blocked too, or for any other target, it turns to the free direction nearest to the one it wanted and Leaps there, or the game flies it around. Travel refuses a point more than 2,000 km away, which needs a cast first, and fails the step when it ends short of its target, as when the game finds no way around something. Every step that goes to a far object Leaps most of the way. A `travel` with `shade` goes to the shaded side of its object, and when the object is in the way, the Leap passes it at 1 km. A `wreck_round` casts to any lookout, wreck or `return_to` farther than `cast_over_m` (370 km by default).
- A `shade` step goes to the nearest shade that the ship knows of: behind a body within 300 km, or where the local atlas remembers some within 2,000 km. It leaves out shade beside players whom the ship would have to leave, and places in an avoid zone. When it finds no way to one, or the ship stands in the sun there after all, it goes on to the next. It fails when none is left, except in sunlight too weak to heat the ship. `radius` limits how far it looks, and `clearance` (60 m by default) says how far behind the body the ship stops. A plan shows where the step would go from where the ship is now, but it looks again when its turn comes.
- A cast takes about 160 kg of fuel at any distance, so a `cast` to a point less than 12 km away is flown instead. A cast home goes [by an empty place first](safety.md#other-players) when a stranger could follow it. With `"refuel": true` the ship loads fuel from the hold right after the landing, while the game holds it still for some 5 s. Before the cast it fills its tank only when that does not cover this cast, a second one and an escape. When something is in the way and would break the cast, the ship lands 20 or 50 km beside the point it goes to, if the way there is clear, and flies the rest by Leap. When no such way is clear and the obstacle is beside the ship, it first flies aside by Leap, twice at most, and casts from there. To a point more than 15 million km away it does so at once, because from beside the obstacle the ways to all places near that point are the same. It casts to open space instead, which takes the fuel of one more cast, when it has no Leap or no free way, when the sun would get it too hot on the way, when it is in danger, or when the cast is still blocked after two flights. When the obstacle is farther away, the step fails with `cast destination unreachable` before it takes any fuel. Some obstacles show only once a cast is plotted, so the ship plots each way before it takes it for clear. The game aims a cast from where the ship is as it plots it, so a ship that still coasts first slows down to 200 m/s, and turns for its cast meanwhile. The cast leaves from where the ship has come to rest by then, up to 500 m from where it plotted the cast, or a few km when an escape casts at speed. So about a second before the charge ends the ship checks the way from there too, and breaks the cast off when something is in it. A cast that breaks on its way, but less than 370 km from its goal, has arrived as well, because a Leap covers the rest sooner than another cast. When the goal is a `point`, the ship flies there. A cast that breaks farther off fails the step. A cast that our own Locus (a module that catches casts landing near it) catches has arrived: the game sets the ship down about 5 km in front of the ship that carries the Locus, however exact the aim was. Someone else's Locus may be a trap, so a cast that one catches ends the mission with `caught by a Locus that is not ours`. The game does not say whose it was, and ghost-mind goes by the nearest ship.
- A `cast` takes along whoever is right beside the ship: with a cast plotted, the game counted in a ship at rest that was 26 or 45 m away, hull to hull, and left out one at 73 m. So no cast starts within 2.5 km of a ship that somebody else flies, friend or stranger, unless `along` names it. The ship first gets away from that one, by a Leap of some 12 km or, when it cannot Leap, at its normal speed. It does so twice at most, and then the step fails and says who is how near. When the sun would get the ship too hot on the way, the step fails at once. When somebody comes that near while the cast charges, the ship breaks it off, which gives the fuel back, and gets away as well. A hull that nobody flies matters only when it would come along: the payload that the game quotes for the cast then weighs more than the ship alone, and the ship gets at least 500 m away from it in the same way. Only an escape goes at once, whoever is near. A pilot who wants more than 2.5 km says so with `min_cast_clearance_m` in `overlay.toml`.
- A `cast` takes somebody along when `along` names them, by the name of their pilot or of their ship: `cast point 1 2 3 along="Example Pilot"`, or `"along": ["Example Pilot"]` in JSON, for each of them. It goes only with exactly these: it refuses when one of them is not within 500 m, when somebody else is within 2.5 km, when an empty hull would come along too, or when the game does not count their weight in, because they are too far away. The game weighs them a few seconds after the plot, so the ship waits up to 6 s for that before it commits the cast, which nobody can take back once its charge is over. With several of them, the weight shows only that at least one is counted in, so let each come to rest within 25 m of the ship. It goes straight to its goal or not at all, also over a few km, because a flight aside would leave them behind. When one of them is not there after the landing, the step fails and says so.
- `rename_ship "NAME"` gives the ship another name, of at most 20 characters, which the programs of everybody near find in `list_ships`. A person does not see it on the screen, because the label of a ship that somebody flies shows its pilot's name. So a passenger can fly close to the ship that takes it along, tell that ship's program by its name that it is in place, stay there through the cast, and take its old name again:

  ```
  travel assembly:"Example Ship" gap=30
  rename_ship "READY TO GO"
  wait 180
  rename_ship "Old Name"
  ```

  The game lists another ship only from near, and once did not from 20 km away. From farther off, begin with a `travel` to a point beside it. Both pilots have to be friends for ghost-mind, by their tribe or [by the overlay](safety.md), because it otherwise leaves when another player's ship comes that near.
- A `laid_cast` lays three Cast Torches from the hold round the ship and casts from them, to another star (`system`) or to a `point`. It takes no fuel and reaches much farther than a fitted cast, but comes down about four times as far off its aim as the game quotes. So the step refuses, before it lays anything, when the ship would come down inside the target system with a chance of less than 95%, or when there would be no way back: no route of Stargates that the game knows, no three more Torches that would hit this system as surely, and the target is not the home system. For a system the pilot has not been to, the mission has to give the size in light seconds (`size_ls`), because until then the star map shows only a guess, which was 2 and 14 times too large for two systems. Once the pilot has been there, the number on the map counts. The Torches take every ship that lies completely inside their ring, and leave one that reaches out of it. A hull within 500 m therefore has to be named in `along`, and when a named one did not come along, the mission ends and says so. From a ship that somebody else flies and that is not named, a `laid_cast` keeps the same 2.5 km as a `cast` when it lays the Torches, and first gets away from it when it is to take nobody along. A hull merged to the ship is part of it and needs no name. When something is in the line of the cast, such as the Stargate the ship has just come through, the ship flies 50 km aside first, twice at most. The step refuses when the line is blocked from there too, and does not fly aside when a hull is named in `along`, because that would stay behind. The capacitor is empty after the lay, so the ship cannot Leap away for a while. When a cast to another star misses it, the step fails at once, and the daemon tries it again from where the ship came down, with three more Torches.
- A `laid_cast` to a `point` may also go into the Caustics, the empty space beyond a system's edge. A system ends 2.5 times as far from its star as its outermost Stargate, and a ship that comes down beyond that is in a place of its own with a number for a name, which no Stargate leads to or from. So the step refuses such a point, and one so near the edge that the ship might come down beyond it, unless three more Torches are aboard for the cast back. From out there, as from any system without Stargates, a `laid_cast` goes to every system that it hits surely enough. In case the star map has no answers there, give the `system` of that cast as a number, with its `size_ls`.
- A `jump` with `gate_to` casts to a gate more than 500 km away first, as `cast` with `gate_to` does, and comes down about 60 km from it. It loads fuel from the hold as a `cast` with `refuel` does. So a way through several gates takes one `jump` for each. A dry run tells how many `casts` each `cast` and `jump` takes, which is none for a `jump` near its gate or after a cast to it, and marks a step as `unseen` when what it looks for only shows once the ship is there. A `jump` goes to a gate more than 12 km away by Leap. When `--detour-hook` reports the way clear, the Leap passes 2 km beside the gate's ball, whose size the game tells, and the ship jumps while it still coasts, about 7 s after the Leap. Otherwise the Leap ends about 4 km out and the ship flies the rest, which takes about a minute.
- A `leap_bursts` step flies short Leaps where the ship is, to measure them, in JSON only: `{"do": "leap_bursts", "bursts_s": [0.25, 0.5, 1], "repeats": 3, "throttles": [1, 0]}`, which are also its defaults. Each burst starts from rest: the ship sets the throttle, holds the yaw key to turn its nose to the side that points back to where the step began (with Assisted Flight off, which the key needs, and on again after it), engages the Leap once the nose has turned 20 degrees (or after 3 s), and lets go as long after the game answered as the burst lasts. The key stays down until 3 s after the release, so the readings show whether the nose turns on during the Leap; a `fly_to` would not show it, since setting the throttle ends a guided flight and so does the Leap. It reads `get_flight_input` some 20 times a second, from the turn until 3 s after the release. Each burst goes to the log as a `leap_burst` decision: the length, the throttle, the nose at the start, the way it turns, the yaw it held (1 or -1, whichever turns the nose that way), each order with the milliseconds at which it was sent and answered and any error, and each reading as `[asked_ms, answered_ms, velocity, forward, throttle]`, all counted from the start of the burst. No burst starts while a ship other than a friend's is within `clear_m`, by default 30 km, and the step ends after three Leaps in a row that the game refuses. The Leaps burn fuel.

## Wreck rounds

A `wreck_round` needs no list of places. `{"do": "wreck_round", "return_to": [0, 0, 0]}` casts to the wreck field of the system that should bring the most wrecks a minute, loots it, chooses the next one from there, and comes home when none is left, when its 63 minutes are over, or when the fuel runs low. It goes by [what the atlas and you know](#how-a-round-chooses-its-fields) of the fields. With `lookouts` it goes through that list in its order instead, and with an empty list, `[]`, it loots only what is in view where the ship is.

At each lookout the round scans toward the `beacons` and loots what it found, nearest first, before it goes on to the next. One scan shows all wrecks within 45 degrees of its aim, so beacons up to 30 degrees apart share a scan. The ship needs a Directional Scanner and a Gravity Sensor for that, and a round without them ends before it sets out. When the way to a lookout is blocked and the cast lands 20 or 50 km beside it, or when the cast breaks that near to it, the ship scans from there. When the game refuses a scan, for example while the ship's own Mass Displacement Shield is up, the step fails with what the game says. A scan may show a wreck for only 3 s, so the round looks the moment something comes into view and goes by the place it saw. A wreck farther than `cast_over_m` waits while a lookout ahead is nearer to it or should bring more wrecks a minute, and until the fuel covers the lookouts ahead as well. Of those, the one from which the ship gets to the most wrecks a minute goes first. Before the round sets out for a wreck that is out of view, it scans toward it again. If that no longer shows it, because the game has replaced it or someone has emptied it, the round leaves it out and goes on with what the scan does show. A wreck farther away than any of its kind has shown cannot be judged like this, so the ship goes there. Some wrecks show only in a scan, even when the ship is beside them. The round then scans there as well, and loots the wreck before it drops out of view. The round also loots dead raiders within 40 km. It loots beside raiders, even while they shoot at the ship, unless they [could kill it](safety.md). A wreck where they could waits until the others within reach of the Leap are looted, and is left out when they still could then. The round visits each wreck once, leaves out one that no cast or flight reaches, and leaves what it threw out to make room where it is. At its end it merges the stacks in the hold (`stack_all`), because all loot comes in stacks of its own, and with many hundred of them the game takes up to half a minute for an order on the hold, such as the one to collect a print. Its record names how many `stacks` are left. To a wreck 4 km away or more the ship Leaps when `--detour-hook` reports the way clear. That Leap is aimed to come to rest 1 km beside the wreck, and the ship loots as soon as it is in reach, while it still coasts. The goods come aboard some 3 s after the game has answered the loot, and not at all once the ship is out of reach. So the ship turns toward its next goal meanwhile and leaves when the wreck is empty or nothing more of it fits. Without such a report the ship Leaps from 12 km on, ends about 4 km out, and flies the rest.

`room` tells how many m3 of the hold have to be free before each loot: 20 in a `wreck_round`, none in a `loot_nearby`. When less is free, the ship throws out whole stacks until at least three times as much is free, so 60 m3 in a round, and of each good all that may go, because each time takes 3 s and the game allows only five in 5 minutes. It also throws stacks out when a loot does not fit. It takes what is bulky and easy to get again, in this order: Emergency Containers, Iron sulfide, Silica, Serpentine, Olivine, Pyroxene, Feldspar, Carbon, Organics, Water. Metal goes only when less than one and a half times `room` is free after that, and only as many stacks of it as that takes: Nickel-iron, Copper, and last Debris and Cargo Debris, because ten pieces of Debris refine into a tonne of Nickel-iron and Copper. A ship with several holds throws out nothing while one of them has `room` free, and otherwise goods from the largest. It keeps at least 60,000 kg of Olivine, 10,000 kg each of Pyroxene and Carbon, 1,000 kg each of Silica and Feldspar, 20,000 kg of Organics, 15,000 kg of Water, and 80,000 kg each of Nickel-iron and Copper. It throws out nothing else.

`keep` names goods of this list of which more has to stay, such as what the ship prints next: `wreck_round keep="Feldspar:27000,Nickel-iron:94000"`, or `"keep": {"Feldspar": 27000, "Nickel-iron": 94000}` in JSON. A `[keep]` table in `overlay.toml`, with a line such as `Nickel-iron = 94000` for each good, holds for every mission that the ship flies, also for what a `kite_drill` loots. Where both name a good, the larger amount counts. One that no hold can take, such as 1e9, keeps all of it.

A ship with a processor online, such as an Emergency Processor, refines the Debris aboard while a mission that loots is on the stack: ten pieces a run and up to ten runs a job, and Cargo Debris in runs of five. The orders for that go out only while the ship does nothing but wait, that is while a cast takes it along, while it recharges for a Leap, and at rest, so a round takes no longer. What a mission crafts in that processor goes first, and `gmind run` ends once the last job is aboard. The pairing needs the scope `industry`, but the mission does not declare it. When the game refuses such an order, the next tries come ever later, and the Debris stays aboard until nothing else is left to throw out.

The lookouts can lie in any number of wreck fields of the system. A cast takes about the same fuel at any distance, so the ship goes from field to field and comes back to `return_to` only after the last. The round fills the tank when it sets out and loads fuel with each cast, unless it has `"refuel": false`. In a list of your own, name the field that brings most first, because the fuel decides how many it gets to: before each lookout, the tanks and the fuel in the hold have to cover the cast there and leave `fuel_floor_kg` (350 kg by default) for the way home. The lookouts that they do not cover are left out. An attack that the ship has to leave, or an error that does not go away, costs a round only the lookout it is at and the wrecks nearest to that one, and the ship goes on with the next. The record of the round lists under `left_out` every lookout and wreck that it did not get to, and why. A `name` tells the lookouts apart there:

```json
{"do": "wreck_round", "repeat": true, "return_to": [0, 0, 0], "lookouts": [
  {"name": "North", "point": [1e9, 0, 0], "beacons": [[1.0001e9, 0, 0]]},
  {"name": "South", "point": [0, 3e9, 0], "beacons": [[0, 3.0001e9, 0]]}
]}
```

### How a round chooses its fields

The game puts the wrecks of a system out again and again at the same places. So the daemon notes in the local atlas where the ship has seen wrecks on its rounds, how many there were each time, and when it last emptied a field. `gmind run` goes by these notes and adds none. Places within 2,000 km of each other are one field, because a scan shows them together. For each field the round estimates how many wrecks it can loot a minute, counting the cast, the scans, and the ways from wreck to wreck, and it lands beside the known place from which that takes the least time. Every wreck counts the same: 991 of them held 1.4 Feral Data on average, and neither their kind nor their field made a difference beyond chance. How far away a field is makes little difference either, because the longest casts take only a few seconds more than the shorter ones.

A field that a ship has emptied counts with the chance that the game has put out new wrecks since. The daemon knows that once it has [seen the game do so](#rounds-that-repeat). Before that the chance grows with the time and is 1 after 73 minutes. The round leaves out a field where it is less than one in two, one that it has emptied itself unless new wrecks have come there for certain, one in an avoid zone, and one that should bring less Feral Data than `min_fd_per_min`. Where fewer than 14 places of a field are known, it also scans on all sides, to find the others. In a system without any known field it does so from where the ship is, and so learns the first one. In a simulation with the wrecks of seven real rounds, the round that chose for itself looted 1.20 wrecks a minute, and one with a list of the same fields made by hand 1.06.

To let it know what others have seen, or fields you know from elsewhere, write them into `wreck-fields.json` beside the atlas file:

```json
{"systems": {"30000001": {"solar_system_id": 30000001, "wreck_fields": [
  {"name": "North", "places": [[1e9, 0, 0], [1.0001e9, 0, 0]], "wrecks": 14, "exchanges": 2, "emptied_ms": 0}
]}}}
```

`places` are the points where wrecks have been, `wrecks` says how many have been seen there in all, and `exchanges` after how many times that the game put them out. `emptied_ms`, which you may leave out, is the time (Unix, in milliseconds) when a ship last emptied the field or set out for it. The round reads the file each time it chooses and never writes it. What your own ship has seen counts for more with every round.

### Rounds that repeat

With `"repeat": true` the daemon flies the round again and again until you take the mission off its stack. The game replaces all wrecks of a system at the same moment, every 63 to 71 minutes, and nothing tells of it from afar. A ship beside wrecks sees it, though, and the daemon writes a `wreck_exchange` record to the log with the moment (`at_ms`) and, from the second one on, the time between two (`every_s`), which stays about the same until the server restarts. A round that waits goes at once then, and as soon as that time is known, each round is due at the next replacement that the last one has not met in its first 10 minutes. Until then the daemon goes by what each round finds. After a round with new wrecks, the next one is due 63 minutes after that round was due. A round that met only wrecks it knew came too early, and the next one is due 40 minutes after its start. In a simulation with the times between replacements measured on four days this found all wrecks, and at least 93% of them when every fifth round had to wait 20 minutes for another mission, or again all once the time between two replacements was known. A round leaves out the wrecks that earlier ones have been to. A mission that you take off the stack and put on it again in the same system waits until its next round is due, also under another id. Without `repeat` a round flies at once.

Between two rounds the ship stays where the last one left it, which is `return_to` if you name one, and other missions and programs may have it. A due round starts when no mission with a smaller number on the stack needs the ship any more, and only in the system where the first one was flown, so give it the largest number. After each round the log gets a `round_done` record with what the round found and the seconds until the next (`next_in_s`). When an attack or an error ends a round at its last lookout, the ship comes back to `return_to`, the record also names the reasons (`errors`), and the next round flies when it is due. Only the daemon repeats a round, and `gmind run` and `gmind stack run` refuse such a mission. Nothing can follow the step in its mission, because it never ends.

With each wreck that a round opens, whether it repeats or not, the log gets a `wrecks_opened` record: how many `wrecks` the round has opened so far, and how much `feral_data` was in them.
