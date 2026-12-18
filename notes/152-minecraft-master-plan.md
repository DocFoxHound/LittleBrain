# 152: The plan for teaching the brain to play Minecraft (with room to correct the brain itself, and cooperation)

*2026-12-14. Owner: "build out a comprehensive plan to teach the AI how to play Minecraft with space allowed to make
corrections to the brain itself ... incredibly comprehensive for goals, objectives, and steps to accomplish them,
along with some cooperative tendencies to train in as well."*

This note is the plan of record for the Minecraft work from here on (it follows note 78, the brain plan, and notes
127-151, the Minecraft work so far). Each phase below has a **goal** (what the brain can do at the end), **objectives**
(measurable pieces), **steps** (the work, in order), and a **gate** (the test that says the phase is done). Section 3
is the standing track for **corrections to the brain itself**: it runs alongside every phase, and every phase ends
with a correction review. Section 12 is the **cooperation** track.

---

## 1. The end goals

1. **Survive and thrive alone** in an ordinary survival world (generated terrain, day and night, hostile mobs,
   hunger), from nothing: wood, stone, iron and diamond tools, armour, food security, a shelter, a light source, a bed.
2. **Pursue long goals on its own**, chosen from its own needs and curiosity (not just goals handed to it each try),
   over hours of play, remembering places and what it has.
3. **Get through the game's progression** as a stretch goal: the Nether (obsidian, a portal), blaze rods, ender pearls,
   a stronghold, and the Ender Dragon.
4. **Cooperate**: live alongside other agents and people without harming them, learn by watching them, follow and help,
   share and trade, split work toward a shared goal, signal needs, defend each other, and take requests from a person.
5. **Do it as a brain**, not a script: senses learned from vision where possible, skills learned and kept, plans made
   from learned rules, with the scaffolding (clean senses, motor programs, innate links) named, measured, and retired
   step by step as the brain earns it.

## 2. Principles (what the work so far has taught)

- **Backward chaining**: teach the last step first, then the step before it (owner's idea, notes 134, 136, 141);
  each lesson starts where the next one's correct steps lead.
- **Focused lessons before mixed ones**: one thing to find or do, then mixes (note 141: open play among four
  resources rarely mined; focused lessons learned at once).
- **Learning by watching** a demonstrator when a technique is not stumbled on (note 150: bridging 0/8 → 6/8).
- **Scaffolding, named and retired**: clean senses (what is in reach, seen, the ground, the memory, the route), motor
  programs (mine, place, pillar, bridge, smelt, fight), innate links (hungry: eat; wanting up: jump; an edge with
  blocks: place). Each is listed in section 4 with its plan for retirement.
- **Replay before changing anything**: each fix so far came from replaying a failed try with learning off and reading
  the brain's own rules and records. No change without a diagnosis.
- **Measure honestly**: one run is a hint, three seeds settle it (AGENTS.md); single runs have swung 31/57 to 39/57
  (note 140). Default-on only after three seeds. The reference brain stays bit-identical in exact mode
  (`regress.py check`).
- **One run at a time** on this machine (owner); no parallel bots until the cooperation phase (and then with the
  owner's go-ahead: see section 12).
- **A note per change**, opt-in flags until evidence, the trained brain of each stage kept in `~/littlebrain-brains/`.

## 3. The correction track: changing the brain itself

The owner asked for room to correct the brain, not only to teach it. This is a standing track with its own process,
a list of known weaknesses (the backlog), and a log.

### 3.1 The process for a correction

1. **Symptom**: a lesson fails or regresses (a number, from a run).
2. **Diagnosis**: replay a failing try with learning off; print the plan, the chosen action, the facts, and the rules
   it used; read the brain's own records (rules, examples, failures). Name the cause in one sentence.
3. **Smallest change** that addresses the cause, behind a flag (opt-in), in the part of the brain where the cause is.
4. **Check**: a scripted check of the mechanism, the tests, `regress.py check` (bit-identical), then the lesson.
5. **Retention check**: the skill suite (section 10) on the changed brain, so a fix does not break an older skill
   (notes 150 and 151 each found a regression this way).
6. **Decision**: keep opt-in, make default (three seeds), or remove. Record it in the log (3.3) and a note.

### 3.2 The backlog: known weaknesses of the brain, and the correction to try

| # | part | symptom (note) | correction to try | test |
|---|---|---|---|---|
| C1 | rule learner: needs | junk needs from what happened to be around (stone shovel "needs" 4 torches, 140; mining "needs" 4 blocks carried, 151) | varied memory (152, done, opt-in); a necessity test with a lasting count of counter-examples (the one tried in 144 forgot them); priors that a carried item is a tool only if it explains failures in otherwise-matching situations | every rule in the suite correct after all phases |
| C2 | rule learner: alternatives | "any pickaxe", "any food" could not be expressed (141, 144) | tiers and "carried" facts (done); general: rules with an "any of" need, learned when two different items each explain the same failures | a goal met with either of two tools |
| C3 | rule learner: context | an action whose effect depends on context (mining gives what is in front; jumping up a step vs over a trench) | rules by outcome (done); rules keyed by the context fact that best splits outcomes, learned | mixed lessons at the level of the focused ones |
| C4 | rule learner: chance | outcomes that need several tries (a pig, 2-3 hits; walking several steps) | motor programs (done); a model of chance (a rule that works with a probability), planned with expected cost | hunting a moving animal without the fight program |
| C5 | planner: no spatial model | a staircase against a ledge, a detour, bridging could not be planned (145-150) | the route sense (147, a stand-in); a learned map of places (grid or place cells) and planning over it; the planner's state to include where the bot is relative to things | staircase and detour planned, not found by exploring |
| C6 | planner: one step's facts | plans that assume what a turn leaves in view (150) | "a turn forgets what was in view" (done, opt-in); simulate the facts each action really changes, from its examples | no plan that relies on a fact the action destroys |
| C7 | planner: goal choice | goals are given each try | needs-driven goal choice (hunger, health, safety, tools wanted), and curiosity goals (section 9) | a day of play with no goals given |
| C8 | exploration | a needed action not tried (mining, attacking, placing at an edge: 138-150) | innate links (done), frustration (done), learning by watching (done); general: curiosity about actions that changed things elsewhere | new skills found without a demonstrator |
| C9 | the neural parts | the striatum's habits and the vision cortex do little; rules and stand-ins do the work | route habits through the rules (a habit forms where a plan repeats: a planned step becomes automatic, skipping planning), and recognition from the brain's own visual areas (V4/IT) instead of hand-made features | skills that run with the planner off; recognition from cortex activity |
| C10 | vision | in reach needs distance (0.50 for stone, 151); recognition does not carry to new scenes (151) | features with depth cues (size, height in view, texture density), training on varied scenes (152), and recognition learned from the brain's cortex (C9) | in reach and seen from vision in new worlds at > 0.85 |
| C11 | memory | the rule learner's memory is short and recent-biased | varied memory (done); sleep consolidating rules (replay that strengthens the rules used, prunes junk) | rules unchanged by a long lesson on something else |
| C12 | speed | ~0.7 s a step (139) | fewer look steps where vision does not matter (done for crafting); planning cached between steps; the brain step's Python overhead | a day of play in under an hour |
| C13 | habits vs plans | a habit pressed "craft pickaxe" whatever was held (135) | a habit's say only where it was reliable (its own reliability per situation) | no habit acting against a plan |
| C14 | forgetting | skills learned early fade after later lessons (regressions 150, 151) | the skill suite after each phase (section 10); rehearsal of old lessons mixed into new ones | no skill below its gate after a later phase |

### 3.3 The correction log (fill in as corrections are made)

| date | # | symptom | diagnosis | change (flag) | evidence | decision |
|---|---|---|---|---|---|---|
| 2026-12-14 | C1 | mining stone "needs 4 blocks carried" after bridging | the last 20 examples all from bridging, dirt in hand | varied memory (`RULE_DIVERSE`: drop the most redundant example); a mine link | note 153: works on toy data; this brain gathered too few counter-examples (2 of 22) | opt-in; next: Phase A from the start with it on, and C1's necessity test |
| 2026-12-14 | C6 | out-of-view finding and navigation down in the Phase A run | no look round with no route known; learned route turns with junk needs | routes always by the innate orienting turn (planner) | note 154: turned away 1/8 to 8/8, stone anywhere 1/6 to 4-6/6 | kept (under the search flag) |
| 2026-12-14 | C1 | climbing and bridging down in the second Phase A run | side effects read as effects and needs (crafting "needed" a route); building thrown away by routes-by-turn; a noisy step sense kept jump's need under 90% | `RULE_EFFECT=common` (effects change by change; no needs from looking; a second chance for place needs); routes by turn only when another way or nothing known | note 155: ledge 0/8 to 6/8, bridging 0/8 to 5/8, terrain any 5/12 to 11/12 | opt-in; in the next Phase A run |
| 2026-12-14 | C1, C14 | finding broke on the second pass of the third Phase A run | sneaking up to stone "needed the route to an oak log on the left"; jump up lost its step need (running jumps) | needs about place only from the same kind of thing; the second chance for ground and height only, a fifth of successes | note 156: rules clean in two brains | opt-in; fourth run next |
| 2026-12-15 | C5, C8 | skill suite 3/11 after the fourth Phase A run | first-found plans (an unreliable setup step); exploring by crafting when stuck; building plans from one-step place facts | `RULE_PLAN_COST` (cheapest whole plan, expected tries), `RULE_EXPLORE_NEEDS` | note 157: suite 4/11; finding, trench, hunting up; climbing and bridging down to 0 | opt-in; C5 (a spatial model) moved ahead of the rest of Phase A |
| 2026-12-15 | C5 | building and getting around planned from one-step place facts | no model of space | a spatial planner over a map of the place, moves learned (`RULE_SPACE`, `MC_SPACE`) | note 158: suite 3/11 to 6/11; every movement skill at its mark but up two | opt-in; into the next Phase A run |
| 2026-12-15 | C1, C11 | finding iron and logs, crafting with a held table, down (fifth run) | needs never tested; the failures that tested them pushed out of memory; place facts as needs of mining | varied failure memory; tool tiers; actions on the thing in front need only it; place insurance opt-in | note 159: suite 6/11 to 7/11 | in the sixth run |
| 2026-12-15 | C8, C4 | gate seeds 9/11 and 6/11 (seed 1: 11/11) | climbing never stumbled on (seed 3); tool tiers on jumping; a hit pig runs out of the fight | climbing demonstrations; tiers only for actions on the thing in front; the fight follows up (`MC_FIGHT_FOLLOW`) | note 163 | gate rerun on three seeds |
| 2026-12-16 | C1, C11, C14 | gate tries 2-5 (notes 164-167) | frustration carried between tries; circular and noisy tool tiers; the start kit credited to the first action; ways trusted on one success; rare crafts fading | fresh start each try; tiers by level and by their tools; the reset waits for the kit; trust on two successes and a fifth; rehearsal | 10/11 on every seed | **Phase A accepted** (owner), note 168 |
| open | C4 | hunting pigs that wander | the fight follows up, finding them again does not | (to do) | | |
| 2026-12-18 | C10, C9 | Phase B: senses from vision (notes 169-174) | recognition by region confused obstacles with targets; memory moved by single misses; mining dug what the clean sense found; walls hid what the clean sense saw through | recognising each visible thing; memory by votes; acting on what the brain sees; exploring; looking when nothing is remembered | vision from the start: 11/11 and 8/11 | gate met on one seed, near on the other; visual-area recognition still open (C9) |
| | | | | | | |

### 3.4 Correction reviews (at every gate)

At the end of each phase: run the skill suite; list the scaffolding still in use; list the backlog items the phase
exposed; pick the one or two corrections to make before the next phase; record the decision here and in the log.

## 4. Where things stand (the starting line, 2026-12-14)

| area | learned by the brain | scaffolding still in use | note |
|---|---|---|---|
| crafting tree to iron tools | every recipe, planned (tree from raw 37/38) | the crafting action per item; the server's inventory as clean facts | 140-142 |
| tools | what each mines (tiers) | "mine" chooses the tool; tier facts | 141 |
| finding resources | approach and turning to the route | `seen_` (now from vision, 149, 151-152), `front_` (clean), the innate search and approach | 143, 149 |
| food | hunt, cook, eat when hungry | the fight program; hunger→eat, meat→attack links | 144 |
| terrain | jump steps, pits, trenches | ground facts (from vision now, 151), the running jump | 145, 151 |
| climbing | place a block and jump, pillar | place and pillar programs; elevation fact | 146 |
| navigation | follow a route, turn to memory | memory and route senses (stand-ins) | 147 |
| bridging | learned by watching | the bridging program; the edge instinct | 150 |
| vision | seen ahead (0.56-0.91 in new scenes), ground (0.92-1.00) | hand-made features, trained offline | 149, 151, 152 |

The world so far: a flat 17 x 17 walled room, noon, no hostile mobs, peaceful animals summoned, terrain built per try.

---

## 5. Phase A: Consolidate (before anything new)

**Goal**: one brain, built by one curriculum run from the brain before crafting, that holds every skill learned so far,
checked over three seeds.

**Objectives**
- A1. A single ordered curriculum (sandbox → tools → gaps → find → food → terrain → climb → nav → bridge) that runs
  start to finish, stopping on failure, with demonstrations where needed.
- A2. The skill suite (section 10) passed by that brain on three seeds (a different world seed each).
- A3. Each opt-in flag that helped (RULE_OUTCOMES, RULE_SEARCH, RULE_APPROACH, PLAN_*, RULE_FRUSTRATION, RULE_DIVERSE,
  RULE_TURN_FORGETS, RULE_PLAN_FRUSTRATION, LOOK_STEPS=8 for crafting, VISION_*) decided: default, keep opt-in, or
  remove; the decision recorded.

**Steps**
1. Write `MC_LESSONS=all` (the full order) and a `--seed` per run; a resume-from-lesson option (exists: first lesson).
2. Run it three times (one at a time); fix what breaks (correction track).
3. Write the skill suite runner (section 10) and run it on each of the three brains.
4. Decide the flags; make the defaults; update AGENTS.md.

**Gate**: the skill suite at its thresholds on 3/3 seeds.

## 6. Phase B: Senses from vision (retire the clean senses)

**Goal**: the brain sees what it needs: what is ahead, what is in reach, the ground, from its own vision, in worlds it
was not trained in.

**Objectives**
- B1. **Seen ahead** from vision at > 0.85 right (both ways) on held-out worlds of every kind (open, terrain, forest,
  caves, night with torches).
- B2. **In reach** from vision (distance from size, height in view, texture density; or depth from the renderer's
  depth as a stand-in for binocular depth first) at > 0.85.
- B3. **Ground ahead** from vision at > 0.95 (done on built terrain, 151; extend to natural terrain).
- B4. **Recognition from the brain's cortex** (C9/C10): the readout reads V4/IT activity, not hand-made features.
- B5. Every lesson of Phase A passed with the clean senses switched off.

**Steps**
1. A view collector that labels from the world (exists for three sets; generalise to any lesson and world).
2. Depth cues in the features; test in reach.
3. A cortex readout: record V4/IT rates during looks, train the same readouts on them, compare to the hand-made features.
4. Self-supervised refinement: walking up to a thing confirms it (the label comes later, from reaching it), so the
   readout keeps learning in play without the clean sense.
5. Switch off each clean sense in turn; run the skill suite each time.

**Gate**: the skill suite passed with no clean `seen_`, `front_`, or ground facts.

## 7. Phase C: Survival in a real world

**Goal**: survive the first nights in a generated survival world.

**Objectives**
- C-1. **Real worlds**: generated terrain (hills, forests, water, caves), a time limit per try, the room retired. The
  renderer draws more block kinds (water, sand, gravel, leaves, flowers, ores in caves) and entities (mobs, items).
- C-2. **Day and night**: a sense of light and time; the brain learns night is dangerous.
- C-3. **Health and damage**: a health sense; falling, drowning, lava, mobs; learned avoidance (do not walk off cliffs,
  out of water, away from lava).
- C-4. **Hostile mobs**: zombies, skeletons, spiders, creepers: recognise, flee or fight (a sword, a shield later);
  a fight program with dodging; creepers avoided.
- C-5. **Shelter**: dig into a hillside or wall up with blocks before night; a door; light inside (torches).
- C-6. **Sleep**: a bed (wool from sheep, planks), sleep at night, set a spawn point.
- C-7. **Recover**: eat to heal; on death, return to the spawn point and recover the items (memory of where it died).

**Steps (each backward-chained, focused first)**
1. Renderer: water, sand, gravel, leaves, grass, flowers; mobs as entities (simple boxes with their colours first).
2. World generator lessons: a small generated area (a seed fixed per lesson), then larger.
3. Health and light facts; mob senses (seen and in reach, like the pig).
4. Lessons: avoid a drop → avoid lava → swim out of water → flee a zombie → fight a zombie with a sword → avoid a
   creeper → build a 3 x 3 shelter with a door before dark → place torches → shear a sheep / kill for wool → craft a bed
   → sleep → a full first night.
5. Corrections expected: C4 (fights by chance), C5 (shelter needs a spatial plan), C7 (night as a need).

**Gate**: survive three nights in a generated world, 2/3 seeds, starting with nothing.

## 8. Phase D: Food security

**Goal**: never go hungry: farm, breed, cook.

**Objectives**
- D1. Wheat: a hoe, tilling near water, seeds (from grass), planting, waiting, harvesting, bread (a recipe).
- D2. Animals: breed cows/pigs/sheep with wheat/carrots; pens (fences: a recipe; a gate).
- D3. Cooking: furnaces at home, fuel (coal, charcoal from logs).
- D4. Food planning: keep a stock (a need for future food, not only present hunger).

**Steps**: crafting lessons for hoe, fence, bread; terrain lessons for tilling near water; time-skipping for growth (the
server's tick sprint, as for smelting); a "stock" need (want N food carried) as a goal the brain can set itself (C7).

**Gate**: a week of game days with food never below 6, 2/3 seeds.

## 9. Phase E: Mining and tools to diamond

**Goal**: diamond tools and iron armour, from caves and strip mines, safely.

**Objectives**
- E1. Caves: enter, light with torches, find ores by sight (coal, iron, gold, redstone, diamond), mine with the right
  tier, get out (memory of the way back: C5).
- E2. Strip-mining: dig a staircase down to a depth, a tunnel along it, torches every few blocks (a learned routine).
- E3. Safety: lava (place a block on it, or avoid), water, gravel falling, mobs in caves.
- E4. Smelting chains at home; iron armour (helmet, chestplate, leggings, boots); iron tools; diamond pickaxe; a shield.
- E5. Storage: chests at home, putting things away and getting them (an inventory of the chest as a memory).

**Steps**: renderer ores at depth; a "depth" fact (y level, as elevation); lessons backward from diamond: a diamond
ore in reach with an iron pickaxe → in a cave → at depth via a staircase; armour recipes (the crafting tree extends:
the rule learner should take new recipes in play, as in note 140).

**Gate**: a diamond pickaxe and full iron armour from nothing in a generated world, 2/3 seeds.

## 10. The skill suite (retention, run at every gate)

A fixed set of short tests, each with a threshold, run on any brain:
crafting tree from raw (≥ 0.9), every recipe at hand (≥ 0.95 of the possible), the tool lessons (mixed ≥ 0.9), finding
(scattered ≥ 0.9), food (hungry with pigs ≥ 0.8), terrain (step, pit ≥ 0.9; trench ≥ 0.7), climbing (up two ≥ 0.9),
navigation (round a wall ≥ 0.8), bridging (≥ 0.7), and each later phase's gate test added as it passes. Output: one
table per brain, kept with the brain. A skill below its threshold after a later phase is a correction (C14).

## 11. Phase F-H: Building, exploring, self-directed play, and the progression

**Phase F, building**: shelters → houses (walls, roof, door, windows) → a farm and a pen → storage room. Blueprints as
goals (a set of blocks at places: "a 5 x 5 house here"), planned with the spatial planner (C5); learned by watching a
builder first. Gate: build a given small house from a blueprint, 2/3.

**Phase G, exploring**: long walks in generated worlds; a lasting map (C5, C11) of places seen (home, a cave, a village,
water); returning home from far away; coordinates as a sense (the game shows them to players). Gate: go 200 blocks out,
find a named thing (a village, a cave), come home, 2/3.

**Phase H, self-directed play**: the brain chooses its goals from its needs and wants (C7): hunger → food; night → shelter;
low tools → mining; curiosity → explore; a "what next" from a progression of wants (wooden → stone → iron → diamond →
the Nether). A day schedule emerges (work by day, shelter by night). Gate: a game week with no goals given, ending with
iron tools, armour, a shelter and food, 2/3.

**The progression (stretch)**: obsidian (water on lava; a diamond pickaxe), a Nether portal (flint and steel: gravel,
iron), the Nether (fortress, blazes: blaze rods), endermen (ender pearls), eyes of ender, a stronghold, the End, the
Ender Dragon. Each a backward-chained phase of its own; the corrections it needs will be found on the way.

---

## 12. The cooperation track

**Goal**: an agent that is good to be around and good to work with: it does not harm others, learns from them, helps
them, shares, and works with them toward shared goals; and it takes requests from a person.

**What the brain has for it**: a `social_contact` body signal (the agent already reads it), the hunger/satiety drives
(needs can be another's as well as its own), learning by watching (note 150: the same path can take in another agent's
actions), entity senses (another player is an entity, like a pig), and the rule learner (what others do, and what follows).

**Needs before it starts**: several bots on one server, each with its own brain (the bridge already takes a bot name;
the server is local). **The owner asked earlier for one run at a time and no multiple bots: cooperation needs them, so
this phase starts only with the owner's go-ahead**, with two bots first (memory allows 2-4 brains).

**Stages (each with a gate)**
1. **Coexistence**: senses for other agents (seen, in reach, which way); never attack another agent or a person (an
   innate inhibition, as animals have toward kin; the fight program refuses a player target); do not take what another
   is holding; avoid bumping. Gate: two bots in one room for a day of tasks, no harm done.
2. **Learning by watching others**: an agent watches another (or a person) do a technique and learns it (generalise the
   demonstration lesson: the demonstrator is another bot or the owner playing; the watcher sees the other's action and
   its outcome through its senses, not through the code). Gate: a skill learned from watching another bot, not a script.
3. **Following and attention to others**: follow a leader; look where another looks (joint attention); stay near a
   companion. Gate: follow a leader through a course.
4. **Helping**: notice another's need (a companion hungry, low on health, stuck in a pit) and act on it (bring food,
   place a block to help it out); the other's need enters the helper's value (a prosocial term: the companion's relief
   is a reward for the helper too, weighted; empathy as shared value). Gate: help a stuck or hungry companion unprompted,
   2/3.
5. **Sharing and trading**: drop items for another (a "give" action: throw an item toward the one in front); trade one
   item for another; remember who gave (reciprocity: a memory of others' help, favouring those who helped); fair shares.
   Gate: two bots each holding half a recipe complete it by trading.
6. **Division of labour**: a shared goal (a house, a farm, a pickaxe for each) split into roles (one mines, one crafts,
   one builds); roles chosen by who is nearer or better equipped; the plan of one includes the others' actions (a shared
   plan over the rules both know). Gate: two bots build a shared shelter faster than one alone.
7. **Signals and communication**: a small set of signals (chat tokens or gestures: "need X", "come", "danger", "here is
   X", "done"), learned by their effect (a signal that brings help is used again); a person's requests in chat as goals
   ("bring me wood", "build a wall here"). Gate: a bot asks for a missing item and gets it; a bot does a person's request.
8. **Cooperative defence**: stand together against mobs; protect a companion; warn of danger. Gate: two bots survive a
   night together better than apart.
9. **Norms**: do not take from others' chests, take turns at a crafting table or furnace, do not break what others build,
   keep promises (a request accepted is finished). Gate: a day in a shared base with no norm broken.

**Safety and values**: cooperation is trained in as the default stance: the inhibition against harming agents and
people is innate and not overridden by reward; prosocial value is part of the reward from the start of this track;
requests from a person are taken only for in-game tasks, inside the training world.

---

## 13. Infrastructure the plan needs

| need | for | status |
|---|---|---|
| world generation per lesson (seeded areas of real terrain) | C, E, G | to do |
| renderer: water, sand, gravel, leaves, flowers, mobs, items, light levels, night | B, C, E | to do (blocks and a sky now) |
| entity senses for mobs and other players | C, 12 | pigs only (144) |
| health, light, time, depth, coordinates facts | C, E, G | food only |
| demonstrations: scripted (done), recorded from a person playing (the owner's own play) | all | scripted only |
| the skill suite runner and its table per brain | A and every gate | to do |
| replay tool (a failed try, step by step, with plans and rules) | corrections | ad hoc scripts (to make a tool) |
| multi-bot runs on one server | 12 | to do (owner's go-ahead) |
| speed (C12) | everything | 0.7 s a step |
| a progress page (lessons, gates, corrections) | the owner | to do (could be a live page) |

## 14. Order of work and rough size

1. Phase A (consolidate; three seeds): a few long runs.
2. Corrections C1, C6, C11, C14 (the ones that caused the recent regressions) while Phase A runs.
3. Phase B (senses from vision), with C9/C10.
4. Phase C (survival in a real world): the biggest step (world generation, renderer, mobs, health, night).
5. Phase D (food security) and Phase E (mining to diamond), with C5 (the spatial planner).
6. Cooperation stages 1-3 (once the owner agrees to multiple bots), then F, G, H interleaved with cooperation 4-9.
7. The progression (stretch).
Each phase ends with its gate, the skill suite, and a correction review (section 3.4).

## 15. Risks and open questions

- **Scaffolding that never gets retired**: the brain may look capable while the stand-ins do the work. Mitigation:
  the table in section 4 kept current; Phase B before the big new phases.
- **Single-run results**: mitigation, three seeds at every gate.
- **The rule learner's limits** (C1-C4) may need a rethink as the world grows (many more items, contexts and chances).
- **The planner's lack of space** (C5) blocks building and exploring; it is the most important correction after Phase B.
- **Speed**: a game day is long; at 0.7 s a step long-horizon play needs faster brains (C12) or shorter days.
- **Cooperation compute**: 2-4 brains at once on this machine; the owner's call.
- **Open**: how much should be learned versus given (innate links, motor programs)? The working answer: give what an
  animal is born with or what a player is told on day one; learn the rest; record each choice.
