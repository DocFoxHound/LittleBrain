# 168: Phase A done (10 of 11 on every seed); the Phase A preset; Phase B begins

*2026-12-16. Owner: "Accept, go to Phase B" (note 167: the gate gave 10 of 11 on every seed, each one try short of one
mark).*

## Phase A, as accepted
One curriculum run from the brain before crafting builds a brain that keeps every skill so far; the skill suite (11
skills, learning off) gives 10 of 11 on each of three seeds, every miss a single try below its mark. Brains kept:
`~/littlebrain-brains/minecraft-phaseA-gate5-seed{1,2,3}-2026-12-16.brain` (with `.suite.md`), and the seed-1 brain that
passed all 11 (`minecraft-phaseA-seed1-2026-12-15.brain`). Notes 152-167 hold the way there; the main corrections were
the spatial planner (note 158, C5) and a long list on how needs are read (notes 153-166, C1, C11).

## The Phase A preset (objective A3: the switches decided)
`MC_PRESET=a` (in `mc_curriculum.py`) turns on everything Phase A ended with: the rule learner's outcome rules, search,
approach, frustration (step and plan), varied memories, turns forgetting, effects read change by change
(`RULE_EFFECT=common`, with all of notes 155-166 under it), the spatial planner and its map (`RULE_SPACE`, `MC_SPACE`),
routes and memory everywhere, the fight that follows up, 8 look steps, and the full lesson order with the crafting
rehearsal. Anything set by hand wins. The brain's own defaults are unchanged (its other games and the reference check
stay as they were). Kept opt-in and off: `RULE_PLAN_COST`, `RULE_EXPLORE_NEEDS` (note 157), `RULE_PLACE_INSURE` (note
159).

## Left over (on the correction list, C4 and C14)
- Hunting pigs that wander (hungry with two pigs below its mark on two of the last fifteen suite runs most often).
- Occasional misses on rarely made things (a wooden sword, a shovel) and on the long chains of mixed kits.

## Phase B: senses from vision (note 152 section 6)
Goal: what is ahead, in reach and underfoot, seen with the brain's own vision in worlds it was not trained in; the gate is
the skill suite with no clean `seen_`, `front_` or ground facts. Order of work:
1. **Baseline**: the suite on a Phase A brain with the existing learned readouts (seen ahead from note 152, the ground
   from note 151) in place of the clean senses.
2. **A size check of the visual areas** on Minecraft views (as note 114 did for the games): grow them only if it helps.
3. **In reach from vision** (depth cues: size, height in view, texture density); it was 0.50 for stone (note 151).
4. **Recognition from the brain's own visual areas** (V4/IT activity) instead of hand-made features (C9/C10).
5. **Learning in play**: walking up to a thing confirms what was seen, so the readouts keep learning without the clean
   sense.
6. Switch off each clean sense in turn, with the suite each time. The map of the room (`MC_SPACE`) and the memory of
   places stay stand-ins for now (they become the brain's own in later work; noted in the plan's table).
