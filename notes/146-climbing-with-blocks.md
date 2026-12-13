# 146: Climbing with blocks: a step built and jumped onto, and pillaring

*2026-12-13. Owner: "Roll through all three [navigation, finer movement, vision]. Also add that we want it to learn
how to place blocks to step on to climb up to an objective."*

## Built
- Actions (at the end; rules keep their numbers): **place block** (a block from the inventory on the ground one
  ahead, at the feet; a motor program that eases back first if the body reaches into that cell: the server refused a
  block where the 0.6-wide body overlapped it, after a step forward) and **pillar up** (jump and place a block under
  yourself, one block up; the first try of an episode tended to fail, so it tries once more).
- Fact `elevation` (blocks above the ground; spatial); goal `elevation` with the height to reach (`climb`), and the
  planner now plans for the whole height (`plan(..., amount=)`, `obs.body["goal_amount"]`), not one block at a time.
- Terrain `flat` and `ledge` (two high, all across the room; `at_ledge`: start at its face); an innate link "wanting
  up: jump" (as "hungry: eat").
- Planner: placing and digging change the ground ahead (`RULE_BUILD_ACTIONS`; the ground facts had been producible only
  by moving, so "place block" was never considered); reliability is measured among the tries that met an action's needs
  (over all tries, placing looked unreliable from the times it was tried with no block in hand).

## Learned (from the terrain brain of note 145; one run each)
jump forward → one up, needs a step ahead; place block → a step ahead, needs a block in hand and the way clear;
pillar up → one up, needs a block in hand.
| lesson | made | steps | plan |
|---|---|---|---|
| a step: up one | 6/6 (an earlier pass), 0/6 (the last; a replay: up in 3) | 3 | walk, jump |
| flat ground, blocks: up one | **6/6** | 2.0 | place block, jump |
| flat ground, blocks: up two | **8/8** | 2.4 | pillar, pillar |
| at a two-high ledge, blocks: up two | **8/8** | 2.0 | pillar, pillar |
| a two-high ledge from a distance: up two | **8/8** | 2.0 | pillar, pillar |
A staircase against the ledge (walk to it, step back, place a block, jump onto it, jump onto the ledge) was not
planned: the rules say what is ahead now, not where the bot is relative to the ledge (the step only helps next to it);
the planner built steps in the open. Pillaring needs no such knowledge. Without blocks, the plan mines stone for them
first. Brain kept: `~/littlebrain-brains/minecraft-climbing-2026-12-13.brain`.
