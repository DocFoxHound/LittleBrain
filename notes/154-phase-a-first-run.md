# 154: Phase A, the first full curriculum run, and two planner fixes for searching and routes

*2026-12-14. Owner: "okay, continue" (Phase A of note 152: one brain, built in one run from the brain before crafting).*

## The run
All 40 lessons, from `minecraft-before-crafting-2026-12-09.brain`, with every fix on from the start: varied memory,
memory of places and the route sense in every lesson (`MC_ROUTES=1` now turns them on everywhere, not only in the
navigation lessons), both kinds of frustration, the innate search, approach and links, learning by watching for bridging.
Clean senses. 117 minutes, 8348 steps.

- **The junk need of note 153 never formed**: mine → cobblestone needs only stone in front; eat needs food carried.
- Crafting: tree from raw 35/38, every recipe 32/38. Tools mostly 6-8 of 8 (mixed kits 14/20 the second time; raw
  iron from a wooden pickaxe 0/10). Climbing mostly 6-8 of 8. Food: hungry with food 5/6, a pig in reach 6/6.
- Down: finding out of view (stone anywhere 1/6, all four scattered 5/20), hunting at a distance (1-4 of 6), terrain
  (0 everywhere), navigation (turned away 0/8, round a wall 0-1/6), bridging on its own (0/8 after watching 4/4).

## A second pass, and its replays
Running the walking lessons again with the finished brain: terrain step 5/6, pit 5/6, any 8/12; bridging 7/8, 7/8,
mixed 8/9. **Those lessons needed a second go**: they came before the brain had learned, from other lessons, that a jump
or a step lands it in front of the thing (replayed: sprint, jump, mine).
Still down: everything starting with the target out of view. Two causes, found by replay:

1. **No look round when no route is known.** With the route sense on, "walk forward to it" also needs "the route to
   it goes ahead". With nothing seen or remembered there is no route, and the planner looked round for a route only
   when it had learned nothing for routes; it had learned turns that follow a known route. No plan: it walked forward,
   then mined the air.
2. **Learned route turns with junk needs.** With the stone remembered behind, the plan was "sprint forward, turn
   left, ..." from learned turns needing a crafting table's route on the left and the like; sprinting into the wall, then
   frustration, then random crafts.

**Fix (in the planner): a route is always got by the innate orienting turn** (toward where the route goes, or a look
round with no route known), as things seen and in reach already were. Learned turns are not used for routes.

| lesson (second-pass brain, then the fixes) | before | look round with no route | and routes by the orienting turn |
|---|---|---|---|
| stone anywhere | 1/6 | 6/6 | 4/6 |
| one resource anywhere | 3/12 | 8/12 | 6/12 |
| all four scattered | 4/20 | 13/20 | 12/20 |
| a pig anywhere / hungry, a pig anywhere | 0/6, 0/6 | 5/6, 5/6 | |
| turned away from the stone | 1/8 | 1/8 | **8/8** |
| round a wall / again | 0/6, 0/6 | 1/6, 0/6 | 3/6, 4/6 |
| terrain: step, pit, trench, wall, any | 5, 5, 0, 3 of 6; 8/12 | | 6, 6, 2, 3 of 6; 9/12 |

Next: the full run again with the fixes and the walking lessons repeated once (seed 1 of the three in the Phase A gate).
