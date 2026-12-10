# 134: The pickaxe, taught backwards, is learned (with a sense of how much is carried)

*2026-12-10. Owner: "Do it" (note 133's next steps: teach the pickaxe backwards; sense how much is carried).*

## A bug found first
Crafting again at once lost items: three batches of planks gave 4 planks, a log came back later, and the table and
pickaxe could then not be made (Mineflayer's inventory out of step with the server's). The bridge now waits 250 ms
after each craft and table placement (`CRAFT_SETTLE_MS`). The first run's pickaxe lesson (note 133, 0.03) was hit
whenever the brain crafted twice in a row.

## Built
- **How much is carried** (`agent.held_levels`: none, 1-2, 3-4, 5+; the step at 3 matches the recipes): the game
  gives counts (`obs.body["amounts"]`); `HELD_LEVELS=1` makes the inventory planner's state one pattern per
  combination of levels (1,024 states instead of 32: "enough planks left" can be told); `HELD_CODE=1` gives the
  levels to the striatum as their own territory.
- **The pickaxe backwards** (`MC_LESSONS=pickaxe`: planks, sticks, then five lessons): table standing with 6 planks
  and 4 sticks held (1 step) → table held (2) → table and 8 planks (3) → 12 planks (4) → 3 logs (7). Each start is a
  state on the way from three logs, so what one lesson reaches is where the next began (already worth something).
  `table_placed` lesson option.

## Result (one run, seed 1, from the brain before any crafting (note 133's run 1); `SACCADE_READ=learned GAZE_CODE=1
ORIENT=1 GOAL_CODE=1 HELD_CODE=1 HELD_LEVELS=1 WM_PLACE=0 WM_ABSTRACT=1`)
| lesson | episodes to mastery | success by 20 episodes | random play (simulated) |
|---|---|---|---|
| craft planks | 20 | 0.90 | |
| craft sticks | 20 | 1.00 | |
| pickaxe, table standing | 22 | 0.60, 1.00 | 0.31 |
| pickaxe, table held | 27 | 0.65, 0.57 | 0.11 |
| pickaxe, table + planks | 20 | 0.85 | 0.08 |
| pickaxe, 12 planks | 73 | 0.45, 0.00, 0.05, **1.00** | 0.06 |
| **pickaxe, 3 logs (7 steps)** | **49** | 0.50, 0.35, **1.00** (last 9) | **0.06** |
All in 49 minutes. The last episodes each made a pickaxe in about 11 steps, ending with the same inventory every time
(6 sticks, 1 plank: one spare stick craft, which the three spare planks allow): a fixed routine. Note 133's direct
attempt (no backward lessons, no amounts, with the bug): 0.03.

Not separated: how much each of the bug fix, backward lessons and the amount sense contributed (one run).
