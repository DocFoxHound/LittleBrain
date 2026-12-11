# 135: The planner is saved with the brain and knows what is around; the pickaxe is now learned reliably

*2026-12-10. Owner: continue backwards toward the tree (planks come from logs, logs from the tree, then find it);
then, after the first run of that failed, "figure out what's going on with mining/chopping".*

## Backward tree lessons (`MC_LESSONS=tree`; option `tree_dist` / `tree_angle`)
Warm-up (3 logs → pickaxe); at the trunk holding 2, 1, 0 logs (mine 1, 2, 3, then craft); the tree 3-5 blocks
ahead; within 30°; anywhere. The reward is only ever the pickaxe. `place table` now uses the first free spot (front,
sides, behind: the trunk was often in front). `MC_LESSONS=pickaxe,tree` chains sets.

## What went wrong, found by replaying tries at the trunk with learning off
1. **The planner was never saved.** The world models (hippocampal planners) lived on the agent, not the brain: every
   saved brain lost them, and a brain that had just mastered the pickaxe failed it after reloading. Now kept on the
   brain (`planner_abs`, `planner_place`), saved (`checkpoint.SCHEMA[WorldModel]`) and reused on loading.
2. **The pickaxe success of note 134 was partly luck**: the same lessons from the same brain failed in a second run
   (12 planks: 0 of 120).
3. **The planner's rewards had been wiped out** (largest 1e-10): its state was only what is carried, and the same
   state held successes and failures ("craft pickaxe" works only with a table standing nearby; "mine" only with a
   log in front); at its learning rate (0.5) a few failures erased a success. With no planner values the habit chose
   alone, and it had learned "goal pickaxe → press craft pickaxe" whatever was held (10-12 presses in 12 steps), and
   that mining does nothing (true in every crafting lesson): "mine" was chosen 1.7% of the time (1/12 = 8.3%).
4. **Bridge bugs**: a table placed diagonally was not found by Mineflayer's `findBlock` (now a scan of the blocks
   within 4); crafting just after placing a table sometimes failed (the bot's view behind the server: one retry after
   400 ms). Scripted solutions at the trunk: 12 of 12.

## Fix: the planner's state includes what is around (`PLAN_PARTS=1`)
The game gives `plan_parts`: logs, planks, sticks (levels none / 1-2 / 3-4 / 5+), a table held, the block in front
within reach (log / table / other), a table standing within reach: 768 states (the pickaxe left out: having it ends
the episode). The same "around" bits go to the striatum with the amounts (`HELD_CODE`). Like the inventory sense,
a clean signal rather than computed from vision (a shortcut).
`MC_STOP_ON_FAIL=1` (default): the curriculum stops at the first lesson not mastered.

## Result (one run, seed 1, from the brain before any crafting; flags as note 134 plus `PLAN_PARTS=1`)
| lesson | episodes | success by 20 |
|---|---|---|
| planks | 28 | 0.30, 1.00 |
| sticks | 20 | 1.00 |
| pickaxe: table standing / table held / table + planks / 12 planks / 3 logs | **20 each** | 0.95 / 0.90 / 0.85 / 0.85 / **0.95** |
| pickaxe from 3 logs again (warm-up) | 20 | **1.00**, 8.0 steps (fewest 7) |
| at the trunk, 2 logs held | 100 | 0.00 (it crafts the 2 logs at once: up to 16 sticks) |
81 minutes. The planner keeps its values (best 1.0). The pickaxe is now learned at the fastest the curriculum
allows, in every lesson (note 134's run: 49-73 episodes for the last two). Mining is still not tried: nothing in the
planner values an action it has never taken (an untried action is modelled as changing nothing).
