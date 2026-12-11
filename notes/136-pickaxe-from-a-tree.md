# 136: A pickaxe from a tree anywhere: the whole curriculum is learned

*2026-12-10/11. Owner: keep going backwards (planks come from logs, logs from the tree, then punch the tree); then
"figure out what's going on with mining/chopping".*

## Three more causes found (each by replaying tries with learning off and looking inside the planner)
1. **An untried action looks useless to the planner** (it is modelled as changing nothing), so mining was never
   tried where it works. `WM_TRY=c` (opt-in): a pull toward actions little tried in the current situation, c /
   sqrt(1 + times tried there) added to the planner's values for the choice only (never learned as value);
   novelty-seeking. Alone it was not enough (3 of 100 at the trunk).
2. **The planner valued situations by what the brain's own wandering earned** (each sampled step's reward plus the
   next situation's value): every wasted turn or useless craft lowered a situation's value; "3 logs" was worth 0.004
   though the brain made a pickaxe from it every time. **And the levels hid the counts that matter** ("1-2 logs":
   the trunk start with 2 logs and 1 log left after crafting looked the same; planks 3 vs 4).
   - **`TabularModel`** (`PLAN_TABULAR=1`, `world_model.py`): keeps only the situations met (the dense model would
     need 12 × 7,020² entries); values each by its best action; after each step carries the change back to the
     situations that led there (reverse replay; Foster & Wilson 2006), so one success values the chain. Saved
     with the brain.
   - **Exact counts** (`MC_PLAN_COUNTS=1`): logs 0-4, planks 0-12, sticks 0-8; 7,020 possible situations.
3. **"Facing the trunk" and "facing away" looked the same** once the log at eye level was mined (the next is above
   or below), so "look down" sometimes reached a log and sometimes not, and the planner kept unlearning the path;
   with no planner values, the orienting reflex (whose "pickaxe" template is meaningless) turned the bot away first
   thing. **Mining reaches** (`MC_MINE_REACH=1`, default in `mc_world`): "mine" digs the crosshair log or table, else
   the nearest log within reach in the facing direction (±40°, any height), a motor program like placing the table;
   "in front" means a log within reach ahead. Leaves only when nothing else.

## Result (one run, seed 1; flags as note 135 plus `PLAN_TABULAR=1 MC_PLAN_COUNTS=1 WM_TRY=0.02`)
From the brain before crafting (note 133's run 1), crafting and pickaxe lessons as note 135, all mastered at the
first chance (20-27 episodes each), then (before mining reached) the trunk lessons: 2 logs 20, 1 log 38, empty
0.20 → 0.55 → 0 (the collapse of cause 3). With mining reaching, from that brain:
| lesson | episodes | success by 20 | steps when successful |
|---|---|---|---|
| warm-up: pickaxe from 3 logs | 20 | 1.00 | 8.4 (fewest 7) |
| at the trunk, 2 logs held | 20 | 1.00 | 11.0 |
| at the trunk, 1 log held | 20 | 0.95 | 13.8 |
| at the trunk, empty-handed | 31 | 0.15, **1.00** | 13.3 |
| tree straight ahead, 3-5 blocks | 20 | 0.85 | 13.0 |
| tree within 30°, 3-5 blocks | 20 | 0.80 | 13.8 |
| **tree anywhere** | **46** | 0.60, 0.55, 0.67 (mastered: ≥ 0.7 over the last 20) | 33.6 (limit 120) |
114 minutes. Note 133's first run: 0 of 150 on "pickaxe from a tree anywhere".

## What carries it, and what is still a shortcut
- **Finding the tree is mostly the "log within reach ahead" sense, not vision**: the trees stand 3-5.5 blocks away
  and the sense reaches 4.5, so turning until it fires finds the trunk (attention on the trunk stayed 0.07-0.18). A
  real search by sight is not shown.
- Shortcuts: what is carried and what is around are clean signals; mining and table placement are motor programs;
  mined logs go straight to the inventory (dropped items are not drawn). One run, one seed: three seeds owed before
  any of this is a default.
- Brains kept outside the repo: `~/littlebrain-brains/minecraft-pickaxe-2026-12-11.brain` (this run's) and
  `minecraft-before-crafting-2026-12-09.brain` (the start).
