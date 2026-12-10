# 133: A Minecraft curriculum: reaching and short crafting learned; long chains and trees not

*2026-12-09. Owner: "we most certainly need to learn more than just gold"; one long unattended run, not a stop per
lesson. Then (owner's idea) crafting before chopping: learn what wood is for before where it comes from.*

## Built
- **Bridge** (`bridge.js`, `bot.py`): `dig` (a block by position), `craft` (one of an item, at a crafting table
  within reach when the recipe needs one), `place_table`, `looking_at`. A scripted check made the whole chain: chop,
  planks, sticks, table, place it, wooden pickaxe.
- **`block_world.py`**: the blocks around the bot kept on the Python side, updated with the bot's block changes (and
  at once on a dig), so the renderer stays current and the crosshair block is found by a ray.
- **`mc_world.py`** (`MinecraftWorld`): one walled room and one set of 12 actions for every lesson (forward, turn
  left / right, jump forward, look up / down, mine, craft planks / sticks / table / pickaxe, place table). Lessons:
  reach a named block (decoys optional) or a tree; chop logs; craft from logs held; make from nothing. Simple trees
  (a 4-log trunk, leaves only above eye height). Mining works only on logs, leaves and tables. The goal is a body
  sense (`obs.body["goal"]`); crafting lessons add what is carried (`holding`: log, planks, stick, table, pickaxe;
  present or not).
- **`mc_curriculum.py`**: lessons in order, each until mastered (≥ 0.7 over the last 20, at least 20 episodes) or
  its cap; the brain saved after each; per-episode and per-lesson logs. Chopping for itself only with `MC_CHOP=1`.
- **Brain** (all opt-in): `GOAL_CODE=1` (the goal as its own striatal territory, `GOAL_COUNT` units); one attention
  template per goal (`attn_templates`; `ATTN_PER_GOAL`); `WM_PLACE=0` (no place-based planner; the inventory planner
  `WM_ABSTRACT=1` still plans crafting); no per-button baselines when the character moves (`agent.moves`, as before
  under `wm_moving`). **More than 8 actions**: the striatal stripes gave 4 of 12 actions no cells; with more actions
  than stripes the map is split into equal blocks (`brainspec.action_channel`; ≤ 8 actions unchanged, the reference
  brain bit-identical).

## Results (one run, seed 1; from the vision brain `t720_0`; `SACCADE_READ=learned GAZE_CODE=1 ORIENT=1 GOAL_CODE=1
WM_PLACE=0 WM_ABSTRACT=1`)
| lesson | episodes | success (last 20) | note |
|---|---|---|---|
| gold ahead | 20 | 0.75 | mastered |
| gold anywhere | 20 | **0.85** | mastered (0.42 in note 132, which had 4 actions and no goal input; 20 episodes only) |
| named block among 2 decoys | 150 | 0.23 (0.30) | slowly learning; attention on the goal 0.25 |
| reach a tree | 100 | 0.03 (0.00) | attention on the trunk 0.17, falling |
| chop a log (for itself) | 120 | 0.00 | no log ever; skipped after this (owner) |
| *restart from that brain, crafting first:* | | | |
| craft planks (≤ 5 steps; random ~0.35) | 20 | **0.95** | 1.1 steps |
| craft sticks (≤ 8 steps) | 20 | **0.95** | 2.0 steps (the fewest) |
| craft a pickaxe from 3 logs (7 actions in order) | 120 | 0.03 (0.00) | the 3 successes took 36 of 40 steps (luck); later it often did nothing |
| planks from a tree | 120 | 0.01 | |
| pickaxe from a tree | 150 | 0.00 | 1 log and 2 saplings in 150 episodes |

## Reading
- One- and two-step crafting are learned at once; a seven-step chain is not: the reward is too far from the first
  steps, mistakes use up planks (it often ended with 8 sticks and nothing else), and `holding` says only whether, not
  how many, so "enough planks left" cannot be sensed.
- Valuing wood did not help with trees: a log is almost never obtained, so the tree is not found and faced. The block
  is finding the trunk (attention on it fell 0.17 → 0.03), not the value of wood.
- Next: teach the pickaxe backwards (start one step from it, then two, …), a sense of how much is carried, and look
  at where attention and steps go in tree episodes.
