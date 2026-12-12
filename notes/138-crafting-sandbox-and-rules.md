# 138: A crafting sandbox and rules of action: most of the tree from 15 episodes of play

*2026-12-12. Owner: "teach the entirety of the crafting tree, first, from raw materials"; switch approaches (note
137).*

## Built
- **`mc_craft.py` (`MC_WORLD=craft`)**: the room with raw materials given (6 logs, 12 cobblestone, 3 coal, 6 raw
  iron), a table and a furnace standing nearby or carried; 30 actions fixed for this and the later stages (moving,
  mine, attack, eat, one craft per item of the tree, place table / furnace, smelt). The tree: planks, sticks, table,
  furnace, torch, chest, and pickaxe / axe / shovel / sword in wood, stone and iron; smelting raw iron. The brain is
  given the goal and the plain facts (`obs.body["state"]`: item counts, `table_near`, `furnace_near`).
- Smelting as a motor program (a furnace within reach, raw iron, fuel: coal smelts 8, a plank or log 1): opening the
  furnace through Mineflayer burned the logs as fuel and upset its inventory, so the server swaps the items. The
  step's facts are read once the inventory stops changing (a late update was credited to the next action).
- **`rules.py` (`RULES=1`, saved with the brain)**: per action, what it changes when it does something (the
  commonest change) and what it uses up (its needs); needs not used up (a table nearby) learned from surprises (it
  should have worked and did not: what every success had and this lacked; a later success without it drops it).
  A plan backward from the goal (what makes it, what that needs ...); its first step gets `RULE_GAIN` (2) on the basal
  ganglia's choice; with no plan, a pull toward little-tried actions (`RULE_TRY` 0.5 / sqrt(1 + tries)).
- `mc_curriculum.py`: `MC_LESSONS=sandbox` (free play, `MC_PLAY` episodes, no mastery test; then goals drawn from the
  tree).

## Result (one run, seed 1, from the brain before crafting; `RULES=1 GOAL_CODE=1 HELD_CODE=1 SACCADE_READ=learned
GAZE_CODE=1 WM_PLACE=0`)
Free play, 15 episodes of 40 steps: 16 rules (8 after the first). Goals: success 0.65, then 0.88 (mastered after 28
episodes; 20 minutes in all, 1.2 s a step). Made every time it was asked: planks, table, furnace, torch, iron ingot,
wooden pickaxe / axe / sword, stone sword (in about the fewest steps: the wooden pickaxe in 7.5). Never: the shovels,
the stone and iron pickaxes (no rule yet: those crafts were tried in play when they could not work, and a failed try
counted as explored).

## Next
Exploration that keeps trying actions that have never worked (count successes, not tries); a test of every goal
(not stopping at the first 70% over 20); then tools (what they are for) and raw materials. Speed (owner's question):
a simulated sandbox, deciding early when the plan is clear, parallel seeds.
