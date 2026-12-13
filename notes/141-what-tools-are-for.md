# 141: What tools are for: mining rules learned, and a raw-iron chain planned from them

*2026-12-13. Owner: "go ahead with your recommendation" (tools next, given in hand; crafting discovery left as it
was).*

## The world (`mc_craft.py`, lesson options `around`, `kits`)
A column of 3 blocks in each of the four directions, 2 blocks away (logs, stone, coal ore, iron ore; shuffled each
episode); the table and furnace on the diagonals; a tool kit per episode. Tools as in the game, as part of "mine"
(a motor program choosing the tool): stone and coal need a pickaxe, iron ore a stone or iron one; without one,
nothing happens in the time of an action; logs by hand or axe (an axe's speed is not felt yet). New facts: what is in
front within reach (`front_oak_log`, `front_stone`, `front_coal_ore`, `front_iron_ore`) and the best pickaxe and axe
held as a tier (`pickaxe_tier`, `axe_tier`: 0 none, 1 wooden, 2 stone, 3 iron; "any pickaxe" is then one need). A
mined item can be picked up only after about half a second: the step now waits for it (it had been credited to a
later action).

## Rules by outcome (`RULE_OUTCOMES=1`, `rules.py`)
A rule is (action, what it brings about): mining gives different things. Its effect is the commonest change among
the tries that brought the item about; its needs are what it uses up and, chosen greedily, what was always there when
it did and missing in the most tries that did not (the needs that explain the failures). The planner prefers
reliable options. Successes are kept per kind of result (20 each; mining coal and logs had pushed the cobblestone and
iron examples out of one list of 20). **Search** (`RULE_SEARCH=1`): a kind of block in front is reached by "turn
left" and re-planning, not a rule (what a turn brings into view depends on the layout; its learned needs were junk); a
stand-in for visual search.

## Lessons (`MC_LESSONS=tools`): open play among four resources rarely mined (1-3 of 24 goals), so focused ones
| lesson | made | |
|---|---|---|
| stone around, a pickaxe | 4-6/8 | second half every time |
| coal around, a pickaxe | 5-8/8 | |
| iron around, a wooden or stone pickaxe | 5/12 | half the kits cannot (wooden) |
| logs around, an axe or bare hands | 7/8 | |
| stone around, a pickaxe or bare hands | 7/12 | half cannot (bare hands) |
| **everything around, mixed kits** | **12/20** | iron 4/5, logs 4/5; without a pickaxe the brain must make one, and this brain never found the wooden pickaxe recipe (note 140) |
| **raw iron from a wooden pickaxe and sticks** | **10/10** | the plan: turn, mine x3, craft a stone pickaxe, turn, mine (11.8 steps) |
Learned: cobblestone ← stone in front, pickaxe tier ≥ 1; coal ← coal ore in front, tier ≥ 1; raw iron ← iron ore in
front, a stone pickaxe; logs ← a log in front. (From the crafting-tree brain of note 140; the mixed and chain lessons
re-run from the brain after the focused ones, with search.) Brain kept: `~/littlebrain-brains/minecraft-tools-2026-12-13.brain`.

## Next
Close the crafting gaps (recipes not found in play: the wooden and iron pickaxes, the iron sword); then finding raw
materials farther away (walking, and real visual search instead of the search stand-in); then food.
