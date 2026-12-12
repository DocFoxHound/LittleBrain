# 140: Learning the crafting tree: clean facts, exploring with what is at hand, gathering variety

*2026-12-12/13. Owner: "Do the fewer vision steps"; "let's not take too long on this. Let's move on with the
learning".*

## Fewer look steps for the sandbox
`LOOK_STEPS=8` (from 12; opt-in for this stage): the decision 267 → 196 ms a step. Learning not visibly hurt (the rule
planner makes most decisions here).

## What the rules learned from was not clean (each found by listing the learned rules)
1. After the fast reset (note 139) the bot's view of the room caught up a few steps late: the old table or furnace
   vanishing and the new one appearing were credited to the first actions ("turning left makes the table go away").
   Now a reset waits until no more block changes arrive (`_settled(quiet=True)`: 0.10-0.16 s), and each step until
   both the inventory and the blocks are still.
2. The bot's own inventory sometimes lagged (a torch made seemed to come a step late). The facts now come from the
   server (`data get entity ... Inventory`, ~26 ms), read until they agree with the bot's view (the server may not have
   handled the bot's last clicks yet; up to ~0.3 s).

## Exploring
- Counting every try gave up on crafts first tried when they could not work; favouring actions that had never worked
  starved the crafts that make their ingredients (11 rules). Now the pull is per **what is at hand** (the kinds of
  things carried and standing near): it fades with the tries made with the same things at hand, and overall with
  successes; with more at hand, an action is new again (`RuleModel.novelty(facts)`, `tried_in`, `wins`).
- `RULE_VARIETY` (0.5): in play, a known action that would bring a kind of thing not at hand pulls harder (gathering
  before tinkering): tools need planks or cobblestone, sticks and a table near at once, which random play rarely had.
- `each`: the goal lesson asks every goal 3 times, shuffled (not stopping at the first 70% over 20).

## Results (one run each from the brain before crafting; 15 episodes of play, then every goal 3 times; LOOK_STEPS=8)
| | rules found | goals made | made every time |
|---|---|---|---|
| novelty by tries (dirty facts) | 17 (many wrong) | 18/57 | 5 |
| clean facts, favour never-worked | 11 | 18/57 | 6 |
| clean facts, novelty by what is at hand | 14 | 27/57 | 9 |
| + gathering variety (bot's inventory) | 23 (some miscredited) | 35/57 | 11 |
| + facts from the server | 18 | 34/57 | 11 |
| **+ server and bot agree before recording** | 17 (16 exactly right) | **39/57 (0.68)** | **12** |
Every goal with a correct rule is made each time, in about the fewest steps (planks 1, sticks 2, a chest 3.7 ...).
Left: junk needs from surprises (a failure despite the rule adds everything the few successes had: the stone shovel
"needs" 4 torches); one miscredited craft; three crafts not found in 15 episodes of play (wooden and iron pickaxe, iron
sword). `RULE_BLAME_AROUND=1` (opt-in): blame what is missing around first. 0.7-0.8 s a step.
