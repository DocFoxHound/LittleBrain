# 137: The stone pickaxe, and why the approach changes: learn the crafting tree as rules first

*2026-12-11/12. Owner: after the pickaxe from a tree, "go down finding/harvesting/mining resources and food"; then,
after a run of planner patches, "it seems like we need to try a different approach", and the owner's idea: "teach
the entirety of the crafting tree, first, from raw materials ... and then teaching that those make tools that can be
used for specific tasks".*

## Built for the resources stage (all opt-in; kept, but the approach below replaces most of it)
- `MC_FULL=1`: 19 actions fixed for resources and food (adds craft stone pickaxe / furnace / iron pickaxe, place
  furnace, smelt (a placeholder), attack, eat), 12 carried items, stone outcrops (2 x 2 x 2, optional ore), the best
  pickaxe chosen for stone and ores (part of "mine"), the furnace texture; the bridge digs with a tool, places any
  block, attacks the animal ahead, eats.
- Senses: what is within reach ahead (7 kinds: nothing, log, table, stone, coal ore, iron ore, furnace; resources
  first, then a table or furnace, which "mine" can also pick up); `MC_SEEN=1`: what is seen ahead beyond reach (the
  nearest resource within 25° and 12 blocks; a stand-in for recognising an object in view).
- Planner: `PLAN_KEYS=1` (a situation is its parts, no numbered table); `PLAN_GOALS=1` (what actions do is shared,
  rewards / endings / values are per goal); a final step's result recorded (`reached`), so other goals can plan
  through it. `ATTN_VALUE=1`: the attentional template taught by the planner's value rising (progress), not by the
  reward at the end of a chain.
- Fixes on the way: "mine" sometimes dug up the table just placed (the same step then led to two situations and the
  planner's values were wiped; now resources come first); the stone lessons now start on the way from 3 logs (3 spare
  planks; the table standing where it was made, to be picked up and carried).

## Results (single runs, each from the brain before crafting with the full action set)
Wood, the wooden pickaxe and every tree lesson relearned at the fastest the curriculum allows, three times (e.g. tree
anywhere in 20-23 episodes). Stone: with the table standing or held at the stone, mastered in 20-25 episodes; stone
3-6 blocks away 0.15 without the seen-ahead sense, mastered in 36 with it; the table standing where it was made
(dig it up, carry it, place it at the stone) mastered. **Not learned: the stone pickaxe from 3 logs** (0 of 97, then
the fix of recording final steps; that run was stopped).

## Why change approach
Each new skill exposed another hole in a planner that learns every exact situation separately (situations it could not
tell apart; a table dug up by chance; goals overwriting each other; spare planks making every situation new; steps that
ended a lesson never known to lead anywhere), each patch cost a 2-5 hour rerun, nothing carried over unless the lessons
were lined up by hand, and most of the progress came from hand-made senses and lesson design, not the brain.

## The new approach (note 138 onward)
1. **A crafting sandbox**: the raw materials are given (logs, cobblestone, coal, raw iron), with a table and furnace
   standing or held; first free play (no goal), then goals across the whole tree (planks, sticks, table, furnace,
   torches, a chest; pickaxe, axe, shovel and sword in wood, stone and iron; smelting iron).
2. **Rules, not situations**: what each action needs and what it gives, learned from how the inventory and the
   surroundings change (one success teaches a rule; spare items do not matter; the rules hold for every goal), and
   a plan made backward from the goal through the rules (the iron pickaxe needs ingots and sticks, ingots come from
   smelting raw iron ...). The plan biases the basal ganglia's choice, as the planner did.
3. **Then what tools are for** (a pickaxe to get anything from stone, a better one for iron; an axe for wood, which
   needs a cost of time per step to matter), **then finding raw materials** (the part for vision and the striatum).
