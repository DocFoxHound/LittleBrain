# 142: The crafting gaps closed; crafting and tools together, every goal from every kit

*2026-12-13. Owner: "go ahead" (close the crafting gaps first).*

## Lessons (`MC_LESSONS=gaps`, from the tools brain of note 141)
1. Every recipe with plenty of its ingredients at hand (12 planks, 8 sticks, 6 cobblestone, 6 iron ingots, ...);
   each goal twice. (Planks and the furnace cannot be made from that: no logs, too little cobblestone.)
2. The tree from raw materials (logs, cobblestone, coal, raw iron), each goal twice.
3. The mixed tools lesson (all four resources around, mixed kits).

## Fixes found on the way (each by a replay with learning off)
- **Digging turned the bot's head** to the block and left it there: its facing drifted, so turns landed at odd
  angles. The bridge now looks back after digging.
- **A stale snapshot of the room** (the last episode's layout) made "in front" say a log while "mine" dug coal: a
  reset now re-takes the snapshot until it shows the blocks just placed (0.2 s).
- **One odd observation wiped out a real need** (one log recorded with nothing in front: "a log in front" lost to a
  junk need, "a furnace nearby"): a need now only has to be there in 90% of the tries that brought the item about.
- **The plan searched first** (turned to find what must be in front, then made a tool elsewhere, then turned back):
  needs of what is in front are now met last, just before the action. Before: a whole episode spent turning.
- `RULE_GOAL_TRY` (0.5): with no plan for a goal, a pull toward the action that makes that very thing ("craft iron
  pickaxe" for an iron pickaxe), as a person would try; the last recipes were found.

## Results (one run each)
| | before the fixes (note 141 / run 1) | after |
|---|---|---|
| every recipe, ingredients at hand | 29/38 | **34/38** (the 4 failures cannot be made from what is given) |
| the tree from raw materials | 33/38 (note 140's best 39/57 = 0.68) | **37/38 (0.97)** |
| everything around, mixed kits | 12/20 | 10 → 12 → 15 → **20/20** (as each fix went in) |
Every recipe is known and right (e.g. iron pickaxe: 3 iron ingots, 2 sticks, a table near), and the mining rules
(cobblestone and coal: what is in front, a pickaxe tier ≥ 1; raw iron: iron ore in front, tier ≥ 2; logs: a log in
front). From logs only, coal: planks, sticks, planks, wooden pickaxe, turn, mine (6 steps; the first plan still adds
an unneeded stone pickaxe, dropped on re-planning). Brain kept: `~/littlebrain-brains/minecraft-crafting-and-tools-2026-12-13.brain`.
