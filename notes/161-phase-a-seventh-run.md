# 161: Phase A, the seventh run; tiers as levels, shared place needs, the goal tried first

*2026-12-15. Phase A of note 152.*

## The seventh full run (note 160's corrections from the start; 111 minutes)
The strongest yet. Second pass: finding 6/6, 6/6, 12/12, **20/20**; hungry with a pig anywhere 6/6, with two pigs walking
6/6; every terrain, climbing, navigation and bridging lesson 5/6-9/9. Weak: raw iron from a wooden pickaxe 0/10, cook
what you hunt 2-3 of 6, crafting tree (first lesson) 0.54. **Skill suite: 7 of 11** (every recipe 36/38 = 0.947 just under
0.95; crafting tree 0.79, mixed kits 0.80, hungry with pigs 0.67); the failures are particular goals: an iron pickaxe and
stone axe (never made in the whole run), iron sword and chest (made a few times), raw iron in mixed kits (4 of 5).

## Causes and corrections (with `RULE_EFFECT=common`)
- **A tier is a level, not a count**: to raise the pickaxe tier from wooden to stone, the plan crafted a second wooden
  pickaxe (its effect was "+1 tier"). The planner now takes the level an action's successes ended at. Raw iron with a
  wooden pickaxe: "craft stone pickaxe, mine".
- **Shared place needs**: an iron sword made 4 times, always at a table and never tested without one, did not need the
  table, and with the table held the plan never placed it. A place need ("_near") that most sibling actions (the same
  first word: the crafts) have learned from failures is assumed for one that never tested it. The table spreads among
  crafts; the furnace (a need of smelting only) does not. It also spread to planks and sticks, which this brain only ever
  made at a table: true needs in its experience, and the first success without a table removes them.
- **The goal tried first**: in "every recipe" (two tries a recipe) the brain explored by crafting an iron axe, using the
  three ingots and two sticks an untried iron pickaxe needed. A goal action that has never worked now pulls strongly
  when there is no plan.
