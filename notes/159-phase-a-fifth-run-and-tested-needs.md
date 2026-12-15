# 159: Phase A, the fifth run (the spatial planner from the start); needs that were never tested

*2026-12-15. Phase A of note 152.*

## The fifth full run (note 158's spatial planner on from the start; 117 minutes, the fastest yet)
Movement is solved on the second pass: terrain step, pit, trench, wall 6/6 each, any 12/12; climbing up two 8/8, both
ledges 8/8; turned away 8/8, round a wall 6/6 twice; bridging 8/8, 8/8, mixed 9/9. Hunting a pig anywhere 6/6, cook
pork 5/5. Down: raw iron and logs in finding (0-1 of 10), raw iron from a wooden pickaxe 0/10.
**Skill suite: 6 of 11** (every movement skill at its mark; up two 8/8).

## Needs that were never tested (replays, learning off)
- **Crafting with the table held, not placed**: every wooden axe, iron shovel and sword had been made beside a table; no
  try that had the rest lacked it, so no failure showed the need, and the plan never placed the table. The failures that
  would have shown it were pushed out of the short memory of failures (last 60 per action) by tries lacking ingredients.
- **Mining iron "needed a wall ahead"** (the iron lessons put the ore in the walls), mining logs "a table near".
- **Mining iron needed no pickaxe**: every raw iron came with a stone pickaxe, and no failure with a wooden one was kept;
  the ore was broken with a wooden pickaxe for nothing.

## Corrections (in `RULE_EFFECT=common` and `RULE_DIVERSE=1`)
- **An action on the thing in front** (mining, attacking) needs that thing in front, not the place around it.
- **A tool tier never tested below what every success had** is a need, if such a tool can be made: iron needs a stone
  pickaxe or better; coal and stone any pickaxe; logs nothing. (A pig "needs" a sword: harmless, every lesson gives one.)
- **A varied memory of failures**: past 60, the oldest of the most common kind (by what was carried) goes, so a rare
  test (planks and sticks, no table, failed) survives.
- The second chance for place needs (note 155) is for the ground and height only, not "near" (placing a table had
  "needed a clear way").
- Tried and made opt-in (`RULE_PLACE_INSURE=1`): a place flag present in every success and never tested, if it can be
  made, as a need. It cannot tell the table that is needed from the furnace that was always beside it (tools "needed a
  furnace near").

Suite on the fifth run's brain with the first of these (and the insurance): **7 of 11** (all four scattered 0.35 → 1.00,
mixed kits 0.60 → 0.80; crafting tree 0.79 → 0.66 from the furnace junk, which led to the insurance being made opt-in).
Next: the sixth full run with all of these from the start.
