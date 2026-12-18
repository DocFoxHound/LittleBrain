# 173: Vision from the start, second try (6/11, 7/11); looking when nothing is remembered; acting on what is seen now

*2026-12-17. Phase B of note 152.*

## The two curricula with note 172's corrections (vision from the start)
Seed 1: **6 of 11**, seed 2: **7** (around a wall 6/6 on seed 2; mining rules now right: stone needs stone in front, iron
ore in front and a stone pickaxe). Finding fell (scattered 0.15/0.20, mixed kits 0.35/0.10), the pit 0/6 and 3/6.
(A first attempt crashed: a segmentation fault in the Python interpreter itself, once, and its orphaned Minecraft server
blocked the next run; the run script now clears leftover servers and bots before each run.)

## Causes (replays of the vision brains) and corrections
- **No plan, so no look round, when nothing is seen**: these brains learned with the route facts off for the four
  kinds (note 169), so "walk up to it" was never trusted; with nothing remembered the spatial planner had no target and
  the plan was nothing. Now a thing to be got within reach with no remembered place is looked for (the look round;
  after a full turn, exploring, note 172). Seed 2's brain: scattered 0.20 → 5/8 in replay, the pit 3/3.
- **A thing seen for the first time was no target**: the mining target and "within reach" needed two votes, so the
  first "mine" of every try did nothing and was learned from; seed 2 never got a log in the logs lesson (0/8) and never
  learned that logs come from mining one. Acting on what is in front now uses what is recognised in this look; votes
  still decide what is remembered where. The tool lessons with vision from the start: logs 8/8.
- **"Seen" taken where "within reach" was meant**: with the brain's own vision both come together; the learner took
  "iron ore seen" for raw iron, and the plan would mine from afar. A "seen" need is replaced by "within reach" when every
  success had that too. The tool-lesson brain's mining rules now match the clean-trained brain's: stone and coal need
  the ore in front and any pickaxe, iron ore in front and a stone one, a log in front.
Next: the two curricula again.
