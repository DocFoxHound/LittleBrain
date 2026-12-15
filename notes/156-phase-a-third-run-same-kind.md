# 156: Phase A, the third full run; place needs only from the same kind of thing

*2026-12-14. Phase A of note 152, continued (note 155's correction on from the start).*

## The third full run (162 minutes; walking, climbing and bridging lessons twice)
Crafting tree from raw 36/38, mixed kits (again) 17/20, stone and coal with a pickaxe 8/8, 8/8; hunting 3-5 of 6;
bridging at the edge 8/8 (first pass); a ledge 3/8 then 6/8; turned away 1/8 then 6/8; a trench 1/6 then 5/6.
**Down**: finding on the second pass (stone straight ahead 6/6 → 1/6, stone anywhere 5/6 → 1/6, one resource 9/12 → 2/12),
terrain step 0/6 both passes, flat-ground climbing up two 0/8 both, round a wall 0-2 of 6, raw iron from wooden 0/10.

## Diagnosis
Replayed with learning off, the finished brain got stone straight ahead and a step in the way right (jump, mine). The
failing tries in the run all began "turn left, sneak forward, mine" with the stone straight ahead: the rule for sneaking
up to stone had taken **"the route to an oak log on the left"** as a need, and a turn left "made" that. Junk of the same
family as notes 153 and 155, now from other kinds of things. Jumping up had lost its need again: only a quarter of its
successes sensed a step at the jump (running jumps from a cell back read a clear way), below note 155's "most".

## The correction (in `RULE_EFFECT=common`)
- **A thing's place does not depend on where other kinds of thing are**: needs about what is in view, in reach, on a
  route or in memory are only of the same kind as the thing the rule gets (stone for stone); a rule for the ground or
  for height (jump up) takes none of them.
- The second chance for place needs (note 155) applies to the ground and height only, and a fact need only be in a
  fifth of the successes (at least 3).

Rules now, in both the second- and third-run brains: jump up needs a step ahead; sneak or jump up to stone needs the route
to stone ahead (and the stone in view); mine needs stone in front (and a pickaxe, in the third: stone around with a
pickaxe or bare hands); pillar up needs a wall ahead (honest: it worked 13 of 13 with one, 3 of 52 without).

Next: the fourth full run.
