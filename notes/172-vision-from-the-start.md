# 172: Vision from the start: what the motor program acts on, hidden is not gone, exploring for what walls hide

*2026-12-17. Phase B of note 152.*

## Two curricula with the brain's own vision from the start (before crafting, patch recognition and ground readouts)
Suite (vision): seed 1 **6 of 11**, seed 2 **7** (a clean-trained brain switched to vision: 8). Crafting, climbing, the
step, the trench and bridging passed; finding fell (scattered 0.10/0.20, mixed kits 0.30/0.10), round a wall 0/6 on both,
the pit 4/6 and 0/6.

## Causes (the vision brain's rules and replays)
- **The mine motor program dug what the clean sense found** (the nearest resource within reach), not what the brain saw:
  when vision missed an iron ore the program dug it anyway, so the rule learner saw raw iron come with no "iron ore in
  front", and the vision brain learned "mining gives raw iron: a stone pickaxe and a clear way", "a log: nothing". Now
  (`MC_MOTOR_TARGET=1`) the brain chooses what to act on (the nearest thing within reach recognised as the kind its goal
  comes from, with two votes, else the nearest recognised) and the motor program digs that (its tool and whether it can
  be broken stay the program's).
- **Hidden is not gone**: the top of the stone column shows over the two-high wall; walking up, the wall hid it, and the
  memory (note 170: "near, in view, nothing there") forgot it. A place loses a vote only when something visible lies
  beyond it at about its bearing (the line of sight passes through it).
- **Exploring for what walls hide**: the clean sense saw through walls; with sight, after a look round with nothing
  seen, the brain walks to a place 4-8 blocks off not visited lately (the spatial planner's new "at" goal,
  `space_plan.explore_target`) and looks again.
- The spatial planner's reach goal is from one below the feet to one above the head (the top of a column over a wall);
  within reach needs two votes on the place.

## The clean-trained brain with all of these (vision suite)
8 of 11: pit 6/6, scattered 0.95, wide trench 8/8; round a wall 2/6 (6/6 in note 170), mixed kits 0.60. These pieces are
for a brain that learns with its own vision (its rules then match what it sees and acts on); the vision curriculum is
run again with them.
