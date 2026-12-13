# 145: Terrain skills: jumping steps, pits and trenches learned; walls not (that needs a memory of where things are)

*2026-12-13. Owner: "right after [food] I want to work on movement. Such as turning, crouching, jumping, etc";
chose terrain skills.*

## The world (`terrain` lesson option in `mc_craft.py`)
A stone column 7 blocks straight ahead (out of reach until the obstacle is crossed), a stone pickaxe in hand, and
across the way one of: a one-block step, a one-deep pit to start in, a one-wide 3-deep trench, a two-high wall 3
wide. **Ground facts** one block ahead at the feet, as a player reads the ground (clean, like the other senses):
`way_clear`, `step_ahead`, `wall_ahead`, `drop_ahead`. Actions added at the end (rules keep their numbers; the agent
now keeps its rules when actions are added): **sneak forward** (a motor program: crouched, stops at an edge, as in the
game; Mineflayer's physics walked the crouching bot over it) and **step back**; "jump forward" is a running jump
(clears a step or a one-wide trench). Checked: walking into a step does nothing, a running jump gets up it, out of a
pit and over a trench; walking into the trench falls in (3 deep: stuck).

## Planner changes
- The ground facts are spatial (`rules.SPATIAL`): their needs only spatial facts, found last in a plan, produced only
  by moving (and, for the ground, turning: facing a clear way).
- A fact missing from an older memory (from before it was sensed) is unknown there, not 0: the old "walk forward to
  bring stone into reach" had no notion of a clear way, and a need on it could not be learned.
- **Frustration** (`RULE_FRUSTRATION=2`): a planned step that did nothing twice in a row in the same situation is set
  aside and the brain explores (the plan kept walking into the step and nothing was tried).

## Learned (from the food brain of note 144; one run)
walk forward → stone in reach, needs the way clear; jump forward → stone in reach, needs a step ahead (and stone seen);
jump forward → the way clear, needs a step ahead; turn → the way clear, needs a wall ahead.
| lesson | learning (first pass) | with the moves learned (second pass) |
|---|---|---|
| a step in the way | 1/6 | **6/6** (4 steps) |
| starting in a pit | 5/6 | **6/6** (4) |
| a trench in the way | 2/6 | 4/6 |
| a wall (around it) | 2/6 | **0/6** |
| any of them | 9/12 | 8/12 |
Walls: going round means turning away (the stone out of sight), walking along, turning back and finding it again: the
planner cannot hold that (the rules are about what is ahead now); it needs a memory of where things are (learned
navigation). Brain kept: `~/littlebrain-brains/minecraft-terrain-2026-12-13.brain`.
