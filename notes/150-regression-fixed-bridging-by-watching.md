# 150: The finding regression fixed; bridging learned by watching

*2026-12-14. Owner: "go with your order" (the regression; bridging; more senses learned from vision).*

## The regression (note 149: the latest brain found resources worse than the finding brain)
Replayed: the plan was right ("turn left, walk, mine"), but a scan repeats with nothing changing until the thing comes
into view, and the step-wise frustration (note 145) set the plan aside after two turns: the brain wandered off crafting
axes and shovels. Turning to look is now exempt. The latest brain (navigation, note 147) on the finding lessons:
6/6, 6/6, 12/12, 20/20 (as the finding brain).

## Bridging (note 148: the motor program worked, the brain never discovered it)
Found and fixed on the way (each by inspecting the brain's own records):
- the "at the edge" start put the bot in the trench (a ledge's offset): a trench start is one cell from the edge;
- facing diagonally (45-degree turns), every placing at a drop failed: the program squares up to the nearest axis first;
- the ground ahead was read 1.0 ahead of the position, which skipped a cell at an edge, so a block placed there was never
  seen to clear the way: it is now the first cell the facing direction enters after leaving the bot's own cell;
- in plans a turn now forgets what was in view or in reach (`RULE_TURN_FORGETS=1`: a plan turned away from the edge "to
  clear the way" and still expected the stone in view);
- frustration with a whole plan (`RULE_PLAN_FRUSTRATION=1`): the same plan four times in eight steps without reaching
  the goal: explore for two steps; an edge instinct (`situation_actions`: at a drop with blocks in hand, a pull toward
  placing one, only while exploring; the owner's "crouch to the edge").
None of these made the brain discover bridging (0-3 of 8): its coarse model kept finding a wrong plan, so placing at the
edge was never tried. **Learning by watching** did (`demo` lesson option; `DEMOS` in `mc_curriculum.py`): in a few
demonstration episodes a demonstrator acts (mine what is in reach, place a block at a drop, else walk forward) and the
brain takes in each step and its outcome as if it had acted (its rules and habits learn from them).
| lesson | before | after watching 4 demonstrations |
|---|---|---|
| at the edge of a wide trench | 0-3/8 | **6/8** (plan: place block, sneak forward, jump forward, mine; 5.3 steps) |
| a wide trench, from a distance | 0-2/8 | **5/8** |
| a step, a trench or a wide trench | 6-8/9 | 8/9 |
Learned: place block → the way clear, needs a drop ahead and blocks in hand (and some junk needs). Brain kept:
`~/littlebrain-brains/minecraft-bridging-2026-12-14.brain`.
