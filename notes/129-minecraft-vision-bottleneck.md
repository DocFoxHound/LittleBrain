# 129: Reach-the-gold: the brain does not search, because its vision barely says where the gold is

*2026-12-09. Following note 128. One run each, today's brain, planner off.*

## A wider view and coarser turns do not help (game seed 1, same 80 episodes for both)
100° field of view (was 70°), 45° turns (was 22.5°); `MC_FOV`, `MC_TURN`, `MC_RANDOM=1` (random play on the same
episodes), per-episode start angle logged, `prototype/minecraft/summarise.py`.
| gold starts | random | brain |
|---|---|---|
| in view (< 50°) | 0.60 | 0.68 |
| to the side (50-100°) | 0.39 | **0.17** |
| behind (> 100°) | 0.09 | 0.06 |
| all | 0.34 | 0.29 |

## Where the gold's position is lost (offline: the room's blocks, gold placed at known angles, rendered, fed in)
Out of view / left / centre / right (out of view 65% of views), cross-validated linear decoding of the striatum's
visual input: thalamic summary 0.72, screen map 0.73 (0.71 with colour channels added, `SCREEN_COLOUR=1`, opt-in),
pooled edge cells 0.67, V2/V4/IT/MT 0.29-0.36, all together 0.57: barely above always guessing "out of view".
With the gold visible, left vs right (chance 0.50): the retina's cells binned by where they look 0.75, the screen map
0.59. The renderer is fine (frames checked by eye). **The gold's position is in the eye only weakly and fades further
before reaching the action system**: the brain cannot learn to turn toward what its input barely locates.
