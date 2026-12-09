# 128: Reach-the-gold: the brain learns, then loses it

*2026-12-09. Following note 127. Today's default brain (seed 0), one run each.*

## Runs
| run | setting | reached, per 10 episodes | random play |
|---|---|---|---|
| 1 | gold anywhere 2-5 blocks, planner on (weight 20) | 0.1, 0.1, 0.0, 0.0, 0.0, 0.1 | ~0.10 |
| 2 | gold ahead (±25°), 2-4 blocks, planner off (`WM_BETA=0`) | 0.9, 0.9, 0.9, 0.7, 1.0, 0.9 (5.6 steps) | 0.90 (7.0 steps): too easy to show learning |
| 3 | gold anywhere, planner off | 0.3, 0.2, 0.4, then a crash (below) | 0.10 (36.7 of 40 steps) |
| 4 | gold anywhere, planner off (after the fix) | 0.1, **0.5, 0.6**, 0.3, 0.1, 0.2, 0.1, 0.2 | 0.10 |
- The place-based planner hurts here (run 1): it steers toward where reward was, and the gold moves every episode.
- With the planner off the brain learns to find and reach the gold (0.5-0.6 by episodes 11-30, 5-6× chance), then
  loses it (back to ~0.1-0.2 from episode 40). Cause not yet known.

## Fixes
- `world_model._norm` floored at 0.05 (was φ·φ + 1e-6): outside the area the place code covers (±5 blocks; the room
  is ±8) the code went nearly silent and φ / (φ·φ) blew up; the values overflowed and the choice got NaN (run 3).
- A planner weight of 0 now means no planner input (it was 0 × the values, NaN when they overflowed); a non-finite
  plan is dropped.
- `ReachGold(view_angle=...)` / `MC_VIEW_ANGLE`, `MC_MAX_DIST`: place the gold within an angle of the bot's facing
  (a curriculum).
Tests pass; the reference brain bit-identical.
