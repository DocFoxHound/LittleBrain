# 100: Goals and routines: crafting, first attempt (plan phase 4)

*2026-11-28. Not yet working; all of it opt-in.*

## Built
- **`games/crafting_games.py`, CraftingGame**: the inventory as a picture (big red / green / blue panels for log,
  planks, sticks); actions chop, planks (needs a log), sticks (needs planks), pickaxe or sword (needs sticks), wait.
  The goal (pickaxe or sword) is shown only at the first step (a big white or black icon, and
  `obs.body["want"]`); making the other tool ends the episode with nothing. 4-step chain, sparse reward, at most 10
  steps. Random play succeeds 0.06.
- **A world model on what is seen** (`WM_ABSTRACT=1`): in games without movement the world model plans on the sparse,
  pattern-separated code of the striatum's (uncentred) visual input, as the hippocampus maps abstract task spaces
  (Behrens et al. 2018). The agent's world-model step is now shared by both codes (`agent._wm_step`).
- **A goal held in mind**: a goal cued once (`obs.body["want"]`) is kept until another arrives. With the prefrontal
  cortex silenced the planner never takes up wants or goals (the same rule as revaluation, note 98).

## Results (3 seeds, last 25 episodes)
| | 150 episodes, small icons | 300 episodes, big panels |
|---|---|---|
| world model on what is seen: success | 0.12 / 0.60 / 0.36 | 0.12 / 0.12 / 0.48 |
| habit only | 0.24 / 0.32 / 0.00 | 0.00 / 0.00 / 0.08 |
| prefrontal cortex silenced (wrong tool) | 0.32 / 0.08 / 0.00 (0.52 / 0.12 / 0.00) | 0.32 / 0.12 / 0.52 (0.16 / 0.08 / 0.32) |
Far from the bar (0.6 on every seed). Seed 0 with the prefrontal cortex silenced, at 150 episodes, finished the chain
and made the wrong tool half the time, as forgetting the goal predicts, but the lesion contrast isn't consistent.

## Why: the state code is blurry
How alike the world model's codes are for the inventory stages (seed 1; same state on the diagonal):
- The trace the striatum learns from is centred on the last few pictures, so it depends on history (the same picture
  correlated ~0.1 with itself); the world model uses the uncentred code, which is stable (0.7-0.9) but with the small
  icons hardly told the stages apart (0.6-0.9 between different stages).
- With big panels and after the slow mean subtraction adapts: the full inventory and both goal screens stand out
  (0.87-0.89 with themselves, ~0 with the rest); empty / log / log+planks still overlap 0.4-0.5 and repeat only at
  0.44-0.78.
- Eye movements are not the cause (same with saccades off).
On the clean place code of the detour game the same planner works well (note 96); a 4-step plan through blurry
states does not.
