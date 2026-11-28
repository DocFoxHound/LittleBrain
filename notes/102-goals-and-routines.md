# 102: Goals and routines: crafting solved (plan phase 4)

*2026-11-28. After note 100's first attempt. Opt-in: `WM_ABSTRACT=1` (world model in games without movement),
`DECIDE_EARLY=1` (decision bound).*

## What changed since note 100
- **A body sense of what is carried** (`obs.body["holding"]`): the crafting game reports the inventory as touch /
  proprioception, besides the picture. The world model plans on a conjunctive code of it (one pattern per
  combination of items held; `WM_BODY=1`), known before looking, so it plans in `begin_turn` as for places.
  Owner's choice (note 101: the visual code alone was too blurry); the visual clean-up (CA3 pattern completion) is a
  separate track.
- **A decision bound** (`DECIDE_EARLY=1`, `DECIDE_BOUND` 0.5): deliberation ends once one option is clearly ahead
  (basal ganglia release plus the plan's bias), as in drift-diffusion accounts of choice; the critic's moment and the
  dopamine read window move up with it. Practised choices, where the plan is clear, take fewer brain steps.
- **Edge cells keep their size in the visual field** at any retina resolution (`edges.py`): a finer retina's image
  is averaged down to the 32-cell map before filtering (scaled for the thinner responses), and retinas of 64+ get a
  second, finer edge scale (A.F0-3) feeding V2/V4. Before, a finer retina made the edge cells detect texture
  (note 101). Unchanged at 32.

## Results (3 seeds, 300 episodes, TD on; random play 0.06)
| | success, first 25 | **success, last 25** | wrong tool, last 25 | steps | brain steps per decision, first 100 → last 100 |
|---|---|---|---|---|---|
| world model (body sense) | 0.88 / 0.44 / 0.84 | **1.00 / 1.00 / 1.00** | 0.00 | 4.0 | 20 (fixed) |
| **+ decision bound** | 0.52 / 0.52 / 0.56 | **1.00 / 1.00 / 1.00** | 0.00 | 4.0 | **16.7 → 11.4 / 17.8 → 11.8 / 16.2 → 10.4** |
| habit only | 0.00 | 0.00 / 0.00 / 0.08 | 0.00-0.08 | 10 | 20 |
| prefrontal cortex silenced (+ bound) | 0.44-0.48 | 0.64 / 0.60 / 0.56 | **0.36 / 0.32 / 0.44** | 4.7-5.2 | 18.6 → 15.3 / 18.5 → 15.9 / 16.7 → 15.0 |
(no bound, PFC silenced: 0.64 / 0.60 / 0.40, wrong tool 0.36 / 0.40 / 0.56.)

## Phase 4 against its bar
- "Completes the 4-step crafting chain ≥ 0.6 of episodes on every seed": **met** (1.00, in the optimal 4 steps).
- "Practised chains get faster (fewer decision steps)": **met** (deliberation ~17 → ~11 brain steps; ~11 is the
  floor set by the read window).
- "PFC silenced → can't hold the goal": **met** (the chain is completed, the tool chosen at chance, decisions stay
  slow).
Not yet: recipes used in a new order (the plan's "later"); the crafting state from vision alone.
