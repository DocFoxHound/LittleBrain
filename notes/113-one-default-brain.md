# 113: One default brain passes phases 1-6

*2026-12-02. Owner: fix centring properly (note 112), aiming for one default brain passing every phase before
Minecraft. 720p brains, 3 seeds.*

## New defaults (brains with a retina; the reference brain is unaffected and stays bit-identical)
| setting | was | now | note |
|---|---|---|---|
| `VISION_SACCADES` | 0 | **1** | eye movements back on |
| `SACCADE_READ` | deep | **sup** | aimed by vector averaging of the colliculus' superficial burst (110) |
| `SACCADE_MIN` | 0 | **0.1** | no jitter on a centred picture (111) |
| `GAZE_LEARN` / `GAZE_RULE` / `GAZE_LR` | 0 / pg / 0.5 | **1 / value / 0.3** | the basal ganglia learn when looking pays (111) |
| `GAZE_AWARE` | 0 | **1** | spatiotopic screen map from an eye-position copy, its own striatal territory (112) |
| `TRACE_MEAN_RATE` | 0.05 | **0** | no centring of the striatum's input (112) |
| `ACTION_BIAS_LR` | 0 | **0.02** | a learned baseline per button, not when the character moves (112) |
Why both of the last two: with centred input and no baseline, a button right in every situation cannot be learned
(the centred inputs sum to ~0 over the situations seen); see note 112.

## Results with the new defaults (nothing overridden; 3 seeds)
| | seed 0 / 1 / 2 | bar |
|---|---|---|
| **phase 1**: key-door, original layouts (last 150 of 600) | **0.91 / 0.99 / 1.00** | ≥ 0.6 |
| key-door without TD / learning off | 0.31 / 0.31 / 0.41 · 0.12 / 0.19 / 0.28 | below |
| key-door layouts with a repeated button (3: 2-2-3, 5: 2-2-2) | **0.98-1.00** (were 0.15-0.24) | |
| dopamine: step-1 value early → late; reward burst | 0.43-0.49 → 0.78-0.81; 0.10-0.20 → 0.00-0.01 | moves to the start |
| **phase 3**: detour, fed in the first 5 after the block | **1.0 / 1.0 / 1.0** (hippocampus lesioned 0.0 ×3) | |
| revaluation, first 5 test episodes | 0.0 / 1.0 / 0.8 (PFC silenced 0.6 / 0.0 / 0.0) | noisy, one seed fails under every setting |
| homing | 1.00 / 0.95 / 1.00 | |
| **phase 4**: crafting (with `WM_ABSTRACT=1 DECIDE_EARLY=1`) | **1.0 ×3** (PFC silenced 0.56-0.64, wrong tool 0.36-0.44) | ≥ 0.6 |
| **phase 5**: shape anywhere (last 300 of 1,200) | **0.72 / 0.70 / 0.69** | ≥ 0.6 every seed |
| **phase 6**: 5-step chain, sleep replay vs rest, day 2 | **0.72 vs 0.25 · 0.93 vs 0.78 · 0.90 vs 0.85** | replay ahead |
| signal | 0.97 / 0.98 / 0.99 (was 0.83 / 0.83 / 0.70) | |
| danger: hurt / fed | 0.11 / 0.09 / 0.04 · 1.00 / 0.64 / 0.82 | |
| colour / detail / motion / peripheral colour | 0.42-0.46 / 0.30-0.50 / 0.45-0.59 / 0.29-0.32 | (no bar) |
(phase 1, 5, 6 and the vision games from the battery run with these settings set explicitly; shape, key-door, signal,
the controls, dopamine and lesions re-run with nothing overridden: identical.)

## Still opt-in
`SLEEP_REPLAY=critic` (phase 6's mechanism), `WM_ABSTRACT=1 DECIDE_EARLY=1` (phase 4's), `IT_CATEGORY` (109),
`TD_OUTCOME=defer` (112, no effect). Making the first three default is a candidate step before the Minecraft template.

## Open
Revaluation is noisy (one seed of three fails under every setting tried); colour, detail and peripheral colour are
weak; CA1 place cells deferred; learned gaze tested only on single-screen games.
