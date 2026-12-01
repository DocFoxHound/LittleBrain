# 111: Learned gaze (opt-in) and a stronger planner now that TD is the default

*2026-11-30. Owner's choice after note 110: learn where to look now, so one default brain passes every phase.
720p brains, TD on, 3 seeds.*

## Learned gaze (`GAZE_LEARN=1`, with `VISION_SACCADES=1 SACCADE_READ=sup`; opt-in)
- **No small saccades** (`SACCADE_MIN`, 0.1 in these tests; default 0 = unchanged): bursts that would move the eye
  less than this are not acted on, so a centred picture is not jittered (detail and colour stop making saccades).
- **A basal-ganglia gate on each collicular burst** (caudate → SNr → SC; Hikosaka, Takikawa & Kawagoe 2000): look
  at the target or hold the gaze, given the striatum's current input and the target's offset. Two learning rules:
  - `GAZE_RULE=pg` (default when on): policy gradient on the dopamine error. Rate 0.5 drifts the wrong way in key-door
    (looks more); rates 2-5 lock seeds into the wrong habit (shape seed 2 stops looking: 0.55).
  - **`GAZE_RULE=value`**: a learned value for holding and for looking (caudate action values; Lauwereyns et al.
    2002), each moved toward the reward that followed plus γ × the next situation's value; softmax (τ 0.05) with 5%
    exploration kept. Rate `GAZE_LR=0.3`.

### Results, value rule (rate 0.3) vs eye still
| seed 0 / 1 / 2 | eye still | learned gaze | p(look) at the end |
|---|---|---|---|
| shape (last 300 of 1,200) | 0.49 / 0.51 / 0.55 | **0.70 / 0.66 / 0.70** | 0.80-0.90 |
| key-door (600, last 150) | 0.72 / 1.00 / 1.00 | 0.71 / 0.97 / 0.96 | 0.54 / 0.16 / 0.20 |
| signal | 0.83 / 0.83 / 0.70 | 0.79 / 0.79 / 0.69 | |
| motion | 0.61 / 0.45 / 0.58 | 0.49 / 0.53 / 0.62 | |
| peripheral colour | 0.23 / 0.20 / 0.22 | 0.34 / 0.18 / 0.33 | |
| detail, colour, danger, homing, crafting, detour | | within noise of eye still | |
| **5-step key-door, sleep replay vs rest (days 1-4)** | replay ≥ rest every seed | seed 0: **0.23, 0.60, 0.97, 0.93 vs 0.23, 0.88, 0.97, 0.97** | |
Phases 1 and 5 pass together with learned gaze; **phase 6 does not** (seed 0), and the 5-step chain is learned more
slowly (seed 1 day 2: 0.35 vs 0.80). Kept opt-in.

## A regression from making TD the default (note 108), fixed
TD strengthens the habit along the old route, which then outvotes the planner when the route is blocked:
| detour: fed in the first 5 episodes after the block | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| TD off, planner weight 10 | 0.8 | 1.0 | 0.8 |
| TD on, planner weight 10 (default since 108) | **0.0** | **0.2** | 1.0 |
| **TD on, planner weight 20** | **1.0** | **1.0** | **1.0** |
| TD on, planner weight 40 | 0.8 | 1.0 | 0.8 |
`WM_BETA` now defaults to **20**. With it: revaluation first 5 test episodes got B 0.8 / 0.8 / 0.0 (seed 2 by
episodes 10-20); every setting tried fails revaluation on one seed, a different one each time (TD off: seed 1; TD on
weight 10: seed 0), so it is noisy rather than broken. Crafting 1.00 / 1.00 / 1.00, homing 1.00 / 0.98 / 1.00; lesion
controls still fail (hippocampal formation: detour fed 0.0 ×3; PFC silenced: revaluation 0.0 / 0.4 / 0.0).
Reference brain bit-identical; tests pass.

## A simpler gate: only where the burst points (`GAZE_CONTEXT=target`, opt-in): worse
The gate sees only the target's offset and a constant, so it learns per game rather than per picture. Shape 0.67 /
0.67 / 0.66, signal 0.82 / 0.78 / 0.68, motion 0.57 / 0.52 / 0.60, but key-door 0.71 / 0.93 / **0.32**, peripheral
0.26-0.30, and the 5-step chain stays slow and unstable (seed 1 with replay 0.57 → 0.45-0.62 over the days).

## Reading
Every gate tried hits the same wall: the brain does not know where its eye points, so each look-or-hold choice
changes what one situation looks like, and multi-step learning pays for it. The fix is gaze-aware vision (an efference
copy of the eye position: parietal gain fields, remapping; Andersen et al. 1985; Duhamel et al. 1992), which note 106
placed in the Minecraft phase.
