# 112: Gaze-aware vision, and a phase 1 weakness: chains where a button repeats

*2026-12-01/02. Owner's choice after note 111: build gaze-aware vision now. 720p brains, TD on, planner weight 20,
3 seeds. Everything below is opt-in; defaults unchanged.*

## Gaze-aware vision (`GAZE_AWARE=1`)
A spatiotopic map: each retinal on/off cell's response placed where its field lies on the screen (8 × 8, plus the
eye position), from a copy of where the eye points (parietal remapping and gain fields; Duhamel, Colby & Goldberg
1992; Andersen et al. 1985); its own striatal territory. Same picture with the eye moved: similarity 0.86 / 0.92 /
0.96 (key-door / signal / shape) vs 0.82 / 0.78 / 0.52 for the pooled edge cells; different pictures 0.59 / 0.49 /
0.12 vs 0.75 / 0.58 / 0.13. With learned gaze (note 111): shape 0.69 ×3, signal 0.83 / 0.81 / 0.65, sleep replay
beats rest on every seed (5-step chain; seed 0 day 4 0.93 vs 0.50); key-door 0.93 / 0.96 / **0.41**. With the eye
still it hurts sleep replay (seed 1 day 2 0.12 vs 0.75).

## Finding: phase 1 fails when the same button is right at consecutive steps
Key-door on new layouts (3 brains, eye still, default settings), last 200 of 600 turns:
| layout | answers | brains 0 / 1 / 2 |
|---|---|---|
| 3 | 2, 2, 3 | 0.99 / 1.00 / 0.99 |
| 4 | 2, 0, 1 | 1.00 / 1.00 / 0.99 |
| **5** | **2, 2, 2** | **0.21 / 0.24 / 0.15** |
On the stuck steps the brain is below chance: it avoids the right button. With learning off it repeats its last
button at chance (0.24-0.28), so this is learned. **Cause: input centring.** The striatum's input minus a running
average over ~20 turns (note 74): a brain going back and forth between two pictures sees them as opposites, so
"step 1 → button 2" teaches "step 2 → not button 2". Learned gaze hits it more often (layout 3 fails too, and the
original layout 2 = 1, 1, 0 was the seed-2 failure).

## Fixes tried
| fix (opt-in) | repeated-button layouts | side effects |
|---|---|---|
| `TD_OUTCOME=defer` (no dip after a step that only leads on) | no change (0.17-0.25) | layout 0 brain 0 0.74 |
| `TRACE_MEAN_RATE=0.005` (slower centring) | no change (0.23-0.44) | none |
| **`TRACE_MEAN_RATE=0` (no centring)** | layout 5 **0.74 / 1.00 / 0.98** | signal **0.95 / 0.97 / 1.00** (was 0.83 / 0.83 / 0.70), danger hurt 0.04-0.09 (was 0.11-0.18), motion up; colour, detail, key-door within noise; homing 1.00 ×3, detour 1.0 / 0.8 / 1.0, crafting 1.0 ×3 (see the correction below) |
| **`ACTION_BIAS_LR=0.02`** (a learned baseline per button) | layout 5 **1.00 / 0.98 / 1.00**, layouts 3 and 0 ≥ 0.96 | homing 1.00 / 1.00 / 0.98 (gated off when the character moves anyway); danger fine in the full combination (see the correction below) |

## The full combination (learned gaze + screen map + per-button baseline, centring on): not adopted
Shape 0.66 / 0.68 / 0.68, key-door 0.87 / 0.97 / 0.99, signal 0.95-0.96, layouts 3 and 5 0.87-0.99 / 0.61-0.93,
crafting 1.0, detour 0.6 / 1.0 / 1.0, danger hurt 0.05 / 0.02 / 0.16 (fed 0.93 / 0.64 / 0.98), homing 0.98 / 1.00 /
0.96; the one failure: sleep replay behind rest on seed 0 (days 2-4 0.35, 0.12, 0.33 vs 0.23, 0.38, 0.72).

## Where this leaves the plan
- Phase 1 is met on the original layouts but **not robust**: chains where a button repeats are unlearnable with
  centred input. Removing centring is the cleanest fix: it helps several games and breaks none tested.
- Phase 5 is met only with learned gaze, which does not yet combine cleanly with everything else.
- What would resolve both without the side effects: centring that removes only what every picture shares (e.g. the
  mean over many situations, or per-feature adaptation) instead of the recent average, and a gaze gate that settles.

## Correction (2026-12-02)
The homing and danger numbers first written here for "no centring" and "per-button baseline" were the first progress
line (after 50 turns, before learning) instead of the final one: a bug in my summary script. Final values: no
centring homing 1.00 / 1.00 / 1.00; per-button baseline homing 1.00 / 0.98 / 1.00 (rate 0.005) and 1.00 / 1.00 / 0.98
(0.02); full combination danger hurt 0.05 / 0.02 / 0.16, fed 0.93 / 0.64 / 0.98, homing 0.98 / 1.00 / 0.96. **Neither
fix breaks homing or danger.**

Why a baseline (or uncentred input) is needed: with centred inputs c_s and a linear readout q_a(s) = w_a · c_s, the
centred inputs of the situations seen sum to ~0, so Σ_s (q_2(s) − q_b(s)) ≈ 0 for any other button b: button 2 cannot
beat b in every situation. A button that is right everywhere (layout 2-2-2) is unlearnable, and one right in the two
most frequent situations nearly so.
