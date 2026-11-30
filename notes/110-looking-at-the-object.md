# 110: Phase 5's real obstacle was the still eye; accurate saccades meet it (opt-in)

*2026-11-29. Following note 109 (owner: push phase 5 to its bar before Minecraft). 720p brains, TD on, 3 seeds.*

## A stronger tag for the category cells (`IT_CATEGORY_TAG=contrast`, opt-in)
Each category cell is tagged by how much it favours the chosen action over the average action. Shape 0.58 / 0.60 /
0.62 (lr 1.0; lr 4.0 0.53 / 0.58 / 0.59): no gain over note 109. The cells' shape decodability still rose only
0.70 → 0.75: what limits them is their input, not their learning rule.

## The finding: foveal magnification with the eye held still
With the eye fixed at the centre (default since note 106), the part of an off-centre shape nearest the gaze is
magnified and dominates the edge cells. Whole-view orientation mix of the edge cells:
| square at | vertical / horizontal share |
|---|---|
| centre | 0.46 / 0.54 |
| x = 0.3 or 0.7 | 0.88-0.90 / 0.08-0.09 (reads as a vertical bar) |
| y = 0.3 or 0.7 | 0.03-0.15 / 0.84-0.96 (reads as a horizontal bar) |
Offline (240 single frames, ridge decoder): per-tile pooled cells 0.83 with the eye at the centre, **0.94 with the
eye on the shape**; weighting the pooling to undo the magnification does nothing (0.72 either way).

## Why the old saccades did not help
They took their aim from the colliculus' deep layer: its map does not line up with the superficial one and it
bursts all the time (top cells ~0.7 regardless of the picture), so the eye landed no closer to the shape than it
started (0.206 vs 0.191; within 0.1 on 15% of looks). The superficial layer's visual burst on the step the picture
arrives, read by **vector averaging** over its active cells (> 0.3 of the peak) in visual-field coordinates (Lee,
Rohrer & Sparks 1988; express saccades), lands 0.04 off offline.

`SACCADE_READ=sup` (opt-in, with `VISION_SACCADES=1`): saccades aimed that way, considered from the picture's first
step. In the agent: gaze-to-shape distance 0.194 → **0.052**, within 0.1 on **92%** of looks.

## Results (3 seeds; mean of the last 300 turns for shape)
| | eye still (default) | accurate saccades |
|---|---|---|
| shape | 0.36 / 0.54 / 0.54 | **0.73 / 0.72 / 0.75** (with category cells 0.75 / 0.72 / 0.82) |
| peripheral colour | 0.22 / 0.25 / 0.22 | **0.35 / 0.46 / 0.38** |
| colour | 0.46 / 0.44 / 0.48 | 0.42 / 0.45 / 0.52 |
| motion | 0.55 / 0.48 / 0.58 | 0.60 / 0.41 / 0.54 |
| key-door (600, TD) | 0.73 / 1.00 / 1.00 | 0.69 / 0.59 / 0.76 |
| signal | 0.80 / 0.76 / 0.72 | 0.74 / 0.69 / 0.61 |
| detail | 0.49 / 0.41 / 0.38 | 0.35 / 0.33 / 0.29 |

**Phase 5 is met with accurate eye movements** (≥ 0.72 on every seed, category cells not needed). They are not the
default: they cost key-door (phase 1 would fall below its bar on seed 1), signal and detail. Not scrambling this
time: for the same key-door state the gaze varies only 0.03. The eye looks at the most salient thing (saccades of
0.22 in key-door and signal), so the cues that tell situations apart fall in the blurry periphery; in detail it
makes small jittery saccades (0.06, varying 0.07) that spoil the alignment fine detail needs. What is missing is
learned, task-driven gaze (basal ganglia → colliculus; Hikosaka et al. 2000) and knowing where the eye points.
