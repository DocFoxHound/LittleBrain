# 106: Eye movements were scrambling vision; now off by default

*2026-11-29. Found while trying to fix the state code for sleep replay (note 105, owner's choice).*

## A pattern-separated striatal code (`STRIATUM_SEPARATE=1`, opt-in; not adopted)
The cortical input expanded through fixed random weights onto 1,024 cells, the top 5% firing all-or-none (dentate
gyrus / cerebellar granule layer; Marr 1969; Babadi & Sompolinsky 2014), as its own striatal territory. On key-door
(seed 1, 100 turns) the correct action's lead was −0.11 / −0.04 / −0.05 per chain step (without it: −0.09 / 0.10 /
0.06), and a night of replay made two steps worse. Why: the input it separates was not stable.

## The finding
How alike the striatum's visual input is for the same key-door picture shown again (cosine; seed 1):
| | same picture again | different pictures |
|---|---|---|
| eye movements on (default until now) | **0.02 / −0.06 / −0.12** | −0.02 … 0.64 |
| eye movements off | **0.96-0.99** | −0.78 … 0.26 |
(per part, eye still: thalamic summary and pooled edge cells 1.00; V2 0.50-0.85; IT 0.27-0.61.) Each look the eye
makes burst-triggered saccades (note 76) whose timing and target vary, so the retinal image differs every time; vision
is in retinal coordinates and the brain doesn't account for where the eye points. Every saccade looks like a new
scene.

## Cost (720p brains, 3 seeds; eye movements on → off)
| | on | **off** |
|---|---|---|
| key-door (600 turns, TD) | ~0.54 / 0.72 / 0.65 | **0.73 / 1.00 / 1.00** |
| signal | 0.55 / 0.43 / 0.47 | **0.63 / 0.80 / 0.69** |
| fine detail | 0.38 / 0.37 / 0.38 | **0.47 / 0.42 / 0.41** |
| motion | 0.45 / 0.43 / 0.51 | 0.47 / 0.49 / 0.57 |
| colour | 0.39 / 0.57 / 0.48 | 0.46 / 0.49 / 0.46 |
| shape | 0.49 / 0.49 / 0.60 | 0.40 / 0.43 / 0.57 |
| peripheral colour (needs the eye to move) | | 0.22 / 0.25 / 0.22 (chance) |

## Change
`VISION_SACCADES` defaults to **0** (eye held at the centre); `=1` restores eye movements. Owner's decision: off for
now; gaze-invariant vision (knowing where the eye points, objects in screen / world coordinates: parietal gain
fields, remapping) is part of the Minecraft phase, where free gaze is required (note 78). Many earlier vision results
(notes 76-105) were obtained with eye movements on and may have been held back by this.
