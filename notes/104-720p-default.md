# 104: The 720p eye becomes the vision default

*2026-11-28. The owner's rule (note 103's question): make 720p the default if it wins.*

## Evidence (3 seeds; today's eye → 720p eye, the 720p brains of note 103)
| | today's eye (retina 32) | **720p eye** (retina 56, LGN 32) |
|---|---|---|
| shape (600 turns) | 0.54 / 0.51 / 0.66 | 0.49 / 0.49 / 0.60 |
| colour | 0.45 / 0.37 / 0.45 | 0.39 / 0.57 / 0.48 |
| motion | 0.31 / 0.27 / 0.44 | **0.45 / 0.43 / 0.51** |
| signal | 0.43 / 0.55 / 0.56 | 0.55 / 0.43 / 0.47 |
| homing | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 |
| **fine detail** (note 103) | 0.29 / 0.26 / 0.26 | **0.38 / 0.37 / 0.38** |
Shape, colour and signal within noise; motion better on every seed; fine detail from chance to above it.

## Change
`VISION_TARGET` defaults to **720p** (`vision_scale.DEFAULT_TARGET`): retina 56, LGN 32, V1 grown with the LGN,
V2-IT by human proportions, the fine edge scale on; 57,984 neurons (was 33,152; ~1.75×). `VISION_TARGET=none`
restores the original 32-cell eye; `VISION_FINE`/`VISION_MID` still override by hand. `VISION_CELLS` (cortical
expansion) stays 1: doubling the visual cortex bought nothing measurable (note 103). Brains saved before load and
play as before (their design is in the file).
