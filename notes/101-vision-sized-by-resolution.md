# 101: The visual system sized by a resolution target; a foveated eye for 720p frames

*2026-11-28. Owner's decisions: keep the brain-wide human-proportion ruleset for everything except vision; the visual
system instead scales with a resolution target (720p now, 4K possible), only where it is needed. Foveated, human-like
eye; V1's size (cells per LGN relay) to be set from the size sweep.*

## The schema (`vision_scale.py`, `VISION_TARGET=720p | 1080p | 1440p | 4k | WxH`)
- **Foveated eye**: at the centre of gaze one receptor per pixel of the target frame, coarser toward the edges (the
  retina's warp, GAMMA = 2); saccades bring the fovea to what matters. Foveal spacing is 2 / grid² of the field, so
  **retina grid = √(2 × the longer side)** rounded up to a multiple of 8, and the **LGN grid** half of it (each relay
  pools ~2 × 2 receptors). The visual system grows with the square root of the resolution, as real eyes do (~1
  million ganglion cells, concentrated in the fovea); a uniform camera-like sheet would need ~0.9 million receptors per
  channel at 720p.
- **V1**: its input layers live on the LGN's map; its other layers grow with the LGN's area; the cortical expansion
  dial `VISION_CELLS` (V1 cells per relay) multiplies all of the visual system (sweep pending).
- **V2, V4, IT, MT** from V1 by human area proportions (V2 0.75, V4 0.3, IT 0.4, MT 0.05), never below today's size.
- **Exempt from the human proportions** (`human_scale.py`, `VISION_EXEMPT=1`): the visual groups (V1-IT, MT, the
  colliculus, the LGN relays) no longer take a share of the human-proportion budget; `vision100k` now means 100,000
  neurons for the rest of the brain, with vision on top.

| target | retina / LGN | visual neurons | with the small brain / with 100k rest | V1 / V2 / V4 / IT / MT |
|---|---|---|---|---|
| none (as before) | 32 / 16 | 14,464 | 33,152 / 114,496 | 2,816 / 2,304 / 2,304 / 2,304 / 2,304 |
| 720p | 56 / 32 | 39,296 | 57,984 / 139,328 | 11,264 / 8,448 / 3,328 / 4,608 / 2,304 |
| 1080p | 64 / 32 | 39,296 | 57,984 / 139,328 | (same LGN grid as 720p) |
| 4K | 88 / 48 | 85,248 | 103,936 / 185,280 | 25,344 / 19,008 / 7,616 / 10,112 / 2,304 |
Under the old rules the 100k brain gave vision almost nothing extra (visual cells 17,024 → 18,048; V1 barely larger
than V2-IT).

## A foveated, once-per-frame eye (`retina.py`)
Pictures larger than 256 px (e.g. 720p game frames) no longer have the whole frame blurred at every scale on every
brain step: coarse fields read an image pyramid (halve, then blur a little), fine fields are blurred only over the patch
around the gaze where fine-field cells are, and each frame is filtered once while it stays on screen. One 720p frame:
**2.31 s → 0.12 s, then 0.017 s per further step**; output matches the exact computation (correlation 0.997-1.000).
Small game pictures keep the exact path (earlier results unchanged).
Also: `VISION_FINE`, `VISION_MID` (retina and LGN grids by hand) and `VISION_CELLS` (visual cells ×k).

## Cost (machine heavily loaded; brain step / per 27-step decision)
| | neurons | eye on a 720p frame | step | decision |
|---|---|---|---|---|
| retina 32, LGN 16, ×1 | 33,152 | 0.09 s | 72 ms | 2.0 s |
| retina 128, LGN 32, ×2 | 69,760 | 0.29 s | 171 ms | 4.6 s |
| retina 128, LGN 32, ×4 | 121,472 | 0.36 s | 952 ms | 25.7 s |

## Pending
The size sweep (recognition quality vs visual cells and retina size) to set `VISION_CELLS`; then whether a resolution
target becomes the default.
