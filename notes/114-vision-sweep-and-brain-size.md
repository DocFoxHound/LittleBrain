# 114: Vision size sweep, and what a bigger brain costs

*2026-12-02/03. Owner: find where more visual neurons stop paying; scale the rest of the brain toward 1 million and
measure what it needs. 20-core CPU, 62 GB RAM, RTX 4070 Laptop (8 GB). Default settings of note 113.*

## Vision: more cells do not help; a sharper eye helps slightly
Shape (last 300 of 1,200), detail, colour, peripheral colour (400 turns); 3 seeds:
| visual system | visual neurons | RAM | s/decision | shape | detail | colour | peripheral | mean |
|---|---|---|---|---|---|---|---|---|
| ×1 (720p, default) | 47,744 | 0.93 GB | 1.45 | 0.72 / 0.70 / 0.69 | 0.50 / 0.30 / 0.44 | 0.46 / 0.42 / 0.45 | 0.30 / 0.32 / 0.29 | 0.466 |
| ×1.5 (`VISION_CELLS`) | 68,608 | 1.40 GB | 1.76 | 0.67 / 0.73 / 0.56 | 0.52 / 0.29 / 0.41 | 0.47 / 0.44 / 0.45 | 0.28 ×3 | 0.448 |
| ×2 | 85,056 | 1.84 GB | 1.98 | 0.67 / 0.69 / 0.73 | 0.52 / 0.38 / 0.47 | 0.44 / 0.42 / 0.43 | 0.25 / 0.44 / 0.33 | 0.481 |
| ×3 | 122,112 | 3.00 GB | 2.79 | 0.61 / 0.69 / 0.70 | 0.38 ×3 | 0.54 / 0.42 / 0.44 | 0.37 / 0.20 / 0.19 | 0.443 |
| 1080p eye (×1 cells) | 47,744 + larger retina | 0.96 GB | 1.53 | 0.71 / 0.70 / 0.72 | **0.46 / 0.46 / 0.51** | 0.54 / 0.41 / 0.46 | 0.31 / 0.34 / 0.29 | **0.492** |
All within noise of ×1; tripling the visual system buys nothing (as note 103 found). The 1080p eye is the best and
steadiest on detail at almost no cost (+0.03 GB, +0.08 s): a candidate default. Vision is limited by how what is seen
is read and learned, not by cell count.

## The rest of the brain scaled by human proportions (`BRAIN=vision100k BRAIN_NEURONS=n`)
~80% of the growth goes to cerebellar granule cells (as in humans and mice); the cortex outside vision grows ~10×
by 1M. One brain each, CPU, 4 threads, quiet machine:
| rest target | total neurons | build time | build peak RAM | file | RAM running | s/decision |
|---|---|---|---|---|---|---|
| (default) | 87,360 | ~10 min | ~1.5 GB | 0.15 GB | 0.93 GB | 1.45 |
| 120,000 | 188,672 | 42 min | 3.2 GB | 0.36 GB | 1.78 GB | 2.15 |
| 200,000 | 268,672 | 1 h 04 | 4.8 GB | 0.51 GB | 2.46 GB | 2.66 |
| 400,000 | 468,672 | 3 h 08 | 8.6 GB | 0.91 GB | 4.08 GB | 3.85 |
| 1,000,000 | 1,068,672 | 15 h 37 | 22.1 GB | 2.68 GB | 11.1 GB | 9.26 |
- RAM grows about linearly (~10 KB per neuron running); time per decision grows more slowly (12× neurons → 6.4×).
- Building is mostly single-core (one core busy for the 1M build).
- GPU: the 1M brain does not fit in 8 GB (out of memory at 5.2 GB allocated); and the current defaults' gaze code
  is not GPU-safe yet (numpy/CuPy mix). Earlier, the default brain ran 4× slower on this GPU than on the CPU.
- Not yet tested: whether the bigger brains still pass phases 1-6 or learn better.

## Other change
`data_archive.MAX_DATA` 2 GiB → 64 GiB: the ×3 vision brain and brains past ~200k neurons could not be saved; still
bounded so a file cannot request unlimited memory.
