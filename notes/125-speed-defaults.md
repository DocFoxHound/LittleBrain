# 125: Shorter look, phasic dopamine and sensory idling become the defaults

*2026-12-08. Owner: "switch now" (without the multi-seed check; single runs in notes 120 and 124).*

For brains with a retina (the reference brain, without one, is unchanged and bit-identical in exact mode):
| setting | default now | evidence (one run each, seed 0) |
|---|---|---|
| `LOOK_STEPS` | 12 (replaces only the standard 20; a caller's own look is kept) | readout settles by step ~10 of 20 (note 120); key-door 0.53 / 0.92 / 0.90 / 0.90 |
| `DA_TONIC` | 1: phasic dopamine against the cells' resting rate (note 116) | key-door 0.77 / 0.97 / 0.86 / 0.87, shape 0.66, sleep chain to 0.90 (note 124) |
| `LOD_FRAC`, `LOD_REGIONS` | 0.8, the sensory areas A, V2, V4, IT, MT, TH, SC, AUD | same runs as above |
Setting any of them in the environment overrides the default (e.g. `LOOK_STEPS=20 DA_TONIC=0 LOD_FRAC=`).

## Speed (seconds per decision)
| brain | start of the speed work | now |
|---|---|---|
| today's (87k) | 1.48 | **0.37** (19 brain steps) |
| capped 1M (1.07M) | 9.3 (uncapped, CPU) / 4.8 (capped, CPU) | **1.52** |
Notes 115-125: vision cache, lazy decay, fused synaptic input and learning, the GPU, vectorised channels, compiled
cell work, the synapses-per-cell cap, and these three.

## Caveat
These defaults rest on single runs; GPU runs are not repeatable and the chain tasks are sensitive to the path. A
multi-seed check of phases 1-6 on the new defaults is still owed before the Minecraft template is fixed.
