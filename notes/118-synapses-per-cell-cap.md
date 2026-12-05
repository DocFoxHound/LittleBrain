# 118: Capping synapses per cell in scaled-up brains

*2026-12-04. Owner's choice (speed plan S3): keep each cell's synapse count at today's size when the brain grows.*

## Why
Scaled by human proportions, a bigger brain grew its cells' synapse counts too (the biological suite sets synapses
per cell from brain size): the other-cortex L2/3 cell went from 512 slots (2 × 256) to 1,280 (5 × 256). Synapse
traffic is what limits speed (memory-bound, note 117); in the 200k-rest brain one group (B.L23) held 24% of all
synapses. The slots are real connections (320-394 distinct inputs per 512 slots, ~0% silent), so nothing was free.

## Change
`SYN_REF_NEURONS=n` (build setting, off by default): synapses per cell are computed as in a brain of n neurons
however big the brain is; cell counts still grow. n = 57,984 = today's default brain (non-input neurons).

## Result (200k-rest brain, 268,672 neurons; one seed)
| | capped | uncapped |
|---|---|---|
| build | 16.5 min, 4.5 GB peak | 64 min, 4.8 GB |
| seconds per decision | **1.50** | 2.17 |
| key-door (last 150 of 600) | 0.74 | 0.91 |
| shape (last 300 of 1,200) | 0.64 | 0.71 |
| signal | 0.96 | 0.97 |
| detour, fed first 5 after the block | 1.0 | 0.8 |
| crafting, last 25 | 1.0 | 1.0 |
| 5-step chain, sleep replay vs rest, days 2-3 | 0.70, 0.85 vs 0.62, 0.75 | 0.68, 0.95 vs 0.70, 0.97 |
Both meet every phase bar on this seed; capped is 3× today's neurons at 1.6× today's time (0.955 s). Key-door and
shape a little lower capped: one seed, not settled.

## Capped big brains (one each; CPU, 4 threads; current code)
| rest target | neurons | build | build peak RAM | file | RAM running | s/decision | uncapped (note 114, before S1-S3) |
|---|---|---|---|---|---|---|---|
| 200,000 | 268,672 | 16.5 min | 4.5 GB | | | 1.50 | 64 min, 2.5 GB, 2.66 s |
| 400,000 | 468,672 | 32 min | 7.8 GB | 0.40 GB | 2.7 GB | 1.99 | 3 h 08, 4.1 GB, 3.85 s |
| 1,000,000 | 1,068,672 | 3 h 27 | 18.2 GB | 0.85 GB | 5.1 GB | 4.80 | 15 h 37, 11.1 GB, 9.3 s |
Behaviour of the capped 400k and 1M brains not yet checked.
