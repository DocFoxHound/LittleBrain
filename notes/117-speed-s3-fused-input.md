# 117: Speed plan S3, first step: fused synaptic input, and the memory-speed limit

*2026-12-04. Owner: proceed into S3 (note 115).*

## What was built (`prototype/brain/fused.py`, `fastkernels.fused_drive`; default, `FUSED_DRIVE=0` turns it off)
Every eligible lean synapse bank (143 in the vision brain) is packed into a few contiguous arrays (src, fast, def0,
gain, the cascade's d, conductance floor); each bank's attributes are re-pointed at its slice, so all per-bank code
(plasticity, traces, decay, sleep, saving) works on the same memory, and an array some code replaces is copied back
and re-pointed before the next call. At the start of each step's excitatory phase one parallel kernel computes every
bank's input; `LeanBank.drive` returns the precomputed slice. The fused state lives outside the brain object (saved
files unchanged). Fast path only: exact mode untouched.

Bit-identical to the per-bank fast path: key-door 4 turns, all 237 groups' rates exactly equal and the same choices;
3 days with sleep between: identical. Exact mode (reference brain) bit-identical; tests pass.

## Getting there
| fused kernel version | per step, 87k brain | per step, 269k brain |
|---|---|---|
| separate per-bank kernels (before) | ~12 ms | ~30 ms |
| first fused kernel | 16.7 ms | 70 ms |
| bank settings read once per cell (not per synapse) | 11.4 ms | 54 ms |
| work split into tasks of equal synapse counts | **9.5 ms** | **28.5 ms** |
The last fix mattered most: cells differ ~100× in synapses (cortex 1,280, cerebellar granule a few), so splitting
by cells left most cores idle while a few did the cortex.

## Result and the limit it shows
Seconds per decision: 87k 1.18 → **1.06** (−10%); 269k 2.48 → **2.41** (−3%).
The 269k brain's input reads ~44 million synapses (~25 bytes each: index, fast weight, seed default, gain, cascade
levels, plus the input copy for traces) in ~29 ms, ~38 GB/s: about this laptop's memory bandwidth. Synaptic input
is memory-bound, not compute-bound, so restructuring alone cannot make it much faster. What remains:
- the per-group Python work (~0.45 s per decision on the 87k brain, ~0.75 s on 269k): fusing cell updates,
  homeostasis, traces and plasticity the same way;
- fewer bytes per synapse (e.g. 16-bit fast weights, traces and gains; refreshing the long-term weight only when the
  cascade catches up): the lever for big brains, but it changes numerics and needs behaviour checks.
The plan's ~3-5× estimate for S3 assumed compute-bound work; with memory the limit, ~1.5-2× is more realistic.

## Step 2: traces and plasticity fused too (`FUSED_LEARN`, default on)
Each group's trace and plasticity touch only its own synapses, so they are deferred to the end of the excitatory phase
and done for every bank in one parallel pass (`fastkernels.fused_learn`: the trace, then plasticity with the decay
that was pending at plasticity time applied first). Purkinje banks (their climbing-fibre learning reads traces
mid-step) and any bank whose plasticity falls back to numpy are flushed first; deferral needs lazy decay (with eager
decay the tick after plasticity would come first). Bit-identical: key-door 4 turns (all 237 groups, same choices),
3 days with sleep. Seconds per decision: 87k 1.05 → **0.98**; 269k 2.37 → **2.29**.

Since the speed plan began: 87k 1.48 → 0.98 s (−34%); 269k 2.81 → 2.29 s (−18%).

## Step 3: each group pooled once per channel-gathering call
`_channels` averaged each source group per tile again for every pathway reading it (~400 times per step for ~250
groups); now once per call (`Brain._pmemo`, exact). 87k 0.98 → **0.955** s; 269k 2.29 → **2.20** s.

## What is left
Per-group cell input sums, rate updates, homeostasis and inhibitory groups (~0.15-0.2 s per decision on the 87k
brain): fusing them means porting every cell type's special cases (bursts, BAC firing, winners-take-all, plateaus,
the association targets): large work for ~15-20%. Synaptic input and learning are memory-bound; for big brains the
lever is fewer bytes per synapse.
