# 120: Speed plan 2 (note 119): where it stopped

*2026-12-08. Owner: "this has been running a bit too long, we need to move on".*

## Done
- **Phase 1 (B), measurement:** over the 20 looking steps the action readout's correlation with its final value is
  0.44 at step 6, 0.94 at step 8, 0.97 at step 10, 0.98 from step 12 (key-door, today's brain, 100 practised
  decisions): it settles by step ~10. `LOOK_STEPS=n` (opt-in) shortens the look keeping the value cue 4 steps before
  the end and the read window skipping the first 4 steps. **Behaviour and speed not measured.**
- **Phase 2 (A), GPU synapse passes:** `prototype/brain/fused_gpu.py`, `SYN_GPU=1` (opt-in): the fused input and
  traces/plasticity as CUDA kernels on GPU-resident packed state (uploads when CPU code replaces arrays, copies back
  around sleep and saving, Purkinje banks on the CPU). Matches the CPU path to float rounding over 3 steps from an
  identical state (rates within 2e-6, weights and traces within 5e-7). Capped 1M brain: ~2 GB of GPU state (7.5 GB
  free). GPU memory ~200 GB/s vs ~38 GB/s CPU. **Speed and behaviour not measured.**
- **Capped 1M brain (note 118), key-door (phase 1), one seed:** 0.71 / 0.97 / 0.95 / 0.99 by quarters of 600 turns.

## Not done
The look test and the GPU benchmark never ran: the job waiting for the 1M run used `pgrep -f`, which matched its own
command line and waited forever (fix: wait on a PID or a log line, never `pgrep -f` with the pattern in the
command). Phases 3-5 (opt-ins switched on, fewer bytes per synapse, the cell-work port) not started.

## Update: GPU synapse passes measured (2026-12-08)
Seconds per decision (CPU 4 threads + GPU): today's brain 1.01 → **0.67** (−33%); capped 200k 1.47 → **0.94**
(−36%); capped 1M 4.8 → **2.17** (−55%), peak GPU memory 2.6 GB.
Behaviour, one run each (seed 0): key-door 0.61 / 0.70 / 0.77 / 0.78 by quarters (CPU runs of this seed 0.72-0.91);
5-step chain with sleep replay: a first run never learned (0.20, 0.12, 0.20, 0.17, ...), a repeat learned (0.28, 0.40,
0.85, 0.80; CPU now 0.50, 0.97, 0.95, 0.97). Hunting the first run's failure: the CPU and GPU learning passes agree
bank by bank on the same state during play (`SYN_GPU_CHECK=1`), poisoning the CPU-side copies with NaN after each
GPU pass (`SYN_GPU_POISON=1`) shows no stale reads over days and nights, and the GPU input with the CPU learning pass
(`SYN_GPU_LEARN=0`) learns. Conclusion: no bug found; the GPU sums in a varying order, so runs are not repeatable
and this chain task is very sensitive to the path (CPU day-2 scores of this seed ranged 0.72-0.97). Single runs
cannot tell the GPU from noise; it stays opt-in until a multi-seed comparison.
