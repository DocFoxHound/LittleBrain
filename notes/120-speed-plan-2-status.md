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
