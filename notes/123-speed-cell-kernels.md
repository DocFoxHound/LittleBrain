# 123: Speed: the per-group cell work compiled

*2026-12-08. Step 4 of the list after note 121.*

Each excitatory group's work around its synaptic input was ~40 small numpy operations per step. Two compiled calls per
group now (`fastkernels.cell_compute`, `fastkernels.cell_update`; fast mode only, `CELL_KERNEL=0` turns them off,
exact mode keeps the original code):
- `cell_compute`: branch spikes and sums, apical gating, BAC firing, PV/SST/TRN/volume inhibition, adaptation, relay
  bursts, the rate sigmoid, complex spikes and the axon-initial-segment veto (`ExcitatoryGroup.compute_fast`);
- `cell_update`: the rate update, adaptation, threshold drift, rate average, branch traces and the brain's
  homeostasis (mean/variance, sharpness cap, the quantile or log threshold rule) (`Brain._update_fast`).
The special cases between them (association targets, conditioned inputs, plateaus, winners-take-all, inhibitory
plasticity) and the synaptic traces stay where they were. Same results to float rounding: rates within 3e-6 and
thresholds within 3e-8 over 5 steps from an identical state.

Seconds per decision: today's brain 0.615 → **0.54**; the capped 1M brain unchanged (~2.2-2.3 s: not its bottleneck).
Since the speed work began: today's brain 1.48 → 0.54 s (2.7×), 0.38-0.4 s expected with the opt-in 12-step look.
