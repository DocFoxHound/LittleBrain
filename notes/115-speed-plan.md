# 115: Plan: making the brain faster (before Minecraft)

*2026-12-04. Owner: "make a phased plan for accomplishing all three" speed-ups found by profiling (note 114).*

## Where the time goes (profiled, 3 decisions; today's brain 87k neurons vs the 200k-rest brain, 269k)
- **27 brain steps per decision** (20 looking, 4 acting, 3 resting); everything below happens every step.
- **Python bookkeeping, about half the time:** ~250 groups, each with several synapse banks, handled one at a time:
  ~33,000 Python function calls per step, ~900,000 per decision, the same count at 87k and 269k neurons. It does not
  shrink with size, keeps the work on one core, and is why the GPU (many tiny launches) was slower than the CPU.
- **Every synapse touched about four times every step, active or not:** input (`_fast_drive`), fast-weight decay
  (`tick`: `fast *= decay`), eligibility trace (`trace`), plasticity (`modulate`, called on every learning step even
  when dopamine is ~0). This is the part that grows with size: 1.7 s → 4.3 s (profiled) going 87k → 269k.
- Already there: compiled kernels (numba, `parallel=True`) for drive/trace/modulate; the slow weight cascade applied
  lazily (`pending`, `_catch_up`); a level-of-detail mechanism that lets quiet regions sleep (`lod_frac`, off).

## Rules for every phase
- `LITTLEBRAIN_FAST=0` (exact mode) keeps the original code; the reference brain stays bit-identical there.
- Fast mode may differ only at float-rounding level per step and must stay statistically the same in behaviour.
- Each phase: tests pass; the speed benchmark (S0); one quick seed of the key games; 3 seeds before a default changes.
- Measure on the 87k and 269k brains (not the 1M brain, owner's preference); extrapolate, then one 1M timing at the end.
- Keep runs small (≤ 8 at once).

## S0: benchmark and guard rails (small; first)
- `bench_speed.py`: seconds per decision and the per-part split (Python overhead vs drive / decay / trace /
  plasticity / vision) for the 87k and 269k brains, saved as the baseline.
- `check_fast_equiv.py`: one brain step in exact vs fast mode on saved brains, per group: largest difference in rates
  and weights, so each change is checked group by group, not only by game scores.
- Quick behaviour set (1 seed): key-door, shape, signal, detour, crafting, sleep test; the full 3-seed battery of
  note 113 only before a default change.

## S1: fewer brain steps per decision (small, ~1.3-1.5×)
- Make the decision bound (`DECIDE_EARLY`, note 102) the default for vision brains: stop looking once one option is
  clearly ahead (crafting went ~17 → ~11 looking steps). Check it with learned gaze (the saccade happens in the first
  steps) and with credit across steps (the critic's moment moves with the bound).
- Check whether the read window (16 of 20 looking steps) and the 3 rest steps can shrink without losing the
  habenula's delayed dip (the outcome window uses act steps 2-3 and rest steps 0-1): measure, don't assume.
- Done when: steps per decision down, phases 1-6 hold on the quick set, then 3 seeds.

## S2: skip work on quiet synapses (moderate, ~2× on big brains)
- **S2a, lazy fast-weight decay:** instead of `fast *= decay` on every synapse every step, keep a per-bank step count
  and apply decay^k when the weights are next read or changed (in the drive and plasticity kernels), as the slow
  cascade already does.
- **S2b, plasticity only when it can change something:** skip `modulate` for a bank when its learning factor
  (lr × ACh × dopamine × gating) is zero and nothing else in it moves (tags, heterosynaptic terms checked first);
  most steps carry no dopamine.
- **S2c, lazy eligibility traces:** decay traces lazily too, adding only where presynaptic input is active.
- **S2d, level of detail:** measure the existing dormant-region mechanism (`lod_frac`) on the quick set; adopt it if
  behaviour holds (big win for the 1M brain, where most granule-cell regions are quiet much of the time).
- Done when: per-step synapse work falls (benchmark split), group-by-group equivalence within tolerance, quick set
  holds.

## S3: one compiled step for the whole brain (large, ~3-5× on today's brain; makes cores and GPU count)
- **S3a, packed layout:** all banks of a kind in contiguous arrays with offsets (struct of arrays), built once from
  the existing groups; the saved brain format unchanged (pack on load, unpack on save).
- **S3b, fused kernels:** per phase of a step, one parallel kernel over all neurons of all groups (drive, update,
  homeostasis, decay, trace, plasticity), replacing ~33,000 Python calls per step with a handful; uses all cores.
- **S3c, special cases:** kWTA (dentate, CA3), association targets, plateaus, conditioned inputs, the olive and
  Purkinje climbing fibres, retina/edges: first as Python hooks between fused kernels, ported one by one if they show
  up in the profile.
- **S3d, equivalence:** the fused step checked against the per-group fast path, group by group (S0's checker), on
  the 87k, 269k and 1M brains.
- **S3e, GPU (optional, later):** the packed layout makes one large launch per kernel possible; worth trying only
  for brains past ~400k neurons, and only if the brain fits the 8 GB card (the 1M brain uses 11 GB of RAM today).
- Done when: today's brain several times faster, multi-core use visible, quick set holds, then 3 seeds.

## Order and targets
S0 → S1 and S2 (independent; S1 first, as it is nearly free) → S3 (built on S2's lazy rules). Minecraft setup that
does not need a fast brain (local server settings, Mineflayer, headless rendering, frame quality and speed) can go in
parallel.

Rough targets, to be replaced by measurements:
| brain | now | after S1 + S2 | after S3 |
|---|---|---|---|
| today's (87k) | 1.45 s | ~0.9 s | ~0.3 s |
| rest 400k (469k) | 3.85 s | ~1.8 s | ~0.6 s |
| rest 1M (1.07M) | 9.3 s | ~4 s | ~1.5 s |
