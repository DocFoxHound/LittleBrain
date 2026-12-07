# 119: Plan: further speed strategies A-E

*2026-12-06. Owner: "build out a phased plan for Strategies A-E, and then start working on them". Follows notes
115-118 (today's brain 1.48 → 0.955 s per decision; capped 1M brain 4.8 s).*

## Where a decision's time goes now
27 brain steps per decision (20 looking, 4 acting, 3 resting). The synapse passes (fused input, fused traces and
plasticity) are memory-bound (~38 GB/s on this CPU); the per-group Python work (cell sums, rate updates,
homeostasis, inhibitory groups, channel gathering) costs ~0.3-0.45 s per decision on today's brain. Only 13% of
synapse inputs are near zero (the busiest synapses come from active cortical cells), so event-driven skipping and
more threads are not worth it.

## Rules (as before)
Exact mode untouched and the reference brain bit-identical; fast changes either exact or checked; **one run at a
time** for behaviour checks (owner), 3 seeds only before a default changes; measure on today's brain and the capped
200k brain, one 1M timing at the end of each phase.

## Phase 1 (strategy B): fewer looking steps (small; first)
- Measure settling: over the 20 looking steps, when do the striatal/GPi readout, the choice it would make and the
  critic's value stop changing? (per step, a few games, today's brain)
- If they settle early, try a shorter look (e.g. 12-14) keeping the relative timing the earlier decision bound broke
  (value cue 4 steps before the end, read window = the settled part). Behaviour: quick set one run at a time.
- Separately: whether act (4) and rest (3) can shrink without losing the habenula's delayed dip (measure first).
- Done when: steps per decision down and behaviour holds, or the measurement shows the look is needed.

## Phase 2 (strategy A): the synapse passes on the GPU (medium; the biggest lever)
- A1: GPU versions of the two fused kernels (CuPy raw kernels or numba.cuda) on GPU-resident packed arrays; per step
  upload the rates and per-bank settings, download the branch inputs (a few MB; traces, plasticity and the input copy
  stay on the GPU).
- A2: ownership: the GPU holds the packed synapse state; CPU code that reads or changes it (sleep, saving, the
  cascade's catch-up, one-shot memories, numpy fallbacks) downloads first and uploads after. Purkinje banks stay on
  the CPU path (their learning reads traces mid-step).
- A3: equivalence: one brain step GPU vs CPU fast path, per group, within float tolerance (not bit-identical: the GPU
  sums in a different order); exact mode stays on the CPU.
- A4: measure (today's, capped 200k, capped 1M: does it fit in 8 GB?) and a quick behaviour check, one run at a time.
- Done when: big brains clearly faster and behaviour holds; `SYN_GPU` opt-in until then.

## Phase 3 (strategy E): switch on what is already built (small)
- Phasic dopamine (`DA_TONIC=1`, note 116: the dopamine reaching synapses sits at −0.16 every step) and letting the
  sensory areas idle when nothing is seen (`LOD_FRAC=0.8 LOD_REGIONS=...`): quick set, one run at a time, then 3
  seeds of the key tests if they hold. ~10-15% together; phasic dopamine is also a correctness fix.

## Phase 4 (strategy D): fewer bytes per synapse (medium)
- D1: cache each synapse's long-term weight (seed default + cascade levels) as one number, refreshed when the cascade
  catches up, instead of rebuilding it from four stored numbers every step. Check the drift between refreshes.
- D2: 16-bit fixed-point storage for fast weights and traces (the compiler has no 16-bit floats): ~25% less traffic
  on big brains; behaviour checks.
- Done when: big brains faster with behaviour holding.

## Phase 5 (strategy C): port the per-group cell work (large; exact)
- Cell input sums, rate updates, homeostasis, inhibitory and modulator groups, channel gathering into compiled passes
  over packed cell state; special cases (bursts, BAC firing, winners-take-all, plateaus, association targets,
  climbing fibres) as hooks first. Exact against the current fast path.
- ~30-40% on today's brain, less on big ones. Last, because it is the largest and helps small brains most.

## Order
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5; Phase 3's behaviour runs can go while Phase 2 is being written.
Rough targets (estimates, to be replaced by measurements):
| brain | now | after 1-3 | after 4-5 |
|---|---|---|---|
| today's (87k) | 0.955 s | ~0.6 s | ~0.4 s |
| capped 200k-rest (269k) | 1.50 s | ~0.8 s | ~0.6 s |
| capped 1M (1.07M) | 4.8 s | ~2 s | ~1.5 s |
