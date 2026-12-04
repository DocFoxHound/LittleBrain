# 116: Speed plan S0-S2 (note 115): tools, a vision cache, lazy decay, and a dopamine finding

*2026-12-04. Owner: start S0 and S1, then S2; S2's behaviour checks stopped early (owner) to move on to S3.*

## S0: tools
- `prototype/brain/bench_speed.py <brain> [decisions] [game]`: seconds per decision split into vision, synaptic input
  (drive), fast-weight decay, eligibility traces, plasticity, the rest of each brain step (Python bookkeeping, cell
  updates, homeostasis) and the agent; also the share of group updates skipped by level of detail.
- `prototype/brain/check_fast_equiv.py <brain> step [n]`: one brain step from an identical state, fast vs exact path,
  per group. Baseline: rates within ~2e-6, weights within ~3e-9 per step. Whole-turn comparison is not usable: two
  copies diverge chaotically (DG and CA3 pick different winners by the second turn) while choosing the same.

## S1: fewer brain steps per decision
- **Vision cache (default, exact):** with the same picture and gaze, the retina's output from the third step on equals
  the second's (transient cells are exactly zero by then), so it is reused (`VISION_CACHE=0` turns it off). Choices,
  gaze and every firing rate bit-identical with it on or off (shape, key-door, motion). Vision 0.41 → 0.09 s per
  decision.
- **Decision bound (`DECIDE_EARLY`): stays opt-in.** Practised signal decisions still took ~19.5 of 20 look steps,
  and moving the critic's moment slowed chain learning (5-step chain with sleep replay, seed 0: day 8 0.62 vs 1.0 by
  day 3 without it).

## S2: skip work on quiet synapses
- **Lazy fast-weight decay (default in fast mode; `LAZY_DECAY=0` turns it off):** the decay is counted by `tick` and
  applied when the weights are next read or changed (the drive kernel scales by decay^k; plasticity, sleep, the
  climbing fibre and saving catch up first). Step equivalence unchanged; exact mode untouched.
- **Finding: the vision brain's dopamine signal never reaches zero.** The dopamine reaching plasticity sits at
  −0.16 (10th-90th percentile −0.22 to −0.08, never positive): the dopamine cells rest below their nominal
  baseline, so every synapse with eligibility gets a constant "worse than expected" signal on every step (the agent's
  own credit learning already corrects for this resting level, `da_rest`, but plasticity inside the brain does not).
- **Phasic dopamine (`DA_TONIC=1`, opt-in):** timed dopamine measured against the cells' running resting rate, with a
  0.03 dead zone, so most steps carry none and plasticity is skipped. Halves plasticity time. Its behaviour checks
  were stopped before finishing: not yet evaluated.
- Lazy eligibility traces: dropped (their inputs change every step).
- **Level of detail (`LOD_FRAC`, `LOD_REGIONS`, opt-in):** at 0.8 it halves the time, but by freezing PFC, ACC and
  cerebellum 97% of steps, BLA 87%, CA1/CA3 65-69%: unusable as is. Limited to the sensory areas
  (`LOD_REGIONS=A,V2,V4,IT,MT,TH,SC,AUD`) it saves ~9%; behaviour not yet evaluated.

## Speed (seconds per decision, CPU, 4 threads, quiet machine)
| | baseline | S1 (vision cache) | + lazy decay | + phasic dopamine | + sensory LOD 0.8 |
|---|---|---|---|---|---|
| today's brain (87k) | 1.48 | 1.15 | 1.12 | 1.06 | 0.97 |
| 200k-rest brain (269k) | 2.81 | 2.44 | 2.40 | 2.19 | 2.04 |
Defaults alone (cache + lazy decay): −24% / −15%. What remains is synaptic input (0.35 / 0.86 s) and the per-group
Python bookkeeping (0.45 / 0.75 s): S3.
