# 109: Reward-shaped category cells for phase 5 (opt-in)

*2026-11-29. Owner's choice after note 108: let IT learn categories from reward. 720p brains, eye movements off, TD on.*

## What was added (`IT_CATEGORY=1`, off by default)
- **Category cells** (`striatal_projection.category_cells`, 32 by default, `IT_CATEGORY_CELLS`): IT-like cells reading
  the pooled edge cells (V4.P), each driven by learned weights through a sigmoid. They are their own striatal
  territory, so the striatum learns how far to trust them.
- **Learning** (`category_learn`): attention-gated reinforcement learning (AGREL; Roelfsema & van Ooyen 2005): the
  weights change by the dopamine error × the feedback from the chosen action's striatal weights × h(1-h), on the
  look-averaged input. Rate `IT_CATEGORY_LR` (0.5 default; 1.0 used below).
- **Gain control**: each cell's drive is divided by its running spread, and the output is normalised to the size of
  the other sources. Without this the cells sat within 0.03 of half-on, neither learned nor were trusted (seed 2:
  trust 0.37, alone 0.51 correct). With it: swing 0.28, trust 3.04 (the most trusted territory), alone 0.76 correct.
- **Sharper arbitration** (`TRUST_POWER`, default 1): territory trust is raised to this power before normalising, so
  a clearly more reliable territory dominates the vote rather than being averaged in (Daw, Niv & Dayan 2005).

## Results: shape game, mean of the last 300 turns (bar 0.6 on every seed)
| setting | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| no category cells (note 108, 1,200 turns, last reading) | 0.36 | 0.54 | 0.54 |
| 32 cells, 1,500 turns | 0.55 | 0.59 | 0.55 |
| 64 cells, 1,500 turns | 0.54 | 0.57 | 0.53 |
| 32 cells, trust power 2, 1,200 turns | **0.59** | **0.58** | **0.63** |
| 32 cells, trust power 3, 1,200 turns | 0.54 | 0.61 | 0.59 |
Colour with category cells: 0.43 / 0.47 / 0.50 (without 0.46 / 0.44 / 0.48): unaffected.

## Reading
- The gain is real (+0.05 to +0.2 per seed) but phase 5 stays **nearly met**: 0.58-0.63 against 0.6 on every seed,
  within single-run noise (±0.05) of the bar.
- Most of the gain came from the gain control making the cells' (initially random) projections usable, not from
  the reward learning: shape decodability from the cells went 0.73 → 0.75 over 600 turns. The learning rule adds
  little so far; a stronger tag (e.g. feedback from the action-value difference rather than the chosen action's
  weights) is the next thing to try.
- More cells do not help; capacity is not the limit.
- Kept opt-in: not yet a 3-seed win at the bar. Reference brain bit-identical; all tests pass.
