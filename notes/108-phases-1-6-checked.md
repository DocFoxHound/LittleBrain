# 108: Checking phases 1, 5 and 6 against their bars (stable vision)

*2026-11-29. Owner's request: make sure phases 1, 5 and 6 work. 720p brains, eye movements off (note 106).*

## Phase 1: credit across steps - **met**
| key-door (3-step chain), last 100 of 600 turns | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| TD on (γ 0.9) | **0.73** | **1.00** | **1.00** |
| TD off | 0.12 | 0.24 | 0.54 |
| learning off | 0.21 | 0.17 | 0.23 |
Dopamine moves earlier in the chain with training (early → late):
| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| value of step 1 (the chain's start) | 0.06 → 0.71 | 0.53 → 0.81 | 0.29 → 0.81 |
| cue dopamine at step 1 | 0.26 → 0.85 | 0.70 → 0.96 | 0.64 → 1.01 |
| outcome dopamine at the reward (when right) | +0.45 → 0.00 | +0.08 → 0.00 | +0.23 → 0.00 |
The predicted reward stops driving a burst and the response moves to the start (Schultz et al. 1997).

**A regression found and fixed**: with TD on, the danger game got worse (hurt 0.64 / 0.44 / 0.53 vs 0.15 / 0.16 /
0.20 without TD). Single-trial games (signal, danger, colour, motion, shape, peripheral, detail) never marked episode
ends, so TD carried value from one unrelated trial into the next (note 80's warning). They now set `info["done"]`
each turn (how they reset is unchanged; brains without TD unaffected; reference bit-identical). With TD: danger hurt
0.16 / 0.11 / 0.18, fed 0.80 / 0.84 / 0.67 (no TD 0.73 / 0.84 / 0.90); signal **0.80 / 0.76 / 0.72** (no TD 0.63 /
0.80 / 0.69).

## Phase 6: learning in sleep - **met where it can show**
5-step chain (8 days × 40 turns), critic replay vs awake rest:
| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| sleep + critic replay, days 1-4 | 0.30, 0.95, 0.97, 0.97 | 0.15, **0.80, 0.95, 0.95** | 0.40, 0.97, 0.97, 0.95 |
| awake rest | 0.30, 0.95, 0.97, 0.97 | 0.15, 0.53, 0.60, 0.82 | 0.40, 1.00, 0.93, 0.97 |
With the 3-step chain (note 107: seeds 0 and 2 helped, seed 1 at ceiling), **every seed shows a clear sleep benefit
in a task where it has room to**.

## Phase 5: objects anywhere - **not met**
Shape game, 1,200 turns, seed 0 / 1 / 2: pooled cells read per tile 0.36 / 0.54 / 0.54; by quadrant 0.43 / 0.60 /
0.52 (bar 0.6 on every seed). Learning curves flat from turn 300.
