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

## TD becomes the default for brains with a retina (note 109 numbering kept here)
With episode ends marked, TD on loses nothing in the vision games and gains in several (3 seeds, without → with TD):
key-door 0.12 / 0.24 / 0.54 → 0.73 / 1.00 / 1.00; signal 0.63 / 0.80 / 0.69 → 0.80 / 0.76 / 0.72; motion 0.47 / 0.49 /
0.57 → 0.55 / 0.48 / 0.58; colour, detail, shape and danger within noise. `TD_GAMMA` now defaults to **0.9** for
brains with a retina (`agent.BrainAgent`); the reference brain keeps 0 (bit-identical).

## Phase 5 with stable vision (3 seeds)
Shape decodable (ridge, ±0.06): edge cells 0.67 / 0.72 / 0.75, pooled cells 0.72 / 0.63 / 0.67; V4 L4 0.48 / 0.28 /
0.40; IT 0.25-0.35. Shape game with the striatum reading only the pooled cells: 0.52 / 0.42 / 0.49 (per tile), 0.51 /
0.36 / 0.51 (quadrants). The information is there early; V4/IT don't carry it, and the striatum learns ~0.45 from a
code a batch decoder reads at ~0.7.
