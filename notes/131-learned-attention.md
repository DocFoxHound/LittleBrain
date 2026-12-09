# 131: Learned attention: the eye learns to find the gold; turning toward it is not learned yet

*2026-12-09/10. Owner's choice after note 130: learned (value-driven) attention.*

## What was built (all opt-in: `SACCADE_READ=learned GAZE_CODE=1`)
- **A learned target template** (`Retina._learned_priority`, `brain.attn_template`): features per place on a 40 × 24
  grid are signed red-green, blue-yellow and brightness from the cones (yellow is a real signal, unlike the blue-ON
  cells); the priority is 0.3 × bottom-up salience (note 130) + how well each place matches the template; the eye /
  attention picks a place by a softmax (`ATTN_TAU` 0.08, so it still explores). Value-driven attention (Anderson et
  al. 2011); the attentional template (Desimone & Duncan 1995).
- **Learning** (`agent.finish_turn`): after a better-than-expected outcome the template moves toward the features of
  what was reached (a reward is credited to the region straight ahead, low in the view, where the object being
  reached is: as an animal learns what its food looks like), otherwise toward the attended place; worse-than-expected
  outcomes do not teach it (`ATTN_NEG=1` restores that: it erased what rare rewards taught).
- **Covert attention**: attention moves to the chosen place whether or not the eye follows (the learned gaze gate
  often holds the eye still); the attended features are kept at that moment (the rest steps' blank frames used to
  overwrite them).
- **The orienting signal** (`GAZE_CODE=1`): where attention went (7 Gaussian bins across the view, plus "none") as
  its own striatal territory.
- `mc_play.py`: `MC_CURRICULUM=n:angle` (the first n episodes with the gold within that angle), attention-on-gold and
  template logged; stopping a run stops its server.

## Results (one run each; game seed 1; 100° view, 45° turns, planner off)
| | reached | in view / side / behind | attention on visible gold | template (red-green, blue-yellow, bright) |
|---|---|---|---|---|
| random play | 0.34 | 0.60 / 0.39 / 0.09 | | |
| brain, no learned attention | 0.29 | 0.68 / 0.17 / 0.06 | | |
| learned attention, all outcomes teach | 0.28 | 0.60 / 0.13 / 0.12 | 0.01-0.12 | ~0 (never formed) |
| **rewards teach + 20 easy episodes first** | easy 0.75; then **0.20** (random ~0.32) | 0.37 / 0.07 / 0.15 | **0.44** | −0.81 after 20 → **[0.19, −4.9, −0.90]** |
Offline, a yellow template moves the eye onto the gold's side 0.76-0.80 (none: 0.49-0.58).

## Reading
The eye now finds the gold (attention on it 0.44, from ~0.05); the brain does not yet turn toward where attention goes:
the orienting signal must be learned (attention left → turn left), a long credit chain, not learned in 60 episodes.
