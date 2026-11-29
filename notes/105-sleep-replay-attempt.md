# 105: Learning in sleep: sequence replay, first attempt (plan phase 6) - not met

*2026-11-28. The bar: "on every seed, a night of replay improves the next day's success clearly more than an awake
rest".*

## Built
- **An episodic record** (`agent.episodes`): the last 400 turns in order, what was sensed, done and got, and
  where episodes ended.
- **`agent.sleep_replay(passes, gain, actor)`**: the day's episodes replayed from end to start (reverse replay after
  reward; Foster & Wilson 2006); each step's TD error (reward + γ × next value − this value) teaches the critic and,
  unless `actor=False` (`SLEEP_ACTOR=0`), the striatum's action values; the world model replays its places too.
  Called by hand at night (not part of the default sleep yet).

## Test: key-door (3-step chain), days of play with nights between (720p brains, TD on)
| accuracy day 1 → last day | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 6 days × 100 turns: sleep + replay (3 passes) | 0.28 → 0.48 | 0.24 → 0.56 | 0.47 → 0.62 |
| sleep as before (sensory reactivation + consolidation) | 0.28 → 0.37 | 0.24 → 0.61 | 0.47 → 0.69 |
| awake rest | 0.28 → 0.54 | 0.24 → 0.72 | 0.47 → 0.65 |
| sleep + replay into the critic only (10 passes) | 0.28 → 0.47 | 0.24 → 0.55 | 0.47 → 0.61 |
| 10 days × 30 turns: replay / strong replay / sleep / rest / critic only | 0.20 → 0.40 / 0.27 / 0.50 / 0.33 / 0.30 | 0.13 → 0.30 / 0.63 / 0.13 / 0.63 / 0.57 | 0.20 → 0.80 / 0.60 / 0.53 / 0.83 / 0.20 |
- After the first night, either kind of sleep helps day 2 on seeds 1 and 2 (+0.42, ~+0.20 vs rest +0.06, +0.15),
  but that is the old sleep's consolidation; replay adds nothing, and the rested brains catch up within a day or two.
  Short days are too noisy (±0.09) to separate anything.
- (The 720p brain learns key-door far better than in phase 1: 0.5-0.7 against ~0.4.)

## Why (seed 1, one night of replay)
The correct action's lead over the best other, per chain step: step 1 −0.087 → −0.082, **step 2 0.103 → 0.026**,
**step 3 0.063 → 0.163**. Replay strengthens the step next to the reward and weakens the one before it: the three
pictures share features, so "do X here" spreads to the other steps, where X is wrong. Replaying only into the critic
(the next day's dopamine then teaching the actions) did not help either.

## What would make it work
The state code the striatum learns on overlaps between situations; offline learning concentrates that interference.
A pattern-separated state code for the actor (like the critic's sparse code), or replay through the world model in
tasks that need planning, are the candidates.
