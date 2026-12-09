# 132: An innate orienting reflex: the brain now finds the gold better than chance

*2026-12-09. Owner's choice after note 131: build the turn-toward-it response in, as animals have it from birth.*

## The reflex (`ORIENT=1`, opt-in; `ORIENT_GAIN` 0.3, `ORIENT_MARGIN` 0.12)
When attention (note 131) lands on a place off to one side (more than 12% of the view from the centre) that matches
the learned template, the "turn" action toward that side gets a bonus on the basal ganglia's release, scaled by how
well the place matches (`Retina.attn_match`, 0 while there is no template). The colliculus driving head and body
orienting; the learned action values can still override it. The game tells the agent which actions turn left and
right (`agent.orient_actions`, set in `mc_play.py`).

## Result (one run; game seed 1; 100° view, 45° turns, planner off; 20 easy episodes, then 60 with the gold anywhere)
| gold anywhere (60 episodes) | without the reflex (note 131) | **with the reflex** | random play (episodes 21-80) |
|---|---|---|---|
| reached | 0.20 | **0.42** | ~0.32 |
| starting in view | 0.37 | **0.63** | ~0.53 |
| to the side | 0.07 | **0.33** | ~0.47 |
| behind | 0.15 | **0.31** | ~0.08 |
| steps per episode | 33.3 | **26.9** | |
Easy phase 0.85 (was 0.75). Attention on visible gold 0.27 (0.44 before: turning moves the gold, and the reflex
centres it). First 30 of the 60: ~0.53, last 30: 0.30 (one run: noise or decay not settled). Side starts still below
random (the gold only part-visible at the edge of the view).

First time the brain beats random play on this task; most of all with the gold behind (~4× random).
