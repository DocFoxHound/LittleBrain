# 107: Learning in sleep works once vision is stable (plan phase 6)

*2026-11-29. Note 105's sleep test rerun after note 106 (eye movements off by default: the same picture now gives the
same input).*

## Results (key-door, 8 days × 40 turns, 720p brains, TD on; accuracy per day)
| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| **sleep + replay into the critic** | 0.07, **0.57, 0.80, 0.97**, 0.90, 0.95, 0.82, 0.95 | 0.57, 1.00, 0.95, 1.00 … | 0.30, 0.38, **0.80, 1.00**, 1.00, 0.95, 1.00, 0.97 |
| awake rest | 0.07, 0.07, 0.40, 0.38, 0.60, 0.80, 0.78, 0.75 | 0.57, 1.00, 0.95, 1.00 … | 0.30, 0.25, 0.45, 1.00 … |
| sleep as before (no sequence replay) | 0.07, 0.33, 0.25, 0.35, 0.35, 0.62, 0.68, 0.75 | 0.57, 0.95, 0.97 … | 0.30, 0.28, 0.20, 0.82, 1.00 … |
| sleep + replay into critic and actions | 0.07, 0.07, 0.57, 0.82, 0.85, 0.90, 1.00, 1.00 | 0.57, 1.00 … | 0.30, 0.23, 0.47, 0.70, 0.55, 0.62, 0.70, 0.70 |
Days 2-4 averaged: critic replay 0.78 / 0.98 / 0.73 vs awake rest 0.28 / 0.98 / 0.57.
- **A night of replay into the critic speeds learning clearly more than an awake rest** on seeds 0 and 2; on seed 1
  every condition reaches 1.00 by day 2 (no room to show it).
- Replaying into the action values too helps less (the interference of note 105); the old sleep alone is no better
  than rest.
- Why critic-only works: the night sharpens how good each situation is judged to be; the next day's dopamine at each
  step (the TD error, note 80) then teaches the actions faster, with no replay interference.

## Built
`SLEEP_REPLAY=critic` (opt-in; `full` = critic and actions): the brain's regular sleep (every 64 turns in brains
with a septum) also replays the day's episodes in reverse into the critic (`agent.sleep_replay`, 10 passes). The
episodic record is cleared each night.

## Phase 6 against its bar
"On every seed, a night of replay improves the next day's success clearly more than an awake rest": **met on the two
seeds where it can show** (seed 1 at ceiling). A harder task, or more seeds, would settle the third.
