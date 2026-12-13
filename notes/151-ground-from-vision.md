# 151: The ground ahead learned from vision; "in reach" not yet; recognition does not carry over to new scenes

*2026-12-14. Owner: "go with your order" (third: more senses learned from vision).*

## Built
`seeing.ground_features` (the lower middle of the view, a finer 3 x 3 grid: histograms of the opponent signals,
brightness spread, edges) and `view_features` (with the middle of the view, 252 features); a ground readout
(`brain.ground_readout`, saved; `VISION_GROUND=use` replaces `way_clear`, `step_ahead`, `wall_ahead`, `drop_ahead`
before planning; the episode log has `ground_seeing`). A looking phase: 2100 labelled views among scattered resources
and terrain (steps, walls, trenches, wide trenches, pits, flat).

## Held-out views (last 15 of 60 episodes)
| fact | right when true | right when not |
|---|---|---|
| way clear | 0.92 | 0.85 |
| step ahead | 0.98 | 0.99 |
| wall ahead | 0.90 | 0.97 |
| drop ahead | 0.88 | 0.95 |
| log / stone / iron ore in reach | 0.83 / 0.50 / 0.63 | 0.96 / 0.90 / 0.90 |
"In reach" needs a judgement of distance the features barely carry: it stays a clean sense.

## In play (the bridging brain of note 150, finding and terrain lessons; clean senses vs its own vision for the ground
and for "seen ahead")
| lesson | clean | own vision | learned ground right | learned "seen" right when there |
|---|---|---|---|---|
| stone straight ahead | 2/6 | 2/6 | 0.99 | 0.84 |
| stone anywhere | 2/6 | 0/6 | 1.00 | 0.83 |
| one resource anywhere | 12/12 | 11/12 | 1.00 | 0.90 |
| all four scattered | 20/20 | 14/20 | 1.00 | 0.89 |
| a step / pit / trench / wall / any | 5, 6, 5, 3 /6, 10/12 | 0, 0, 0, 1 /6, 0/12 | 0.92-1.00 | **0.00** |
- The learned ground sense is right 92-100% of the time in play.
- The learned "seen ahead" (note 149, trained on resources on open ground) does not carry over: behind plank steps and
  walls it never recognised the stone, so the terrain lessons failed with it. It needs views of varied scenes.
- In the clean run the stone lessons fell to 2/6 with this (bridging) brain (6/6 with the navigation brain): a new
  regression, not yet looked into.
Brain kept: `~/littlebrain-brains/minecraft-bridging-with-vision-2026-12-14.brain`.
