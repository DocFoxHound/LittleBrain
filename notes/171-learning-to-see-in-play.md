# 171: Learning to see in play, from what mining gives (safe, but too few examples yet)

*2026-12-17. Phase B of note 152, step 4.*

`VISION_SIGHT_LEARN=1` (with `VISION_SIGHT=patch`, learning on): the brain keeps the patch of the thing it faces within
reach (the visible thing nearest the middle of the view); when a "mine" then gives cobblestone, coal, raw iron or a log,
and that thing is gone from view (it is the one that broke), the patch was stone, coal ore, iron ore or a log, and the
recognition readout learns from it. No teacher: what a thing is, is what it gives.

Test: a weak readout (455 of the 24,000 labelled patches: logs, stone, coal 0.95-1.00 right, iron ore 0.59 when there),
then the tool and finding lessons (29 minutes) with learning in play, scored on the same held-out patches.
| | iron ore there / not | coal ore there / not | examples learned in play |
|---|---|---|---|
| before | 0.59 / 0.99 | 1.00 / 0.99 | |
| first version (the nearest thing near the middle) | 0.44 / 1.00 | 1.00 / **0.79** | 41 |
| the thing nearest the middle, only if it broke | 0.59 / 0.99 | 1.00 / 0.99 | 29 |
The first version taught wrong labels (a neighbour of the block mined); the second does no harm but learns too little:
a readout that cannot see iron seldom leads to iron, so iron is seldom mined (iron lessons 5/12). Learning in play
needs exploring things not yet recognised (mining what is unknown); left opt-in. The readout learned from labelled
views (note 169, 0.99) stays the brain's recognition for now.
