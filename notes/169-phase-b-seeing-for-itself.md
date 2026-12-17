# 169: Phase B, first steps: the brain sees for itself where things are (8 of 11 with vision)

*2026-12-16. Phase B of note 152 (note 168's order of work).*

## The baseline that was not one
With the learned "seen ahead" and ground readouts in place of the clean senses, the suite gave 8 of 11, but the seen
readout said 0.5 to everything: with routes on, the facts list more kinds that can be seen (a furnace, a table, a pig)
than the readout knew, and the agent replaced it with an untrained one. Fixed (a trained readout is kept and used for
the kinds it knows). More important: finding still worked, because the spatial planner (note 158) steers by the
**memory of places, which the world filled from its clean sight** (which also sees through walls). Seeing "stone
somewhere ahead" was no longer what mattered; seeing **where** it is was.

## Recognition from the brain's visual areas: not yet (C9/C10)
Each of the 4,200 stored views was shown to a frozen Phase A brain and the pooled activity of its visual areas (IT, V4,
MT, V2, the pooled edge cells, thalamus: 832 numbers) read out (`prototype/minecraft/view_cortex_features.py`). Seen
ahead, held-out views, right when there: hand-made features 0.46-0.89, the visual areas 0.33-0.56, both together no better
than the hand-made ones. Object identity is lost on the way up (as for shape, notes 89-90). The hand-made features stand
in for a better visual cortex; C9/C10 stays a research item.

## Seeing where things are
1. **By region** (left, middle, right of the view, with the depth of the nearest thing in each): recognition 0.77-0.92
   right when there, 0.93-0.97 when not; but the memory took the nearest thing in the region where stone was recognised,
   which was the step, the pit wall or the wall in front of it. Suite 5 of 11 (step, pit, wall 0/6).
2. **Attending to each thing in view** (`MC_SIGHT=1`, `VISION_SIGHT=patch`): the world gives the visible solid cells in
   the picture (not the floor), nearest first, with where each shows and how far it is (a stand-in for depth), not what
   they are. The brain recognises each from a patch of its view around it (`seeing.patch_features`, a block across) with
   one readout for all kinds (`brain.sight_readout`, learned from 24,000 labelled patches of 3,000 views:
   `collect_sight_patches.py`): held out, 0.99-1.00 right when there, 0.95-1.00 when not. From it: seen (recognised
   anywhere in view), within reach (recognised within 4.5 blocks), and **its own memory of where each kind is** (the
   nearest recognised), which the spatial planner now steers by; the routes and remembered directions for these kinds
   from the world's clean memory are dropped.
3. Corrections found by replay: **forget only after three looks** (one look from the crouch at a trench's edge missed
   the stone, and it was forgotten mid-bridge); **look round, then go elsewhere** (after a full turn with nothing seen,
   a jump forward: from inside a pit the walls hide the stone the clean sense saw through); **only what is in the
   picture** (the bridging placement left the eye looking straight down, and the stone, out of view, was "seen" and
   missed), and the bridging motor program now looks ahead again.

## The suite with the brain's own vision (seed-1 Phase A brain, learning off)
| skill | clean senses | vision by region | attending to each thing | with the corrections |
|---|---|---|---|---|
| crafting tree | 1.00 | 0.95 | 0.95 | 0.95 |
| every recipe | 0.95 | 1.00 | 0.95 | 0.95 |
| mixed kits | 0.85 | 0.45 | 0.70 | 0.60 |
| all four scattered | 0.95 | 0.50 | 1.00 | 0.90 |
| hungry, two pigs | 0.67-0.83 | 0.83 | 0.83 | 0.67 |
| step / pit / trench | 1.00 each | 0, 0, 1.00 | 1.00, 0, 1.00 | 1.00, 1.00, 0.83 |
| up two | 1.00 | 1.00 | 1.00 | 1.00 |
| round a wall | 1.00 | 0 | 1.00 | 1.00 |
| bridging | 1.00 | 0.38 | 0 | 1.00 |
| **at the mark** | **10** | **5** | **7** | **8** |
Every movement skill passes with the brain's own vision. Below: every recipe (the same wooden sword as with clean
senses), the pigs (Phase A's leftover), and mixed kits (0.85 → 0.60: vision costs something there; next).
Stand-ins left: depth and where things show (the visible cells), the map of the room, the ground readout's features.
