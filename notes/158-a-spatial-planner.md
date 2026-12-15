# 158: A spatial planner: planning moves over a map of the place (backlog C5)

*2026-12-15. Phase A of note 152; C5 moved ahead (note 157: the Phase A gate cannot be met by planning over facts).*

## What it is
`prototype/brain/space_plan.py`: a search over where the body stands (cell, height) and the blocks it has placed, with
moves as a body schema: **walk, drop (one or two), step up, jump a one-wide gap, bridge (place a block in a gap, then
step on), build a step (place a block ahead, then jump onto it), pillar up**. A change of direction costs a turn (from
the way it faces now, so re-planning each step keeps a straight line). Goals: a thing within reach and faced (`front_`),
or n blocks higher (`elevation`). It returns steps; the first action is taken (a turn first if not facing the way), and
it plans again next step.

- **The map is a stand-in** (`MC_SPACE=1`): the world sends the room's solid cells, the body's position and facing, the
  blocks carried, and where each kind of thing was last seen (the memory of places). Vision and memory should build it
  (Phase B). `spatial.py` remains the brain's sense of heading and position (grid cells).
- **The moves are learned** (`RULE_SPACE=1`, in `rules.py`): a move is usable once its rule has worked at least twice
  (jump up: step up and gap jump; placing at an edge clears the way: bridge; placing makes a step: build a step;
  pillar up), and costs its expected number of tries, counted where the planner would use it (place needs the map
  checks, such as a gap for a bridge, are kept; one it does not check, such as the wall pillaring "needed", is not, so
  failures elsewhere count). Walking and dropping are innate.
- The rule planner hands it "get this in reach" and "get up n" (before its own search); everything else (crafting,
  mining, eating) is planned as before. The map and action names are passed per step outside the saved model.

## Results (the fourth Phase A run's brain, learning off)
First tries in the game: up two on flat ground 3/3 ("pillar up, pillar up"), a wide trench 3/3 ("forward, place block,
forward, place block, forward, mine"), a step 2/2, round a wall 2/2.

| skill (suite, seed 100) | before | with the spatial planner |
|---|---|---|
| crafting tree from raw | 0.74 | 0.74 |
| every recipe | 0.79 | 0.82 |
| mixed kits | 0.65 | 0.65 |
| all four scattered | 0.75 | **1.00** |
| hungry, two pigs | 0.33 | 0.67 |
| a step / a pit | 1.00, 1.00 | 1.00, 1.00 |
| a trench | 0.33 | **1.00** |
| up two on flat ground | 0.50 | 0.62 |
| round a wall | 1.00 | 1.00 |
| a wide trench (bridging) | 0.38 | **1.00** |
| **at their mark** | **3 of 11** | **6 of 11** |

Left below the mark: crafting (tree, every recipe, mixed kits), hunting moving pigs, climbing up two. Next: those, then
a full Phase A run with the spatial planner on from the start.
