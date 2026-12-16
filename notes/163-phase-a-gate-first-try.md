# 163: The Phase A gate, first try: 11/11, 9/11, 6/11; climbing by watching; following up a hit

*2026-12-15. Phase A of note 152: the gate is the skill suite at its marks on three seeds.*

## The ninth run (seed 1): 11 of 11
With note 162's goal-first fix: crafting tree 38/38, every recipe 38/38, mixed kits 19/20, scattered 20/20, hungry with
two pigs 5/6, step, pit, trench 6/6, up two 8/8, round a wall 6/6, bridging 8/8. Run 101 minutes. Brain kept:
`~/littlebrain-brains/minecraft-phaseA-seed1-2026-12-15.brain` (with its `.suite.md`).

## Seeds 2 and 3 (same code; suite seeds 102, 103)
| skill | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| crafting tree from raw | 1.00 | 0.97 | 0.66 |
| every recipe | 1.00 | 1.00 | 1.00 |
| mixed kits | 0.95 | 0.80 | 0.55 |
| all four scattered | 1.00 | 0.90 | 0.85 |
| hungry, two pigs | 0.83 | 0.50 | 0.67 |
| step / pit / trench | 1.00 each | 1.00 each | 1.00 each |
| up two on flat ground | 1.00 | 1.00 | **0.00** |
| round a wall | 1.00 | 1.00 | 0.83 |
| bridging | 1.00 | 1.00 | 1.00 |
| **at the mark** | **11** | **9** | **6** |

Not passed. The skills that are learned by stumbling on something vary by seed.

## Causes and corrections
- **Seed 3 never climbed with blocks** (0 in every climbing lesson, both passes): it never placed a block as a step or
  pillared up successfully, so no move for building up was learned and the spatial planner could not climb. Two
  demonstration lessons now come before the climbing lessons, as for bridging (note 150): "watching a block placed and
  climbed" and "watching pillaring up".
- **Jumping up "needed a stone pickaxe"** (note 161's tool tiers): tool tiers are now needs only of actions on the thing
  in front (mining, fighting).
- **A hit pig runs** and the fight program stopped when it left reach; the brain chased it to where it had been. The
  fight now follows up (`MC_FIGHT_FOLLOW=1`): with the hit animal 3-7 blocks off, turn to it and step after it, and hit
  again. Seed 2's brain, hungry with two pigs: 3/6 → 4/6, most kills now one attack; the failures never reached a pig
  (finding animals that wander is the weakness left).

Next: the gate again, all three seeds.
