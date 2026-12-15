# 160: Phase A, the sixth run; carried things that are not used up; two test-setup bugs

*2026-12-15. Phase A of note 152.*

## The sixth full run (note 159's corrections from the start; 117 minutes)
Movement held (every terrain, climbing, navigation and bridging lesson 6/6-9/9 on the second pass); one resource
anywhere 12/12. **Skill suite: 8 of 11** (crafting tree from raw 0.92 passed; every recipe 0.84, mixed kits 0.75,
hungry with two pigs 0.67 below).

## Replays
- **Every recipe: a test bug.** The gap lesson's kit (no logs, 6 cobblestone) made planks and a furnace impossible; its
  mark (0.95) was out of reach. The suite's copy now has 4 logs and 9 cobblestone (the training lesson is unchanged).
  With it: 38/38.
- **Hungry with two pigs: a setup bug.** A fixed 2.5 s of the hunger effect sometimes used up only the saturation; the
  bar stayed full and eating could not work. Now it waits until the bar has dropped (up to 8 s).
- **Mixed kits: planks and sticks "needed a furnace held."** Every crafting lesson gives a furnace, and one stray failure
  (planks, with 6 logs in hand) made it a need; a wooden pickaxe from logs had no plan. **A thing carried and not used up
  is not a need** (a tool's part is its tier; an ingredient is used up). A need explained by one failure only, against a
  success without it, also waits for a second failure. The chain from 3 logs is planned now: planks, sticks, wooden
  pickaxe, a step to the stone, mine.
- **Looking round is not frustrating**: plan frustration no longer fires while the plan is a search (it had the brain
  crafting in the middle of looking for a pig).

Suite on the sixth run's brain with these (learning off): every recipe 1.00, but the crafting tree 0.71 and hungry with
pigs 0.17 (replayed: 2/2): a brain that learned under the old rules, read with the new ones. The seventh full run tests
them properly.
