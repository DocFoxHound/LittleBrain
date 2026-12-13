# 144: Food and hunger: hunting, cooking and eating, planned from learned rules

*2026-12-13. Owner: "We should learn food and hunger, but right after that I want to work on movement".*

## The world (`mc_craft.py`)
- Hunger: the game's food bar (survival mode, easy difficulty, no natural mob spawning); `hungry` lessons drain it
  to 0 with a strong hunger effect before the episode. Facts: `food_level`, `hungry` (not full: eating only works
  then; before it, failed eating with a full bar was blamed on the food not being cooked), `food_carried` (any food,
  one need for eating), `sword_tier`.
- Pigs (`animals`), standing still (`still`) or free; `front_pig` (within 3.5, 40°) and `seen_pig` (12, 25°) from the
  animals the bridge now reports. **Attack is a fight** as a motor program: the best sword held, hitting the animal
  in front until it dies or is out of reach, its drop collected (a pig takes 2-3 hits: single hits made the outcome
  look like chance, and the rules took junk needs). Eat chooses the most filling food carried. Smelt also cooks pork.
- Goals: `porkchop`, `cooked_porkchop`, and `food_level` (fed: the bar rose).
- Innate links between a need and an action (`goal_actions`, with RULE_GOAL_TRY): hungry, eat; wanting meat,
  attack; wanting it cooked (or iron), smelt (as "want an axe, craft an axe"): tried first when there is no plan.
- Tried and set aside: needs by a necessity test (`RULE_NEEDS=necessary`: what the action never worked without,
  chosen one at a time); it dropped junk but lost real needs whose counter-examples had left the memory.

## Results (`MC_LESSONS=food`, from the finding brain of note 143; one run)
| lesson | made | steps |
|---|---|---|
| hungry, food carried | 6/6 | 1 |
| a pig in reach, a sword | 6/6 | 1.2 |
| a pig anywhere, a sword | 6/6 | 9.3 (turn, walk, fight) |
| cook pork | 5/5 | 1.6 |
| hungry, a pig standing anywhere | 4/6 | 11 |
| **hungry, two pigs walking about** | **6/6** | 16 |
33 of 35 (the first run, before the innate links and the fight: 4 of 35). Learned: pork ← attack, a pig in front;
fed ← eat, hungry and food carried; cooked ← smelt, raw pork and coal; a pig in reach ← walk, a pig seen ahead. The
plan when hungry: turn until a pig is seen, walk to it, fight, eat. Brain kept:
`~/littlebrain-brains/minecraft-food-2026-12-13.brain`.

Left: cooking after walking away from the furnace (no way back is known); obstacles are not walked around.
