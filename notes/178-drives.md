# 178: Goals from needs: drives for surviving the night (backlog C7)

*2026-12-18. Phase C of note 175.*

Until now a goal was always given. To survive, the goal has to come from the situation, as hunger already led to eating
(note 144). With `DRIVES=1` and the lesson's goal "survive", the agent chooses its goal each step from its senses:
- a hostile creature within reach: fight it (goal: its drop, rotten flesh; the innate "want meat: attack" link carries
  over to "want rotten flesh: attack");
- hit by something not seen: turn to face it (an orienting reflex to pain);
- night, a hostile creature seen, or just hurt, and not two blocks up: get up two (goal elevation 2: pillaring, the
  climbing learned in Phase A);
- up out of reach, or night: stay and keep watch (small turns: wandering, it stepped off its pillar);
- hungry with food: eat;
- daytime with fewer than 6 blocks: gather cobblestone, to have blocks to climb with at night (from nothing: a tree, a
  pickaxe, then stone, the crafting learned in Phase A);
- else nothing.
These are innate drives; what the brain learns is how to meet each. `SurvivalWorld` (note 177) gained a "nightfall"
lesson (the evening just before dark, two zombies 8 away), a "wild" lesson (the generated land as it is, from nothing,
at a chosen time of day), the elevation measured from the ground it started on, and "survive" scored as alive at the
end (health comes back; the lowest it fell to is reported); the bridge reports the time of day, and the attack program
also takes creatures typed "hostile".

First tries (Phase B vision brain, learning off): a zombie at night 2/2 unharmed (it pillared up, and attacked when the
zombie came within reach); nightfall 3/3 alive (lowest health 3, 9 and 6: the zombies came before dark at first; the
drive now also climbs when a hostile is seen or when hurt).
