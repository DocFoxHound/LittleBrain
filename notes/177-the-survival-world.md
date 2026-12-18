# 177: The survival world: the crafting body in a generated world

*2026-12-18. Phase C of note 175.*

`prototype/minecraft/mc_survival.py`: `SurvivalWorld`, the crafting world's body, senses and motor programs played in the
generated world (`MC_SERVER_DIR=~/minecraft-survival-server`, note 176).
- **Each episode**: a seeded place within 300 blocks of the world's centre; a 13 x 13 arena levelled there for the
  lesson's pieces; the generated land beyond. The kit is given, the time set (day or night), health topped up.
- **Following the bot**: the block snapshot (32 x 16 x 32), the view and the planner's map are taken round the bot
  and taken again when it has walked 6 blocks from where they were.
- **Senses added**: health, hurt, night (the bridge now reports the time of day and death); hostile creatures (zombie,
  skeleton, creeper, spider) seen and within reach (clean for now, as the pig's were). The view draws creatures and the
  night's light (note 176). Lava and water are not ground to stand on in the planner's map.
- **Lessons**: "fetch" (a stone column 6 ahead, with nothing, a lava pool, a drop or water across the way; `unharmed`:
  a success only without losing health) and "zombie" (a zombie 6 away, at night; goal "survive": alive and unharmed at
  the end, or its rotten flesh).

First tries with the Phase B vision brain (learning off): the stone with nothing in the way, done in 11 steps (looked
round, walked up, mined); with a lava pool across the way, not done (not harmed either: it did not cross); a zombie at
night: alive and unharmed after 25 steps (the zombie did not come; the lesson needs it nearer).

Next: lessons for the curriculum in this world, and learning what harms (stepping into lava, a fall, a zombie's hit) so
that the planner keeps away from it.
