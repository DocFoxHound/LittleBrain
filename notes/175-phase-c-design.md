# 175: Phase C, the design: survival in a real world

*2026-12-18. Phase C of note 152 (Phase B: note 174).*

Goal (note 152 section 7): survive the first nights in a generated survival world, from nothing. The gate: three nights
in a generated world, 2 of 3 seeds. Everything so far has happened in a 17 x 17 walled room at noon with no hostile mobs.

## What is needed, in order
1. **A generated world** beside the training room: a second local server folder (`MC_SERVER_DIR`) with
   `level-type=normal` and a fixed seed per lesson (the training room stays as it is, for the skill suite). The bot's
   block grid (`grid`, radius 12) already follows the bot; the spatial planner's map is built from it (the room's
   bounds become the grid's).
2. **The renderer**: water and lava (see-through, tinted), mobs as boxes in their colours (zombie, skeleton, creeper,
   spider; pig, cow, sheep), dropped items as small cubes, and night (the sky and the light by the time of day).
3. **Senses**: health (a body sense, like hunger), the light level and time of day, hostile mobs seen and within reach
   (like the pig, by the brain's own recognition of patches, note 169), falling and burning.
4. **Lessons, backward-chained** (each focused first, then mixed): step back from a drop; keep off lava; get out of
   water; flee a zombie; fight a zombie with a sword (the fight program, note 163); keep away from a creeper; build a
   shelter (3 x 3, a door) before dark; place torches; get wool and make a bed; sleep; a whole first night.
5. **Corrections expected** (note 152's backlog): C4 (chance: fights, mobs moving), C5 (a shelter is a spatial plan:
   the spatial planner gets a "build this" goal), C7 (night as a need: goals chosen from needs).

## First step
The generated world and the renderer: set up the second server, generate the world, place the bot, and look at what it
sees (frames), then draw water, lava, mobs and night.
