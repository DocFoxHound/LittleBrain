# 176: Phase C, first step: a generated world, and what the brain's eye draws there

*2026-12-18. Phase C of note 175.*

- **A second local server** (`~/minecraft-survival-server`, chosen with `MC_SERVER_DIR`): the same server files, a
  generated world (`level-type=normal`, seed 20261218, easy, structures on), local only and offline like the training
  server; the training room stays as it was for the skill suite. Only one server runs at a time. The world spawns the
  bot in plains beside snowy hills (stone, dirt, grass, snow, coal, iron and copper ore within 16 blocks).
- **The renderer** (`render.py`): the snow block's texture is "snow" (it showed magenta); water (tinted with the plains
  water colour) and lava are drawn with `MC_DRAW_FLUIDS=1`; **creatures are drawn** as boxes of their colours (zombie,
  skeleton, creeper, spider, pig, cow, sheep, chicken), stamped into the block grid each frame from the bot's list of
  entities (`draw(..., entities=...)`); **night**: `draw(..., light=...)` darkens the view (the sky and the land; torches
  and the moon come later). Callers pass no entities or light yet, so nothing so far changes.
- A note on the face table: stacking the creature rows made it 64-bit, which the drawing kernel reads as 32-bit (every
  block took the grass texture); it is kept 32-bit.

Next (note 175): a survival world class (no room built; placed in the generated world, time of day, mobs), senses for
health, light and mobs, and the first lessons (a drop, lava, water, a zombie).
