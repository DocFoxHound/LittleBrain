# 127: Minecraft eyes (our own GPU renderer) and the first task

*2026-12-08/09. Owner's choice after note 126: draw the bot's view ourselves on the GPU.*

## The eyes: `prototype/minecraft/render.py`
A ray-caster on the GPU (CuPy kernel): one ray per pixel steps through the block grid around the bot (Amanatides &
Woo); the first solid block's face is textured with Minecraft's own textures (from Mojang's official 26.1 client,
checksum verified, extracted to `~/.cache/littlebrain-mc/26.1/`, never committed), shaded by face direction, faded
into a sky gradient with distance; leaves are see-through where their texture is; grass and leaves take the plains
colours from the game's colour maps; past the grid a flat ground plane runs to the horizon. 320 × 180 in **0.3 ms**.
Mineflayer's yaw convention checked: yaw 0 faces north (−z), −π/2 faces east. Mobs and items not drawn yet.

## The bridge
`bridge.js` (one Mineflayer bot, JSON lines on stdin/stdout: blocks around the bot, state with block changes, timed
actions) and `bot.py` (its Python side). Pillow added to requirements.txt (reading textures).

## The first task: `mc_games.ReachGold`
A walled room 16 × 16 (blue wool north, red east, white south, lime west); the bot starts at the centre facing a
random way, a gold block 2-5 blocks away; reach it (within 1.6 blocks) for +1, 40 steps at most. Actions: forward,
turn left / right (22.5°), jump forward. The brain sees the rendered view and feels its turns and steps
(`obs.motion`, for the head-direction and grid cells). `mc_play.py <brain> <episodes>` plays it.

## First run (today's default brain, one run, 60 episodes)
Reached the gold 0.1 / 0.1 / 0.0 / 0.0 / 0.0 / 0.1 per 10 episodes (~5%); random play ~1 in 6. ~0.8 s per step
(game ~0.2 s + brain ~0.4 s + bridge). **Not learning.** Likely causes: the world model's place-based planner (on,
since the bot reports self-motion; weight 20) steers toward where reward was, but the gold moves every episode; the
reward comes only after a 5-15 step approach; the gold often starts out of view.
