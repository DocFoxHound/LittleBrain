# 103: Does the 720p eye see finer detail? (vision size, part 2)

*2026-11-28. After note 101's schema; the owner asked for a test that can show what a sharper eye buys, before
making 720p the default.*

## The size sweep on today's games (seed 0; after fixing the edge cells' scale, note 102)
| | neurons | shape decodable: edges / pooled / V4 | shape game | colour game |
|---|---|---|---|---|
| today (retina 32) | 33,152 | 0.68 / 0.75 / 0.42 | 0.54 | 0.45 |
| 720p target, ×1 | 57,984 | 0.67 / 0.73 / 0.48 | 0.51 | 0.40 |
| 720p target, ×2 | 97,984 | 0.72 / 0.65 / 0.45 | 0.48 | 0.47 |
| retina 128, ×2 | 69,760 | **0.78 / 0.85 / 0.55** | 0.47 | 0.46 |
A sharper retina gives a richer code; doubling the visual cortex buys nothing measurable; the games (64×64
pictures with large objects) can't show either. `VISION_CELLS` stays at 1.

## The detail test (`games/detail_games.py`, DetailGame)
A real 1280×720 frame with one 24-px icon near the centre of view: horizontal, vertical or diagonal stripes (~5 px
period) or a checkerboard, all of the same mean colour and brightness, so only fine detail tells them apart. At the
centre of gaze today's LGN cells are ~10 px apart (can't resolve 5 px stripes); the 720p eye's ~2.5 px. The 720p
eye also gets the finer edge scale (now for any retina above 32).

## Results (3 seeds)
| | game (400 turns; chance 0.25) | relays | V1 L4 / L2/3 | V2 / V4 | edges | fine edges |
|---|---|---|---|---|---|---|
| today's eye | 0.29 / 0.26 / 0.26 | 0.18-0.33 | 0.18-0.25 / 0.27-0.32 | 0.20-0.28 / 0.22-0.30 | 0.25-0.45 | - |
| **720p eye** | **0.38 / 0.37 / 0.38** | 0.22-0.42 | 0.23-0.37 / 0.23-0.32 | 0.22-0.35 / 0.30-0.32 | **0.48-0.50** | **0.50-0.53** |
(decodability: ridge, 60 trials, ±0.06.)
- **The 720p eye sees the detail and learns the game above chance on every seed (+0.10); today's eye is at chance.**
- Much of the detail is lost on the way up through V1 and V2 (the learned cortex again, as for shape).
