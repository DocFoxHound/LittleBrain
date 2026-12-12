# 139: Where the time goes, and a faster sandbox and sleep

*2026-12-12. Owner: "Is there any way we can accelerate the experiments ...?"; then "add the timer and see where we
can speed this up".*

## A timer (`MC_TIMING=1` in `mc_curriculum.py`)
Wraps the agent's, the game's and the bridge's calls from outside and logs seconds per episode by name (brain
decision and its looking, brain learning, rule plan / learning; game step, reset, server commands, settle wait,
drawing the view, each bridge command). `MC_CAP` limits episodes per lesson for short tests.

## What it found (crafting sandbox, 13 episodes; per step)
| | first | after the game trims | after the sleep on the GPU |
|---|---|---|---|
| brain decision (12 look steps) | 269 ms | 262 | 267 |
| brain learning (4 act + 3 rest steps, and sleep) | 336 | 448 | 253 |
| game step | 421 | 218 | 189 |
| game reset | 65 | 86 | 3 |
| **total** | **1.10 s** | **1.02 s** | **0.72 s** |
- The game ran in real time with fixed waits: each server command slept 0.2 s (about 10 per reset), a craft 0.25 s
  (and 0.4 s more when one failed, and retried), the inventory settle 0.12 s at a time. The game is not sped up
  (Minecraft at 20 ticks a second; the bot's movement and mining are simulated in real time on our side), except
  smelting, which is now a server swap.
- **The brain's sleep** (every 64 turns) took ~17 s and grew; 15.7 s of it was choosing new partners for rewired
  synapses (`_seeded_choice`: distances to every cell of the source group, on the CPU, as sleep moves all synapse
  state to the CPU).
- The eye costs 27 ms a new frame (not the problem); a brain step costs ~22 ms, mostly Python overhead.

## Changes
- Game (sandbox): server commands sent without the fixed wait and followed by one marker (`Server.sync`: the
  server handles commands in order, so the marker's echo means all are done); crafting waits until the item arrives
  (at most 250 ms), not a fixed 250 ms, and a failed craft is retried after 150 ms (was 400); placing waits until the
  item leaves; the inventory settle polls every 40 ms. Reset 1-2 s → 0.08 s; smelting ~0.6 → 0.05 s.
- **Sleep's candidate sampling on the GPU** in fast mode (`federation._sleep_gpu`; `SLEEP_GPU=0` turns it off; exact
  mode keeps the CPU code): distances from a matrix product, sums in double precision. 16.8 s → 1.8 s a sleep (4.9 s
  the first, while the GPU code warms up), **every one of 14.2 million synapse partners the same as on the CPU**;
  the reference brain bit-identical in exact mode.
- `DECIDE_EARLY=1` (ending the look when one action is clearly ahead) did not trigger here (its timing condition
  does not fit); no gain.

## Left
The brain is now ~70% of the time (19 brain steps a turn, ~22 ms each, mostly Python overhead). Further: fewer look
steps where vision does not matter, several runs in parallel (2-4 brains fit), or a simulated sandbox (the game's
~190 ms).
