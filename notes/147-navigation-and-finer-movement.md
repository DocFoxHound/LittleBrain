# 147: Navigation with a memory of places and a sense of route; finer movement; junk blocks for building

*2026-12-13/14. Owner: "Roll through all three" (navigation, finer movement, vision) "Also add ... place blocks to
step on to climb"; then "it probably shouldn't be using gold blocks to jump on, so maybe it should require a junk
block"; "the ledge may be failing because the character might need to crouch-walk to the edge" (next, note 148).*

## Built (`mc_craft.py`; all lesson options and env switches, opt-in)
- **Junk blocks only** for building (`BUILD = dirt, cobblestone`); `blocks_carried` (any junk block, one need).
- **A memory of places** (`memory`): where each kind of thing was last seen this episode (resources, the furnace, the
  table, a pig), and where that is now relative to facing (`mem_<kind>_left/_right/_behind`); the furnace and table
  are seen like the resources (`seen_furnace`, `seen_crafting_table`). A stand-in kept by the world. `turn_away`: the
  bot sees the target, then is turned away.
- **A sense of route** (`MC_ROUTES=1`): for each remembered thing, which way the first stretch of the shortest walkable
  path to it goes (`path_<kind>_ahead/_left/_right/_behind`), worked out over the map of the room (one block up or
  down allowed): the hippocampus planning a route through a known place; a stand-in.
- **Finer movement** (actions at the end): strafe left and right, small turns (15°), sprint forward.
- The ground senses in every lesson where the bot walks (missing, a walk learned to need a clear way looked blocked).

## Planner
- Moving forward brings a thing into reach only if it is seen ahead, or, with routes, if the way to it goes ahead (a
  rule learned from a few tries had no needs: the bot sneaked forward with the stone behind it).
- A way of making something must have worked at least twice, or half the times its needs were met (one cobblestone that
  came during a sneak, a late pickup, had made "sneak forward" a cheap way to get it).
- Spatial facts now include the memory, routes, and what stands near (`table_near`, `furnace_near`).
- The innate orienting turn goes toward where a thing is remembered or the route goes; for a route only when nothing
  is learned for it (before the learned turns, it undid the walls).
- Tried and dropped: learning turns from the memory alone ("turn right when it is remembered on the right"): the turns
  changed several facts at once and the plans fell apart (1/8, 1/6, 0/6).

## Results (`MC_LESSONS=nav`, from the climbing brain of note 146; one run each)
| lesson | before routes | with routes |
|---|---|---|
| turned away from the stone (seen, then turned away) | 5/8 | **7-8/8** |
| cook what you hunt (hunt, walk back to the furnace, cook) | 3/6 | 2-4/6 |
| around a wall | 0/6 | **6/6** (twice) |
Plans like: walk, strafe right, turn left, walk, mine (round a wall); turn right twice, walk, mine (turned away). The
hunt part fails most of the cooking failures. Brain kept: `~/littlebrain-brains/minecraft-navigation-2026-12-13.brain`.
