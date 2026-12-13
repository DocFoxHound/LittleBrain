# 143: Finding raw materials farther away: seen, walked to, mined

*2026-12-13. Owner: "let's start with the next thing, finding raw materials farther away".*

## The world (`scatter` lesson option in `mc_craft.py`)
Each resource a column of 3 blocks, 4-7 blocks away (out of reach), in a random direction (`ahead`: the first
within 20° of facing); no table or furnace standing (walking up to a resource beyond one of them bumped into it for a
whole episode). A new fact, **seen ahead**: `seen_<kind>` for logs, stone, coal ore and iron ore within 25° of facing
and 12 blocks (a clean stand-in for recognising it by sight, like the other senses).

## How it is reached (`RULE_APPROACH=1`; the curriculum sets the action numbers)
- Turning is for scanning only, never a way to bring a thing into reach (`RULE_SCAN_ACTIONS`; in the earlier lessons
  turning had brought stone into reach, and here it turned for a whole episode); only moving brings a thing into
  reach or view in a plan (`RULE_MOVE_ACTIONS`; crafts had "done so", from earlier misread senses).
- **An innate approach** (`RULE_APPROACH_ACTION`), with the innate search (note 141): with nothing learned yet for
  bringing it into reach, step toward it if it is seen ahead, else turn and look; the brain then learns its own rule
  ("walking forward brings stone into reach, when stone is seen ahead") and plans with that.
- What comes into reach or view depends on where things are, not on what is carried: its needs are only spatial facts
  (a walk that fell short, the distance unseen, had been "explained" by a pickaxe that happened to differ).
- A tie between needs goes to the more general one, a tool tier over a particular tool ("a wooden pickaxe" had been
  learned for cobblestone, and a stone one in hand was not enough).

## Results (`MC_LESSONS=find`, from the crafting-and-tools brain of note 142; the needed pickaxe in hand)
| lesson | made | steps |
|---|---|---|
| stone straight ahead, out of reach | 6/6 | 2.2 (walk, mine) |
| stone anywhere | 6/6 | 7.3 (turn until seen, walk, mine) |
| one resource anywhere (coal, iron, logs) | **12/12** | 6.6 |
| all four scattered | **20/20** | 5.0 |
(The last two after the fixes above; the one-resource lesson had a bug keeping the first episode's resource.) Brain
kept: `~/littlebrain-brains/minecraft-finding-2026-12-13.brain`.

## What is still a stand-in
Seeing a resource at a distance is the `seen_` fact, not the brain's vision; turning to look and the first steps
toward it are innate; obstacles are not walked around. Next: food (hunger, eating, hunting animals, cooking), and
replacing the `seen_` fact with recognising stone, logs and ores from the brain's own vision.
