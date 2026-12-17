"""Run the Minecraft curriculum (note 133): one brain, lessons in order, each until it is mastered (success over the
last 20 episodes >= 0.7, at least 20 episodes) or its episode cap; the brain is saved after every lesson.

    python mc_curriculum.py <brain file> <out dir> [seed] [first lesson]
Writes <out dir>/episodes.jsonl (one line per episode), lessons.jsonl (one per lesson), curriculum.brain.
MC_RANDOM=1 plays random actions (a smoke test / baseline).
"""
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

# The settings Phase A ended with (note 168): MC_PRESET=a turns them all on (anything set by hand wins); the brain's
# own defaults stay as they were, so its other games and the reference check are unchanged
PRESETS = {"a": dict(
    MC_WORLD="craft", RULES="1", GOAL_CODE="1", HELD_CODE="1", SACCADE_READ="learned", GAZE_CODE="1", WM_PLACE="0",
    BRAIN="vision", LOOK_STEPS="8",
    RULE_OUTCOMES="1", RULE_SEARCH="1", RULE_APPROACH="1", RULE_GOAL_TRY="0.5", RULE_VARIETY="0.5", RULE_MEMORY="1",
    RULE_FRUSTRATION="2", RULE_PLAN_FRUSTRATION="1", RULE_TURN_FORGETS="1", RULE_DIVERSE="1", RULE_EFFECT="common",
    RULE_SPACE="1", MC_SPACE="1", MC_ROUTES="1", MC_FIGHT_FOLLOW="1", MC_STOP_ON_FAIL="0",
    MC_LESSONS="sandbox,tools,gaps,find,food,terrain,climb,nav,bridge,find,food,terrain,climb,nav,bridge,gaps")}
for _k, _v in PRESETS.get(os.environ.get("MC_PRESET", ""), {}).items():
    os.environ.setdefault(_k, _v)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "brain"))
np.seterr(over="ignore")

LESSONS = [
    dict(name="gold ahead", kind="reach", goal="gold_block", view_angle=30, max_steps=30, cap=60),
    dict(name="gold anywhere", kind="reach", goal="gold_block", max_steps=40, cap=120),
    dict(name="named block among others", kind="reach", goal="*", distractors=2, max_steps=40, cap=150),
    dict(name="reach a tree", kind="reach", goal="oak_log", max_steps=40, cap=100),
    # crafting before chopping (note 133, owner's idea): learn what wood is for first, so getting wood is worth
    # something (its value is learned) before having to learn where wood comes from; chopping is then only ever a
    # step toward building, never rewarded for itself
    dict(name="craft planks", kind="craft", goal="oak_planks", start={"oak_log": 1}, max_steps=5, cap=80),
    dict(name="craft sticks", kind="craft", goal="stick", start={"oak_log": 1}, max_steps=8, cap=80),
    dict(name="craft a pickaxe", kind="craft", goal="wooden_pickaxe", start={"oak_log": 3}, max_steps=40, cap=120),
    dict(name="planks from a tree", kind="make", goal="oak_planks", max_steps=80, cap=120),
    dict(name="make a pickaxe from a tree", kind="make", goal="wooden_pickaxe", max_steps=200, cap=150),
]
# chopping rewarded for itself (failed in the first run: the tree is not found; note 133); MC_CHOP=1 adds them back
if os.environ.get("MC_CHOP") == "1":
    LESSONS[4:4] = [dict(name="chop a log", kind="chop", goal="oak_log", count=1, max_steps=60, cap=120),
                    dict(name="chop three logs", kind="chop", goal="oak_log", count=3, max_steps=100, cap=100)]
# the pickaxe taught backwards (note 134): each lesson starts one step further from it, at a state on the way from
# three logs (12 planks: table 4, sticks 2, pickaxe 3, three spare), so each lesson's start is what the next one
# reaches and is already worth something; MC_LESSONS=pickaxe runs these
PICKAXE_BACKWARD = [
    dict(name="pickaxe: table standing, planks and sticks held", kind="craft", goal="wooden_pickaxe", table_placed=True,
         start={"oak_planks": 6, "stick": 4}, max_steps=6, cap=60),
    dict(name="pickaxe: table held, planks and sticks", kind="craft", goal="wooden_pickaxe",
         start={"crafting_table": 1, "oak_planks": 6, "stick": 4}, max_steps=10, cap=80),
    dict(name="pickaxe: table held, planks", kind="craft", goal="wooden_pickaxe",
         start={"crafting_table": 1, "oak_planks": 8}, max_steps=15, cap=100),
    dict(name="pickaxe: 12 planks", kind="craft", goal="wooden_pickaxe", start={"oak_planks": 12}, max_steps=20, cap=120),
    dict(name="pickaxe: 3 logs", kind="craft", goal="wooden_pickaxe", start={"oak_log": 3}, max_steps=40, cap=150),
]
# then backwards toward the tree (note 135, owner's plan): planks come from logs, logs from the tree, the tree must be
# found; the reward is only ever the pickaxe, so logs and trees are worth something only for what they lead to
TREE_BACKWARD = [
    dict(name="pickaxe: 3 logs (warm-up)", kind="craft", goal="wooden_pickaxe", start={"oak_log": 3}, max_steps=40, cap=60),
    dict(name="tree: at the trunk, 2 logs held", kind="make", goal="wooden_pickaxe", tree_dist=(2.0, 2.0),
         start={"oak_log": 2}, max_steps=40, cap=100),
    dict(name="tree: at the trunk, 1 log held", kind="make", goal="wooden_pickaxe", tree_dist=(2.0, 2.0),
         start={"oak_log": 1}, max_steps=50, cap=120),
    dict(name="tree: at the trunk, empty-handed", kind="make", goal="wooden_pickaxe", tree_dist=(2.0, 2.0),
         max_steps=60, cap=120),
    dict(name="tree: straight ahead, 3-5 blocks", kind="make", goal="wooden_pickaxe", tree_dist=(3.0, 5.0),
         max_steps=70, cap=120),
    dict(name="tree: within 30 degrees, 3-5 blocks", kind="make", goal="wooden_pickaxe", tree_dist=(3.0, 5.0),
         tree_angle=30.0, max_steps=80, cap=120),
    dict(name="tree: anywhere", kind="make", goal="wooden_pickaxe", max_steps=120, cap=150),
]
# R1 (note 137): the stone pickaxe, backwards; a 2 x 2 x 2 stone outcrop; the reward is only the stone pickaxe
STONE_BACKWARD = [   # each starts on the way from 3 logs (3 spare planks, 2 sticks, the wooden pickaxe)
    dict(name="stone pickaxe: table standing, cobblestone and sticks held", kind="craft", goal="stone_pickaxe",
         boulder=True, table_placed=True, start={"cobblestone": 3, "stick": 2, "wooden_pickaxe": 1, "oak_planks": 3},
         max_steps=8, cap=60),
    dict(name="stone pickaxe: at the stone, table standing", kind="craft", goal="stone_pickaxe", boulder=True,
         boulder_dist=(2.0, 2.0), table_placed=True, start={"stick": 2, "wooden_pickaxe": 1, "oak_planks": 3},
         max_steps=20, cap=100),
    dict(name="stone pickaxe: at the stone, table held", kind="craft", goal="stone_pickaxe", boulder=True,
         boulder_dist=(2.0, 2.0), start={"stick": 2, "wooden_pickaxe": 1, "crafting_table": 1, "oak_planks": 3},
         max_steps=25, cap=100),
    dict(name="stone pickaxe: stone 3-6 blocks anywhere, table held", kind="craft", goal="stone_pickaxe", boulder=True,
         start={"stick": 2, "wooden_pickaxe": 1, "crafting_table": 1, "oak_planks": 3}, max_steps=60, cap=120),
    dict(name="stone pickaxe: stone anywhere, table standing where it was made", kind="craft", goal="stone_pickaxe",
         boulder=True, table_placed=True, start={"stick": 2, "wooden_pickaxe": 1, "oak_planks": 3},
         max_steps=70, cap=120),
    dict(name="stone pickaxe: from 3 logs, stone anywhere", kind="craft", goal="stone_pickaxe", boulder=True,
         start={"oak_log": 3}, max_steps=80, cap=150),
    dict(name="stone pickaxe: from a tree and stone, anywhere", kind="make", goal="stone_pickaxe", boulder=True,
         max_steps=160, cap=150),
]
# the crafting sandbox (note 138, MC_WORLD=craft): raw materials given; free play first, then goals across the tree
PILE = {"oak_log": 6, "cobblestone": 12, "coal": 3, "raw_iron": 6}
SANDBOX = [
    dict(name="free play", kind="sandbox", goal="none", start=PILE, table="near|held", furnace="near|held",
         max_steps=40, cap=int(os.environ.get("MC_PLAY", "15")), play=True),
    dict(name="the crafting tree", kind="sandbox", goal="*tree", start=PILE, table="near|held", furnace="near|held",
         max_steps=30, cap=300, each=3),   # every goal 3 times, shuffled (note 140), not stopping at the first 70%
]
# what tools are for (note 141): resources around (shuffled), tool kits; every kit can reach every goal from 3 logs
AROUND = ("oak_log", "stone", "coal_ore", "iron_ore")
KITS = [{"oak_log": 3}, {"oak_log": 3, "wooden_pickaxe": 1}, {"oak_log": 3, "stone_pickaxe": 1},
        {"oak_log": 3, "wooden_pickaxe": 1, "stick": 2}, {"oak_log": 3, "wooden_axe": 1}]
def _tool(name, goal, around, kits, each=8, max_steps=20):
    return dict(name=name, kind="sandbox", goal="*tree", goals=(goal,), around=around, kits=kits, table="near",
                furnace="near", max_steps=max_steps, cap=300, each=each)


# focused lessons first (note 141: open play among four resources rarely mined; the rule is found quickly where only
# one thing can be mined), then mixed, then a chain
TOOLS = [
    _tool("stone around, a pickaxe held", "cobblestone", ("stone",) * 4, [{"wooden_pickaxe": 1}, {"stone_pickaxe": 1}]),
    _tool("coal around, a pickaxe held", "coal", ("coal_ore",) * 4, [{"wooden_pickaxe": 1}, {"stone_pickaxe": 1}]),
    _tool("iron around, a wooden or stone pickaxe", "raw_iron", ("iron_ore",) * 4,
          [{"wooden_pickaxe": 1}, {"stone_pickaxe": 1}], each=12),
    _tool("logs around, an axe or bare hands", "oak_log", ("oak_log",) * 4, [{}, {"wooden_axe": 1}]),
    _tool("stone around, a pickaxe or bare hands", "cobblestone", ("stone",) * 4, [{}, {"wooden_pickaxe": 1}], each=12),
    dict(name="everything around, mixed kits", kind="sandbox", goal="*tree",
         goals=("cobblestone", "coal", "raw_iron", "oak_log"), around=AROUND, kits=KITS, table="near",
         furnace="near", max_steps=30, cap=300, each=5),
    _tool("raw iron from a wooden pickaxe and sticks", "raw_iron", AROUND,
          [{"wooden_pickaxe": 1, "stick": 2}], each=10, max_steps=40),
]
# closing the crafting gaps (note 142): every recipe with plenty of its ingredients at hand (where an undiscovered
# craft is quickly tried), then the tree from raw materials, then the mixed tools lesson (a pickaxe to be made)
PLENTY = {"oak_planks": 12, "stick": 8, "cobblestone": 6, "iron_ingot": 6, "coal": 2, "raw_iron": 2}
GAPS = [
    dict(name="every recipe, ingredients at hand", kind="sandbox", goal="*tree", start=PLENTY, table="near",
         furnace="near", max_steps=12, cap=300, each=2),
    dict(name="the crafting tree from raw materials", kind="sandbox", goal="*tree", start=PILE, table="near|held",
         furnace="near|held", max_steps=30, cap=300, each=2),
    dict(TOOLS[5], name="everything around, mixed kits (again)"),
]
# finding raw materials farther away (note 143): out of reach, seen and walked to; the right pickaxe in hand
PICKS_HELD = [{"stone_pickaxe": 1}, {"stone_pickaxe": 1, "wooden_pickaxe": 1}]
def _find(name, goals, scatter, ahead=False, each=6, max_steps=40):
    # no table or furnace standing: walking up to a resource beyond one of them bumped into it for a whole episode
    return dict(name=name, kind="sandbox", goal="*tree", goals=goals, scatter=scatter, ahead=ahead, kits=PICKS_HELD,
                table="", furnace="", max_steps=max_steps, cap=300, each=each)
FIND = [
    _find("stone straight ahead, out of reach", ("cobblestone",), ("stone",), ahead=True),
    _find("stone anywhere, out of reach", ("cobblestone",), ("stone",)),
    _find("one resource anywhere", ("coal", "raw_iron", "oak_log"), None, each=4),
    _find("all four scattered", ("cobblestone", "coal", "raw_iron", "oak_log"), ("oak_log", "stone", "coal_ore", "iron_ore"),
          each=5),
]
# food and hunger (note 144): eating, hunting a pig (standing still at first, then free), cooking
SWORDS_HELD = [{"stone_sword": 1}, {"wooden_sword": 1}, {"iron_sword": 1}]
def _food(name, goal, each=6, max_steps=30, **kw):
    return dict(dict(name=name, kind="sandbox", goal="*tree", goals=(goal,), table="", furnace="", max_steps=max_steps,
                     cap=300, each=each), **kw)
FOOD = [
    _food("hungry, food carried", "food_level", hungry=True, kits=[{"cooked_porkchop": 1}, {"porkchop": 1}], max_steps=10),
    _food("a pig in reach, a sword", "porkchop", animals=[("pig", 1)], animal_ahead=True, kits=SWORDS_HELD,
          max_steps=15),
    _food("a pig anywhere, a sword", "porkchop", animals=[("pig", 1)], animal_dist=(4.0, 6.5), kits=SWORDS_HELD),
    _food("cook pork", "cooked_porkchop", furnace="near", start={"porkchop": 1, "coal": 1}, max_steps=10, each=5),
    _food("hungry, a pig anywhere", "food_level", hungry=True, animals=[("pig", 1)], animal_dist=(4.0, 6.5),
          kits=SWORDS_HELD, furnace="near", start={"coal": 1}),
    _food("hungry, two pigs walking about", "food_level", hungry=True, animals=[("pig", 2)], animal_dist=(3.0, 6.5),
          still=False, kits=SWORDS_HELD, furnace="near", start={"coal": 1}, max_steps=40),
]
# terrain (note 145): an obstacle between the bot and a stone column 7 blocks ahead; a stone pickaxe in hand
def _terrain(name, kinds, each=6, max_steps=25):
    return dict(name=name, kind="sandbox", goal="*tree", goals=("cobblestone",), terrain=kinds,
                kits=[{"stone_pickaxe": 1}], table="", furnace="", max_steps=max_steps, cap=300, each=each)
TERRAIN = [
    _terrain("a step in the way", "step"),
    _terrain("starting in a pit", "pit"),
    _terrain("a trench in the way", "trench"),
    _terrain("a wall in the way (around it)", "wall", max_steps=35),
    _terrain("any of them", "step|pit|trench|wall", each=12, max_steps=35),
]
# climbing (note 146): goal elevation (stand `climb` blocks up); blocks in hand to build a step
def _climb(name, kind, climb, kits, each=6, max_steps=20):
    return dict(name=name, kind="sandbox", goal="*tree", goals=("elevation",), terrain=kind, climb=climb, kits=kits,
                table="", furnace="", max_steps=max_steps, cap=300, each=each)
CLIMB = [
    _climb("a step: up one", "step", 1, [{"stone_pickaxe": 1}]),
    _climb("flat ground, blocks in hand: up one", "flat", 1, [{"cobblestone": 4}]),
    _climb("flat ground, blocks in hand: up two", "flat", 2, [{"cobblestone": 4}], each=8),
    dict(_climb("at a two-high ledge, blocks in hand: up two", "ledge", 2, [{"cobblestone": 4}], each=8), at_ledge=True),
    _climb("a two-high ledge, blocks in hand: up two", "ledge", 2, [{"cobblestone": 4}], each=8, max_steps=25),
]
# navigation with a memory of places (note 147)
def _nav(name, goal, each=6, max_steps=35, **kw):
    return dict(dict(name=name, kind="sandbox", goal="*tree", goals=(goal,), memory=True, table="", furnace="",
                     max_steps=max_steps, cap=300, each=each), **kw)
NAV = [
    _nav("turned away from the stone", "cobblestone", scatter=("stone",), ahead=True, turn_away=True,
         kits=[{"stone_pickaxe": 1}], each=8),
    _nav("cook what you hunt", "cooked_porkchop", animals=[("pig", 1)], animal_dist=(5.0, 6.5), furnace="near",
         kits=[{"stone_sword": 1, "coal": 1}], max_steps=40),
    _nav("around a wall", "cobblestone", terrain="wall", kits=[{"stone_pickaxe": 1}], max_steps=40),
    _nav("around a wall, again", "cobblestone", terrain="wall", kits=[{"stone_pickaxe": 1}], max_steps=40),
]
# bridging (note 148): a trench three wide, junk blocks in hand: crouch to the edge, place against the block underfoot
def _demo_bridge(f):
    """A demonstrator's bridging (note 150): mine what is in reach, place a block at a drop, else walk forward."""
    if f.get("front_stone"):
        return "mine"
    if f.get("drop_ahead") and f.get("blocks_carried", 0) > 0:
        return "place block"
    return "forward"


DEMOS = {"bridge": _demo_bridge}


# climbing by watching (note 163): one gate seed never stumbled on placing a block as a step or on pillaring, and failed
# every climbing lesson; a demonstrator shows each, as for bridging
def _demo_step(f):
    """Place a block on clear ground ahead, then jump onto it."""
    if f.get("step_ahead"):
        return "jump forward"
    if f.get("blocks_carried", 0) > 0 and f.get("way_clear"):
        return "place block"
    return "jump forward"


def _demo_pillar(f):
    """Jump and place a block underneath."""
    return "pillar up" if f.get("blocks_carried", 0) > 0 else "jump forward"


DEMOS.update(step=_demo_step, pillar=_demo_pillar)
CLIMB.insert(1, dict(_climb("watching a block placed and climbed", "flat", 1, [{"cobblestone": 4}], each=4), demo="step"))
CLIMB.insert(3, dict(_climb("watching pillaring up", "flat", 2, [{"cobblestone": 4}], each=4), demo="pillar"))
BRIDGE = [
    dict(_terrain("watching bridging over a wide trench", "wide_trench", each=4, max_steps=20), demo="bridge"),
    dict(_terrain("at the edge of a wide trench, junk blocks in hand", "wide_trench", each=8, max_steps=30), at_ledge=True),
    _terrain("a wide trench, junk blocks in hand", "wide_trench", each=8, max_steps=30),
    _terrain("a step, a trench or a wide trench", "step|trench|wide_trench", each=9, max_steps=30),
]
for _L in BRIDGE:
    _L["kits"] = [{"stone_pickaxe": 1, "dirt": 6}]
_SETS = {"sandbox": SANDBOX, "tools": TOOLS, "gaps": GAPS, "find": FIND, "food": FOOD, "terrain": TERRAIN, "climb": CLIMB,
         "nav": NAV, "bridge": BRIDGE, "tree": TREE_BACKWARD, "stone": STONE_BACKWARD, "refresh": [dict(TREE_BACKWARD[0], name="pickaxe: 3 logs (refresh)")],   # one- and two-step crafting, then the pickaxe backwards:
         "pickaxe": [L for L in LESSONS if L["name"] in ("craft planks", "craft sticks")] + PICKAXE_BACKWARD}
# The skill suite (note 152 section 10, note 157): one lesson per skill, each with its pass mark, played with learning off
# (MC_LEARN=0) to check a brain keeps every skill; `skill_suite.py` runs it and writes the table.
SUITE_MARKS = [("the crafting tree from raw materials", 0.9), ("every recipe, ingredients at hand", 0.95),
               ("everything around, mixed kits", 0.9), ("all four scattered", 0.9),
               ("hungry, two pigs walking about", 0.8), ("a step in the way", 0.9), ("starting in a pit", 0.9),
               ("a trench in the way", 0.7), ("flat ground, blocks in hand: up two", 0.9), ("around a wall", 0.8),
               ("a wide trench, junk blocks in hand", 0.7)]
_ALL = [L for s in (SANDBOX, TOOLS, GAPS, FIND, FOOD, TERRAIN, CLIMB, NAV, BRIDGE) for L in s]
SUITE = [dict(next(L for L in _ALL if L["name"] == n), mark=m) for n, m in SUITE_MARKS]
# (in the suite, every recipe has what it needs: the gap lesson's kit had no logs and 6 cobblestone, so planks and a
# furnace could not be made and its mark was out of reach; note 160)
SUITE[1] = dict(SUITE[1], start=dict(PLENTY, oak_log=4, cobblestone=9))
_SETS["suite"] = SUITE
if os.environ.get("MC_LESSONS"):   # e.g. "pickaxe,tree"
    LESSONS = [L for name in os.environ["MC_LESSONS"].split(",") for L in _SETS[name]]
MASTERED, WINDOW = 0.7, 20


class Timer:
    """Where a step's time goes (MC_TIMING=1): wraps the agent's, the game's and the bridge's calls from outside and
    adds up seconds by name; `take()` returns the totals since the last call and starts again."""

    def __init__(self):
        self.t = {}

    def wrap(self, obj, name, label=None):
        import functools
        f = getattr(obj, name)
        label = label or name

        @functools.wraps(f)
        def timed(*args, **kw):
            t0 = time.perf_counter()
            try:
                return f(*args, **kw)
            finally:
                self.t[label] = self.t.get(label, 0.0) + time.perf_counter() - t0
        setattr(obj, name, timed)

    def wrap_call(self, bot):
        """The bridge's commands, by command."""
        f = bot.call

        def timed(cmd, **kw):
            t0 = time.perf_counter()
            try:
                return f(cmd, **kw)
            finally:
                k = "bridge " + cmd
                self.t[k] = self.t.get(k, 0.0) + time.perf_counter() - t0
        bot.call = timed

    def take(self):
        out, self.t = self.t, {}
        return {k: round(v, 3) for k, v in out.items()}


def main():
    if os.environ.get("MC_WORLD") == "craft":
        from mc_craft import CraftWorld as MinecraftWorld, GOALS, TREE, ITEMS
        TARGETS = TREE + ("iron_ingot",)
        os.environ.setdefault("HELD_COUNT", str(len(ITEMS)))
        if os.environ.get("RULE_SEARCH") == "1":   # the search step for "a kind of block in front" (note 141)
            from mc_craft import ACTIONS as _A
            os.environ["RULE_SEARCH_ACTION"] = str(_A.index("turn left"))
            os.environ["RULE_SCAN_ACTIONS"] = f"{_A.index('turn left')},{_A.index('turn right')}"
            os.environ["RULE_APPROACH_ACTION"] = str(_A.index("forward"))
            os.environ["RULE_MOVE_ACTIONS"] = ",".join(str(_A.index(n)) for n in ("forward", "jump forward", "sneak forward",
                                                                                   "step back") if n in _A)
            os.environ["RULE_BUILD_ACTIONS"] = ",".join(str(_A.index(n)) for n in ("place block", "mine", "place table",
                                                                                    "place furnace") if n in _A)
            os.environ["RULE_SEARCH_RIGHT"] = str(_A.index("turn right"))
            os.environ["RULE_MOVE_ACTIONS"] += "," + ",".join(str(_A.index(n)) for n in ("pillar up", "strafe left",
                                                                                     "strafe right", "sprint forward") if n in _A)
    else:
        from mc_world import MinecraftWorld, GOALS, TARGETS
    from server import Server
    brain_path, out = sys.argv[1], Path(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GOAL_COUNT", str(len(GOALS)))
    from mc_world import HELD, FRONT
    os.environ.setdefault("HELD_COUNT", str(len(HELD)))   # (already set for the sandbox)
    os.environ.setdefault("AROUND_COUNT", str(2 * len(FRONT) + 4 if len(FRONT) > 3 else len(FRONT) + 2))
    rand = os.environ.get("MC_RANDOM") == "1"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))    # stopping the run stops its server (finally below)
    s = Server()
    g = MinecraftWorld(s, seed=seed)
    rng = np.random.default_rng(seed + 7)
    a = b = None
    if not rand:
        from run_signal_game import Brain, BrainAgent
        b = Brain.load(brain_path, quiet=True)
        a = BrainAgent(b, g.n_actions, seed=seed, learn=os.environ.get("MC_LEARN", "1") == "1")
        a.goal_names = list(GOALS)
        a.orient_actions = (g.action_names.index("turn left"), g.action_names.index("turn right"))
        a.goal_actions = {n[len("craft "):]: i for i, n in enumerate(g.action_names) if n.startswith("craft ")}
        # innate links between a need and an action (note 144): hungry, eat; wanting meat, attack; wanting it
        # cooked (or iron), smelt
        for want, act_ in (("food_level", "eat"), ("porkchop", "attack"), ("cooked_porkchop", "smelt"),
                           ("iron_ingot", "smelt"), ("elevation", "jump forward"),   # wanting up: jump (note 146)
                           ("cobblestone", "mine"), ("coal", "mine"), ("raw_iron", "mine"), ("oak_log", "mine")):
            # (wanting a raw material: mine, note 153: with no plan, a junk need could never be tested)
            if act_ in g.action_names:
                a.goal_actions[want] = g.action_names.index(act_)
        if getattr(a, "rules", None) is not None:   # for the spatial planner's moves (note 158; not saved)
            import rules as _rules
            _rules.set_context(a.rules, action_names=list(g.action_names))
        if "place block" in g.action_names:   # an edge instinct (note 150)
            a.situation_actions = {"edge_with_blocks": g.action_names.index("place block")}
    timer = None
    if os.environ.get("MC_TIMING") == "1":
        timer = Timer()
        timer.wrap(g, "step", "game step")
        timer.wrap(g, "_obs", "game: view and senses")
        timer.wrap(g, "reset", "game reset")
        timer.wrap(g.server, "command", "game: server commands")
        timer.wrap(g.view, "draw", "game: drawing the view")
        timer.wrap_call(g.bot)
        if a is not None:
            timer.wrap(a, "begin_turn", "brain decision")
            timer.wrap(a, "choose", "brain: looking")
            timer.wrap(a, "finish_turn", "brain learning")
            if getattr(a, "rules", None) is not None:   # (on the class: the rules are saved with the brain)
                timer.wrap(type(a.rules), "plan", "brain: rule plan")
                timer.wrap(type(a.rules), "observe", "brain: rule learning")
    episodes = open(out / "episodes.jsonl", "a")
    lessons = open(out / "lessons.jsonl", "a")
    t0 = time.perf_counter()
    try:
        for li, L in enumerate(LESSONS[first:], start=first):
            results = []
            order = None
            if L.get("each"):   # every goal L["each"] times, in a shuffled order
                order = [t_ for t_ in (L.get("goals") or TARGETS) for _ in range(int(L["each"]))]
                rng.shuffle(order)
            while len(results) < min(len(order) if order else L["cap"], int(os.environ.get("MC_CAP", "1000000"))):
                goal = (order[len(results)] if order else str(rng.choice(TARGETS)) if L["goal"] in ("*", "*tree")
                        else L["goal"])
                Le = L
                if "scatter" in L and L["scatter"] is None:   # one resource: the one the goal comes from (each episode)
                    Le = dict(L, scatter=({"cobblestone": "stone", "coal": "coal_ore", "raw_iron": "iron_ore",
                                           "oak_log": "oak_log"}[goal],))
                g.set_lesson(**{k: v for k, v in Le.items() if k not in ("name", "cap", "goal", "goals", "demo", "mark")}, goal=goal)
                obs = g.reset()
                on, vis, total, info = 0, 0, 0.0, {}
                first_plan = None
                while True:
                    gx = g.goal_screen_x(g.last)
                    act = int(rng.integers(g.n_actions)) if rand else a.begin_turn(obs)
                    if L.get("demo") and a is not None:
                        # learning by watching (note 150): a demonstrator's action is taken; the brain sees it and its
                        # outcome as if it had acted (its rules and habits learn from it)
                        act = g.action_names.index(DEMOS[L["demo"]](obs.body["state"]))
                        a.pending = (act, a.pending[1])
                    if gx is not None and not rand:
                        vis += 1
                        at = getattr(a, "attended", None)
                        on += int(at is not None and abs(at[0] - gx) < 0.12)
                    if first_plan is None and a is not None and getattr(a, "rule_plan", None) is not None:
                        first_plan = [g.action_names[x] for x in a.rule_plan]
                    g.motor_target = getattr(a, "motor_target", None) if a is not None else None   # (note 172)
                    obs, r, done, info = g.step(act)
                    total += r
                    if not rand:
                        a.episode_over = bool(done)
                        a.finish_turn(r, info)
                    if done:
                        break
                results.append(bool(info.get("correct")) or (L["kind"] == "chop" and total >= L.get("count", 1)))
                if a is not None and getattr(a, "ground_log", None):   # learned ground senses (note 151)
                    gl = a.ground_log
                    info["ground_seeing"] = round(float(np.mean([(p >= 0.5) == bool(tr) for d in gl for p, tr in d.values()])), 2)
                    a.ground_log = []
                if a is not None and getattr(a, "seen_log", None):
                    # learned recognition (note 149): how often it agreed with the truth, when something was ahead
                    # and when nothing was
                    pos = [(p >= 0.5) == bool(tr) for d in a.seen_log for p, tr in d.values() if tr]
                    neg = [(p >= 0.5) == bool(tr) for d in a.seen_log for p, tr in d.values() if not tr]
                    info["seeing"] = {"when there": round(float(np.mean(pos)), 2) if pos else None, "n there": len(pos),
                                      "when not": round(float(np.mean(neg)), 2) if neg else None}
                    a.seen_log = []
                if a is not None and getattr(a, "sight_log", None):
                    # recognition by region (note 169): right when the thing is in the region, and when it is not
                    pos = [(p >= 0.5) == bool(tr) for d in a.sight_log for p, tr in d.values() if tr]
                    neg = [(p >= 0.5) == bool(tr) for d in a.sight_log for p, tr in d.values() if not tr]
                    info["seeing"] = {"when there": round(float(np.mean(pos)), 2) if pos else None, "n there": len(pos),
                                      "when not": round(float(np.mean(neg)), 2) if neg else None}
                    a.sight_log = []
                if a is not None and getattr(a, "rules", None) is not None:
                    info["rules_known"] = len(a.rules.succ)
                    info["first_plan"] = first_plan
                episodes.write(json.dumps(dict(lesson=L["name"], goal=goal, success=results[-1], steps=info["steps"],
                                               rules=info.get("rules_known"), first_plan=info.get("first_plan"),
                                               seeing=info.get("seeing"), ground_seeing=info.get("ground_seeing"),
                                               reward=total, eye_on_goal=round(on / vis, 2) if vis else None,
                                               inventory=info.get("inventory"),
                                               minutes=round((time.perf_counter() - t0) / 60, 1),
                                               timing=(dict(timer.take(), **{"game: settle wait": round(getattr(g, "settle_s", 0.0), 3)})
                                                       if timer else None))) + "\n")
                if timer:
                    g.settle_s = 0.0
                episodes.flush()
                if not order and len(results) >= WINDOW and np.mean(results[-WINDOW:]) >= MASTERED:
                    break
            summary = dict(lesson=L["name"], episodes=len(results), success_last20=round(float(np.mean(results[-WINDOW:])), 2),
                           success_all=round(float(np.mean(results)), 2),
                           mastered=bool(len(results) >= WINDOW and np.mean(results[-WINDOW:]) >= MASTERED),
                           minutes=round((time.perf_counter() - t0) / 60, 1))
            lessons.write(json.dumps(summary) + "\n")
            lessons.flush()
            print(json.dumps(summary), flush=True)
            if b is not None and os.environ.get("MC_LEARN", "1") == "1":
                b.save(str(out / "curriculum.brain"))
            if not summary["mastered"] and not L.get("play") and os.environ.get("MC_STOP_ON_FAIL", "1") == "1":
                print("stopping: each lesson builds on the one before (MC_STOP_ON_FAIL=0 goes on)", flush=True)
                break
    finally:
        g.close()
        s.stop()


if __name__ == "__main__":
    main()
