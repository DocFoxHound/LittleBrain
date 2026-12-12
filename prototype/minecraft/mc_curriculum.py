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
         max_steps=30, cap=300),
]
_SETS = {"sandbox": SANDBOX, "tree": TREE_BACKWARD, "stone": STONE_BACKWARD, "refresh": [dict(TREE_BACKWARD[0], name="pickaxe: 3 logs (refresh)")],   # one- and two-step crafting, then the pickaxe backwards:
         "pickaxe": [L for L in LESSONS if L["name"] in ("craft planks", "craft sticks")] + PICKAXE_BACKWARD}
if os.environ.get("MC_LESSONS"):   # e.g. "pickaxe,tree"
    LESSONS = [L for name in os.environ["MC_LESSONS"].split(",") for L in _SETS[name]]
MASTERED, WINDOW = 0.7, 20


def main():
    if os.environ.get("MC_WORLD") == "craft":
        from mc_craft import CraftWorld as MinecraftWorld, GOALS, TREE, ITEMS
        TARGETS = TREE + ("iron_ingot",)
        os.environ.setdefault("HELD_COUNT", str(len(ITEMS)))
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
        a = BrainAgent(b, g.n_actions, seed=seed, learn=True)
        a.goal_names = list(GOALS)
        a.orient_actions = (g.action_names.index("turn left"), g.action_names.index("turn right"))
    episodes = open(out / "episodes.jsonl", "a")
    lessons = open(out / "lessons.jsonl", "a")
    t0 = time.perf_counter()
    try:
        for li, L in enumerate(LESSONS[first:], start=first):
            results = []
            while len(results) < L["cap"]:
                goal = str(rng.choice(TARGETS)) if L["goal"] in ("*", "*tree") else L["goal"]
                g.set_lesson(**{k: v for k, v in L.items() if k not in ("name", "cap", "goal")}, goal=goal)
                obs = g.reset()
                on, vis, total, info = 0, 0, 0.0, {}
                while True:
                    gx = g.goal_screen_x(g.last)
                    act = int(rng.integers(g.n_actions)) if rand else a.begin_turn(obs)
                    if gx is not None and not rand:
                        vis += 1
                        at = getattr(a, "attended", None)
                        on += int(at is not None and abs(at[0] - gx) < 0.12)
                    obs, r, done, info = g.step(act)
                    total += r
                    if not rand:
                        a.episode_over = bool(done)
                        a.finish_turn(r, info)
                    if done:
                        break
                results.append(bool(info.get("correct")) or (L["kind"] == "chop" and total >= L.get("count", 1)))
                if a is not None and getattr(a, "rules", None) is not None:
                    info["rules_known"] = len(a.rules.succ)
                episodes.write(json.dumps(dict(lesson=L["name"], goal=goal, success=results[-1], steps=info["steps"],
                                               rules=info.get("rules_known"),
                                               reward=total, eye_on_goal=round(on / vis, 2) if vis else None,
                                               inventory=info.get("inventory"),
                                               minutes=round((time.perf_counter() - t0) / 60, 1))) + "\n")
                episodes.flush()
                if len(results) >= WINDOW and np.mean(results[-WINDOW:]) >= MASTERED:
                    break
            summary = dict(lesson=L["name"], episodes=len(results), success_last20=round(float(np.mean(results[-WINDOW:])), 2),
                           success_all=round(float(np.mean(results)), 2),
                           mastered=bool(len(results) >= WINDOW and np.mean(results[-WINDOW:]) >= MASTERED),
                           minutes=round((time.perf_counter() - t0) / 60, 1))
            lessons.write(json.dumps(summary) + "\n")
            lessons.flush()
            print(json.dumps(summary), flush=True)
            if b is not None:
                b.save(str(out / "curriculum.brain"))
            if not summary["mastered"] and not L.get("play") and os.environ.get("MC_STOP_ON_FAIL", "1") == "1":
                print("stopping: each lesson builds on the one before (MC_STOP_ON_FAIL=0 goes on)", flush=True)
                break
    finally:
        g.close()
        s.stop()


if __name__ == "__main__":
    main()
