"""A Minecraft curriculum world (note 133): one walled room, one action set, many lessons.

Lessons (`MinecraftWorld.set_lesson`):
  reach  - walk up to the goal block (gold / diamond / emerald / iron block, or a tree's log), other blocks as
           distractors; +1 on reaching it.
  chop   - mine logs from a tree; +1 per log collected; ends at `count` logs.
  craft  - start with logs in the inventory and make the goal item (planks, sticks, a crafting table, a wooden
           pickaxe: the pickaxe needs a table placed nearby); +1 when it is in the inventory.
  make   - from nothing: chop a tree, then craft up to the goal item.
The brain sees the bot's view, feels its turns and steps, is told the goal (obs.body["goal"]), and in crafting lessons
feels what it carries (obs.body["holding"]: log, planks, stick, crafting table, wooden pickaxe).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games.core import Game, Observation   # noqa: E402
from bot import Bot                          # noqa: E402
from render import Renderer                  # noqa: E402
from block_world import World                # noqa: E402

GROUND_Y = -60
ACTIONS = ("forward", "turn left", "turn right", "jump forward", "look up", "look down", "mine",
           "craft planks", "craft sticks", "craft table", "craft pickaxe", "place table")
CRAFTS = {"craft planks": "oak_planks", "craft sticks": "stick", "craft table": "crafting_table",
          "craft pickaxe": "wooden_pickaxe"}
MINEABLE = ("oak_log", "oak_leaves", "crafting_table")
HELD = ("oak_log", "oak_planks", "stick", "crafting_table", "wooden_pickaxe")
TARGETS = ("gold_block", "diamond_block", "emerald_block", "iron_block")
GOALS = TARGETS + ("oak_log", "oak_planks", "stick", "crafting_table", "wooden_pickaxe")


class MinecraftWorld(Game):
    action_names = ACTIONS
    n_actions = len(ACTIONS)

    def __init__(self, server, seed=0, name="brain0", fov=100.0, turn_degrees=45.0, size=(320, 180), half=8):
        self.server, self.name, self.rng = server, name, np.random.default_rng(seed)
        self.turn, self.half = math.radians(turn_degrees), half
        self.bot = Bot(name)
        self.view = Renderer(*size, fov=fov)
        self.chance = None
        self.placed = []
        self.lesson = dict(kind="reach", goal="gold_block", distractors=0, max_steps=40, view_angle=None)
        server.command("gamerule doDaylightCycle false")
        server.command("time set noon")
        server.command("gamerule doMobSpawning false")
        self._build_room()

    # ---------------------------------------------------------------- the room
    def _build_room(self):
        h, y0 = self.half, GROUND_Y
        w = h + 8   # clear a margin around the room too (leftovers from earlier runs would be seen over the walls)
        self.server.command(f"fill {-w} {y0} {-w} {w} {y0 + 10} {w} minecraft:air")
        self.server.command(f"kill @e[type=item]")
        walls = ((-h, -h, h, -h, "blue_wool"), (-h, h, h, h, "white_wool"),
                 (-h, -h, -h, h, "lime_wool"), (h, -h, h, h, "red_wool"))
        for x1, z1, x2, z2, block in walls:
            self.server.command(f"fill {x1} {y0} {z1} {x2} {y0 + 1} {z2} minecraft:{block}")

    def _clear(self):
        h, y0 = self.half - 1, GROUND_Y
        self.server.command(f"fill {-h} {y0} {-h} {h} {y0 + 8} {h} minecraft:air")
        self.server.command(f"fill {-h} {y0 - 1} {-h} {h} {y0 - 1} {h} minecraft:grass_block")   # dirt under old trees
        self.server.command(f"kill @e[type=item]")
        self.placed = []

    def _spot(self, taken, rmin=2.5, rmax=5.5):
        for _ in range(100):
            a, d = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(rmin, rmax)
            p = (int(math.floor(0.5 + d * math.cos(a))), int(math.floor(0.5 + d * math.sin(a))))
            if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) >= 3 for q in taken) and p != (0, 0):
                return p
        return (3, 3)

    def _tree(self, x, z, height=4):
        """A simple oak: a trunk of `height` logs, leaves only from the top log up (above eye height, so the trunk
        can be reached and seen)."""
        y0, top = GROUND_Y, GROUND_Y + height - 1
        self.server.command(f"fill {x - 2} {top} {z - 2} {x + 2} {top + 1} {z + 2} minecraft:oak_leaves[persistent=true]")
        self.server.command(f"fill {x - 1} {top + 2} {z - 1} {x + 1} {top + 2} {z + 1} minecraft:oak_leaves[persistent=true]")
        self.server.command(f"fill {x} {y0} {z} {x} {top} {z} minecraft:oak_log", wait=0.3)

    def set_lesson(self, **lesson):
        self.lesson = {**dict(kind="reach", goal="gold_block", distractors=0, max_steps=40, view_angle=None,
                              count=1, start=None, tree=False, table_placed=False), **lesson}

    # ---------------------------------------------------------------- an episode
    def reset(self):
        L = self.lesson
        self._clear()
        self.server.command(f"clear {self.name}")
        face = self.rng.uniform(-180, 180)
        self.server.command(f"tp {self.name} 0.5 {GROUND_Y} 0.5 {face:.1f} 0", wait=0.3)
        taken = []
        self.goal_pos = None
        st0 = self.bot.state()
        if L["kind"] == "reach" and L["goal"] in TARGETS:
            self.goal_pos = self._spot(taken)
            if L.get("view_angle") is not None:           # the curriculum: the goal within this angle of facing
                yaw = st0["yaw"] + math.radians(self.rng.uniform(-L["view_angle"], L["view_angle"]))
                d = self.rng.uniform(2.5, 5.0)
                self.goal_pos = (int(math.floor(0.5 - d * math.sin(yaw))), int(math.floor(0.5 - d * math.cos(yaw))))
            taken.append(self.goal_pos)
            self.server.command(f"setblock {self.goal_pos[0]} {GROUND_Y} {self.goal_pos[1]} minecraft:{L['goal']}")
            others = [t for t in TARGETS if t != L["goal"]]
            for k in range(L["distractors"]):
                p = self._spot(taken)
                taken.append(p)
                self.server.command(f"setblock {p[0]} {GROUND_Y} {p[1]} minecraft:{others[k % len(others)]}")
        if L["kind"] in ("chop", "make") or L.get("tree") or (L["kind"] == "reach" and L["goal"] == "oak_log"):
            p = self._spot(taken, 3.0, 5.5)
            taken.append(p)
            self._tree(*p)
            self.goal_pos = p   # the trunk
        if L.get("table_placed"):   # a crafting table already standing nearby (backward-chained lessons, note 134)
            self.server.command(f"setblock 2 {GROUND_Y} -1 minecraft:crafting_table")
        for item, n in (L.get("start") or {}).items():
            self.server.command(f"give {self.name} minecraft:{item} {n}")
        self.steps, self.rewarded = 0, 0
        st = self.bot.state()
        self.world = World(self.bot.grid(r=12, down=3, up=10))
        self.view.set_world(self.world.as_grid(), ground_y=GROUND_Y)
        self.last = st
        self.start_inv = dict(st["inventory"])
        return self._obs(st, first=True)

    def _obs(self, st, first=False, motion=None):
        body = {"goal": self.lesson["goal"]}
        if first:
            body["from_home"] = 1.0
        if self.lesson["kind"] in ("craft", "make"):
            inv = st["inventory"]
            body["holding"] = np.array([float(inv.get(k, 0) > 0) for k in HELD], np.float32)
            body["amounts"] = np.array([float(inv.get(k, 0)) for k in HELD], np.float32)   # how many (note 134)
        img = self.view.draw(st["pos"], st["yaw"], st["pitch"]).astype(np.float32)
        return Observation(img, body=body, motion=motion)

    def goal_screen_x(self, st):
        """Where the goal block is across the view (0 left, 1 right), or None."""
        if self.goal_pos is None:
            return None
        fx, fz = -math.sin(st["yaw"]), -math.cos(st["yaw"])
        gx, gz = self.goal_pos[0] + 0.5 - st["pos"][0], self.goal_pos[1] + 0.5 - st["pos"][2]
        ahead = fx * gx + fz * gz
        if ahead <= 0.1:
            return None
        side = (math.cos(st["yaw"]) * gx - math.sin(st["yaw"]) * gz) / ahead
        half = math.tan(math.radians(self.view.fov) / 2) * self.view.W / self.view.H
        x = 0.5 + 0.5 * side / half
        return x if 0.0 <= x <= 1.0 else None

    def step(self, action):
        a = ACTIONS[int(action)]
        before = self.last
        info = {}
        if a == "forward":
            self.bot.act(ms=300, forward=True)
        elif a == "jump forward":
            self.bot.act(ms=300, forward=True, jump=True)
        elif a in ("turn left", "turn right"):
            self.bot.act(ms=60, turn=self.turn if a == "turn left" else -self.turn)
        elif a in ("look up", "look down"):
            self.bot.act(ms=60, pitch=0.5 if a == "look up" else -0.5)
        elif a == "mine":
            hit = self.world.crosshair(before["pos"], before["yaw"], before["pitch"])
            if hit is not None and hit[1] in MINEABLE:   # (not the goal blocks, walls or floor)
                r = self.bot.dig(hit[0])
                info["mined"] = r.get("dug")
                if r.get("dug"):
                    self.world.apply([[*hit[0], "air"]])   # known now; the server's update may come later
                self.server.command(f"execute at {self.name} run tp @e[type=item,distance=..8] {self.name}", wait=0.5)
        elif a in CRAFTS:
            info["crafted"] = self.bot.craft(CRAFTS[a]).get("crafted", False)
        elif a == "place table":
            st_ = self.bot.state()
            fwd = (-math.sin(st_["yaw"]), -math.cos(st_["yaw"]))
            spot = (int(math.floor(st_["pos"][0] + 1.6 * fwd[0])), GROUND_Y - 1, int(math.floor(st_["pos"][2] + 1.6 * fwd[1])))
            info["placed"] = self.bot.place_table(spot).get("placed", False)
        st = self.bot.state()
        if self.world.apply(st["changes"]) or info.get("mined"):
            self.view.set_world(self.world.as_grid(), ground_y=GROUND_Y)
        self.last = st
        self.steps += 1
        reward, done = self._score(st, info)
        timeout = self.steps >= self.lesson["max_steps"] and not done
        moved = math.hypot(st["pos"][0] - before["pos"][0], st["pos"][2] - before["pos"][2])
        turned = (st["yaw"] - before["yaw"] + math.pi) % (2 * math.pi) - math.pi
        info.update(correct=bool(done and reward > 0), steps=self.steps, timeout=timeout, done=done or timeout,
                    inventory=dict(st["inventory"]))
        return self._obs(st, motion=[(turned, moved)]), reward, done or timeout, info

    def _score(self, st, info):
        L = self.lesson
        if L["kind"] == "reach":
            gx, gz = self.goal_pos[0] + 0.5, self.goal_pos[1] + 0.5
            if math.hypot(st["pos"][0] - gx, st["pos"][2] - gz) < 1.6:
                return 1.0, True
            return 0.0, False
        inv = st["inventory"]
        if L["kind"] == "chop":
            have = inv.get("oak_log", 0) - self.start_inv.get("oak_log", 0)
            gained = have - self.rewarded
            if gained > 0:
                self.rewarded = have
                return float(gained), have >= L["count"]
            return 0.0, False
        if inv.get(L["goal"], 0) > self.start_inv.get(L["goal"], 0):    # craft / make
            return 1.0, True
        return 0.0, False

    def close(self):
        self.bot.close()
