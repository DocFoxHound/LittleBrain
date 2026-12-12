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
import os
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
# the full set (note 137, MC_FULL=1): resources and food; actions fixed now so the striatum's action channels are not
# reshuffled each time a skill is added (unused ones do nothing until their stage)
FULL = os.environ.get("MC_FULL", "0") == "1"
if FULL:
    ACTIONS = ACTIONS + ("craft stone pickaxe", "craft furnace", "place furnace", "smelt", "craft iron pickaxe",
                         "attack", "eat")
    CRAFTS = {**CRAFTS, "craft stone pickaxe": "stone_pickaxe", "craft furnace": "furnace",
              "craft iron pickaxe": "iron_pickaxe"}
    MINEABLE = MINEABLE + ("stone", "cobblestone", "coal_ore", "iron_ore", "furnace")
    HELD = HELD + ("cobblestone", "stone_pickaxe", "coal", "raw_iron", "iron_ingot", "furnace", "iron_pickaxe")
    GOALS = GOALS + ("cobblestone", "stone_pickaxe", "coal", "raw_iron", "iron_ingot", "furnace", "iron_pickaxe",
                     "porkchop", "cooked_porkchop")
# how many of each item the planner tells apart (more counts as this many)
CAPS = {"oak_log": 4, "oak_planks": 12, "stick": 8, "crafting_table": 1, "wooden_pickaxe": 1, "cobblestone": 8,
        "stone_pickaxe": 1, "coal": 4, "raw_iron": 3, "iron_ingot": 3, "furnace": 1, "iron_pickaxe": 1}
# what can be in front (the "around" sense): resources are reached for by "mine" (a motor program, note 136)
RESOURCES = ("oak_log", "stone", "cobblestone", "coal_ore", "iron_ore") if FULL else ("oak_log",)
FRONT = (("other",), ("oak_log",), ("crafting_table",)) + ((("stone", "cobblestone"), ("coal_ore",), ("iron_ore",),
                                                              ("furnace",)) if FULL else ())
STONY = ("stone", "cobblestone", "coal_ore", "iron_ore", "furnace")
PICKAXES = ("iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")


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

    def _boulder(self, x, z, ore=None, ores=1):
        """A 2 x 2 x 2 stone outcrop at (x, z)-(x+1, z+1), with `ores` of its blocks an ore (note 137)."""
        y0 = GROUND_Y
        self.server.command(f"fill {x} {y0} {z} {x + 1} {y0 + 1} {z + 1} minecraft:stone")
        if ore:
            cells = [(x + i, y0 + j, z + k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
            for c in [cells[int(i)] for i in self.rng.choice(len(cells), size=min(ores, 8), replace=False)]:
                self.server.command(f"setblock {c[0]} {c[1]} {c[2]} minecraft:{ore}")
        self.server.command("say ok", wait=0.2)

    def set_lesson(self, **lesson):
        self.lesson = {**dict(kind="reach", goal="gold_block", distractors=0, max_steps=40, view_angle=None,
                              count=1, start=None, tree=False, table_placed=False, tree_dist=None, tree_angle=0.0,
                              boulder=False, boulder_dist=None, boulder_angle=0.0, ore=None, ores=1),
                       **lesson}

    # ---------------------------------------------------------------- an episode
    def reset(self):
        L = self.lesson
        self._clear()
        self.server.command(f"clear {self.name}")
        face = self.rng.uniform(-180, 180)
        if L.get("tree_dist") is not None:   # a tree placed relative to facing (note 135): face a compass direction
            face = float(self.rng.choice([0.0, 90.0, 180.0, -90.0]))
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
            if L.get("tree_dist") is not None:
                # the tree at a distance ahead, within tree_angle degrees of facing (Minecraft yaw: 0 is +z, 90 is -x)
                ang = math.radians(face + self.rng.uniform(-L.get("tree_angle", 0.0), L.get("tree_angle", 0.0)))
                d = self.rng.uniform(*L["tree_dist"])
                p = (int(math.floor(0.5 - d * math.sin(ang))), int(math.floor(0.5 + d * math.cos(ang))))
                if p == (0, 0):
                    p = (0, 2)
            else:
                p = self._spot(taken, 3.0, 5.5)
            taken.append(p)
            self._tree(*p)
            self.goal_pos = p   # the trunk
        if L.get("boulder"):   # a stone outcrop (note 137), placed like the tree
            if L.get("boulder_dist") is not None:
                ang = math.radians(face + self.rng.uniform(-L.get("boulder_angle", 0.0), L.get("boulder_angle", 0.0)))
                d = self.rng.uniform(*L["boulder_dist"])
                p = (int(math.floor(0.5 - d * math.sin(ang))), int(math.floor(0.5 + d * math.cos(ang))))
            else:
                p = self._spot(taken, 3.0, 6.0)
            if p in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
                p = (2, 2)
            taken.append(p)
            self._boulder(*p, ore=L.get("ore"), ores=L.get("ores", 1))
            if L["kind"] != "reach" and not (L["kind"] in ("chop", "make") or L.get("tree")):
                self.goal_pos = p
        if L.get("table_placed"):   # a crafting table already standing nearby (backward-chained lessons, note 134)
            if FULL:   # behind the bot, out of the way of what is ahead (note 137)
                a_ = math.radians(face + 180.0)
                self.server.command(f"setblock {int(math.floor(0.5 - 2 * math.sin(a_)))} {GROUND_Y} "
                                    f"{int(math.floor(0.5 + 2 * math.cos(a_)))} minecraft:crafting_table")
            else:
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
            # what is around (note 135): the block in front within reach (log, table, other) and a table standing
            # within reach; with what is carried, the planner's state (the pickaxe left out: having it ends the episode)
            hit = self.world.crosshair(st["pos"], st["yaw"], st["pitch"])
            if FULL:
                # the nearest resource within reach ahead, else a table or furnace in the crosshair (note 137)
                ahead = self._ahead(st, RESOURCES)
                if ahead is None:
                    ahead = self._ahead(st, ("crafting_table", "furnace"))
                name = ahead[1] if ahead is not None else (hit[1] if hit is not None else "other")
                front = next((i for i, names in enumerate(FRONT) if name in names), 0)
            else:
                log_ahead = (self._log_ahead(st) is not None if os.environ.get("MC_MINE_REACH", "1") == "1"
                             else hit is not None and hit[1] == "oak_log")
                front = 1 if log_ahead else 2 if hit is not None and hit[1] == "crafting_table" else 0
            near = int(self._table_near(st["pos"]))
            lv = lambda n: 0 if n <= 0 else 1 if n <= 2 else 2 if n <= 4 else 3
            if FULL:
                f_near = int(self._table_near(st["pos"], block="furnace"))
                seen = 0
                if os.environ.get("MC_SEEN", "1") == "1" and front == 0:
                    # what is seen straight ahead beyond reach (note 137): the nearest resource within 25 degrees of
                    # facing and 12 blocks; a clean stand-in for recognising an object in view (a shortcut, like the
                    # other senses), so the way to a resource out of reach can be planned
                    far = self._ahead(st, RESOURCES, reach=12.0, half_angle=25.0)
                    seen = next((i for i, names in enumerate(FRONT) if far is not None and far[1] in names), 0)
                body["plan_parts"] = ([(min(int(inv.get(k, 0)), CAPS[k]), CAPS[k] + 1) for k in HELD]
                                      + [(front, len(FRONT)), (seen, len(FRONT)), (near, 2), (f_near, 2)])
            elif os.environ.get("MC_PLAN_COUNTS", "0") == "1":
                # exact counts (note 136): levels lumped "2 logs" with "1 log" and planks 3 with 4, the very counts
                # the recipes turn on
                c = lambda k, cap: min(int(inv.get(k, 0)), cap)
                body["plan_parts"] = [(c("oak_log", 4), 5), (c("oak_planks", 12), 13), (c("stick", 8), 9),
                                      (min(inv.get("crafting_table", 0), 1), 2), (front, 3), (near, 2)]
            else:
                body["plan_parts"] = [(lv(inv.get("oak_log", 0)), 4), (lv(inv.get("oak_planks", 0)), 4),
                                      (lv(inv.get("stick", 0)), 4), (min(inv.get("crafting_table", 0), 1), 2), (front, 3), (near, 2)]
            if FULL:
                body["around"] = np.array([front == i for i in range(len(FRONT))] + [seen == i for i in range(len(FRONT))]
                                          + [near == 0, near == 1, f_near == 0, f_near == 1], np.float32)
            else:
                body["around"] = np.array([front == 0, front == 1, front == 2, near == 0, near == 1], np.float32)
        img = self.view.draw(st["pos"], st["yaw"], st["pitch"]).astype(np.float32)
        return Observation(img, body=body, motion=motion)

    def _log_ahead(self, st, reach=4.5, half_angle=40.0):
        """The nearest log within reach of the eye whose direction is within half_angle degrees of facing (any
        height), as (x, y, z), or None."""
        found = self._ahead(st, ("oak_log",), reach, half_angle)
        return None if found is None else found[0]

    def _ahead(self, st, kinds, reach=4.5, half_angle=40.0):
        """The nearest block of one of `kinds` within reach of the eye, within half_angle degrees of facing (any
        height): ((x, y, z), name), or None."""
        ids = [self.world.index[k] for k in kinds if k in self.world.index]
        if not ids:
            return None
        at = np.argwhere(np.isin(self.world.blocks, ids))
        if not len(at):
            return None
        xyz = at[:, [2, 0, 1]] + self.world.origin
        eye = np.array([st["pos"][0], st["pos"][1] + 1.62, st["pos"][2]])
        d = xyz + 0.5 - eye
        dist = np.linalg.norm(d, axis=1)
        fwd = np.array([-math.sin(st["yaw"]), -math.cos(st["yaw"])])
        flat = np.linalg.norm(d[:, [0, 2]], axis=1) + 1e-9
        cos = (d[:, 0] * fwd[0] + d[:, 2] * fwd[1]) / flat
        ok = (dist <= reach) & (cos >= math.cos(math.radians(half_angle)))
        if not ok.any():
            return None
        i = np.flatnonzero(ok)[np.argmin(dist[ok])]
        y, z, x = at[i]
        return tuple(int(v) for v in xyz[i]), self.world.palette[self.world.blocks[y, z, x]]

    def _table_near(self, pos, reach=4.0, block="crafting_table"):
        """A crafting table (or another block) standing within reach (crafting at it works from here)."""
        if block not in self.world.index:
            return False
        at = np.argwhere(self.world.blocks == self.world.index[block])   # [y, z, x]
        if not len(at):
            return False
        xyz = at[:, [2, 0, 1]] + self.world.origin + 0.5
        return bool((np.linalg.norm(xyz - np.array([pos[0], pos[1] + 0.5, pos[2]]), axis=1) <= reach).any())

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
            if FULL:
                # a resource within reach ahead comes first; a table or furnace only when the crosshair is on it and
                # no resource is in reach (note 137: digging up the table it had just placed, by chance of where the
                # crosshair fell, made the same step lead to two different situations)
                ahead = self._ahead(before, RESOURCES)
                if ahead is None:   # then a table or furnace within reach ahead, picked up to be carried
                    ahead = self._ahead(before, ("crafting_table", "furnace"))
                hit = ahead if ahead is not None else hit
            keep = ("oak_log", "crafting_table") + (STONY if FULL else ())
            if not FULL and (hit is None or hit[1] not in keep) and os.environ.get("MC_MINE_REACH", "1") == "1":
                # a motor program (note 136): a log within reach ahead, at any height, is reached for (the bot looks at
                # it as it digs); before, the logs above and below eye level needed a look up or down first, and
                # "facing the trunk" and "facing away" looked the same once the log at eye level was gone
                ahead = self._ahead(before, RESOURCES)
                hit = ahead if ahead is not None else hit
            if hit is not None and hit[1] in MINEABLE:   # (not the goal blocks, walls or floor)
                # the best pickaxe held for stone and ores (choosing the tool is part of the motor program, note 137)
                tool = (next((k for k in PICKAXES if before["inventory"].get(k, 0) > 0), None)
                        if hit[1] in STONY else None)
                r = self.bot.dig(hit[0], tool=tool)
                info["mined"] = r.get("dug")
                if r.get("dug"):
                    self.world.apply([[*hit[0], "air"]])   # known now; the server's update may come later
                self.server.command(f"execute at {self.name} run tp @e[type=item,distance=..8] {self.name}", wait=0.5)
        elif a in CRAFTS:
            info["crafted"] = self.bot.craft(CRAFTS[a]).get("crafted", False)
        elif a in ("place table", "place furnace"):
            item = "crafting_table" if a == "place table" else "furnace"
            # on the first free spot: in front, then either side, then behind (where it goes is a motor detail; the
            # trunk is often in front; note 135)
            st_ = self.bot.state()
            here = (int(math.floor(st_["pos"][0])), int(math.floor(st_["pos"][2])))
            info["placed"] = False
            for turn in (0.0, math.pi / 2, -math.pi / 2, math.pi):
                y_ = st_["yaw"] + turn
                spot = (int(math.floor(st_["pos"][0] - 1.6 * math.sin(y_))), int(math.floor(st_["pos"][2] - 1.6 * math.cos(y_))))
                if spot == here or self.world.name_at(spot[0], GROUND_Y, spot[1]) not in ("air", None):
                    continue
                if self.bot.place_table((spot[0], GROUND_Y - 1, spot[1]), item=item).get("placed", False):
                    info["placed"] = True
                    self.world.apply([[spot[0], GROUND_Y, spot[1], item]])
                    break
        elif a == "attack":
            info["hit"] = self.bot.attack().get("hit")
            self.server.command(f"execute at {self.name} run tp @e[type=item,distance=..8] {self.name}", wait=0.3)
        elif a == "eat":
            info["ate"] = self.bot.eat().get("ate")
        elif a == "smelt":
            info["smelted"] = False   # stage R3 (note 137)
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
        obs = self._obs(st, motion=[(turned, moved)])
        info["final_body"] = obs.body   # what the last step reached (the planner records it; note 137)
        return obs, reward, done or timeout, info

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
