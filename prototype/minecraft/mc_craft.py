"""The crafting sandbox (note 138): the room with raw materials given, for learning the whole crafting tree as rules.

One fixed action set for this and the later stages (tools, raw materials): moving, mining, attacking, eating, one
craft action per item of the tree, placing a table or a furnace, smelting. The brain is told the goal
(obs.body["goal"], or "none" in free play) and feels what it carries and what stands around it as plain facts
(obs.body["state"]: item counts, and "table_near" / "furnace_near" as 0 or 1), from which it learns rules.
"""
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games.core import Observation   # noqa: E402
from mc_world import MinecraftWorld, GROUND_Y   # noqa: E402
from block_world import World        # noqa: E402

TREE = ("oak_planks", "stick", "crafting_table", "furnace", "torch", "chest",
        "wooden_pickaxe", "wooden_axe", "wooden_shovel", "wooden_sword",
        "stone_pickaxe", "stone_axe", "stone_shovel", "stone_sword",
        "iron_pickaxe", "iron_axe", "iron_shovel", "iron_sword")
RAW = ("oak_log", "cobblestone", "coal", "raw_iron")
FOODS = ("porkchop", "cooked_porkchop")
ITEMS = RAW + ("iron_ingot",) + TREE + FOODS + ("dirt",)
MOVES = ("forward", "turn left", "turn right", "jump forward", "look up", "look down")
ACTIONS = MOVES + ("mine", "attack", "eat") + tuple("craft " + i for i in TREE) + ("place table", "place furnace",
                                                                                 "smelt")
ACTIONS = ACTIONS + ("sneak forward", "step back")   # terrain (note 145), added at the end so rules keep their numbers
ACTIONS = ACTIONS + ("place block",)                 # climbing (note 146): a block from the inventory, in front, at the feet
ACTIONS = ACTIONS + ("pillar up",)                   # jump and place a block under yourself (note 146)
ACTIONS = ACTIONS + ("strafe left", "strafe right", "turn left a little", "turn right a little", "sprint forward")
                                                     # finer movement (note 148)
BUILD = ("dirt", "cobblestone")   # only junk blocks to build with, never planks or anything worth keeping (owner, note 147)
FUEL = {"coal": 8, "oak_planks": 1, "oak_log": 1}   # items smelted per piece of fuel
GOALS = ("none",) + TREE + ("iron_ingot",)
# what tools are for (note 141): resources around the bot, mined with the right tool
FRONT_KINDS = ("oak_log", "stone", "coal_ore", "iron_ore")
GOALS = GOALS + ("cobblestone", "coal", "raw_iron", "oak_log") + FOODS + ("food_level",) + ("elevation",)
SWORDS = ("iron_sword", "stone_sword", "wooden_sword")
ANIMALS = ("pig",)
PICKS = ("iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")
AXES = ("iron_axe", "stone_axe", "wooden_axe")
SIDES = {"N": (0, -2), "E": (2, 0), "S": (0, 2), "W": (-2, 0)}


class CraftWorld(MinecraftWorld):
    action_names = ACTIONS
    n_actions = len(ACTIONS)

    def set_lesson(self, **lesson):
        self.lesson = {**dict(kind="sandbox", goal="none", max_steps=30, start=None, table="near", furnace="near",
                              around=None, kits=None, scatter=None, ahead=False, animals=None, animal_dist=(2.5, 3.0),
                              animal_ahead=False, still=True, hungry=False, terrain=None, memory=False,
                              turn_away=False), **lesson}

    def _cmd(self, cmd):
        """A server command without the fixed wait (note 139): `self.server.sync()` waits for a batch."""
        self.server.command(cmd, wait=0.0)

    def _clear(self):
        h, y0 = self.half - 1, GROUND_Y
        self._cmd(f"fill {-h} {y0} {-h} {h} {y0 + 8} {h} minecraft:air")
        self._cmd(f"fill {-h} {y0 - 1} {-h} {h} {y0 - 1} {h} minecraft:grass_block")
        self._cmd("kill @e[type=item]")
        self.placed = []

    def reset(self):
        L = self.lesson
        self._clear()
        self._cmd(f"clear {self.name}")
        face = float(self.rng.choice([0.0, 90.0, 180.0, -90.0]))
        self._cmd(f"tp {self.name} 0.5 {GROUND_Y + (3 if self.lesson.get('terrain') else 0)} 0.5 {face:.1f} 0")
        start = dict(L.get("start") or {})
        if L.get("kits"):   # one of the tool kits (note 141)
            for k, n in L["kits"][int(self.rng.integers(len(L["kits"])))].items():
                start[k] = start.get(k, 0) + n
        expect = {}   # blocks placed now, which the bot's snapshot of the room must show (note 142)
        if L.get("around"):
            # a column of 3 blocks of each kind, 2 blocks away in the four directions, kinds shuffled each episode
            kinds = list(L["around"])
            self.rng.shuffle(kinds)
            for (dx, dz), kind in zip(SIDES.values(), kinds):
                self._cmd(f"fill {dx} {GROUND_Y} {dz} {dx} {GROUND_Y + 2} {dz} minecraft:{kind}")
                expect.update({(dx, GROUND_Y + j, dz): kind for j in range(3)})
        if L.get("scatter"):
            # each kind as a column of 3, 4-7 blocks away (note 143): out of reach, to be seen and walked to; with
            # `ahead`, the first one within 20 degrees of where the bot faces
            taken = []
            for i, kind in enumerate(L["scatter"]):
                for _ in range(50):
                    ang = (math.radians(face + self.rng.uniform(-20, 20)) if (L.get("ahead") and i == 0)
                           else self.rng.uniform(0, 2 * math.pi))
                    d = self.rng.uniform(4.0, 7.0)
                    p = (int(math.floor(0.5 - d * math.sin(ang))), int(math.floor(0.5 + d * math.cos(ang))))
                    if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) >= 3 for q in taken) and max(abs(p[0]), abs(p[1])) <= 7:
                        break
                taken.append(p)
                self._cmd(f"fill {p[0]} {GROUND_Y} {p[1]} {p[0]} {GROUND_Y + 2} {p[1]} minecraft:{kind}")
                expect.update({(p[0], GROUND_Y + j, p[1]): kind for j in range(3)})
        self._cmd("kill @e[type=!player,type=!item]")
        self._cmd(f"fill {-self.half + 1} {GROUND_Y - 3} {-self.half + 1} {self.half - 1} {GROUND_Y - 2} {self.half - 1} "
                  f"minecraft:grass_block")   # (trenches and pits filled again)
        self.spawn_y = GROUND_Y
        if L.get("terrain"):
            # an obstacle across the way to a stone column straight ahead (note 145): a one-block step, a pit to start
            # in, a one-wide trench 3 deep, or a two-high wall 3 wide (to be walked around)
            kind = str(self.rng.choice(L["terrain"].split("|")))
            self.terrain_kind = kind
            fx, fz = -math.sin(math.radians(face)) , math.cos(math.radians(face))
            fx, fz = int(round(fx)), int(round(fz))
            px, pz = -fz, fx   # across the way
            at = lambda d: (0 + fx * d, 0 + fz * d)
            sx, sz = at(7)   # out of reach until the obstacle is crossed
            if kind not in ("ledge", "flat"):
                self._cmd(f"fill {sx} {GROUND_Y} {sz} {sx} {GROUND_Y + 2} {sz} minecraft:stone")
                expect.update({(sx, GROUND_Y + j, sz): "stone" for j in range(3)})
            cx, cz = at(3)
            w = 7 if kind in ("step", "trench") else 1
            x1, z1, x2, z2 = cx - px * w, cz - pz * w, cx + px * w, cz + pz * w
            if kind == "step":
                self._cmd(f"fill {x1} {GROUND_Y} {z1} {x2} {GROUND_Y} {z2} minecraft:oak_planks")
            elif kind == "wall":
                self._cmd(f"fill {x1} {GROUND_Y} {z1} {x2} {GROUND_Y + 1} {z2} minecraft:oak_planks")
            elif kind == "trench":
                self._cmd(f"fill {x1} {GROUND_Y - 3} {z1} {x2} {GROUND_Y - 1} {z2} minecraft:air")
            elif kind == "wide_trench":   # three wide: too far to jump; to be bridged (note 148)
                for d_ in (2, 3, 4):
                    ax, az = at(d_)
                    self._cmd(f"fill {ax - px * 7} {GROUND_Y - 3} {az - pz * 7} {ax + px * 7} {GROUND_Y - 1} {az + pz * 7} "
                              f"minecraft:air")
            elif kind == "ledge":   # two high, all across the room: to be climbed (note 146)
                self._cmd(f"fill {cx - px * 7} {GROUND_Y} {cz - pz * 7} {cx + px * 7} {GROUND_Y + 1} {cz + pz * 7} "
                          f"minecraft:oak_planks")
            elif kind == "flat":
                pass
            elif kind == "pit":
                self._cmd(f"fill -1 {GROUND_Y - 1} -1 1 {GROUND_Y - 1} 1 minecraft:air")
                self.spawn_y = GROUND_Y - 1
        for kind, n in (L.get("animals") or []):
            # animals (note 144): standing still (`still`, for the first lessons) or free, at a distance; with
            # `animal_ahead`, within 20 degrees of facing
            for i in range(n):
                ang = (math.radians(face + self.rng.uniform(-20, 20)) if L.get("animal_ahead")
                       else self.rng.uniform(0, 2 * math.pi))
                d = self.rng.uniform(*L.get("animal_dist", (2.5, 3.0)))
                x, z = 0.5 - d * math.sin(ang), 0.5 + d * math.cos(ang)
                x, z = max(-6.5, min(7.5, x)), max(-6.5, min(7.5, z))
                nbt = "{NoAI:1b}" if L.get("still", True) else "{}"
                self._cmd(f"summon minecraft:{kind} {x:.2f} {GROUND_Y} {z:.2f} {nbt}")
        # a table and a furnace standing nearby (on the diagonals, out of the way of what is around), carried, or absent
        for block, where, (dx, dz) in (("crafting_table", L.get("table"), (2, 2)), ("furnace", L.get("furnace"), (-2, 2))):
            where = self.rng.choice(where.split("|")) if where else None
            if where == "near":
                self._cmd(f"setblock {dx} {GROUND_Y} {dz} minecraft:{block}")
                expect[(dx, GROUND_Y, dz)] = block
            elif where == "held":
                start[block] = start.get(block, 0) + 1
        for item, n in start.items():
            self._cmd(f"give {self.name} minecraft:{item} {int(n)}")
        self._cmd(f"gamemode survival {self.name}")
        self._cmd("difficulty easy")
        self._cmd(f"effect clear {self.name}")
        if L.get("hungry"):   # hungry (note 144): a strong hunger effect drains the food bar, then is taken away
            self._cmd(f"effect give {self.name} minecraft:hunger 10 255 true")
            self.server.sync()
            # until the food bar has dropped (note 160: a fixed 2.5 s sometimes only used up the saturation, the bar
            # stayed full, and eating could not work: a third of the "hungry, two pigs" tries)
            t0_ = time.time()
            time.sleep(1.5)
            while time.time() - t0_ < 8.0 and int(self.bot.state().get("food", 20)) > 14:
                time.sleep(0.25)
            self._cmd(f"effect clear {self.name}")
        else:
            self._cmd(f"effect give {self.name} minecraft:saturation 1 20 true")
        self.fuel_left = 0   # what the furnace can still smelt with the fuel already in it
        self.steps = 0
        if L.get("terrain"):   # placed after the terrain is built (a pit: inside it; `at_ledge`: at its face)
            off_ = 1.0 if kind == "wide_trench" else 1.7   # (a trench starts a cell nearer: one cell from its edge)
            sx_ = 0.5 + (round(-math.sin(math.radians(face))) * off_ if L.get("at_ledge") else 0)
            sz_ = 0.5 + (round(math.cos(math.radians(face))) * off_ if L.get("at_ledge") else 0)
            self._cmd(f"tp {self.name} {sx_:.2f} {self.spawn_y} {sz_:.2f} {face:.1f} 0")
        self.server.sync()
        st = self._settled(quiet=True)   # the room's changes all arrived before its snapshot (note 140)
        for _ in range(15):
            # until the snapshot shows what was just placed: a stale one (the last episode's layout) made "in front"
            # say a log while "mine" dug coal (note 142)
            self.world = World(self.bot.grid(r=12, down=3, up=10))
            if all(self.world.name_at(*p) == k for p, k in expect.items()):
                break
            time.sleep(0.1)
        self.view.set_world(self.world.as_grid(), ground_y=GROUND_Y)
        self.last, self.goal_pos = st, None
        self.memory = {}
        if L.get("memory") or os.environ.get("MC_ROUTES") == "1":
            self.remember(st)   # what is seen at the start is remembered
            if L.get("turn_away"):   # then the bot is turned away (note 147)
                self._cmd(f"tp {self.name} ~ ~ ~ {face + 180:.1f} 0")
                self.server.sync()
                st = self._settled()
        t0_ = time.time()
        while time.time() - t0_ < 3.0 and any(st["inventory"].get(k, 0) < int(n) for k, n in start.items()):
            # the kit given at the start, all there before the first step (note 165: logs given at the start arrived
            # during the first action, and placing a furnace, pillaring or crafting a table "made 5 logs")
            time.sleep(0.1)
            st = self._settled()
        self.start_inv = dict(st["inventory"])
        self.start_food = int(st.get("food", 20))
        return self._obs(st, first=True)

    def _settled(self, quiet=False):
        """The bot's state once its inventory, and its view of the blocks, stop changing: a late update was credited
        to the next action (note 140: after a fast reset, the old table vanishing and the new one appearing were
        credited to the first actions, and the rules learned nonsense). `quiet`: wait longer (after a reset)."""
        st = self.bot.state()
        for _ in range(40 if quiet else 8):
            time.sleep(0.05 if quiet else 0.04)
            st2 = self.bot.state()
            same = st2["inventory"] == st["inventory"] and not st2["changes"]
            st2["changes"] = st["changes"] + st2["changes"]
            st = st2
            if same:
                break
        return st

    def server_inventory(self):
        """The inventory as the server has it (note 140): the bot's own view sometimes lagged, and a change was
        credited to the next action (a torch made seemed to come a step late, a chest to give a table)."""
        n = len(self.server.lines)
        self._cmd(f"data get entity {self.name} Inventory")
        self.server.sync()
        line = next((x for x in self.server.lines[n:] if "entity data" in x), None)
        if line is None:
            return None
        inv, count = {}, None
        for m in re.finditer(r'count: (\d+)|id: "minecraft:(\w+)"', line):
            if m.group(1) is not None:
                count = int(m.group(1))
            else:
                inv[m.group(2)] = inv.get(m.group(2), 0) + (count if count is not None else 1)
                count = None
        return inv

    MEMORY_KINDS = ("oak_log", "stone", "coal_ore", "iron_ore", "furnace", "crafting_table")

    def remember(self, st):
        """A memory of places (note 147): where each kind of thing was last seen this episode (a stand-in, kept by the
        world), and where that is now relative to facing: `mem_<kind>_left` / `_right` / `_behind` (ahead is seen);
        the furnace and table are seen like the resources. Also `seen_furnace`, `seen_crafting_table`."""
        mem = getattr(self, "memory", None)
        if mem is None:
            mem = self.memory = {}
        f = {}
        for k in self.MEMORY_KINDS:
            hit = self._ahead(st, (k,), reach=12.0, half_angle=25.0)
            if hit is not None:
                mem[k] = hit[0]
            if k in ("furnace", "crafting_table"):
                f["seen_" + k] = int(hit is not None)
        for e in st.get("entities") or []:   # an animal seen ahead is remembered too
            if e["name"] in ANIMALS and self._animal_ahead(st, e["name"], 12.0, 25.0):
                mem[e["name"]] = tuple(int(math.floor(v)) for v in e["pos"])
        yaw = st["yaw"]
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        if os.environ.get("MC_ROUTES") == "1":
            f.update(self.routes(st, mem, fx, fz))
        for k in self.MEMORY_KINDS + ANIMALS:
            for side in ("left", "right", "behind"):
                f[f"mem_{k}_{side}"] = 0
            if k not in mem:
                continue
            dx, dz = mem[k][0] + 0.5 - st["pos"][0], mem[k][2] + 0.5 - st["pos"][2]
            ang = math.degrees(math.atan2(fx * dz - fz * dx, fx * dx + fz * dz))   # + to the right
            if abs(ang) > 135:
                f[f"mem_{k}_behind"] = 1
            elif ang > 25:
                f[f"mem_{k}_right"] = 1
            elif ang < -25:
                f[f"mem_{k}_left"] = 1
        return f

    def routes(self, st, mem, fx, fz):
        """A sense of route (note 148): for each remembered thing, which way the first stretch of the shortest walkable
        path to it goes, relative to facing (`path_<kind>_ahead` / `_left` / `_right` / `_behind`): the hippocampus
        planning a route through a known place; a stand-in, worked out over the map of the room (cells with room to
        stand, one block up or down allowed)."""
        from collections import deque
        y0 = int(math.floor(st["pos"][1] + 0.01))
        solid = lambda x, y, z: self.world.name_at(x, y, z) not in ("air", None, "short_grass", "tall_grass")
        def stand(x, z, y):   # a cell to stand in at y, y-1 or y+1 (ground below, room for the body)
            for yy in (y, y + 1, y - 1):
                if solid(x, yy - 1, z) and not solid(x, yy, z) and not solid(x, yy + 1, z):
                    return yy
            return None
        start = (int(math.floor(st["pos"][0])), int(math.floor(st["pos"][2])))
        out = {}
        for k, p in mem.items():
            for side in ("ahead", "left", "right", "behind"):
                out[f"path_{k}_{side}"] = 0
            goal = {(p[0] + dx, p[2] + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1)}
            prev, q, ys = {start: None}, deque([start]), {start: y0}
            end = None
            while q and len(prev) < 600:
                c = q.popleft()
                if c in goal and c != start or (c == start and start in goal):
                    end = c
                    break
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    n = (c[0] + dx, c[1] + dz)
                    if n in prev or abs(n[0]) > self.half or abs(n[1]) > self.half:
                        continue
                    yy = stand(n[0], n[1], ys[c])
                    if yy is None:
                        continue
                    prev[n], ys[n] = c, yy
                    q.append(n)
            if end is None or end == start:
                continue
            path = [end]
            while prev[path[-1]] != start:
                path.append(prev[path[-1]])
            path.reverse()
            tgt = path[min(1, len(path) - 1)]   # a cell or two along, for the direction of the first stretch
            dx, dz = tgt[0] + 0.5 - st["pos"][0], tgt[1] + 0.5 - st["pos"][2]
            ang = math.degrees(math.atan2(fx * dz - fz * dx, fx * dx + fz * dz))
            side = "behind" if abs(ang) > 135 else "right" if ang > 30 else "left" if ang < -30 else "ahead"
            out[f"path_{k}_{side}"] = 1
        return out

    def ground_ahead(self, st):
        """What is one block ahead at the feet (note 145), as a player reads the ground: the way clear, a step (one
        block, room above), a wall (two high), a drop (no ground). Clean facts, like the other senses."""
        yaw = st["yaw"]
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        # the first cell the facing direction enters after leaving the bot's own cell (note 150: 1.0 ahead of the
        # position skipped a cell when the bot stood at an edge, so a block placed there was never seen to clear the way)
        own = (int(math.floor(st["pos"][0])), int(math.floor(st["pos"][2])))
        x, z = own
        for i in range(1, 30):
            c = (int(math.floor(st["pos"][0] + 0.05 * i * fx)), int(math.floor(st["pos"][2] + 0.05 * i * fz)))
            if c != own:
                x, z = c
                break
        y = int(math.floor(st["pos"][1] + 0.01))
        solid = lambda yy: self.world.name_at(x, yy, z) not in ("air", None, "short_grass", "tall_grass")
        foot, head, above, floor = solid(y), solid(y + 1), solid(y + 2), solid(y - 1)
        return {"way_clear": int(not foot and not head and floor), "step_ahead": int(foot and not head and not above),
                "wall_ahead": int(foot and head), "drop_ahead": int(not foot and not floor)}

    def _animal_ahead(self, st, kind, reach, half_angle):
        fwd = (-math.sin(st["yaw"]), -math.cos(st["yaw"]))
        for e in st.get("entities") or []:
            if e["name"] != kind:
                continue
            dx, dz = e["pos"][0] - st["pos"][0], e["pos"][2] - st["pos"][2]
            d = math.hypot(dx, dz)
            if d <= reach and (dx * fwd[0] + dz * fwd[1]) / (d + 1e-9) >= math.cos(math.radians(half_angle)):
                return True
        return False

    SIGHT_REGIONS = ((-25.0, -8.3), (-8.3, 8.3), (8.3, 25.0))   # left, middle, right of facing (degrees, + right)

    def sight(self, st):
        """Depth by region of the view (note 169), a stand-in for binocular depth: for the left, middle and right of
        the view (the clean "seen ahead" cone, split in three), the nearest solid block along a fan of lines of sight
        (floor excluded) within 12 blocks: its cell and distance, not what it is. With it, separately, what the blocks
        hit in each region are (a teacher's labels: only for learning and for scoring)."""
        eye_y = st["pos"][1] + 0.01
        foot = int(math.floor(eye_y))
        out, labels = [], []
        for lo, hi in self.SIGHT_REGIONS:
            best, kinds = None, {}
            for yaw_off in np.linspace(lo, hi, 4):
                yaw = st["yaw"] - math.radians(yaw_off)   # (Mineflayer yaw: + turns left)
                for pitch in (-40, -28, -18, -10, -4, 2, 10):
                    hit = self.world.crosshair(st["pos"], yaw, math.radians(pitch), reach=12.0)
                    if hit is None:
                        continue
                    (x, y, z), name = hit
                    if y < foot:   # the floor: nothing standing there along this line
                        continue
                    d = math.hypot(x + 0.5 - st["pos"][0], z + 0.5 - st["pos"][2])
                    if best is None or d < best[1]:
                        best = ((x, y, z), d)
                    if name in FRONT_KINDS and (name not in kinds or d < kinds[name][1]):
                        kinds[name] = ((x, y, z), d)
            out.append(best)
            labels.append(kinds)
        return out, labels

    def sight_cells(self, st, n=8):
        """What stands in view (note 169), a stand-in for depth: the visible solid cells (not the floor) within 12
        blocks and +-25 degrees of facing, nearest first: each one's cell, distance, and where it shows in the view
        (x, y as fractions of width and height, and its apparent size). What each is comes separately (a teacher's
        label, for learning and scoring only)."""
        foot = int(math.floor(st["pos"][1] + 0.01))
        eye = (st["pos"][0], st["pos"][1] + 1.62, st["pos"][2])
        tv = math.tan(math.radians(self.view.fov) / 2)
        th = tv * self.view.W / self.view.H
        seen = {}
        for yaw_off in np.arange(-25.0, 25.1, 2.5):
            yaw = st["yaw"] - math.radians(yaw_off)
            for pitch in (-40, -32, -25, -19, -14, -10, -6, -3, 0, 4, 10):
                hit = self.world.crosshair(st["pos"], yaw, math.radians(pitch), reach=12.0)
                if hit is None or hit[0][1] < foot or hit[0] in seen:
                    continue
                (x, y, z), name = hit
                c = (x + 0.5 - eye[0], y + 0.5 - eye[1], z + 0.5 - eye[2])
                fx, fz = -math.sin(st["yaw"]), -math.cos(st["yaw"])
                fwd = c[0] * fx + c[2] * fz
                if fwd <= 0.2:
                    continue
                side = c[0] * (-fz) + c[2] * fx   # + to the right
                pitch_c = math.atan2(c[1], math.hypot(c[0], c[2])) - st["pitch"]
                sx = 0.5 + (side / fwd) / (2 * th)
                sy = 0.5 - math.tan(pitch_c) / (2 * tv)
                dist = math.hypot(c[0], c[2])
                size = (1.0 / max(fwd, 0.5)) / (2 * tv)   # a block's height as a fraction of the view's
                if not (0.0 <= sx <= 1.0 and 0.0 <= sy <= 1.0):
                    continue   # (in the picture only: looking down at a placed block, the stone ahead is out of view)
                seen[(x, y, z)] = (dist, sx, sy, size, name)
        cells = sorted(seen.items(), key=lambda kv: kv[1][0])[:n]
        return ([(cell, d, sx, sy, sz) for cell, (d, sx, sy, sz, _) in cells],
                [name for _, (_, _, _, _, name) in cells])

    def space_map(self, st, f):
        """The map of the place for planning moves (note 158): which cells of the room are solid, from a few blocks
        below the floor to a few above; where the body is and faces; the blocks carried; and where each kind of thing
        was last seen (the memory of places). A stand-in for the map vision and memory build."""
        h, y0 = self.half + 1, GROUND_Y - 4
        xs, ys = range(-h, h + 1), range(y0, GROUND_Y + 6)
        solid = np.zeros((len(xs), len(ys), len(xs)), bool)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                for k, z in enumerate(xs):
                    solid[i, j, k] = self.world.name_at(x, y, z) not in ("air", None, "short_grass", "tall_grass")
        return dict(origin=(-h, y0, -h), solid=solid, pos=tuple(st["pos"]), yaw=st["yaw"],
                    blocks=int(f.get("blocks_carried", 0)), targets=dict(getattr(self, "memory", None) or {}))

    def facts(self, st):
        """What is carried and what stands around: the plain facts the rules are learned from."""
        inv = self.server_inventory()
        for _ in range(10):
            # until the server has handled the bot's last clicks too (its view and the bot's agree): a craft's
            # result could otherwise land in the next step (note 140)
            if inv is None or inv == {k: v for k, v in st["inventory"].items() if v}:
                break
            time.sleep(0.03)
            st = self.bot.state()
            inv = self.server_inventory()
        if inv is None:
            inv = st["inventory"]
        f = {k: int(inv.get(k, 0)) for k in ITEMS}
        f["food_level"] = int(st.get("food", 20))
        f["food_carried"] = sum(f.get(k, 0) for k in FOODS)   # any food, as one need for eating (note 144)
        f["blocks_carried"] = sum(f.get(k, 0) for k in BUILD)   # any junk block, as one need for building (note 147)
        f["edge_with_blocks"] = int(f["blocks_carried"] > 0 and self.ground_ahead(st).get("drop_ahead", 0))
        f["hungry"] = int(f["food_level"] < 20)   # eating only works when not full: else "not cooked" took the blame
        f["sword_tier"] = max([3 - i for i, k in enumerate(SWORDS) if inv.get(k, 0) > 0] or [0])
        if self.lesson.get("animals"):   # an animal within reach ahead, and seen ahead (note 144)
            for k in ANIMALS:
                f["front_" + k] = int(self._animal_ahead(st, k, 3.5, 40.0))
                f["seen_" + k] = int(self._animal_ahead(st, k, 12.0, 25.0))
        f["table_near"] = int(self._table_near(st["pos"]))
        f["furnace_near"] = int(self._table_near(st["pos"], block="furnace"))
        # the best pickaxe and axe held, as a tier (0 none, 1 wooden, 2 stone, 3 iron; note 141): "needs at least a
        # stone pickaxe" is then one need (any of several tools could not be)
        f["pickaxe_tier"] = max([3 - i for i, k in enumerate(PICKS) if inv.get(k, 0) > 0] or [0])
        f["axe_tier"] = max([3 - i for i, k in enumerate(AXES) if inv.get(k, 0) > 0] or [0])
        if self.lesson.get("around") or self.lesson.get("scatter") or self.lesson.get("terrain"):   # in reach (note 141)
            ahead = self._ahead(st, FRONT_KINDS)
            for k in FRONT_KINDS:
                f["front_" + k] = int(ahead is not None and ahead[1] == k)
        if self.lesson.get("memory") or os.environ.get("MC_ROUTES") == "1":   # (with routes: in every lesson, note 154)
            f.update(self.remember(st))
        if (self.lesson.get("terrain") or self.lesson.get("memory") or self.lesson.get("scatter")
                or self.lesson.get("animals") or self.lesson.get("around")):   # the ground ahead wherever the bot walks (note 147: missing, a walk
            f.update(self.ground_ahead(st))     # learned to need a clear way looked blocked)
            f["elevation"] = max(0, int(math.floor(st["pos"][1] + 0.01)) - GROUND_Y)   # blocks above the ground (note 146)
        if self.lesson.get("scatter") or self.lesson.get("terrain"):
            # what is seen straight ahead, up to 12 blocks (note 143): a clean stand-in for recognising it by sight
            for k in FRONT_KINDS:
                f["seen_" + k] = int(self._ahead(st, (k,), reach=12.0, half_angle=25.0) is not None)
        return f

    def _obs(self, st, first=False, motion=None):
        f = self.facts(st)
        body = {"goal": self.lesson["goal"], "state": f,
                "goal_amount": (int(self.lesson.get("climb", 1)) if self.lesson["goal"] == "elevation" else None),
                "holding": np.array([float(f[k] > 0) for k in ITEMS], np.float32),
                "amounts": np.array([float(f[k]) for k in ITEMS], np.float32)}
        if first:
            body["from_home"] = 1.0
        if os.environ.get("MC_SPACE") == "1":
            body["space"] = self.space_map(st, f)
        if os.environ.get("MC_SIGHT") == "1":
            body["sight"], body["sight_labels"] = self.sight(st)
            body["sight_cells"], body["sight_cell_labels"] = self.sight_cells(st)
        img = self.view.draw(st["pos"], st["yaw"], st["pitch"]).astype(np.float32)
        return Observation(img, body=body, motion=motion)

    def step(self, action):
        a = ACTIONS[int(action)]
        before = self.last
        info = {}
        if a == "forward":
            self.bot.act(ms=300, forward=True)
        elif a == "sneak forward":
            # crouched: stops at an edge instead of falling, as in the game (Mineflayer's physics walked the crouching
            # bot over it); a motor program: no step over a drop (note 145)
            if not self.ground_ahead(before).get("drop_ahead"):
                self.bot.act(ms=450, forward=True, sneak=True)
        elif a == "step back":
            self.bot.act(ms=300, back=True)
        elif a in ("strafe left", "strafe right"):   # sideways, still facing the same way (note 148)
            self.bot.act(ms=350, **{"left" if a == "strafe left" else "right": True})
        elif a in ("turn left a little", "turn right a little"):   # 15 degrees
            self.bot.act(ms=60, turn=math.radians(15) * (1 if a == "turn left a little" else -1))
        elif a == "sprint forward":
            self.bot.act(ms=300, forward=True, sprint=True)
        elif a == "pillar up":
            item = next((k for k in BUILD if before["inventory"].get(k, 0) > 0), None)
            info["pillared"] = False
            for _ in range(2 if item else 0):   # (the first try of an episode tended to fail: once more)
                if self.bot.call("pillar", item=item).get("up"):
                    info["pillared"] = True
                    break
                time.sleep(0.2)
            if info["pillared"]:
                p_ = before["pos"]
                self.world.apply([[int(math.floor(p_[0])), int(math.floor(p_[1] + 0.01)), int(math.floor(p_[2])), item]])
        elif a == "place block":
            # a block from the inventory on the ground (or block) one ahead, at the feet, if that cell is free (note 146)
            item = next((k for k in BUILD if before["inventory"].get(k, 0) > 0), None)
            yaw = before["yaw"]
            x = int(math.floor(before["pos"][0] - 1.0 * math.sin(yaw)))
            z = int(math.floor(before["pos"][2] - 1.0 * math.cos(yaw)))
            y = int(math.floor(before["pos"][1] + 0.01))
            info["placed"] = False
            if item and self.ground_ahead(before).get("drop_ahead"):
                # bridging (note 148, the owner's point): no floor ahead: crouch-walk to the very edge (staying on the
                # block underfoot), where the side of that block is in view and reach, and place a block against it
                # to make the floor ahead
                bx, bz = int(math.floor(before["pos"][0])), int(math.floor(before["pos"][2]))
                # square up to the nearest axis first, as a player would (facing diagonally after 45-degree turns, the
                # cell ahead was a corner away and every placing failed; note 150)
                sx_, sz_ = -math.sin(before["yaw"]), -math.cos(before["yaw"])
                fx_, fz_ = (int(round(math.copysign(1, sx_))), 0) if abs(sx_) >= abs(sz_) else (0, int(round(math.copysign(1, sz_))))
                x, z = bx + fx_, bz + fz_
                self.bot.call("act", ms=50, turn=0.0, pitch=0.0)
                self.bot.call("look_dir", dx=fx_, dz=fz_)
                if abs(fx_) + abs(fz_) == 1:
                    for _ in range(6):
                        p_ = self.bot.state()["pos"]
                        ahead_ = (p_[0] + 0.45 * fx_, p_[2] + 0.45 * fz_)
                        if int(math.floor(ahead_[0])) != bx or int(math.floor(ahead_[1])) != bz:
                            break
                        self.bot.act(ms=120, forward=True, sneak=True)
                    r_ = self.bot.call("place_against", ref=[bx, y - 1, bz], face=[fx_, 0, fz_], item=item)
                    info["placed"] = bool(r_.get("placed"))
                    if os.environ.get("MC_SIGHT") == "1":
                        # and look ahead again, as a player does (it was left looking straight down; note 169)
                        self.bot.call("look_dir", dx=fx_, dz=fz_)
                    if info["placed"]:
                        self.world.apply([[x, y - 1, z, item]])
                item = None   # (done: not the ordinary placing below)
            for _ in range(3):
                # the body must be clear of the cell (the server refused a block where the bot's 0.6-wide body
                # reached into it, after a step forward): ease back a little first, part of the motor program
                p_ = self.bot.state()["pos"]
                gap = max(x - (p_[0] + 0.3), (p_[0] - 0.3) - (x + 1), z - (p_[2] + 0.3), (p_[2] - 0.3) - (z + 1))
                if gap >= 0.02:
                    break
                self.bot.act(ms=90, back=True)
                time.sleep(0.15)
            if item and self.world.name_at(x, y, z) in ("air", None) and self.world.name_at(x, y - 1, z) not in ("air", None):
                if self.bot.place_table((x, y - 1, z), item=item).get("placed", False):
                    info["placed"] = True
                    self.world.apply([[x, y, z, item]])
        elif a == "jump forward":   # a running jump (note 145): clears a step up, or a one-wide trench
            self.bot.act(ms=400, forward=True, jump=True, sprint=True)
        elif a in ("turn left", "turn right"):
            self.bot.act(ms=60, turn=self.turn if a == "turn left" else -self.turn)
        elif a in ("look up", "look down"):
            self.bot.act(ms=60, pitch=0.5 if a == "look up" else -0.5)
        elif a.startswith("craft "):
            info["crafted"] = self.bot.craft(a[len("craft "):]).get("crafted", False)
        elif a in ("place table", "place furnace"):
            item = "crafting_table" if a == "place table" else "furnace"
            here = (int(math.floor(before["pos"][0])), int(math.floor(before["pos"][2])))
            info["placed"] = False
            if before["inventory"].get(item, 0) > 0:
                for turn in (0.0, math.pi / 2, -math.pi / 2, math.pi):
                    y_ = before["yaw"] + turn
                    spot = (int(math.floor(before["pos"][0] - 1.6 * math.sin(y_))),
                            int(math.floor(before["pos"][2] - 1.6 * math.cos(y_))))
                    if spot == here or self.world.name_at(spot[0], GROUND_Y, spot[1]) not in ("air", None):
                        continue
                    if self.bot.place_table((spot[0], GROUND_Y - 1, spot[1]), item=item).get("placed", False):
                        info["placed"] = True
                        self.world.apply([[spot[0], GROUND_Y, spot[1], item]])
                        break
        elif a == "smelt":
            info["smelted"] = self._smelt(before)
        elif a == "mine":
            hit = self._ahead(before, FRONT_KINDS + ("cobblestone",))
            if hit is None:
                hit = self._ahead(before, ("crafting_table", "furnace"))
            if os.environ.get("MC_SIGHT") == "1" and os.environ.get("MC_MOTOR_TARGET") == "1":
                # the motor program digs what the brain attends to (note 172), not what the clean sense finds: with
                # the brain's own vision, mining dug iron the brain had not seen, and "mining gives raw iron" never
                # came to need iron ore in front
                tgt = getattr(self, "motor_target", None)
                hit = None
                if tgt is not None:
                    name = self.world.name_at(*tgt)
                    d_ = math.dist((tgt[0] + 0.5, tgt[2] + 0.5), (before["pos"][0], before["pos"][2]))
                    if name in FRONT_KINDS + ("cobblestone", "crafting_table", "furnace") and d_ <= 4.5:
                        hit = (tuple(tgt), name)
            # the right tool for the block (a motor program); without one that can break it, nothing happens in the
            # time of one action (stone and coal need a pickaxe; iron ore a stone or iron one) (note 141)
            inv = before["inventory"]
            tool = None
            if hit is not None and hit[1] in ("stone", "cobblestone", "coal_ore", "iron_ore", "furnace"):
                ok = PICKS[:2] if hit[1] == "iron_ore" else PICKS
                tool = next((k for k in ok if inv.get(k, 0) > 0), None)
                if tool is None:
                    hit = None
            elif hit is not None and hit[1] in ("oak_log", "crafting_table"):
                tool = next((k for k in AXES if inv.get(k, 0) > 0), None)
            if hit is not None:
                had = self.server_inventory() or {}
                r = self.bot.dig(hit[0], tool=tool)
                info["mined"] = r.get("dug")
                if r.get("dug"):
                    self.world.apply([[*hit[0], "air"]])
                self._cmd(f"execute at {self.name} run tp @e[type=item,distance=..8] {self.name}")
                self.server.sync()
                if r.get("dug"):
                    # a dropped item cannot be picked up for about half a second: wait for it (else its arrival was
                    # credited to a later action; note 141)
                    end = time.time() + 1.2
                    while time.time() < end and (self.server_inventory() or {}) == had:
                        time.sleep(0.05)
        elif a == "attack":
            # with the best sword held (part of the motor program, note 144)
            sword = next((k for k in SWORDS if before["inventory"].get(k, 0) > 0), None)
            if sword:
                self.bot.call("equip", item=sword)
            had = self.server_inventory() or {}
            # a fight, as a motor program (note 144): hit the animal in front until it dies or is out of reach, as
            # "mine" takes several swings (a pig needs 2-3 hits; single hits made the outcome look like chance)
            info["hit"] = None
            for _ in range(8):
                hit = self.bot.attack().get("hit")
                if not hit:
                    break
                info["hit"] = hit
                time.sleep(0.6)   # the sword's cool-down
                st_ = self.bot.state()
                near = [e for e in st_.get("entities") or [] if e["name"] == hit]
                dist = lambda e: math.hypot(e["pos"][0] - st_["pos"][0], e["pos"][2] - st_["pos"][2])
                if os.environ.get("MC_FIGHT_FOLLOW") == "1" and near and 3.0 <= min(map(dist, near)) < 7.0:
                    # follow it up (note 163): a hit pig is knocked back and runs; a player turns to it and steps after
                    # it while it is close, and the fight went on only while it stayed within reach
                    e = min(near, key=dist)
                    self.bot.call("look_dir", dx=e["pos"][0] - st_["pos"][0], dz=e["pos"][2] - st_["pos"][2])
                    self.bot.act(ms=350, forward=True, sprint=True)
                    continue
                if not any(dist(e) < 3.6 for e in near):
                    break
            if info["hit"]:
                time.sleep(0.35)
                self._cmd(f"execute at {self.name} run tp @e[type=item,distance=..10] {self.name}")
                self.server.sync()
                end = time.time() + 0.9   # a kill's drop can be picked up only after about half a second
                while time.time() < end and (self.server_inventory() or {}) == had:
                    time.sleep(0.05)
        elif a == "eat":
            info["ate"] = self.bot.eat().get("ate")
        t_settle = time.perf_counter()
        st = self._settled()
        self.settle_s = getattr(self, "settle_s", 0.0) + time.perf_counter() - t_settle
        if self.world.apply(st["changes"]) or info.get("mined"):
            self.view.set_world(self.world.as_grid(), ground_y=GROUND_Y)
        self.last = st
        self.steps += 1
        goal = self.lesson["goal"]
        if goal == "food_level":   # fed: the food bar rose (note 144)
            got = int(st.get("food", 0)) > self.start_food
        elif goal == "elevation":   # climbed: standing `climb` blocks above the ground (note 146)
            got = int(math.floor(st["pos"][1] + 0.01)) - GROUND_Y >= int(self.lesson.get("climb", 1))
        else:
            got = goal != "none" and st["inventory"].get(goal, 0) > self.start_inv.get(goal, 0)
        reward, done = (1.0, True) if got else (0.0, False)
        timeout = self.steps >= self.lesson["max_steps"] and not done
        moved = math.hypot(st["pos"][0] - before["pos"][0], st["pos"][2] - before["pos"][2])
        turned = (st["yaw"] - before["yaw"] + math.pi) % (2 * math.pi) - math.pi
        obs = self._obs(st, motion=[(turned, moved)])
        info.update(correct=bool(done), steps=self.steps, timeout=timeout, done=done or timeout,
                    inventory=dict(st["inventory"]), final_body=obs.body)
        return obs, reward, done or timeout, info

    def _smelt(self, st):
        """Smelting as a motor program (note 138): a furnace within reach, raw iron, and fuel (coal smelts 8, a plank
        or log 1); the server swaps the items (opening the furnace through Mineflayer upset its inventory)."""
        inv = st["inventory"]
        what = next((k for k in ("porkchop", "raw_iron") if inv.get(k, 0) > 0), None)   # cooking first (note 144)
        if not self._table_near(st["pos"], block="furnace") or what is None:
            return False
        if self.fuel_left <= 0:
            fuel = next((k for k in FUEL if inv.get(k, 0) > 0), None)
            if fuel is None:
                return False
            self._cmd(f"clear {self.name} minecraft:{fuel} 1")
            self.fuel_left = FUEL[fuel]
        self.fuel_left -= 1
        self._cmd(f"clear {self.name} minecraft:{what} 1")
        self._cmd(f"give {self.name} minecraft:{'cooked_porkchop' if what == 'porkchop' else 'iron_ingot'} 1")
        self.server.sync()
        return True
