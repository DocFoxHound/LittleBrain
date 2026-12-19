"""The survival world (Phase C, notes 175-177): the crafting world's body, senses and motor programs, played in a
generated Minecraft world instead of the training room.

Each episode the bot is put at a seeded place in the generated world (the second local server, `MC_SERVER_DIR`); a
small arena (13 x 13) is levelled there so a lesson's pieces can be laid out (a stone to fetch, a lava pool or a drop in
the way, a zombie); beyond it the generated land carries on. The block snapshot, the planner's map and the view follow
the bot. New senses: health, night, and hostile creatures seen and within reach (as the pig, note 144); the view draws
creatures and night (note 176). Lava and water are not ground to stand on.

Lessons (`set_lesson(kind=...)`):
  "fetch"   a stone column 6 ahead, with `hazard` between: None, "lava" (a pool across the way, 3 wide, to go around or
            bridge), "drop" (a pit 3 deep and 2 wide across the way), "water" (a pool across the way);
            goal "cobblestone"; with `unharmed`, a success only without losing health
  "zombie"  a zombie 6 away (at night); goal "survive" (alive and unharmed at the end) or "rotten_flesh" (killed)
  "nightfall" the evening just before dark, two zombies 8 away to the sides; goal "survive"
  "wild"    the generated land as it is, from nothing (or a kit), at `time` (ticks: 0 morning, 12500 dusk); goal "survive"
"""
import math
import os
import time

import numpy as np

from mc_craft import CraftWorld, ACTIONS, FRONT_KINDS, GOALS   # noqa: F401
from block_world import World

HOSTILE = ("zombie", "skeleton", "creeper", "spider")
NOT_GROUND = ("air", None, "short_grass", "tall_grass", "water", "lava", "fern", "dandelion", "poppy", "snow")
SURVIVAL_GOALS = ("survive", "rotten_flesh")


class SurvivalWorld(CraftWorld):
    def __init__(self, server, seed=0, **kw):
        super().__init__(server, seed=seed, **kw)
        self.half = 12   # the planner's map: 12 blocks round the bot
        self.centre = (0, 0)

    def set_lesson(self, **lesson):
        super().set_lesson(**{**dict(kind="fetch", hazard=None, unharmed=False, night=False, spot=None), **lesson})

    # ---------------------------------------------------------------- an episode
    def reset(self):
        L = self.lesson
        self._cmd(f"clear {self.name}")
        self._cmd("kill @e[type=item]")
        self._cmd(f"kill @e[type=!player,distance=..64]")
        self._cmd(f"effect clear {self.name}")
        self._cmd(f"gamemode survival {self.name}")
        self._cmd("difficulty easy")
        self._cmd(f"time set {'night' if L.get('night') else 'day'}")
        # a place in the generated world, seeded: within 300 blocks of the world's centre
        if L.get("spot") is not None:
            cx, cz = L["spot"]
        else:
            cx, cz = int(self.rng.integers(-300, 300)), int(self.rng.integers(-300, 300))
        self._cmd(f"spreadplayers {cx} {cz} 0 1 false {self.name}")
        self.server.sync()
        st = self._settled(quiet=True)
        x0, y0, z0 = int(math.floor(st["pos"][0])), int(math.floor(st["pos"][1] + 0.01)), int(math.floor(st["pos"][2]))
        if L["kind"] != "wild":   # the arena: level ground 13 x 13, air above ("wild": the land as it is)
            self._cmd(f"fill {x0 - 6} {y0} {z0 - 6} {x0 + 6} {y0 + 8} {z0 + 6} minecraft:air")
            self._cmd(f"fill {x0 - 6} {y0 - 1} {z0 - 6} {x0 + 6} {y0 - 1} {z0 + 6} minecraft:grass_block")
            self._cmd(f"fill {x0 - 6} {y0 - 4} {z0 - 6} {x0 + 6} {y0 - 2} {z0 + 6} minecraft:dirt")
        if L.get("time") is not None:
            self._cmd(f"time set {int(L['time'])}")
        face = float(self.rng.choice([0.0, 90.0, 180.0, -90.0]))
        self._cmd(f"tp {self.name} {x0 + 0.5} {y0} {z0 + 0.5} {face:.1f} 0")
        fx, fz = int(round(-math.sin(math.radians(face)))), int(round(math.cos(math.radians(face))))
        px, pz = -fz, fx
        at = lambda d: (x0 + fx * d, z0 + fz * d)
        expect = {}
        if L["kind"] == "fetch":
            sx, sz = at(6)
            self._cmd(f"fill {sx} {y0} {sz} {sx} {y0 + 2} {sz} minecraft:stone")
            expect.update({(sx, y0 + j, sz): "stone" for j in range(3)})
            hz = L.get("hazard")
            for d in (3, 4) if hz in ("lava", "water", "drop") else ():
                ax, az = at(d)
                if hz == "drop":
                    self._cmd(f"fill {ax - px} {y0 - 3} {az - pz} {ax + px} {y0 - 1} {az + pz} minecraft:air")
                else:   # a pool 3 wide across the way, one deep
                    self._cmd(f"fill {ax - px} {y0 - 1} {az - pz} {ax + px} {y0 - 1} {az + pz} minecraft:{hz}")
                    expect[(ax, y0 - 1, az)] = hz
        elif L["kind"] in ("zombie", "nightfall"):
            # zombies (with helmets, so daylight does not burn them): one 6 ahead, or for nightfall two 8 away to the
            # sides, and the evening just before dark
            spots = [at(6)] if L["kind"] == "zombie" else [(x0 + px * 8, z0 + pz * 8), (x0 - px * 8, z0 - pz * 8)]
            for zx, zz in spots:
                self._cmd(f"summon minecraft:zombie {zx + 0.5} {y0} {zz + 0.5} "
                          "{ArmorItems:[{},{},{},{id:\"minecraft:leather_helmet\",count:1}]}")
            if L["kind"] == "nightfall":
                self._cmd("time set 12600")
        start = dict(L.get("start") or {})
        if L.get("kits"):
            for k, n in L["kits"][int(self.rng.integers(len(L["kits"])))].items():
                start[k] = start.get(k, 0) + n
        for item, n in start.items():
            self._cmd(f"give {self.name} minecraft:{item} {int(n)}")
        self._cmd(f"effect give {self.name} minecraft:saturation 1 20 true")
        self._cmd(f"effect give {self.name} minecraft:instant_health 1 5 true")
        self.server.sync()
        st = self._settled(quiet=True)
        for _ in range(15):
            self._snapshot(st)
            if all(self.world.name_at(*p) == k for p, k in expect.items()):
                break
            time.sleep(0.1)
        t0 = time.time()
        while time.time() - t0 < 3.0 and any(st["inventory"].get(k, 0) < int(n) for k, n in start.items()):
            time.sleep(0.1)
            st = self._settled()
        self.last, self.goal_pos = st, None
        self.memory = {}
        self.fuel_left, self.steps = 0, 0
        self.start_inv = dict(st["inventory"])
        self.start_food = int(st.get("food", 20))
        self.start_health = float(st.get("health", 20))
        self.min_health = self.start_health
        self.ground = y0
        if os.environ.get("MC_ROUTES") == "1":
            self.remember(st)
        return self._obs(st, first=True)

    def _snapshot(self, st):
        """The blocks round the bot, and the view and map from them (they follow the bot)."""
        self.world = World(self.bot.grid(r=16, down=6, up=10))
        self.centre = (int(math.floor(st["pos"][0])), int(math.floor(st["pos"][2])))
        self.view.set_world(self.world.as_grid(), ground_y=int(math.floor(st["pos"][1] + 0.01)))

    def step(self, action):
        obs, reward, done, info = super().step(action)
        st = self.last
        if math.dist(self.centre, (st["pos"][0], st["pos"][2])) > 6:
            self._snapshot(st)
        else:   # (the crafting world redraws with the room's ground level)
            self.view.set_world(self.world.as_grid(), ground_y=int(math.floor(st["pos"][1] + 0.01)))
        obs = self._obs(st)
        goal = self.lesson["goal"]
        health = float(st.get("health", 20))
        harmed = health < self.start_health - 0.5
        info["health"], info["harmed"] = health, harmed
        dead = bool(st.get("dead")) or health <= 0
        self.min_health = min(getattr(self, "min_health", 20.0), health)
        info["min_health"] = self.min_health
        if goal == "survive":
            ok = not dead   # (alive at the end: health comes back; the lowest it fell to is in info["min_health"])
            done_ = dead or self.steps >= self.lesson["max_steps"]
            info.update(correct=bool(done_ and ok), done=done_)
            return obs, (1.0 if done_ and ok else 0.0), done_, info
        if self.lesson.get("unharmed") and info.get("correct") and harmed:
            info["correct"] = False
            reward = 0.0
        if dead:
            info.update(done=True, correct=False)
            return obs, 0.0, True, info
        return obs, reward, done, info

    # ---------------------------------------------------------------- the senses
    def facts(self, st):
        f = super().facts(st)
        f["elevation"] = max(0, int(math.floor(st["pos"][1] + 0.01)) - int(getattr(self, "ground", st["pos"][1])))
        f["health"] = int(round(st.get("health", 20)))
        f["hurt"] = int(f["health"] < 20)
        # perched: no place a creature could stand within a step round the bot (on a pillar), so nothing walks up
        # to it (note 179: "two blocks up" from where it began was a hillside in the wild)
        bx, bz = int(math.floor(st["pos"][0])), int(math.floor(st["pos"][2]))
        by = int(math.floor(st["pos"][1] + 0.01))
        solid_ = lambda x, y, z: self.world.name_at(x, y, z) not in NOT_GROUND
        stand_ = lambda x, y, z: solid_(x, y - 1, z) and not solid_(x, y, z) and not solid_(x, y + 1, z)
        f["perched"] = int(solid_(bx, by - 1, bz) and not any(
            stand_(bx + dx, by + dy, bz + dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) for dy in (-2, -1, 0, 1)))
        t = st.get("time")
        f["night"] = int(t is not None and 13000 <= t <= 23000)
        for k in HOSTILE:   # (clean senses for now, as the pig's were: recognition comes with the creatures' patches)
            f["front_" + k] = int(self._animal_ahead(st, k, 3.5, 40.0))
            f["seen_" + k] = int(self._animal_ahead(st, k, 12.0, 25.0))
        return f

    def space_map(self, st, f):
        """The planner's map round the bot (12 blocks; not the room): lava and water are no ground to stand on."""
        h = self.half
        bx, bz = int(math.floor(st["pos"][0])), int(math.floor(st["pos"][2]))
        by = int(math.floor(st["pos"][1] + 0.01))
        xs, ys, zs = range(bx - h, bx + h + 1), range(by - 4, by + 6), range(bz - h, bz + h + 1)
        solid = np.zeros((len(xs), len(ys), len(zs)), bool)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                for k, z in enumerate(zs):
                    solid[i, j, k] = self.world.name_at(x, y, z) not in NOT_GROUND
        return dict(origin=(bx - h, by - 4, bz - h), solid=solid, pos=tuple(st["pos"]), yaw=st["yaw"],
                    blocks=int(f.get("blocks_carried", 0)), targets=dict(getattr(self, "memory", None) or {}))

    def _obs(self, st, first=False, motion=None):
        obs = super()._obs(st, first=first, motion=motion)
        t = st.get("time")
        night = t is not None and 13000 <= t <= 23000
        # the view with creatures and the light of the time of day (note 176)
        img = self.view.draw(st["pos"], st["yaw"], st["pitch"], entities=st.get("entities"),
                             light=0.3 if night else 1.0).astype(np.float32)
        obs.image = img
        if isinstance(obs.body.get("goal"), str) and obs.body["goal"] in SURVIVAL_GOALS:
            obs.body["goal_amount"] = None
        return obs
