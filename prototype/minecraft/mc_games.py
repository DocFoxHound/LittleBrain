"""Minecraft tasks as LittleBrain games (note 127): the same reset/step interface as prototype/games, so BrainAgent plays
them unchanged. The brain sees the bot's first-person view (render.py) and feels its own turns and steps (obs.motion,
for the head-direction and grid cells, note 83).

ReachGold: in a walled room (16 x 16, a different wool colour on each wall), the bot starts at the centre facing a
random way; a gold block stands 2-5 blocks away. Reach it (within
1.6 blocks) for +1; 40 steps at most. Actions: forward, turn left, turn right (22.5°), jump forward.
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

GROUND_Y = -60          # the flat world's surface (blocks stand on y = -61)
TURN = math.pi / 8


class ReachGold(Game):
    action_names = ("forward", "turn left", "turn right", "jump forward")
    n_actions = 4

    def __init__(self, server, seed=0, name="brain0", centre=(0, 0), radius=(2.0, 5.0), max_steps=40,
                 size=(320, 180), step_ms=300, view_angle=None, fov=70.0, turn_degrees=22.5):
        """view_angle (degrees): place the gold within this angle of where the bot faces (a curriculum: start with
        the gold in view, widen later); None = anywhere."""
        self.view_angle = view_angle
        self.turn = math.radians(turn_degrees)
        self.server, self.name, self.rng = server, name, np.random.default_rng(seed)
        self.centre, self.radius, self.max_steps, self.step_ms = centre, radius, max_steps, step_ms
        self.chance = None
        self.bot = Bot(name)
        self.view = Renderer(*size, fov=fov)
        self.gold = None
        self.server.command("gamerule doDaylightCycle false")
        self.server.command("time set noon")
        self._build_room()

    def _build_room(self, half=8):
        """A walled room around the centre, a different wool on each side (landmarks to tell direction by)."""
        cx, cz = self.centre
        y0, y1 = GROUND_Y, GROUND_Y + 1
        self.server.command(f"fill {cx - half} {y0} {cz - half} {cx + half} {y1 + 2} {cz + half} minecraft:air")
        walls = {"north": (cx - half, cz - half, cx + half, cz - half, "blue_wool"),
                 "south": (cx - half, cz + half, cx + half, cz + half, "white_wool"),
                 "west": (cx - half, cz - half, cx - half, cz + half, "lime_wool"),
                 "east": (cx + half, cz - half, cx + half, cz + half, "red_wool")}
        for x1, z1, x2, z2, block in walls.values():
            self.server.command(f"fill {x1} {y0} {z1} {x2} {y1} {z2} minecraft:{block}")

    def _frame(self, st):
        return self.view.draw(st["pos"], st["yaw"], st["pitch"]).astype(np.float32)

    def _sync_world(self):
        st = self.bot.state()
        self.view.set_world(self.bot.grid(r=16, down=4, up=12), ground_y=GROUND_Y)
        return st

    def reset(self):
        cx, cz = self.centre
        if self.gold is not None:
            self.server.command(f"setblock {self.gold[0]} {GROUND_Y} {self.gold[1]} minecraft:air")
        face = self.rng.uniform(-180, 180)
        self.server.command(f"tp {self.name} {cx + 0.5} {GROUND_Y} {cz + 0.5} {face:.1f} 0", wait=0.4)
        dist = self.rng.uniform(*self.radius)
        if self.view_angle is None:
            ang = self.rng.uniform(0, 2 * math.pi)
            dx, dz = math.cos(ang), math.sin(ang)
        else:   # within view_angle of the way the bot faces (Mineflayer yaw: facing (-sin yaw, -cos yaw))
            yaw = self.bot.state()["yaw"] + math.radians(self.rng.uniform(-self.view_angle, self.view_angle))
            dx, dz = -math.sin(yaw), -math.cos(yaw)
        self.gold = (int(math.floor(cx + 0.5 + dist * dx)), int(math.floor(cz + 0.5 + dist * dz)))
        if self.gold == (cx, cz):
            self.gold = (cx + 2, cz)
        self.server.command(f"setblock {self.gold[0]} {GROUND_Y} {self.gold[1]} minecraft:gold_block")
        self.steps = 0
        st = self._sync_world()
        self.last = st
        fx, fz = -math.sin(st["yaw"]), -math.cos(st["yaw"])
        gx, gz = self.gold[0] + 0.5 - st["pos"][0], self.gold[1] + 0.5 - st["pos"][2]
        n = math.hypot(gx, gz) or 1.0
        self.start_angle = math.degrees(math.acos(max(-1.0, min(1.0, (fx * gx + fz * gz) / n))))
        return Observation(self._frame(st), body={"from_home": 1.0})

    def gold_screen_x(self, st):
        """Where the gold's centre is across the view (0 left, 1 right), or None if it is out of view."""
        fx, fz = -math.sin(st["yaw"]), -math.cos(st["yaw"])
        rx, rz = -fz, fx      # the view's right-hand direction... (checked below by sign)
        gx, gz = self.gold[0] + 0.5 - st["pos"][0], self.gold[1] + 0.5 - st["pos"][2]
        ahead = fx * gx + fz * gz
        if ahead <= 0.1:
            return None
        side = (math.cos(st["yaw"]) * gx - math.sin(st["yaw"]) * gz) / ahead    # +: to the right
        half = math.tan(math.radians(self.view.fov) / 2) * self.view.W / self.view.H
        x = 0.5 + 0.5 * side / half
        return x if 0.0 <= x <= 1.0 else None

    def _distance(self, st):
        x, _, z = st["pos"]
        return math.hypot(x - (self.gold[0] + 0.5), z - (self.gold[1] + 0.5))

    def step(self, action):
        a = int(action)
        before = self.last
        if a == 0:
            self.bot.act(ms=self.step_ms, forward=True)
        elif a == 1:
            self.bot.act(ms=60, turn=self.turn)
        elif a == 2:
            self.bot.act(ms=60, turn=-self.turn)
        else:
            self.bot.act(ms=self.step_ms, forward=True, jump=True)
        st = self.bot.state()
        self.last = st
        self.steps += 1
        moved = math.hypot(st["pos"][0] - before["pos"][0], st["pos"][2] - before["pos"][2])
        turned = (st["yaw"] - before["yaw"] + math.pi) % (2 * math.pi) - math.pi
        d = self._distance(st)
        reached = d < 1.6
        timeout = self.steps >= self.max_steps
        info = {"correct": reached, "distance": d, "steps": self.steps, "timeout": timeout and not reached,
                "done": reached or timeout, "start_angle": self.start_angle}
        return (Observation(self._frame(st), motion=[(turned, moved)]), 1.0 if reached else 0.0,
                reached or timeout, info)

    def close(self):
        self.bot.close()
