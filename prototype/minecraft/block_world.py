"""The blocks around the bot, kept on the Python side (note 133): the grid the bot reported, updated with the block
changes it reports, so the renderer stays current and the crosshair block can be found by a ray."""
import math

import numpy as np

AIR = {"air", "cave_air", "void_air"}


class World:
    def __init__(self, grid):
        self.origin = np.array(grid["origin"], int)
        self.blocks = grid["blocks"].copy()                 # [y, z, x]
        self.palette = list(grid["palette"])
        self.index = {n: i for i, n in enumerate(self.palette)}

    def _id(self, name):
        if name not in self.index:
            self.index[name] = len(self.palette)
            self.palette.append(name)
        return self.index[name]

    def apply(self, changes):
        """Block changes from Bot.state(): [[x, y, z, name], ...]; True if any landed inside the grid."""
        hit = False
        for x, y, z, name in changes:
            ix, iy, iz = x - self.origin[0], y - self.origin[1], z - self.origin[2]
            if 0 <= iy < self.blocks.shape[0] and 0 <= iz < self.blocks.shape[1] and 0 <= ix < self.blocks.shape[2]:
                self.blocks[iy, iz, ix] = self._id(name)
                hit = True
        return hit

    def name_at(self, x, y, z):
        ix, iy, iz = x - self.origin[0], y - self.origin[1], z - self.origin[2]
        if 0 <= iy < self.blocks.shape[0] and 0 <= iz < self.blocks.shape[1] and 0 <= ix < self.blocks.shape[2]:
            return self.palette[self.blocks[iy, iz, ix]]
        return None

    def as_grid(self):
        return dict(origin=self.origin, blocks=self.blocks, palette=self.palette)

    def crosshair(self, pos, yaw, pitch, reach=4.5, eye=1.62):
        """The first solid block along the view (Mineflayer yaw/pitch), within reach: ((x, y, z), name) or None."""
        d = np.array([-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
        p = np.array(pos, float) + np.array([0.0, eye, 0.0])
        t = 0.0
        while t < reach:
            q = p + d * t
            b = (int(math.floor(q[0])), int(math.floor(q[1])), int(math.floor(q[2])))
            n = self.name_at(*b)
            if n is not None and n not in AIR and not n.startswith(("short_grass", "tall_grass")):
                return b, n
            t += 0.05
        return None
