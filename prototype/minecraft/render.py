"""The bot's first-person view, drawn on the GPU (note 127): a ray-caster over the blocks around the bot, with
Minecraft's own block textures (from the official client, kept in ~/.cache/littlebrain-mc, never in the repo).

One ray per pixel steps through the block grid (Amanatides & Woo); the first non-air block hit is textured from its
face (top / side / bottom), shaded by face direction and faded into the sky with distance; leaves are see-through
where their texture is; past the edge of the grid a flat ground plane carries on to the horizon. Grass and leaves
take the plains biome's colours. Mobs and dropped items are not drawn yet.
"""
import os
from pathlib import Path

import numpy as np
import cupy as cp
from PIL import Image

TEX = Path(os.environ.get("MC_TEXTURES", Path.home() / ".cache/littlebrain-mc/26.1/textures"))
AIR = {"air", "cave_air", "void_air"}
NOT_DRAWN = ("short_grass", "tall_grass", "fern", "dandelion", "poppy", "torch", "water", "lava")
if os.environ.get("MC_DRAW_FLUIDS") == "1":   # water and lava drawn (note 176: the survival world has both)
    NOT_DRAWN = ("short_grass", "tall_grass", "fern", "dandelion", "poppy", "torch")
TINT_GRASS = ("grass_block_top", "short_grass", "tall_grass", "fern")
TINT_FOLIAGE = ("oak_leaves", "birch_leaves", "spruce_leaves", "jungle_leaves", "acacia_leaves", "dark_oak_leaves")
FACES = {   # block: (top, side, bottom) texture names; anything else uses <block>.png on every face
    "grass_block": ("grass_block_top", "grass_block_side", "dirt"),
    "oak_log": ("oak_log_top", "oak_log", "oak_log_top"),
    "crafting_table": ("crafting_table_top", "crafting_table_front", "oak_planks"),
    "furnace": ("furnace_top", "furnace_front", "furnace_top"),
    "snow_block": ("snow", "snow", "snow"),
    "water": ("water_still", "water_still", "water_still"),
    "lava": ("lava_still", "lava_still", "lava_still"),
}
WATER_TINT = np.array([0.25, 0.46, 0.89], np.float32)   # the plains biome's water colour
# creatures as boxes of their colours, stamped into the grid each frame (note 176): (body colour, spot colour)
MOBS = {"zombie": ((0.30, 0.55, 0.42), (0.20, 0.30, 0.65)), "skeleton": ((0.80, 0.80, 0.78), (0.55, 0.55, 0.55)),
        "creeper": ((0.35, 0.72, 0.30), (0.10, 0.20, 0.10)), "spider": ((0.22, 0.18, 0.16), (0.65, 0.10, 0.10)),
        "pig": ((0.94, 0.64, 0.64), (0.85, 0.50, 0.50)), "cow": ((0.35, 0.25, 0.18), (0.90, 0.90, 0.88)),
        "sheep": ((0.92, 0.92, 0.90), (0.75, 0.70, 0.65)), "chicken": ((0.97, 0.97, 0.97), (0.85, 0.20, 0.15))}

_KERNEL = r'''
extern "C" __global__ void cast(const unsigned short* grid, int nx, int ny, int nz, float ox, float oy, float oz,
    const int* faces, const unsigned char* solid, const float* tex, int ntex,
    float ex, float ey, float ez, float fx, float fy, float fz, float rx, float ry, float rz,
    float ux, float uy, float uz, float tanh_, float tanv, int W, int H, float maxd, float ground_y,
    int ground_tex, float* out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    float u = (2.0f * (px + 0.5f) / W - 1.0f) * tanh_, v = (1.0f - 2.0f * (py + 0.5f) / H) * tanv;
    float dx = fx + u * rx + v * ux, dy = fy + u * ry + v * uy, dz = fz + u * rz + v * uz;
    float inv = rsqrtf(dx * dx + dy * dy + dz * dz); dx *= inv; dy *= inv; dz *= inv;
    // the sky: brighter toward the horizon
    float sr = 0.47f + 0.25f * (1.0f - fmaxf(dy, 0.0f)), sg = 0.65f + 0.2f * (1.0f - fmaxf(dy, 0.0f)), sb = 1.0f;
    float px0 = ex - ox, py0 = ey - oy, pz0 = ez - oz;      // the eye in grid coordinates
    int ix = (int)floorf(px0), iy = (int)floorf(py0), iz = (int)floorf(pz0);
    int stx = dx > 0 ? 1 : -1, sty = dy > 0 ? 1 : -1, stz = dz > 0 ? 1 : -1;
    float tdx = fabsf(1.0f / dx), tdy = fabsf(1.0f / dy), tdz = fabsf(1.0f / dz);
    float tmx = (dx > 0 ? (ix + 1 - px0) : (px0 - ix)) * tdx;
    float tmy = (dy > 0 ? (iy + 1 - py0) : (py0 - iy)) * tdy;
    float tmz = (dz > 0 ? (iz + 1 - pz0) : (pz0 - iz)) * tdz;
    float t = 0.0f; int axis = -1;
    float cr = sr, cg = sg, cb = sb;
    bool hit = false;
    for (int n = 0; n < 512 && t < maxd; n++) {
        if (ix >= 0 && iy >= 0 && iz >= 0 && ix < nx && iy < ny && iz < nz && axis >= 0) {
            int id = grid[(iy * nz + iz) * nx + ix];
            if (id && solid[id]) {
                float hx = px0 + dx * t, hy = py0 + dy * t, hz = pz0 + dz * t, tu, tv; int face; float shade;
                if (axis == 1) { face = dy < 0 ? 0 : 2; tu = hx - floorf(hx); tv = hz - floorf(hz); shade = dy < 0 ? 1.0f : 0.5f; }
                else if (axis == 0) { face = 1; tu = hz - floorf(hz); tv = 1.0f - (hy - floorf(hy)); shade = 0.8f; }
                else { face = 1; tu = hx - floorf(hx); tv = 1.0f - (hy - floorf(hy)); shade = 0.65f; }
                int ti = faces[id * 3 + face];
                int sx = min(15, (int)(tu * 16.0f)), sy = min(15, (int)(tv * 16.0f));
                const float* tx = tex + ((ti * 16 + sy) * 16 + sx) * 4;
                if (tx[3] > 0.5f) {
                    float fog = fminf(t / maxd, 1.0f); fog = fog * fog;
                    cr = (tx[0] * shade) * (1 - fog) + sr * fog; cg = (tx[1] * shade) * (1 - fog) + sg * fog;
                    cb = (tx[2] * shade) * (1 - fog) + sb * fog; hit = true; break;
                }
            }
        }
        if (tmx < tmy && tmx < tmz) { t = tmx; tmx += tdx; ix += stx; axis = 0; }
        else if (tmy < tmz) { t = tmy; tmy += tdy; iy += sty; axis = 1; }
        else { t = tmz; tmz += tdz; iz += stz; axis = 2; }
        bool outside = ix < -1 || iy < -1 || iz < -1 || ix > nx || iy > ny || iz > nz;
        if (outside) break;
    }
    if (!hit && dy < 0.0f) {                               // past the grid: the flat ground to the horizon
        float tg = (ground_y - ey) / dy;
        if (tg > 0.0f) {
            float gx = ex + dx * tg, gz = ez + dz * tg;
            int sx = (int)((gx - floorf(gx)) * 16.0f), sy = (int)((gz - floorf(gz)) * 16.0f);
            const float* tx = tex + ((ground_tex * 16 + min(sy, 15)) * 16 + min(sx, 15)) * 4;
            float fog = fminf(tg / (maxd * 2.5f), 1.0f);
            cr = tx[0] * (1 - fog) + sr * fog; cg = tx[1] * (1 - fog) + sg * fog; cb = tx[2] * (1 - fog) + sb * fog;
        }
    }
    int o = (py * W + px) * 3;
    out[o] = cr; out[o + 1] = cg; out[o + 2] = cb;
}
'''


def _colormap(name, temperature=0.8, downfall=0.4):
    """The plains biome's colour from Minecraft's colour map (as the game picks it)."""
    img = np.asarray(Image.open(TEX / f"{name}.png").convert("RGB"), np.float32) / 255
    x = int((1 - temperature) * 255)
    y = int((1 - downfall * temperature) * 255)
    return img[y, x]


class Renderer:
    def __init__(self, width=320, height=180, fov=70.0, max_distance=40.0):
        self.W, self.H, self.fov, self.maxd = width, height, fov, max_distance
        self.kernel = cp.RawKernel(_KERNEL, "cast")
        self.tex_index, self.tex = {}, []
        self.grass, self.foliage = _colormap("grass"), _colormap("foliage")
        self.palette_ids = {}
        self.out = cp.zeros((height, width, 3), cp.float32)

    def _mob_texture(self, name):
        key = "mob:" + name
        if key in self.tex_index:
            return self.tex_index[key]
        body, spot = MOBS[name]
        rng = np.random.default_rng(len(name))
        img = np.ones((16, 16, 4), np.float32)
        img[..., :3] = body
        m = rng.random((16, 16)) < 0.18
        img[m, :3] = spot
        self.tex_index[key] = len(self.tex)
        self.tex.append(img)
        return self.tex_index[key]

    def _texture(self, name):
        if name in self.tex_index:
            return self.tex_index[name]
        path = TEX / "block" / f"{name}.png"
        if path.exists():
            img = np.asarray(Image.open(path).convert("RGBA"), np.float32)[:16, :16] / 255
        else:
            img = np.zeros((16, 16, 4), np.float32)
            img[..., 0], img[..., 2], img[..., 3] = 1.0, 1.0, 1.0   # unknown block: magenta
        if name in ("water_still", "water_flow"):
            img[..., :3] *= WATER_TINT
        if name in TINT_GRASS:
            img[..., :3] *= self.grass
        elif name in TINT_FOLIAGE:
            img[..., :3] *= self.foliage
        self.tex_index[name] = len(self.tex)
        self.tex.append(img)
        return self.tex_index[name]

    def set_world(self, grid, ground_y):
        """grid: Bot.grid() (origin, blocks[y, z, x], palette)."""
        pal = grid["palette"]
        faces = np.zeros((len(pal), 3), np.int32)
        solid = np.zeros(len(pal), np.uint8)
        for i, name in enumerate(pal):
            if name in AIR or name.startswith(NOT_DRAWN):
                continue
            solid[i] = 1
            top, side, bottom = FACES.get(name, (name, name, name))
            faces[i] = [self._texture(top), self._texture(side), self._texture(bottom)]
        self.air_ids = {i for i in range(len(pal)) if solid[i] == 0}
        self.mob_ids = {}
        for k in MOBS:   # creatures after the blocks in the palette (drawn by stamping, note 176)
            i = len(faces)
            faces = np.vstack([faces, [[self._mob_texture(k)] * 3]]).astype(np.int32)   # (the kernel reads int32)
            solid = np.append(solid, np.uint8(1))
            self.mob_ids[k] = i
        self.ground_tex = self._texture("grass_block_top")
        self.d_tex = cp.asarray(np.stack(self.tex))
        self.d_faces, self.d_solid = cp.asarray(faces), cp.asarray(solid)
        self.h_grid = np.ascontiguousarray(grid["blocks"], np.uint16)
        self.d_grid = cp.asarray(self.h_grid)
        ny, nz, nx = grid["blocks"].shape                           # stored [y, z, x]
        self.dims = (nx, ny, nz)
        self.origin = grid["origin"].astype(np.float32)
        self.ground_y = float(ground_y)

    def draw(self, pos, yaw, pitch, eye_height=1.62, entities=None, light=1.0):
        """The first-person view (H, W, 3, values 0-1) from a bot at pos with Mineflayer's yaw and pitch (radians).
        `entities`: creatures [{name, pos, h}] drawn as boxes; `light`: the light level, 0-1 (night, note 176)."""
        stamped = False
        if entities and getattr(self, "mob_ids", None):
            g_ = self.h_grid.copy()
            ox_, oy_, oz_ = self.origin
            for e_ in entities:
                k_ = self.mob_ids.get(e_.get("name"))
                if k_ is None:
                    continue
                x_, z_ = int(np.floor(e_["pos"][0])) - int(ox_), int(np.floor(e_["pos"][2])) - int(oz_)
                y0_ = int(np.floor(e_["pos"][1] + 0.01)) - int(oy_)
                for y_ in range(y0_, y0_ + max(1, int(np.ceil(e_.get("h", 1) - 0.05)))):
                    if 0 <= y_ < g_.shape[0] and 0 <= z_ < g_.shape[1] and 0 <= x_ < g_.shape[2] and g_[y_, z_, x_] in self.air_ids:
                        g_[y_, z_, x_] = k_
                        stamped = True
            if stamped:
                self.d_grid = cp.asarray(g_)
        f = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], np.float32)
        r = np.cross(f, [0.0, 1.0, 0.0]).astype(np.float32)
        r /= np.linalg.norm(r) + 1e-9
        u = np.cross(r, f).astype(np.float32)
        tv = np.tan(np.radians(self.fov) / 2)
        th = tv * self.W / self.H
        e = np.asarray(pos, np.float32) + np.array([0, eye_height, 0], np.float32)
        nx, ny, nz = self.dims
        ox, oy, oz = self.origin
        block = (16, 16)
        grid_ = ((self.W + 15) // 16, (self.H + 15) // 16)
        f32 = np.float32
        self.kernel(grid_, block, (self.d_grid, np.int32(nx), np.int32(ny), np.int32(nz), f32(ox), f32(oy), f32(oz),
                                   self.d_faces, self.d_solid, self.d_tex, np.int32(len(self.tex)),
                                   f32(e[0]), f32(e[1]), f32(e[2]), f32(f[0]), f32(f[1]), f32(f[2]),
                                   f32(r[0]), f32(r[1]), f32(r[2]), f32(u[0]), f32(u[1]), f32(u[2]), f32(th), f32(tv),
                                   np.int32(self.W), np.int32(self.H), f32(self.maxd), f32(self.ground_y),
                                   np.int32(self.ground_tex), self.out))
        if stamped:
            self.d_grid = cp.asarray(self.h_grid)
        out = cp.asnumpy(self.out)
        return out * float(light) if light < 1.0 else out
