"""
A retina for LittleBrain (note 72): the eye as a filter bank, the way the real retina pre-processes light.

The brain's eye used to be 256 grey point samples. A real retina sends ~20 kinds of ganglion-cell output. This
models the main ones as functional filters (computed, like the old retina input, not simulated cell by cell):

  RET.on / RET.off       midget (parvocellular) ON and OFF centre-surround cells: fine contrast detail.
                         Difference of Gaussians, surround 3x the centre (Enroth-Cugell & Robson 1966).
  RET.rg_on / RET.rg_off midget red-green opponent cells: L-cone centre against M-cone surround (Dacey 2000).
  RET.by                 small bistratified blue-ON cells: S cones against L+M (Dacey & Lee 1994).
  RET.ton / RET.toff     parasol (magnocellular) transient cells: respond to change between frames; larger fields.
  RET.ds0..3             ON-OFF direction-selective cells, 4 directions (Barlow & Levick 1965), as correlation
                         detectors on the parasol signal (Reichardt-style).
  retina                 the old 8x8 light-level input, kept for older pathways (e.g. light to the SCN clock,
                         like intrinsically photosensitive ganglion cells).

Fovea (cortical magnification): every channel sits on a uniform map, but the map is warped onto the visual field
so the centre is sampled densely and sharply and the periphery sparsely and blurrily: a map point at distance r
(0..1) from the map centre looks at visual-field radius r^GAMMA, and its receptive field grows with eccentricity.
Downstream visual areas inherit the magnification because they sit on the same map.

Contrast is divided by local mean light (Weber adaptation) and squashed to firing rates in [0, 1].
"""

import os

import numpy as np

GAMMA = 2.0            # foveal magnification: field radius = map radius ** GAMMA
RF_SCALE = 0.6         # centre sigma relative to the local spacing of cells
PARASOL_SCALE = 2.0    # parasol cells have ~2x larger fields than midget cells
GAIN = 4.0             # contrast -> rate
MIN_SIGMA_PX = 0.6     # smallest centre field, in pixels of the incoming picture
DS_GAIN = 160.0        # direction-selective cells (was 16: too weak for textures such as random dots, note 74)

PARVO = ("RET.on", "RET.off", "RET.rg_on", "RET.rg_off")
KONIO = ("RET.by",)
MAGNO = ("RET.ton", "RET.toff")
DS = ("RET.ds0", "RET.ds1", "RET.ds2", "RET.ds3")   # preferred directions: right, down, left, up
CHANNELS = PARVO + KONIO + MAGNO + DS
DIRS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], np.float64)


def cones(image):
    """RGB in [0,1] (or grey) -> L, M, S cone images (a simple linear approximation)."""
    img = np.asarray(image, np.float32)
    if img.ndim == 2:
        return img, img, img
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return 0.6 * r + 0.4 * g, 0.3 * r + 0.7 * g, b


def _blur(img, sigma):
    """Gaussian blur with sigma in pixels (FFT, wrap-free by padding)."""
    if sigma < 0.3:
        return img
    h, w = img.shape
    pad = int(min(3 * sigma, max(h, w)))
    p = np.pad(img, pad, mode="edge")
    H, W = p.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    out = np.fft.irfft2(np.fft.rfft2(p) * g, s=p.shape)
    return out[pad:pad + h, pad:pad + w].astype(np.float32)


class Retina:
    """Samples images for one brain. gaze: where the fovea points, in image coordinates [0,1]^2.
    extent: how much of the image the eye covers (1 = the whole image when looking at its centre)."""

    def __init__(self, brain, gaze=(0.5, 0.5), extent=1.0):
        self.b = brain
        self.gaze, self.extent = np.array(gaze, np.float64), float(extent)
        self.keys = [k for k in CHANNELS if k in brain.pos]
        self.prev = None
        self._attn_rng = np.random.default_rng(int(getattr(brain, "seed_", 0) or 0) + 31337)
        self.attn_choice = None
        from edges import EdgeCells
        self.edges = EdgeCells(brain)   # V1 edge cells, if the brain has them (note 85)
        self.geo = {}
        for k in self.keys + (["retina"] if "retina" in brain.pos else []):
            gs = getattr(brain, "grid", {}).get(k, 8)
            c = 2 * brain.pos[k] - 1                          # map position, centred, in [-1, 1]
            r = np.minimum(np.linalg.norm(c, axis=1), 1.0)
            spacing = GAMMA * np.maximum(r, 1.0 / gs) ** (GAMMA - 1) * (2.0 / gs)   # field units per map tile
            scale = PARASOL_SCALE if (k in MAGNO or k in DS) else 1.0
            self.geo[k] = (c * r[:, None] ** (GAMMA - 1), RF_SCALE * scale * spacing / 2)  # offset, sigma (half-field units)

    def look_at(self, gaze):
        self.gaze = np.clip(np.asarray(gaze, np.float64), 0, 1)

    def _where(self, k, shape, shift=None):
        off, sig = self.geo[k]
        h, w = shape
        xy = self.gaze + off * self.extent / 2
        if shift is not None:
            xy = xy + shift
        # sigma in pixels, never below ~half a pixel: the picture's own resolution limits the sharpest field
        # (like the eye's optics limiting the fovea)
        return xy, np.maximum(sig * self.extent / 2 * max(h, w), MIN_SIGMA_PX)

    @staticmethod
    def _sample(img, xy):
        """Bilinear sample of img at image coordinates xy (N,2) in [0,1]; outside the image = edge value."""
        h, w = img.shape
        x = np.clip(xy[:, 0] * w - 0.5, 0, w - 1)
        y = np.clip(xy[:, 1] * h - 0.5, 0, h - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        fx, fy = x - x0, y - y0
        return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
                + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)

    LEVELS = np.array([0.0, 0.7, 1.4, 2.8, 5.6, 11.2, 22.4])
    BIG = 256   # pictures larger than this (e.g. 720p game frames) use the foveated path (note 101)

    def _bank(self, img, sigmas, cells=None):
        """Blurred copies of img at a few scales; each cell reads the copy nearest its own field size.
        Large pictures (note 101): coarse scales come from an image pyramid (halve, then blur a little), and the
        fine scales are blurred only over the patch where the fine-field cells are (around the gaze), as a real
        retina has fine fields only in the fovea. `cells`: the positions (image coordinates) and field sizes."""
        levels = self.LEVELS
        want = np.unique(np.abs(levels[:, None] - np.concatenate([s.ravel() for s in sigmas])[None]).argmin(0))
        if max(img.shape) <= self.BIG or cells is None:
            return levels, {int(i): _blur(img, levels[i]) for i in want}
        pyr = [img]
        while len(pyr) < 5 and min(pyr[-1].shape) >= 16:
            a = pyr[-1][: pyr[-1].shape[0] // 2 * 2, : pyr[-1].shape[1] // 2 * 2]
            pyr.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
        out = {}
        xy, sg = cells
        h, w = img.shape
        for i in want:
            L = levels[i]
            if L <= 1.4:   # fine fields: full resolution, but only the patch they cover
                m = np.abs(levels[:, None] - sg[None]).argmin(0) == i
                if not m.any():
                    continue
                pad = 3 * L + 2
                x0 = int(max(0, np.floor(xy[m, 0].min() * w - pad))); x1 = int(min(w, np.ceil(xy[m, 0].max() * w + pad)))
                y0 = int(max(0, np.floor(xy[m, 1].min() * h - pad))); y1 = int(min(h, np.ceil(xy[m, 1].max() * h + pad)))
                out[int(i)] = ("crop", _blur(img[y0:y1, x0:x1], L) if L else img[y0:y1, x0:x1], x0, y0, w, h)
            else:          # coarse fields: from the pyramid level 2^p, blurred by 1.4 px there (= L px at full size)
                p = int(min(len(pyr) - 1, round(np.log2(L / 1.4))))
                out[int(i)] = _blur(pyr[p], L / 2 ** p)
        return levels, out

    def _read(self, bank, xy, sigma):
        levels, imgs = bank
        idx = np.abs(levels[:, None] - sigma[None]).argmin(0)
        out = np.empty(len(xy), np.float32)
        for i in np.unique(idx):
            m = idx == i
            im = imgs.get(int(i))
            if isinstance(im, tuple):   # a full-resolution patch: map image coordinates into it
                _, crop, x0, y0, w, h = im
                ch, cw = crop.shape
                pts = np.stack([(xy[m, 0] * w - x0) / cw, (xy[m, 1] * h - y0) / ch], 1)
                out[m] = self._sample(crop, pts)
            else:
                out[m] = self._sample(im, xy[m])
        return out

    def __call__(self, image, blank=False):
        """All channels for one frame: {group key: rates}. Keeps the previous frame for transient and motion cells."""
        import os
        # A still picture (note 116): with the same picture and gaze, every channel is a fixed function of the picture,
        # except the transient and motion cells, which compare with the previous step and are exactly zero from the
        # second identical step on. So from the third identical step the output equals the second's: reuse it.
        # (The caller's picture object is held, so a recycled id cannot be mistaken for it.)
        still = os.environ.get("VISION_CACHE", "1") == "1" and not blank
        key = (self.gaze[0], self.gaze[1], self.extent)
        if still and getattr(self, "_still_src", None) is image and self._still_key == key:
            self._still_n += 1
            if self._still_n >= 3 and self._still_out is not None:
                if self._still_screen is not None:
                    self.b._screen = self._still_screen.copy()
                return {k: v.copy() for k, v in self._still_out.items()}
        else:
            self._still_src, self._still_key, self._still_n, self._still_out = (image if still else None), key, 1, None
        out = self._compute(image, blank)
        if still and self._still_n == 2:
            self._still_out = {k: v.copy() for k, v in out.items()}
            s = getattr(self.b, "_screen", None)
            self._still_screen = s.copy() if s is not None else None
        return out

    def _priority(self, out, pos, gx=40, gy=24, full=False):
        """A priority map (note 130): where something stands out from its surroundings, in brightness or colour, as
        the parietal and frontal eye fields' maps that feed the superior colliculus (Itti & Koch 2001; Bisley &
        Goldberg 2010). Each retina channel binned by where its cells look on the screen, its local excess over a
        wide surround taken, and each channel normalised so that one strong peak counts for more than activity
        everywhere; summed, the peak is where to look. Returns (x, y, how far the peak stands out), image coords."""
        total = np.zeros((gy, gx))
        k1 = np.array([1, 4, 6, 4, 1], float) / 16
        def blur(m, times):
            for _ in range(times):
                m = np.apply_along_axis(lambda r: np.convolve(r, k1, mode="same"), 1, m)
                m = np.apply_along_axis(lambda c: np.convolve(c, k1, mode="same"), 0, m)
            return m
        for k in ("RET.on", "RET.off", "RET.rg_on", "RET.rg_off", "RET.by"):
            if k not in out:
                continue
            xy = np.clip(pos[k][0], 0, 1 - 1e-6)
            idx = (xy[:, 1] * gy).astype(int) * gx + (xy[:, 0] * gx).astype(int)
            cnt = np.bincount(idx, minlength=gx * gy)
            m = (np.bincount(idx, weights=out[k], minlength=gx * gy) / np.maximum(cnt, 1)).reshape(gy, gx)
            m = np.maximum(blur(m, 1) - blur(m, 6), 0.0)          # centre minus a wide surround
            mx = m.max()
            if mx <= 1e-9:
                continue
            m = m / mx
            total += m * (1.0 - m.mean()) ** 2                     # a lone peak counts most (Itti & Koch's N)
        if full:
            return total if total.max() > 0 else None
        if total.max() <= 0:
            return None
        iy, ix = np.unravel_index(np.argmax(total), total.shape)
        return ((ix + 0.5) / gx, (iy + 0.5) / gy, float(total.max() / (total.mean() + 1e-9)))

    def _learned_priority(self, out, pos, L, M, S, gx=40, gy=24):
        """Learned attention (note 131): bottom-up salience plus how well each place matches a learned template of
        features worth looking at (value-driven attention, Anderson et al. 2011; the attentional template of
        Desimone & Duncan 1995). Features per place: signed red-green, blue-yellow and brightness from the cones (so
        yellow is a real signal, unlike the blue-ON cells). The eye picks a place by a softmax over the priority (it
        still explores); the chosen place's features are kept so the agent can teach the template from the outcome."""
        bu = self._priority(out, pos, gx, gy, full=True)
        h, w = L.shape
        def bins(img):
            ys, xs = (np.arange(gy + 1) * h) // gy, (np.arange(gx + 1) * w) // gx
            c = np.add.reduceat(np.add.reduceat(img, ys[:-1], axis=0), xs[:-1], axis=1)
            return c / np.outer(np.diff(ys), np.diff(xs))
        Lb, Mb, Sb = bins(L), bins(M), bins(S)
        feat = np.stack([Lb - Mb, Sb - 0.5 * (Lb + Mb), 0.5 * (Lb + Mb)], -1)       # gy x gx x 3
        mean = feat.reshape(-1, 3).mean(0)
        goal = getattr(self.b, "current_goal", None)
        per_goal = getattr(self.b, "attn_templates", None) or {}
        if goal is not None and os.environ.get("ATTN_PER_GOAL", "1") == "1":
            # the template of the current goal (note 133); the shared one is what the update works on
            tmpl = per_goal.get(goal)
            self.b.attn_template = None if tmpl is None else np.asarray(tmpl, np.float32).copy()
        tmpl = getattr(self.b, "attn_template", None)
        tmpl = np.zeros(3) if tmpl is None else np.asarray(tmpl, float)
        top = np.maximum((feat - mean) @ tmpl, 0.0)
        pri = np.zeros((gy, gx))
        if bu is not None:
            pri += 0.3 * bu / (bu.max() + 1e-9)
        if top.max() > 0:
            pri += top / top.max()
        tau = float(os.environ.get("ATTN_TAU", "0.08"))
        p = np.exp((pri - pri.max()) / tau).ravel()
        i = int(self._attn_rng.choice(p.size, p=p / p.sum()))
        iy, ix = divmod(i, gx)
        self.attn_choice = (feat[iy, ix].copy(), mean.copy())
        # how well the attended place matches the template (0-1), and whether there is a template at all
        self.attn_match = float(top[iy, ix] / (top.max() + 1e-9)) if np.linalg.norm(tmpl) > 0.5 else 0.0
        # what is straight ahead, low in the view (where an object being reached or touched is), and the frame mean
        self.attn_ahead = (feat[int(gy * 0.55):int(gy * 0.95), int(gx * 0.35):int(gx * 0.65)].reshape(-1, 3).mean(0),
                           mean.copy())
        return ((ix + 0.5) / gx, (iy + 0.5) / gy, float(pri.max() / (pri.mean() + 1e-9)))

    def _compute(self, image, blank=False):
        frame_id = id(image)   # the caller's frame (before any conversion), for the once-per-frame cache
        image = np.asarray(image, np.float32)
        L, M, S = cones(image)
        shape = L.shape
        lum = 0.5 * (L + M)
        mean_light = float(lum.mean()) + 0.1
        out, sig_all = {}, []
        pos = {k: self._where(k, shape) for k in self.geo}
        for k in self.geo:
            sig_all += [pos[k][1], 3 * pos[k][1]]
        cells = None
        if max(shape) > self.BIG:
            cells = (np.concatenate([np.concatenate([pos[k][0], pos[k][0]]) for k in self.geo]),
                     np.concatenate([np.concatenate([pos[k][1], 3 * pos[k][1]]) for k in self.geo]))
        key = (frame_id, image.shape, tuple(np.round(self.gaze, 6)))
        if max(shape) > self.BIG and getattr(self, "_cache_key", None) == key:
            bL, bM, bS, blum = self._cache_banks    # the same frame still on screen: filtered once (note 101)
        else:
            bL, bM, bS, blum = (self._bank(x, sig_all, cells) for x in (L, M, S, lum))
            if max(shape) > self.BIG:
                self._cache_key, self._cache_banks = key, (bL, bM, bS, blum)
        f = lambda v: np.tanh(GAIN * np.maximum(v, 0) / mean_light).astype(np.float32)
        for k in self.keys:
            xy, s = pos[k]
            if k in ("RET.on", "RET.off"):
                d = self._read(blum, xy, s) - self._read(blum, xy, 3 * s)
                out[k] = f(d if k == "RET.on" else -d)
            elif k in ("RET.rg_on", "RET.rg_off"):
                d = self._read(bL, xy, s) - self._read(bM, xy, 3 * s)
                out[k] = f(d if k == "RET.rg_on" else -d)
            elif k == "RET.by":
                out[k] = f(self._read(bS, xy, s) - 0.5 * (self._read(bL, xy, s) + self._read(bM, xy, s)))
        # parasol signal now, and at a small displacement in each preferred direction (for direction selectivity)
        now = {}
        for k in [k for k in self.keys if k in MAGNO or k in DS]:
            xy, s = pos[k]
            now[k] = self._read(blum, xy, s) - self._read(blum, xy, 3 * s)
            if k in DS:
                d = DIRS[DS.index(k)] * (s / max(shape))[:, None] * 2.0
                now[k + "@"] = self._read(blum, xy - d, s) - self._read(blum, xy - d, 3 * s)
        prev = self.prev if self.prev is not None else now
        for k in self.keys:
            if k in MAGNO:
                d = now[k] - prev[k]
                out[k] = f(d if k == "RET.ton" else -d)
            elif k in DS:
                # Reichardt correlator: motion along the preferred direction moves the earlier signal from the
                # displaced point to here; the mirror term cancels flicker and the opposite direction
                corr = now[k] * prev[k + "@"] - now[k + "@"] * prev[k]
                out[k] = np.tanh(DS_GAIN * np.maximum(corr, 0) / mean_light ** 2).astype(np.float32)
        self.prev = now
        if "retina" in self.geo:   # the old light-level input: plain samples, as before
            xy, _ = pos["retina"]
            out["retina"] = self._sample(lum, xy).astype(np.float32)
        if self.edges.ok:
            out.update(self.edges(out))
        import os
        mode = os.environ.get("SACCADE_READ", "sup")
        if mode == "priority":
            self.priority = self._priority(out, pos)
        elif mode == "learned":
            self.priority = self._learned_priority(out, pos, L, M, S)
        if os.environ.get("GAZE_AWARE", "1") == "1" and "RET.on" in out and "RET.off" in out:   # default since note 113
            # a spatiotopic map (note 112): each cell's response placed where its field lies on the screen, which the
            # brain knows from a copy of the eye's position (parietal remapping and gain fields; Duhamel, Colby &
            # Goldberg 1992; Andersen et al. 1985), so the same scene gives the same map wherever the eye looks
            g = int(os.environ.get("SCREEN_GRID", "8"))
            maps = []
            keys = ("RET.on", "RET.off") + (tuple(k for k in ("RET.rg_on", "RET.rg_off", "RET.by") if k in out)
                                            if os.environ.get("SCREEN_COLOUR", "0") == "1" else ())
            for k in keys:   # SCREEN_COLOUR=1 (note 129): the colour-opponent cells on the map too
                xy = np.clip(pos[k][0], 0, 1 - 1e-6)
                idx = (xy[:, 1] * g).astype(int) * g + (xy[:, 0] * g).astype(int)
                tot = np.bincount(idx, weights=out[k], minlength=g * g)
                cnt = np.bincount(idx, minlength=g * g)
                maps.append(tot / np.maximum(cnt, 1))
            self.b._screen = np.concatenate(maps + [2 * self.gaze - 1]).astype(np.float32)
        return out


class Sight:
    """What the agent passes around for one picture on a brain with a retina: each brain step asks for this
    step's channels, so transient and motion cells see the picture appear, change and vanish."""

    def __init__(self, retina, image):
        """image: one picture, or a list of pictures (a movie, one per brain step, looping)."""
        self.retina = retina
        if isinstance(image, (list, tuple)):
            self.frames = [np.asarray(f, np.float32) for f in image]
        else:
            self.frames = [np.asarray(image, np.float32)]
        self.image, self.t = self.frames[0], 0

    def channels(self):
        img = self.frames[self.t % len(self.frames)]
        self.t += 1
        return self.retina(img)

    def __mul__(self, k):            # 0 * sight = darkness (the agent's rest phase)
        return Sight(self.retina, self.frames[0] * k)

    __rmul__ = __mul__
