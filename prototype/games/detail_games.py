"""
Fine detail in a 720p frame (note 103): can the eye resolve small things?

DetailGame: a 1280x720 frame, mid-grey, with one 24-pixel icon near the centre of view (within +-20 px). The four
icons are textures with the same mean colour and brightness, so only their fine detail differs: horizontal stripes,
vertical stripes, diagonal stripes (period ~5 px) and a checkerboard (5 px squares). Each needs its own button; the
mapping is random per game (reward 1 if right). Like reading a small item icon in a Minecraft hotbar.
"""
import numpy as np

from .core import Game, Observation

W, H, ICON, PERIOD = 1280, 720, 24, 5
KINDS = ("horizontal", "vertical", "diagonal", "checker")


def icon(kind):
    y, x = np.mgrid[0:ICON, 0:ICON]
    if kind == "horizontal":
        on = (y // ((PERIOD + 1) // 2)) % 2 == 0
    elif kind == "vertical":
        on = (x // ((PERIOD + 1) // 2)) % 2 == 0
    elif kind == "diagonal":
        on = ((x + y) // ((PERIOD + 1) // 2)) % 2 == 0
    else:
        on = ((x // PERIOD) + (y // PERIOD)) % 2 == 0
    return np.where(on, 0.85, 0.15).astype(np.float32)


class DetailGame(Game):
    n_actions = 4

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.answer = self.rng.permutation(4)
        self.action_names = tuple(f"button {i}" for i in range(4))
        self.icons = {k: icon(k) for k in KINDS}

    def picture(self, kind, dx=0, dy=0):
        img = np.full((H, W, 3), 0.5, np.float32)
        x0, y0 = W // 2 - ICON // 2 + dx, H // 2 - ICON // 2 + dy
        img[y0:y0 + ICON, x0:x0 + ICON] = self.icons[kind][..., None]
        return img

    def reset(self):
        self.signal = int(self.rng.integers(4))
        dx, dy = self.rng.integers(-20, 21, 2)
        self.frame = self.picture(KINDS[self.signal], int(dx), int(dy))
        return Observation(self.frame)

    def step(self, action):
        correct = int(action) == int(self.answer[self.signal])
        info = {"signal": self.signal, "kind": KINDS[self.signal], "correct": correct}
        info["done"] = True   # each turn is a whole trial: an episode ends here (note 108)
        return self.reset(), float(correct), False, info
