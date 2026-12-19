"""Learned recognition of what is seen ahead (note 149): features of the eye's signals in the middle of the view
(cone-opponent red-green, blue-yellow and brightness, and their texture), and per kind of thing a readout learned
while a teacher (the clean "seen ahead" sense, standing in for what touch and walking up to things later confirm) is
there; then it stands in for that sense. As category cells in IT learn from visual input (note 109)."""
import numpy as np


def eye_features(img, strip=0.3, rows=3, cols=3, bins=4):
    """Features of the middle of the view: per cell of a rows x cols grid over the central strip, a histogram of each
    opponent signal (red-green, blue-yellow, brightness), the spread of brightness and the edge energy (126 features:
    on held-out views, logs 0.90 / 0.97 right when there / not, coal ore 0.91 / 0.95, stone 0.77 / 0.88, iron ore
    0.66 / 0.80; the cell means alone gave 0.61-0.83)."""
    img = np.asarray(img, np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = (r + g) / 2
    rg, by = r - g, b - lum
    H, W = lum.shape
    x0, x1 = int(W * (0.5 - strip / 2)), int(W * (0.5 + strip / 2))
    edge = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1])) + np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    out = []
    for i in range(rows):
        for j in range(cols):
            ys = slice(int(H * i / rows), int(H * (i + 1) / rows))
            xs = slice(x0 + int((x1 - x0) * j / cols), x0 + int((x1 - x0) * (j + 1) / cols))
            for ch, lo, hi in ((rg, -0.3, 0.3), (by, -0.4, 0.2), (lum, 0.0, 1.0)):
                h, _ = np.histogram(ch[ys, xs], bins=bins, range=(lo, hi))
                out += list(h / max(1, h.sum()))
            out += [lum[ys, xs].std(), edge[ys, xs].mean()]
    return np.asarray(out, np.float32)


def region_features(img, x0f, x1f, rows=3, cols=2, bins=4):
    """The eye features of one vertical slice of the view (note 169): from x0f to x1f of the width, the full height."""
    img = np.asarray(img, np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = (r + g) / 2
    rg, by = r - g, b - lum
    H, W = lum.shape
    x0, x1 = int(W * x0f), max(int(W * x0f) + cols, int(W * x1f))
    edge = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1])) + np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    out = []
    for i in range(rows):
        for j in range(cols):
            ys = slice(int(H * i / rows), int(H * (i + 1) / rows))
            xs = slice(x0 + int((x1 - x0) * j / cols), x0 + int((x1 - x0) * (j + 1) / cols))
            for ch, lo, hi in ((rg, -0.3, 0.3), (by, -0.4, 0.2), (lum, 0.0, 1.0)):
                h, _ = np.histogram(ch[ys, xs], bins=bins, range=(lo, hi))
                out += list(h / max(1, h.sum()))
            out += [lum[ys, xs].std(), edge[ys, xs].mean()]
    return np.asarray(out, np.float32)


# the left, middle and right of the view as fractions of its width, matching the sight regions (+-25 and +-8.3 degrees
# across; the renderer's 100 degrees are vertical, so the 16:9 view spans about +-65 degrees across)
REGIONS_X = ((0.39, 0.466), (0.466, 0.534), (0.534, 0.61))


def regions_features(img):
    """Region features for the left, middle and right of the view (note 169)."""
    return [region_features(img, a, b) for a, b in REGIONS_X]


def patch_features(img, sx, sy, size, rows=2, cols=2, bins=4):
    """The features of a patch of the view around (sx, sy) (fractions of width and height), about a block across
    (size: a block's height as a fraction of the view's; note 169): attending to one thing in view."""
    img = np.asarray(img, np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    H, W = img.shape[:2]
    h = max(4, int(size * H * 0.8))
    cx, cy = int(sx * W), int(sy * H)
    x0, x1 = max(0, cx - h // 2), min(W, cx + h // 2 + 1)
    y0, y1 = max(0, cy - h // 2), min(H, cy + h // 2 + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros(rows * cols * (3 * bins + 2), np.float32)
    patch = img[y0:y1, x0:x1]
    return region_features(patch, 0.0, 1.0, rows=rows, cols=cols, bins=bins)


def ground_features(img, rows=3, cols=3, bins=4):
    """The lower middle of the view, finer (note 151): where the ground one block ahead shows."""
    img = np.asarray(img, np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = (r + g) / 2
    rg, by = r - g, b - lum
    H, W = lum.shape
    ys0, xs0, xs1 = int(H * 0.45), int(W * 0.3), int(W * 0.7)
    edge = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1])) + np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    out = []
    for i in range(rows):
        for j in range(cols):
            ys = slice(ys0 + int((H - ys0) * i / rows), ys0 + int((H - ys0) * (i + 1) / rows))
            xs = slice(xs0 + int((xs1 - xs0) * j / cols), xs0 + int((xs1 - xs0) * (j + 1) / cols))
            for ch, lo, hi in ((rg, -0.3, 0.3), (by, -0.4, 0.2), (lum, 0.0, 1.0)):
                h, _ = np.histogram(ch[ys, xs], bins=bins, range=(lo, hi))
                out += list(h / max(1, h.sum()))
            out += [lum[ys, xs].std(), edge[ys, xs].mean()]
    return np.asarray(out, np.float32)


def view_features(img):
    """The middle of the view and the lower middle together (252 features)."""
    return np.concatenate([eye_features(img), ground_features(img)])


class SeenReadout:
    """Per kind, a logistic readout from the eye features, learned online from a teacher."""

    def __init__(self, n_features, kinds, lr=0.5, l2=1e-4):
        self.kinds = list(kinds)
        self.w = {k: np.zeros(n_features + 1, np.float32) for k in self.kinds}
        self.mu = np.zeros(n_features, np.float32)
        self.sd = np.ones(n_features, np.float32)
        self.n = 0
        self.lr, self.l2 = lr, l2

    def _x(self, feat):
        return np.append((feat - self.mu) / (self.sd + 1e-6), 1.0).astype(np.float32)

    def predict(self, feat):
        x = self._x(feat)
        return {k: float(1.0 / (1.0 + np.exp(-np.clip(self.w[k] @ x, -30, 30)))) for k in self.kinds}

    def fit(self, F, Y, iters=3000, lr=0.5, l2=1e-3):
        """A looking phase (note 149): all labelled views at once, the classes balanced (a thing is seen in few views)."""
        F = np.asarray(F, np.float32)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6
        self.n = len(F)
        X = np.hstack([(F - self.mu) / self.sd, np.ones((len(F), 1), np.float32)])
        for i, k in enumerate(self.kinds):
            y = np.asarray(Y[:, i], np.float32)
            pw = (1 - y.mean()) / max(y.mean(), 1e-3)
            w = np.zeros(X.shape[1])
            for _ in range(iters):
                p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
                w -= lr * (X.T @ ((p - y) * np.where(y > 0, pw, 1.0)) / len(y) + l2 * w)
            self.w[k] = w.astype(np.float32)

    def learn(self, feat, teacher):
        self.n += 1
        a = 1.0 / min(self.n, 500)   # running mean and spread of the features
        self.mu += a * (feat - self.mu)
        self.sd += a * (np.abs(feat - self.mu) - self.sd)
        x = self._x(feat)
        for k in self.kinds:
            if k not in teacher:
                continue
            p = 1.0 / (1.0 + np.exp(-np.clip(self.w[k] @ x, -30, 30)))
            self.w[k] += self.lr * ((float(teacher[k]) - p) * x - self.l2 * self.w[k]) / len(x)


class TwoLayerReadout:
    """Recognition with a hidden layer (note 179): 64 units between the features and the kinds, as cells in IT combine
    simpler features; the linear readout confused grass hills with logs and stone in the generated world (5-7% wrong
    on things that were none of them). Same use as SeenReadout: `predict(feat)` -> {kind: p}, `learn`, `fit`."""

    def __init__(self, n_features, kinds, hidden=64, lr=0.05, l2=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        self.kinds = list(kinds)
        self.w1 = rng.normal(0, 0.2, (n_features, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.w2 = rng.normal(0, 0.2, (hidden, len(self.kinds))).astype(np.float32)
        self.b2 = np.zeros(len(self.kinds), np.float32)
        self.mu = np.zeros(n_features, np.float32)
        self.sd = np.ones(n_features, np.float32)
        self.wpos = np.ones(len(self.kinds), np.float32)
        self.lr, self.l2, self.n = lr, l2, 0

    def _forward(self, X):
        h = np.maximum(0, ((X - self.mu) / self.sd) @ self.w1 + self.b1)
        return h, 1.0 / (1.0 + np.exp(-np.clip(h @ self.w2 + self.b2, -30, 30)))

    def predict(self, feat):
        _, p = self._forward(np.asarray(feat, np.float32)[None])
        return {k: float(p[0, i]) for i, k in enumerate(self.kinds)}

    def _step(self, X, Y):
        h, p = self._forward(X)
        g2 = (1 + (self.wpos - 1) * Y) * (p - Y) / len(X)
        gh = g2 @ self.w2.T * (h > 0)
        x = (X - self.mu) / self.sd
        for P_, G in ((self.w1, x.T @ gh), (self.b1, gh.sum(0)), (self.w2, h.T @ g2), (self.b2, g2.sum(0))):
            P_ -= self.lr * (G + self.l2 * P_)

    def fit(self, F, Y, epochs=120, batch=256, seed=0):
        """Offline, from labelled patches (the rare kinds weighted up by the square root of how rare they are)."""
        F, Y = np.asarray(F, np.float32), np.asarray(Y, np.float32)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6
        pos = Y.mean(0)
        self.wpos = (np.clip((1 - pos) / np.maximum(pos, 1e-4), 1, 50) ** 0.5).astype(np.float32)
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            idx = rng.permutation(len(F))
            for s in range(0, len(F), batch):
                j = idx[s:s + batch]
                self._step(F[j], Y[j])
        self.n = len(F)

    def learn(self, feat, teacher):
        """One example in play."""
        y = np.array([[float(teacher.get(k, 0)) for k in self.kinds]], np.float32)
        self._step(np.asarray(feat, np.float32)[None], y)
        self.n += 1
