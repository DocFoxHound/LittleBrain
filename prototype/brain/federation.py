"""
The federated brain: regions built from data (groups + pathways) instead of hand-written code.
Roadmap step 7. Pathway IDs refer to notes/regions/connections.md.

A brain is a list of GROUPS (cell type x structure, placed on an 8x8 tile map shared by all
structures, so "same map location" means the same thing everywhere) and two kinds of connection:

  Synaptic pathway   learnable excitatory synapses into a group's basal or apical dendrites, sampled
                     either "local" (same structure, distance-weighted) or "topo" (another structure,
                     same map location, with a spread). Long-range = from another structure.
  Pooled pathway     population-level influence (all inhibition, inhibitory projections, tonic
                     systems): the target receives the source's rate pooled per tile and blurred by a
                     kernel. Into excitatory cells it arrives on a channel: pv (cell body), sst (apical),
                     dend (basal branches), ais (axon initial segment), volume (slow GABA-B),
                     inh (generic subtractive, e.g. Purkinje -> DCN, TRN -> relay), exc (additive).
Global signals (acetylcholine, dopamine, arousal, reward) are passed to step() each time.
"""

import os
from dataclasses import dataclass, field

import numpy as np

import backend
from backend import like, to_host, xpof
from cells import ExcitatoryGroup, InhibitoryGroup, ModulatorGroup, make_group
from lean_neuron import _hash_uniform

import weakref
_CHAN_PLANS = weakref.WeakKeyDictionary()   # per brain: the vectorised channel plans (note 122)
FUSED = os.environ.get("FUSED_DRIVE", "1") == "1"
CELL_KERNEL = os.environ.get("CELL_KERNEL", "1") == "1"   # compiled cell compute/update/homeostasis (note 123)
_DUMMY1 = np.zeros(1, np.float32)   # speed plan S3 (note 117): default (bit-identical to the fast path)

GRID = 8
CHOICES = 64   # seeded choice: candidates offered per rewiring slot (6 bits stored)
LOG_MAX = 512  # moments that mattered, kept per day for value-guided rewiring
CONTACTS = 4   # synaptic contacts per connected pair (cortical pyramidal pairs: ~1-8, typically ~4-5)
T = GRID * GRID


@dataclass
class Group:
    key: str          # "A.L23", "CA1.pyr", ...
    ctype: object
    per_tile: int
    structure: str    # cells in the same structure connect "locally"
    kwta: float = 0.0 # if set: only this top fraction may fire (stands in for very strong, fast
                      # feedback inhibition that a rate model can't resolve, e.g. dentate gyrus ~2%)
    every: int = 1    # clock: update every N steps (slow regions: hypothalamus, hormones, mood)
    grid: int = 8     # this structure's own map resolution (tiles per side; a multiple of GRID). Finer maps
                      # (16, 32) keep more spatial detail, e.g. the retina and early visual areas (note 71).
                      # per_tile is per tile of this grid. Every group also keeps its coarse 8x8 tile.


@dataclass
class Synaptic:
    id: str           # pathway ID from connections.md, or "local"
    src: str | list   # group key(s)
    dst: str
    comp: str         # "basal" | "apical"
    frac: float       # fraction of the destination compartment's slots
    gain: float = 1.0
    spread: float = 0.12
    kind: str = "topo"   # "topo" | "local"
    ach_suppress: float = 0.0   # acetylcholine turns this pathway down by this much per unit ACh (Hasselmo:
                                # while learning, recurrent/associational input is muted so new input writes)


@dataclass
class Pooled:
    id: str
    src: str | list | None   # group key(s); None = a global signal named in `signal`
    dst: str | list
    weight: float
    channel: str = "drive"   # for excitatory targets: pv | sst | dend | ais | volume | inh | exc
    sigma: float = 1.0       # kernel width in tiles; 0 = same tile only; None = whole structure
    signal: str = ""         # global signal name (e.g. "ach") when src is None


@dataclass
class Spec:
    groups: list
    synaptic: list
    pooled: list
    inputs: list = field(default_factory=list)   # group keys whose rates are set from outside


def _kernel(sigma):
    d = np.arange(T)
    dist2 = (d[:, None] % GRID - d[None] % GRID) ** 2 + (d[:, None] // GRID - d[None] // GRID) ** 2
    if sigma is None:
        K = np.ones((T, T))
    elif sigma == 0:
        K = np.eye(T)
    else:
        K = np.exp(-dist2 / (2.0 * sigma ** 2))
    return (K / K.sum(1, keepdims=True)).astype(np.float32)


_SLEEP_POS = {}   # (id of brain, source group) -> its positions on the GPU (not saved with the brain)


def _sleep_gpu(brain, src):
    """cupy and the source group's positions on the GPU, when sleep's sampling may use it (fast mode, a GPU,
    SLEEP_GPU not 0); else None (exact mode keeps the CPU code)."""
    if (not FUSED or os.environ.get("LITTLEBRAIN_FAST", "1") != "1" or cupy_mod() is None
            or os.environ.get("SLEEP_GPU", "1") == "0"):
        return None
    cp = cupy_mod()
    key = (id(brain), src)
    if key not in _SLEEP_POS:
        p = cp.asarray(to_host(brain.pos[src]), dtype=cp.float64)
        _SLEEP_POS[key] = (cp, p, (p * p).sum(1))
    return _SLEEP_POS[key]


def cupy_mod():
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
        return cupy
    except Exception:
        return None


def _rowwise_search(cdf, u):
    """searchsorted for each row of cdf with that row's u, in one call (works on CPU and GPU)."""
    xp = xpof(cdf)
    n, m = cdf.shape
    off = xp.arange(n, dtype=xp.float64)[:, None]
    total = cdf[:, -1:].astype(xp.float64)
    idx = xp.searchsorted((cdf / total + off).ravel(), (u / total + off).ravel()).reshape(u.shape)
    return xp.minimum(idx - (off * m).astype(idx.dtype), m - 1)


class Brain:
    def __init__(self, spec: Spec, seed=0, lean=None, suite=None, scale=None):
        """lean / suite: see cells.ExcitatoryGroup (lean synapse storage; biological sizes per suite).
        scale: cap each cell's synapses at CONTACTS x the distinct partners within its reach, so synapse
        counts scale with the size of the simulated brain (default: env SCALE=1)."""
        # Defaults (notes/24-25): the Biological Synapse Count Scale with the partner cap. SUITE=none gives the
        # reference layout (float unless LEAN=1), for comparisons with earlier results.
        suite = suite or os.environ.get("SUITE", "biological")
        suite = None if suite == "none" else suite
        scale = os.environ.get("SCALE", "1") == "1" if scale is None else scale
        self.spec, self.rng = spec, np.random.default_rng(seed)
        rng = self.rng
        self.g, self.index, self.pos, self.tile = {}, {}, {}, {}
        self.ftile, self.grid = {}, {}   # fine tiles and grid size, for groups on a finer map than 8x8
        off = 0
        for gr in spec.groups:
            gs = getattr(gr, "grid", GRID)
            if gs == GRID:
                tiles = np.repeat(np.arange(T), gr.per_tile)
                self.pos[gr.key] = (np.stack([tiles % GRID, tiles // GRID], 1) + rng.random((tiles.size, 2))) / GRID
            else:
                if gs % GRID:
                    raise ValueError(f"{gr.key}: grid {gs} must be a multiple of {GRID}")
                fine = np.repeat(np.arange(gs * gs), gr.per_tile)
                fx, fy = fine % gs, fine // gs
                self.pos[gr.key] = (np.stack([fx, fy], 1) + rng.random((fine.size, 2))) / gs
                tiles = (fx * GRID // gs) + (fy * GRID // gs) * GRID
                self.ftile[gr.key], self.grid[gr.key] = fine, gs
            self.tile[gr.key] = tiles
            self.index[gr.key] = np.arange(off, off + tiles.size)
            off += tiles.size
        caps = self._partner_caps() if scale else {}
        self.n_neurons = sum(self.tile[gr.key].size for gr in spec.groups if gr.key not in spec.inputs)
        for gr in spec.groups:
            if gr.key not in spec.inputs:
                c = caps.get(gr.key)
                self.g[gr.key] = make_group(gr.ctype, self.tile[gr.key].size, rng, lean=lean, suite=suite,
                                            caps=None if c is None else (c.get("basal", 1e9), c.get("apical", 1e9)),
                                            brain_neurons=self.n_neurons)
        self.structure = {gr.key: gr.structure for gr in spec.groups}
        self.kwta = {gr.key: gr.kwta for gr in spec.groups}
        self.every = {gr.key: gr.every for gr in spec.groups}
        self.clock = 0
        # Level of detail: a region whose incoming activity drops below lod_frac of its usual level
        # goes dormant (not updated, rates held) until input returns. 0 = off.
        self.lod_frac, self.lod_patience = 0.0, 3
        self.dormant, self._quiet, self._in_ref = set(), {}, {}
        self.lod_skipped = self.lod_total = 0
        self._log = []
        self._vbar = {}
        self.adapt_rate = float(os.environ.get("KWTA_ADAPT", "0.02"))  # competition adapts to each cell's usual drive
        self.n_total = off
        self.r = np.zeros(off, np.float32)
        self.kernels = {}
        self.ablated = set()
        self.homeostasis = 0.02      # always-on intrinsic plasticity (0 = off)
        self.max_scale = float(os.environ.get("MAX_SCALE", "0")) or None  # cap on intrinsic sharpness (None = no cap)
        # How the always-on homeostasis corrects a cell's firing (notes/28):
        #   "quantile": nudge up when it fires, down when it doesn't (settles at the target, but recovers from
        #               silence ~12x slower than from over-firing at an 8% target)
        #   "log":      push by log(recent rate / target), so 10x too quiet and 10x too loud are corrected
        #               equally fast; inhibitory plasticity uses the same error
        self.homeo_rule = os.environ.get("HOMEO_RULE", "quantile")
        # Groups left out of the always-on homeostasis (e.g. striatal cells, whose learned firing it would undo)
        self.homeo_skip = set(filter(None, os.environ.get("HOMEO_SKIP", "").split(",")))
        # Per-group homeostasis speed, e.g. HOMEO_SLOW="STR.SO:0.1" (slow enough not to erase what they learn)
        self.homeo_speed = {k: float(v) for k, v in (x.split(":") for x in
                            filter(None, os.environ.get("HOMEO_SLOW", "").split(",")))}
        self._ravg = {}
        # If the brain has dopamine cells (notes/32), their phasic firing is the dopamine signal for learning,
        # added to any dopamine passed to step()
        self.dopamine_group = "VTA.DA"
        self.da_base, self.last_dopamine = None, 0.0
        self._stats = {}
        self._wire()
        if getattr(spec, "feature_wiring", None):   # feature-specific convergence, at build time only (note 87)
            from edges import feature_wiring
            feature_wiring(self)
        self._configure_afferent_plasticity()
        self.device = "cpu"
        if backend.DEVICE == "gpu":
            self.to("gpu")

    # ---------- device and saving ----------

    def to(self, device):
        """Move the whole brain to "gpu" or "cpu" (positions stay on the host for the tasks; a device copy
        is kept for night-time rewiring)."""
        backend.move(self, device, skip=("pos",))
        self._posx = {k: backend.to_device(v, device) for k, v in self.pos.items()}
        for grp in self.g.values():
            backend.move(grp, device)
            if isinstance(grp, ExcitatoryGroup):
                for b in grp.banks():
                    backend.move(b, device, skip=("M",))
        self.device = device
        return self

    def save(self, path):
        """Save the whole brain (host copy, compressed). Load on either device with Brain.load."""
        from checkpoint import save_brain
        device = self.device
        try:
            self.to("cpu")
            save_brain(path, self)
        finally:
            self.to(device)

    @staticmethod
    def load(path, device=None, kind=None, quiet=False):
        """kind: the brain kind expected (refused if different). The design stamp is checked before any repair of
        older designs below (design.py, note 79): a different runtime version or a damaged file is refused."""
        from checkpoint import load_brain
        import design
        b = load_brain(path)
        for w in design.check(b, kind):
            if not quiet:
                import sys
                print(f"warning: {path}: {w}", file=sys.stderr)
        if "CA1.NGF" in b.g:
            # Repair the original HC-6 pooled terminal in saved full brains.
            for path in b.spec.pooled:
                if (path.id, path.src, path.dst, path.channel) == (
                        "EC.island -> CA1.pyr", "EC.island", "CA1.pyr", "exc"):
                    if path.id in b.ablated:
                        b.ablated.remove(path.id)
                        b.ablated.add("EC.island -> CA1.NGF")
                    path.id, path.dst, path.channel = "EC.island -> CA1.NGF", "CA1.NGF", "drive"
        b._configure_afferent_plasticity()
        if getattr(b, "design", None):
            import design
            b.design = dict(b.design, spec_hash=design.spec_hash(b.spec))   # after repairs of older designs
        return b.to(device or backend.DEVICE)

    # ---------- wiring ----------

    def _configure_afferent_plasticity(self):
        # These two glutamatergic routes reversed their net current after
        # development. Depression can silence them. Turnover keeps the route.
        for source, target in (("DG.gc", "CA3.pyr"), ("TH.TC", "STR.SO")):
            if target in self.g and source in self.index:
                bank = self.g[target].basal
                slots = np.isin(bank.src, self.index[source])
                bank.conductance_floor = np.where(slots, 0., -np.inf).astype(np.float32)
                if target == "STR.SO":
                    bank.thalamic_afferents = slots
        # Per-pathway learning speed (spec.plasticity: pathway id -> factor), e.g. the perforant path from grid cells
        # learns slowly so place fields are not rewritten on every visit (note 84)
        for p in self.spec.synaptic:
            f = getattr(self.spec, "plasticity", {}).get(p.id)
            bank = getattr(self.g.get(p.dst), p.comp, None) if p.dst in self.g else None
            if f is None or bank is None:
                continue
            srcs = [s_ for s_ in (p.src if isinstance(p.src, list) else [p.src]) if s_ in self.index]
            slots = np.isin(to_host(bank.src), np.concatenate([np.atleast_1d(to_host(self.index[s_])) for s_ in srcs]))
            base = to_host(bank.learn_mask) if bank.learn_mask is not None else np.ones(slots.shape, np.float32)
            bank.learn_mask = like(bank.fast, np.where(slots, f, base).astype(np.float32))

    def _partner_caps(self, sample=64):
        """Per destination compartment: CONTACTS x the effective number of distinct partners within reach,
        summed over its pathways. Effective partners of one cell = (sum w)^2 / sum w^2 of its sampling
        weights (the participation ratio: all reachable cells if equal, fewer if the kernel is narrow)."""
        caps = {}
        for p in self.spec.synaptic:
            recv = self.pos[p.dst][:: max(1, len(self.pos[p.dst]) // sample)]
            for s_ in (p.src if isinstance(p.src, list) else [p.src]):
                d = np.linalg.norm(recv[:, None, :] - self.pos[s_][None, :, :], axis=2)
                w = np.exp(-d / p.spread) if p.kind == "local" else np.exp(-d ** 2 / (2 * p.spread ** 2))
                pr = float(np.mean(w.sum(1) ** 2 / (w ** 2).sum(1)))
                comp = caps.setdefault(p.dst, {})
                comp[p.comp] = comp.get(p.comp, 0.0) + CONTACTS * pr
        return caps

    def _sample(self, recv, src, k, spread, kind, chunk=512):
        out = []
        P = self.pos[recv]
        for i in range(0, len(P), chunk):  # in chunks: at fly scale a full distance matrix is gigabytes
            d = np.linalg.norm(P[i:i + chunk, None, :] - self.pos[src][None, :, :], axis=2)
            w = np.exp(-d / spread) if kind == "local" else np.exp(-d ** 2 / (2 * spread ** 2))
            cdf = np.cumsum(w, axis=1)
            u = self.rng.random((w.shape[0], k)) * cdf[:, -1:]
            out.append(_rowwise_search(cdf, u))
        idx = np.concatenate(out)
        return self.index[src][np.minimum(idx, len(self.pos[src]) - 1)]

    def _wire(self):
        by_dst = {}
        for p in self.spec.synaptic:
            by_dst.setdefault((p.dst, p.comp), []).append(p)
        self.long_fraction = {}
        for (dst, comp), paths in by_dst.items():
            grp = self.g[dst]
            bank = grp.basal if comp == "basal" else grp.apical
            if bank is None:
                raise ValueError(f"{dst} has no {comp} dendrites")
            n, slots = bank.src.shape[0], bank.src.shape[1] * bank.src.shape[2]
            total = sum(p.frac for p in paths)
            counts = [int(round(p.frac / total * slots)) for p in paths]
            counts[int(np.argmax([p.frac for p in paths]))] += slots - sum(counts)
            cols, longs, gains, pids, sups = [], [], [], [], []
            bank.paths = []
            for p, k in zip(paths, counts):
                if k <= 0:
                    continue
                srcs = p.src if isinstance(p.src, list) else [p.src]
                share = np.array_split(np.arange(k), len(srcs))
                for s, part in zip(srcs, share):
                    if part.size == 0:
                        continue
                    cols.append(self._sample(dst, s, part.size, p.spread, p.kind))
                    is_long = self.structure[s] != self.structure[dst]
                    longs.append(np.full((n, part.size), is_long))
                    gains.append(np.full((n, part.size), p.gain, np.float32))
                    pids.append(np.full((n, part.size), len(bank.paths), np.uint8))
                    sups.append(np.full((n, part.size), p.ach_suppress, np.float32))
                    bank.paths.append((s, p.spread, p.kind))
            src_all, long_all, gain_all, pid_all = (np.concatenate(x, 1) for x in (cols, longs, gains, pids))
            perm = self.rng.permuted(np.tile(np.arange(slots), (n, 1)), axis=1)
            take = lambda a: np.take_along_axis(a, perm, 1).reshape(bank.src.shape)
            bank.src[:], bank.long[:], bank.gain[:] = take(src_all), take(long_all), take(gain_all)
            if hasattr(bank, "path"):
                bank.path[:] = take(pid_all)
            sup_all = np.concatenate(sups, 1)
            bank.ach_suppress = take(sup_all) if sup_all.any() else None
        for key, grp in self.g.items():
            if isinstance(grp, ExcitatoryGroup):
                lf = np.mean(np.concatenate([b.long.ravel() for b in grp.banks()]))
                self.long_fraction[key] = float(lf)
                if lf > grp.c.long_range_max + 0.02:
                    print(f"warning: {key} long-range fraction {lf:.2f} > cap {grp.c.long_range_max}")

    # ---------- running ----------

    def _pool(self, key):
        memo = getattr(self, "_pmemo", None)   # within one _channels call each group is pooled once (note 117)
        if memo is not None and ("p", key) in memo:
            return memo[("p", key)]
        rate = self.r[self.index[key]]
        out = (np.bincount(self.tile[key], weights=rate, minlength=T) / np.maximum(
            np.bincount(self.tile[key], minlength=T), 1)).astype(np.float32)
        if memo is not None:
            memo[("p", key)] = out
        return out

    def _K(self, sigma):
        if sigma not in self.kernels:
            self.kernels[sigma] = like(self.r, _kernel(sigma))
        return self.kernels[sigma]

    def record_waking_outcome(self, dopamine):
        """Retain a signed activity snapshot for the next night's partner selection."""
        if dopamine:
            self._log.append((float(dopamine), self.r.astype(np.float16)))
            if len(self._log) > LOG_MAX:
                self._log.pop(int(self.rng.integers(len(self._log))))

    def step(self, inputs: dict, learn=False, ach=0.5, dopamine=0.0, arousal=0.0, signals=None):
        """inputs: {group key: rates} for input groups. signals: extra global scalars by name."""
        sig = {"ach": ach, "dopamine": dopamine, "arousal": arousal, **(signals or {})}
        for key, x in inputs.items():
            self.r[self.index[key]] = like(self.r, x)
        if learn:
            self.record_waking_outcome(dopamine)
        timed = getattr(self.spec, "timed_dopamine", False)
        outcome_due = bool(sig.get("outcome_due", False))
        self.clock += 1
        if self.lod_frac:
            self._level_of_detail()
        # Phase 1: inhibitory and other pooled cells respond to the previous step's activity.
        # Phase 2: excitatory cells respond, feeling this step's inhibition (as in notes/19's circuit;
        # a one-step lag in feedback inhibition destabilizes the network).
        new = {}
        for phase in (1, 2):
            if phase == 2 and getattr(self, "dopamine_group", None) in self.g:
                dopamine = dopamine + self._own_dopamine()   # the brain's dopamine cells, after they updated
                sig["dopamine"] = dopamine
            if phase == 2 and "CeM" in self.g:
                arousal = float(np.clip(arousal + self._own_arousal(), 0.0, 1.0))   # amygdala alarm -> LC
                sig["arousal"] = arousal
            chan = self._channels(sig, excitatory=(phase == 2))
            if phase == 1 and "timing_offset" in sig and "IO.olive" in self.g:
                chan["IO.olive"]["offset"] = sig["timing_offset"]
            if phase == 2 and "TH.core" in self.g:
                from striatal_projection import amygdala_input, transmit
                amygdala_input(self, chan)
                transmit(self, chan)
            if phase == 2 and FUSED and backend.fastkernels_enabled() and isinstance(self.r, np.ndarray):
                import fused   # every lean bank's synaptic input in one parallel call (note 117)
                fused.for_brain(self).run(self.r, ach)
            for key, grp in self.g.items():
                if isinstance(grp, ExcitatoryGroup) != (phase == 2):
                    continue
                self.lod_total += 1
                if self.clock % self.every[key] or key.split(".")[0] in self.dormant:
                    self.lod_skipped += 1
                    continue
                credit = None
                if timed and key in ("STR.D1", "STR.D2"):
                    if outcome_due:
                        credit = self._pool("MOT")[self.tile[key]]
                    elif sig.get("credit_motor") is not None:
                        # credit across steps (note 80): the dopamine at this cue belongs to the previous action's
                        # channel, whose synapses still carry eligibility from that choice
                        credit = like(self.r, sig["credit_motor"])[self.tile[key]]
                    else:
                        credit = 0.0
                new[key] = self._update(key, grp, chan[key], phase, learn, ach, dopamine, arousal, credit)
                if phase == 1:
                    self.r[self.index[key]] = new[key]
        if FUSED:
            import fused
            fused.learn_pass()   # every deferred trace and plasticity update of this step at once (note 117)
            fused.end_step()
        for key, rate in new.items():
            self.r[self.index[key]] = rate

    def _own_dopamine(self, deadzone=0.03):
        """Phasic dopamine: the dopamine cells' firing relative to their own slow (tonic) level. A burst is
        better than expected, a dip worse. Small wobbles are ignored."""
        g = self.g[self.dopamine_group]
        if self.dopamine_group in self.ablated or self.dopamine_group.partition(".")[0] in self.ablated:
            self.last_dopamine = 0.0
            return 0.0
        rate = float(np.mean(to_host(g.rate)))
        if getattr(self.spec, "timed_dopamine", False):
            # A pause has the baseline-to-zero range. A burst has the remaining headroom.
            baseline = g.c.baseline
            if os.environ.get("DA_TONIC", "1" if "RET.on" in self.pos else "0") == "1":   # default with a retina (125)
                # phasic dopamine relative to the cells' own tonic level (note 116): the vision brain's dopamine cells
                # rest ~0.16 below the nominal baseline, so every synapse got a constant "worse than expected"
                # signal; bursts and dips are deviations from the running resting rate, small wobbles ignored
                n = getattr(self, "da_tonic_n", 0) + 1
                tonic = getattr(self, "da_tonic", None)
                tonic = rate if tonic is None else tonic + max(0.005, 1.0 / n) * (rate - tonic)
                self.da_tonic, self.da_tonic_n = tonic, n
                span = 1.0 - tonic if rate >= tonic else tonic
                da = float(np.clip((rate - tonic) / max(span, 1e-3), -1., 1.))
                self.last_dopamine = da if abs(da) > deadzone else 0.0
                return self.last_dopamine
            span = 1.0 - baseline if rate >= baseline else baseline
            self.last_dopamine = float(np.clip((rate - baseline) / span, -1., 1.))
            return self.last_dopamine
        if self.da_base is None:
            self.da_base = rate
        da = (rate - self.da_base) / 0.7
        self.da_base += 0.005 * (rate - self.da_base)
        self.last_dopamine = float(np.clip(da, -1, 1)) if abs(da) > deadzone else 0.0
        return self.last_dopamine

    def _own_arousal(self, gain=2.0):
        """Central amygdala output above its resting level raises arousal (CeM -> locus coeruleus)."""
        rate = float(np.mean(to_host(self.g["CeM"].rate)))
        base = getattr(self, "cem_base", None)
        self.cem_base = rate if base is None else base + 0.005 * (rate - base)
        self.last_arousal = max(gain * (rate - self.cem_base), 0.0)
        return self.last_arousal

    def _channels(self, sig, excitatory):
        self._pmemo = {}
        try:
            if FUSED and isinstance(self.r, np.ndarray) and backend.fastkernels_enabled():
                return self._channels_vec(sig, excitatory)   # note 122: vectorised (fast mode only)
            return self._channels_(sig, excitatory)
        finally:
            self._pmemo = None

    def _chan_plan(self, excitatory):
        """The coarse pooled pathways and broadcast signals of one phase as index arrays (note 122): every group pooled
        per tile in one bincount, each pathway's sources averaged by one small matrix, each kernel applied to all its
        pathways in one product, everything scattered to the destinations in one bincount. Fine-map pathways keep
        the per-pathway code. Rebuilt when the set of ablated pathways changes."""
        abl = frozenset(p.id for p in self.spec.pooled if p.id in self.ablated)
        plans = _CHAN_PLANS.setdefault(self, {})
        key = (excitatory, abl)
        if key in plans:
            return plans[key]
        keys = list(self.index)
        gid = {k: i for i, k in enumerate(keys)}
        pos = np.concatenate([np.asarray(self.index[k]) for k in keys])
        slot = np.concatenate([i * T + np.asarray(self.tile[k]) for i, k in enumerate(keys)])
        cnt = np.maximum(np.bincount(slot, minlength=len(keys) * T), 1).astype(np.float64)
        blocks, order = {}, []
        def block(dst, channel):
            if (dst, channel) not in blocks:
                start = sum(self.g[d].n for d, _ in order)
                blocks[(dst, channel)] = start
                order.append((dst, channel))
            return blocks[(dst, channel)]
        S_rows, sig_list, kern, fine = [], [], {}, []
        e_rows, e_src, e_w, s_rows, s_pid, s_w = [], [], [], [], [], []
        for p in self.spec.pooled:
            if p.id in self.ablated:
                continue
            dsts = [d for d in (p.dst if isinstance(p.dst, list) else [p.dst])
                    if d in self.g and isinstance(self.g[d], ExcitatoryGroup) == excitatory]
            if not dsts:
                continue
            if p.src is None:
                sid = len(sig_list)
                sig_list.append(p.signal)
                for dst in dsts:
                    st = block(dst, p.channel)
                    s_rows.append(np.arange(st, st + self.g[dst].n)), s_pid.append(np.full(self.g[dst].n, sid))
                    s_w.append(np.full(self.g[dst].n, p.weight, np.float64))
                continue
            srcs = p.src if isinstance(p.src, list) else [p.src]
            if getattr(self, "grid", None) and any(k in self.grid for k in srcs + dsts):
                fine.append((p, srcs, dsts))
                continue
            row = np.zeros(len(keys), np.float32)
            for s_ in srcs:
                row[gid[s_]] += 1.0 / len(srcs)
            pid = len(S_rows)
            S_rows.append(row)
            kern.setdefault(p.sigma, []).append(pid)
            for dst in dsts:
                st = block(dst, p.channel)
                n = self.g[dst].n
                e_rows.append(np.arange(st, st + n)), e_src.append(pid * T + np.asarray(self.tile[dst]))
                e_w.append(np.full(n, p.weight, np.float64))
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        plan = dict(pos=pos, slot=slot, cnt=cnt, G=len(keys),
                    S=np.stack(S_rows) if S_rows else np.zeros((0, len(keys)), np.float32),
                    kern={s: np.array(v, np.int64) for s, v in kern.items()}, fine=fine, sig=sig_list,
                    e_rows=cat(e_rows, np.int64), e_src=cat(e_src, np.int64), e_w=cat(e_w, np.float64),
                    s_rows=cat(s_rows, np.int64), s_pid=cat(s_pid, np.int64), s_w=cat(s_w, np.float64),
                    order=order, starts=[blocks[o] for o in order],
                    total=sum(self.g[d].n for d, _ in order))
        plans[key] = plan
        return plan

    def _channels_vec(self, sig, excitatory):
        P = self._chan_plan(excitatory)
        out = np.zeros(P["total"], np.float64)
        if P["S"].shape[0]:
            pooled = (np.bincount(P["slot"], weights=self.r[P["pos"]], minlength=P["G"] * T) / P["cnt"]
                      ).astype(np.float32).reshape(P["G"], T)
            X = P["S"] @ pooled                                   # each pathway's sources averaged, per tile
            F = np.empty_like(X)
            for sigma, ids in P["kern"].items():
                F[ids] = X[ids] @ self._K(sigma).T                # field = K @ pooled, for all its pathways at once
            out += np.bincount(P["e_rows"], weights=F.ravel()[P["e_src"]] * P["e_w"], minlength=P["total"])
        if P["sig"]:
            val = np.array([float(sig.get(s_, 0.0)) for s_ in P["sig"]])
            out += np.bincount(P["s_rows"], weights=val[P["s_pid"]] * P["s_w"], minlength=P["total"])
        out = out.astype(np.float32)
        chan = {key: {} for key in self.g}
        for (dst, channel), st in zip(P["order"], P["starts"]):
            chan[dst][channel] = out[st:st + self.g[dst].n]
        for p, srcs, dsts in P["fine"]:
            self._fine_pooled(p, srcs, dsts, chan)
        return chan

    def _channels_(self, sig, excitatory):
        chan = {key: {} for key in self.g}
        for p in self.spec.pooled:
            if p.id in self.ablated:
                continue
            dsts = [d for d in (p.dst if isinstance(p.dst, list) else [p.dst])
                    if d in self.g and isinstance(self.g[d], ExcitatoryGroup) == excitatory]
            if not dsts:
                continue
            if p.src is None:
                field_ = xpof(self.r).full(T, sig.get(p.signal, 0.0), np.float32)
            else:
                srcs = p.src if isinstance(p.src, list) else [p.src]
                if getattr(self, "grid", None) and any(k in self.grid for k in srcs + dsts):
                    self._fine_pooled(p, srcs, dsts, chan)   # a structure on a finer map is involved
                    continue
                field_ = self._K(p.sigma) @ xpof(self.r).stack([self._pool(s) for s in srcs]).mean(axis=0)
            for dst in dsts:
                c = chan[dst].setdefault(p.channel, xpof(self.r).zeros(self.g[dst].n, np.float32))
                c += p.weight * field_[self.tile[dst]]
        return chan

    def _grid(self, key):
        return self.grid.get(key, GRID)

    def _pool_fine(self, key):
        """Mean rate per tile of the group's own map."""
        if key not in self.grid:
            return self._pool(key)
        memo = getattr(self, "_pmemo", None)
        if memo is not None and ("f", key) in memo:
            return memo[("f", key)]
        rate, ft, n = self.r[self.index[key]], self.ftile[key], self.grid[key] ** 2
        out = (np.bincount(ft, weights=rate, minlength=n) / np.maximum(np.bincount(ft, minlength=n), 1)
               ).astype(np.float32)
        if memo is not None:
            memo[("f", key)] = out
        return out

    def _Kx(self, gs, gd, sigma):
        """Kernel from a gs x gs map to a gd x gd map. sigma is in 8x8-map tiles (the same physical width on every
        map); 0 = the same place (about one fine tile); None = the whole structure."""
        name = f"x{gs}-{gd}-{sigma}"
        if name not in self.kernels:
            cs = (np.stack([np.arange(gs * gs) % gs, np.arange(gs * gs) // gs], 1) + 0.5) / gs
            cd = (np.stack([np.arange(gd * gd) % gd, np.arange(gd * gd) // gd], 1) + 0.5) / gd
            if sigma is None:
                K = np.ones((gd * gd, gs * gs))
            else:
                s = sigma / GRID if sigma else 0.35 / max(gs, gd)
                d2 = ((cd[:, None, :] - cs[None, :, :]) ** 2).sum(-1)
                K = np.exp(-d2 / (2 * s * s))
            self.kernels[name] = like(self.r, (K / K.sum(1, keepdims=True)).astype(np.float32))
        return self.kernels[name]

    def _fine_pooled(self, p, srcs, dsts, chan):
        xp = xpof(self.r)
        for dst in dsts:
            gd = self._grid(dst)
            field_ = xp.stack([self._Kx(self._grid(s), gd, p.sigma) @ self._pool_fine(s) for s in srcs]).mean(axis=0)
            c = chan[dst].setdefault(p.channel, xp.zeros(self.g[dst].n, np.float32))
            c += p.weight * field_[self.ftile[dst] if dst in self.grid else self.tile[dst]]

    def _update(self, key, grp, ch, phase, learn, ach, dopamine, arousal, credit=None):
        if key.split(".")[0] in self.ablated or key in self.ablated:
            grp.rate[:] = 0.0
            return grp.rate
        n = self.every[key]
        if phase == 1:
            if isinstance(grp, InhibitoryGroup):
                # Slow GABA and peptide terminals release the filtered output.
                return grp.step(ch.get("drive", xpof(self.r).zeros(grp.n, np.float32)), steps=n)
            elif isinstance(grp, ModulatorGroup):
                grp.step(float(np.mean(ch.get("drive", 0.0))), steps=n)
            elif key == "IO.olive" and "offset" in ch:
                # Separate olivary ensembles carry errors of opposite direction.
                offset = ch["offset"]
                drive = ch.get("drive", 0.)
                early = self.tile[key] % GRID < GRID // 2
                grp.step(xpof(self.r).where(early, drive if offset < 0 else 0., drive if offset > 0 else 0.))
            else:  # olive / pacemaker groups take a single drive
                grp.step(float(np.mean(ch.get("drive", 0.0))))
            return grp.rate
        for b in grp.banks():
            if b.ach_suppress is not None:
                b.transmit = 1.0 - b.ach_suppress * ach
        cell_fast = CELL_KERNEL and isinstance(self.r, np.ndarray) and backend.fastkernels_enabled()
        kw = dict(pv_in=ch.get("pv", 0.0), sst_in=ch.get("sst", 0.0), trn_in=ch.get("inh", 0.0),
                  dend_in=ch.get("dend", 0.0), ais_in=ch.get("ais", 0.0), volume_in=ch.get("volume", 0.0),
                  external=ch.get("exc", 0.0), tuft_in=ch.get("tuft", 0.0), apical_mode=1.0 - 0.5 * (ach - 0.5),
                  allow_burst=ach < 0.3, cf=ch.get("cf", 0.0))
        target = grp.compute_fast(self.r, **kw) if cell_fast else None   # note 123
        if target is None:
            cell_fast = False
            target = grp.compute(self.r, **kw)
        if "VA.relay" in self.g and "TH.core" in self.g and key in ("TH.core", "PFC.IT", "MD.relay", "PONS.relay", "CB.granule", "CB.Purkinje", "DCN.proj", "VA.relay"):
            import association
            target = association.target(self, key, target, ch)
        if "conditioned" in ch:
            # A valence projection ensemble in each BLA tile receives the learned cue.
            target.reshape(T, -1)[:, 0] = ch["conditioned"]
        if "plateau" in ch:
            # Coincident thalamostriatal input can recruit an MSN up-state. The
            # contribution saturates and precedes the cell's own membrane kinetics.
            plateau = xpof(target).tanh(ch["plateau"])
            target = target * (1 - np.abs(plateau)) + np.maximum(plateau, 0.0)
        if self.kwta[key]:
            # Rank by the membrane drive, not the output: saturated outputs tie at 1.0, and a cut on the output
            # then lets every saturated cell through (CA3 ran at 27% active under a "5%" rule, notes/26)
            # The winners fire: the inhibition sets the bar at the k-th cell, so a winner fires by how far it
            # clears that bar (scale-free), even when every cell is below its own threshold (the dentate gyrus
            # went silent otherwise)
            # Cells compete on how unusual their drive is now, relative to their own usual level and swing
            # (fast adaptation and gain control). The entorhinal input is nearly the same for every pattern,
            # so ranking on the raw drive let the same cells win every time (notes/26)
            v = grp.soma - grp.threshold
            m, var = self._vbar.setdefault(key, (v.copy(), xpof(v).ones_like(v)))
            m += self.adapt_rate * (v - m)
            var += self.adapt_rate * ((v - m) ** 2 - var)
            v = (v - m) / np.sqrt(var + 1e-6)
            k = max(1, int(round(self.kwta[key] * v.size)))
            cut = xpof(v).partition(v, v.size - k)[v.size - k]
            over = 1.0 / (1.0 + np.exp(-(4.0 * (v - cut) / (v.std() + 1e-6) + 1.0)))
            target = np.where(v >= cut, np.maximum(target, over), 0.05 * target)
        skip = key in self.homeo_skip
        log_rule = self.homeostasis and self.homeo_rule == "log" and not skip
        if "pv" in ch:
            grp.inhibitory_plasticity(ch["pv"], eta=0.05, err=self._rate_error(key, grp) if log_rule else None)
        grp.own_threshold_rule = not (log_rule or skip)   # the log rule replaces the cell's own asymmetric drift
        if cell_fast and isinstance(target, np.ndarray):
            self._update_fast(key, grp, target, learn, skip, log_rule)
        else:
            grp.update(target, learn=learn)
            if self.homeostasis and not skip:
                self._homeostasis(key, grp, self.homeostasis * getattr(self, "homeo_speed", {}).get(
                    key, getattr(self.spec, "homeo_speed", {}).get(key, 1.0)))
        if learn:
            if grp.c.family == "purkinje" and "cf" in ch:
                grp.climbing_fiber(ch["cf"])
            else:
                grp.modulate(dopamine, ach, arousal, credit=credit)
        grp.tick(n)
        return grp.rate

    def _level_of_detail(self):
        """Per region: mean activity arriving from other regions vs its long-run average."""
        if not hasattr(self, "_feeds"):
            self._feeds = {}
            for p in list(self.spec.synaptic) + [q for q in self.spec.pooled if q.src is not None]:
                for d in (p.dst if isinstance(p.dst, list) else [p.dst]):
                    for s_ in (p.src if isinstance(p.src, list) else [p.src]):
                        if s_.split(".")[0] != d.split(".")[0]:
                            self._feeds.setdefault(d.split(".")[0], set()).add(s_)
        allowed = getattr(self, "lod_regions", None)
        for region, srcs in self._feeds.items():
            if allowed and region not in allowed:
                continue   # only these regions may go dormant (LOD_REGIONS, note 116)
            now = float(np.mean([float(self.r[self.index[s_]].mean()) for s_ in srcs]))
            ref = self._in_ref.get(region, now)
            self._in_ref[region] = 0.999 * ref + 0.001 * now
            if self.lod_frac and now < self.lod_frac * ref:
                self._quiet[region] = self._quiet.get(region, 0) + 1
                if self._quiet[region] >= self.lod_patience and region not in self.dormant:
                    self.dormant.add(region)  # going dormant = falling silent, not freezing mid-thought
                    for key in self.g:
                        if key.split(".")[0] == region:
                            self.g[key].rate[:] = 0.0
                            self.r[self.index[key]] = 0.0
            else:
                self._quiet[region] = 0
                self.dormant.discard(region)

    def _update_fast(self, key, g, target, learn, skip, log_rule, slope=6.0):
        """ExcitatoryGroup.update + _homeostasis in one compiled call (note 123); the synaptic traces as before."""
        import fastkernels
        c, rules = g.c, g.c.rules
        homeo = bool(self.homeostasis) and not skip
        eta = 0.0
        mean = var = ravg = _DUMMY1
        if homeo:
            eta = self.homeostasis * getattr(self, "homeo_speed", {}).get(
                key, getattr(self.spec, "homeo_speed", {}).get(key, 1.0))
            if key not in self._stats:
                self._stats[key] = (g.soma.copy(), np.ones_like(g.soma))
            mean, var = self._stats[key]
            if self.homeo_rule == "log":
                if self._ravg.get(key) is None:
                    self._ravg[key] = np.full(g.n, c.target_rate, np.float32)
                ravg = self._ravg[key]
        cap = getattr(self, "scale_caps", {}).get(key) or self.max_scale
        learn_bt = bool(learn and c.learns)
        fastkernels.cell_update(np.ascontiguousarray(target, np.float32), g.rate, float(c.alpha), g.adapt_state,
                                float(c.adapt_decay), float(c.adapt), learn_bt, g.branch_trace, g._spikes,
                                float(rules.elig_decay), bool(g.own_threshold_rule), g.threshold,
                                float(rules.threshold_lr), float(c.target_rate), g.avg_rate, float(rules.rate_avg_tau),
                                homeo, g.soma, mean, var, g.scale, float(slope / c.slope), float(cap or 0.0),
                                homeo and self.homeo_rule == "log", ravg, float(eta))
        if learn_bt:
            xs_b, xs_a = g._xs
            g.basal.trace(xs_b, g.rate)
            if g.apical is not None:
                g.apical.trace(xs_a, g.rate)

    def _homeostasis(self, key, g, eta, slope=6.0):
        """Intrinsic plasticity: each cell keeps adjusting its threshold and sharpness so it fires about
        its target fraction of the time, whatever learning does to its inputs."""
        mean, var = self._stats.get(key, (g.soma.copy(), np.ones_like(g.soma)))
        mean = 0.98 * mean + 0.02 * g.soma
        var = 0.98 * var + 0.02 * (g.soma - mean) ** 2
        self._stats[key] = (mean, var)
        std = np.sqrt(var) + 1e-3
        g.scale = self._cap_scale(slope / g.c.slope / std, key)
        if self.homeo_rule == "log":
            avg = self._ravg.get(key)
            avg = like(g.rate, np.full(g.n, g.c.target_rate, np.float32)) if avg is None else avg
            self._ravg[key] = avg + 0.02 * (g.rate - avg)
            g.threshold += (eta * (std + 0.05) * 0.4 * self._rate_error(key, g)).astype(np.float32)
        else:
            g.threshold += (eta * (std + 0.05) * ((g.soma > g.threshold) - g.c.target_rate)).astype(np.float32)

    def _rate_error(self, key, g):
        """log(recent rate / target), clipped: 0 at target, about +-2 at saturated or silent."""
        t = g.c.target_rate
        avg = self._ravg.get(key)
        if avg is None:
            return xpof(g.rate).zeros_like(g.rate)
        return np.clip(np.log((avg + 0.2 * t) / (1.2 * t)), -3.0, 3.0).astype(np.float32)

    def _cap_scale(self, s, key=None):
        cap = getattr(self, "scale_caps", {}).get(key) or self.max_scale   # per-group cap (vision, note 75) or global
        s = np.minimum(s, cap) if cap else s
        return s.astype(np.float32)

    def replay_and_sleep(self):
        """Brief low-ACh reactivation of recent sensory episodes before consolidation."""
        if self._log:
            # Snapshot the experiences before stepping; replay must not write new waking outcomes.
            indices = self.rng.choice(len(self._log), min(8, len(self._log)), replace=False)
            quiet = {key: self.r[self.index[key]] * 0 for key in self.spec.inputs}
            replay_ach = 0.2
            if "LH.MCH" in self.g:
                replay_ach *= 1.0 - 0.5 * float(to_host(self.g["LH.MCH"].rate.mean()))
            for i in indices:
                _, activity = self._log[i]
                inputs = dict(quiet, retina=activity[self.index["retina"]].astype(np.float32))
                for _ in range(3):
                    self.step(inputs, learn=True, ach=replay_ach)
        self.sleep()

    def sleep(self):
        if FUSED:
            import fused
            fused.to_host(self)   # with the GPU: its synapse state to the CPU first (note 120)
            try:
                return self._sleep()
            finally:
                fused.to_device(self)
        return self._sleep()

    def _sleep(self):
        for key, grp in self.g.items():
            if isinstance(grp, ExcitatoryGroup):
                grp.sleep()
                for bank in grp.banks():
                    if getattr(bank, "to_rewire", None) is not None:
                        self._seeded_choice(key, bank)
        self._log = []

    def _seeded_choice(self, key, bank, chunk=256):
        """Value-guided seeded choice (notes/24): each rewiring slot is offered CHOICES candidates by the seed,
        drawn from its own pathway's source group with the wiring's distance rule. It takes the one that fired
        together with its branch's strongest input when it mattered today (signed by dopamine)."""
        cells, br, sl = bank.to_rewire
        xp = xpof(bank.src)
        pos = getattr(self, "_posx", self.pos)
        c0 = bank.cascade[0]
        anchor = bank.src[cells, br, np.argmax(c0[cells, br], axis=1)]
        if self._log:
            da = like(bank.src, [m[0] for m in self._log])
            R = xp.stack([m[1] for m in self._log]).astype(np.float32)          # (moments, all cells)
        new_src = bank.src[cells, br, sl].copy()
        choice = xp.zeros(len(cells), np.uint8)
        pid = bank.path[cells, br, sl]
        for p in [int(v) for v in to_host(np.unique(pid))]:
            src, spread, kind = bank.paths[p]
            sel = np.flatnonzero(pid == p)
            gpu = _sleep_gpu(self, src)
            for i in range(0, len(sel), chunk):
                rows = sel[i:i + chunk]
                k = xp.arange(CHOICES, dtype=np.uint64)[None, :]
                gen = (bank.gen[cells[rows], br[rows], sl[rows]].astype(np.uint64) + np.uint64(1))[:, None]
                h = _hash_uniform(bank.ids[cells[rows], 0, 0][:, None], bank.slot[0][br[rows], sl[rows]][:, None],
                                  gen * np.uint64(256) + k)
                if gpu is not None:
                    # the sampling of candidates on the GPU in fast mode (note 139: this took ~15 s of each ~17 s
                    # sleep on the CPU); distances from a matrix product, sums in double precision
                    cp, psrc, psq = gpu
                    a_ = cp.asarray(pos[key][cells[rows]], dtype=cp.float64)
                    d2 = cp.maximum((a_ * a_).sum(1)[:, None] + psq[None, :] - 2.0 * (a_ @ psrc.T), 0.0)
                    w = cp.exp(-cp.sqrt(d2) / spread) if kind == "local" else cp.exp(-d2 / (2 * spread ** 2))
                    cdf = cp.cumsum(w, axis=1)
                    pick = to_host(_rowwise_search(cdf, cp.asarray(h, dtype=cp.float64) * cdf[:, -1:]))
                else:
                    d = np.linalg.norm(pos[key][cells[rows], None, :] - pos[src][None, :, :], axis=2)
                    w = np.exp(-d / spread) if kind == "local" else np.exp(-d ** 2 / (2 * spread ** 2))
                    cdf = np.cumsum(w, axis=1)
                    pick = _rowwise_search(cdf, h * cdf[:, -1:])
                cand = self.index[src][pick]                                              # (rows, CHOICES)
                if self._log:
                    a = da[:, None] * R[:, anchor[rows]]                                  # (moments, rows)
                    X = R[:, cand.ravel()].reshape(len(da), len(rows), CHOICES)
                    score = np.einsum("mr,mrc->rc", a, X) / (X.sum(axis=0) + 1.0)
                    best = np.argmax(score, axis=1)
                else:
                    best = xp.zeros(len(rows), np.int64)  # nothing mattered today: the seed's first offer
                new_src[rows] = cand[np.arange(len(rows)), best]
                choice[rows] = best
        bank.rewire((cells, br, sl), new_src, choice)

    def storage(self):
        """Synapses, and bytes of learnable synapse state: as float arrays now, packed (32 bits each),
        and lean long-term storage (only for lean banks)."""
        syn = lean_bits = 0
        for g in self.g.values():
            if isinstance(g, ExcitatoryGroup):
                for b in g.banks():
                    syn += b.src.size
                    lean_bits += b.storage_bits() if hasattr(b, "storage_bits") else 0
        return {"synapses": syn, "float MB": syn * 37 / 1e6, "packed MB": syn * 4 / 1e6,
                "lean MB": lean_bits / 8 / 1e6}

    def excitatory(self):
        return {k: g for k, g in self.g.items() if isinstance(g, ExcitatoryGroup)}

    def calibrate(self, make_input, steps=900, slope=6.0, hold=6, blank=3, eta=0.2):
        """Development, part 1: each cell tunes its threshold and sharpness closed-loop (fast homeostasis),
        as a warm start for the always-on homeostasis in step()."""
        live, self.homeostasis = self.homeostasis, 0.0
        E = self.excitatory()
        mean, var, warm = {k: 0.0 for k in E}, {k: 1.0 for k in E}, {k: [] for k in E}
        for t in range(steps):
            if t % (hold + blank) == 0:
                x = make_input()
            s = t % (hold + blank)
            # a "movie" stimulus supplies each step's input itself (vision.py); a plain one is held, then blanked
            self.step(x.frame(s, hold) if hasattr(x, "frame") else {k: (v if s < hold else 0 * v) for k, v in x.items()})
            if t < 45:
                for k, g in E.items():
                    warm[k].append(g.soma.copy())
                if t == 44:
                    for k, g in E.items():
                        h = xpof(g.soma).stack(warm[k])
                        g.threshold = np.quantile(h, 1 - g.c.target_rate, axis=0).astype(np.float32)
                        mean[k], var[k] = h.mean(0), h.var(0)
                continue
            for k, g in E.items():
                mean[k] = 0.98 * mean[k] + 0.02 * g.soma
                var[k] = 0.98 * var[k] + 0.02 * (g.soma - mean[k]) ** 2
                std = np.sqrt(var[k]) + 1e-3
                g.scale = self._cap_scale(slope / g.c.slope / std, k)
                g.threshold += (eta * (std + 0.05) * ((g.soma > g.threshold) - g.c.target_rate)).astype(np.float32)
        self._stats = {k: (mean[k], var[k]) for k in E}
        self.homeostasis = live
        self.reset()

    def develop(self, make_input, days=4, presentations=60, hold=6, blank=3):
        """Development, part 2: ordinary experience with learning on, and sleep each night."""
        t = 0
        for _ in range(days):
            for _ in range(presentations):
                x = make_input()
                for s in range(hold + blank):
                    inputs = x.frame(s, hold) if hasattr(x, "frame") else {k: (v if s < hold else 0 * v) for k, v in x.items()}
                    self.step(inputs, learn=True, ach=0.6, dopamine=0.5 if s == 2 else 0.0, arousal=0.3)
                    t += 1
            self.sleep()

    def reset(self):
        for g in self.g.values():
            g.rate[:] = 0
            if isinstance(g, ExcitatoryGroup):
                g.adapt_state[:] = 0
        self.r[:] = 0
