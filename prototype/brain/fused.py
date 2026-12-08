"""Fused synaptic input (note 117, speed plan S3, first step): every eligible lean synapse bank's input in one
compiled, parallel call per brain step, instead of one call per bank.

The banks' arrays (src, fast, def0, d, gain, floor) are packed into a few contiguous blocks and each bank's attributes
re-pointed at its slice, so all the per-bank code (plasticity, traces, decay, sleep, saving) keeps working on the same
memory. If some code replaces one of those arrays (e.g. the cascade's catch-up writes a new d), it is copied back into
its slice and re-pointed before the next fused call. At the start of each step's excitatory phase the brain calls
run(); a bank's drive(r) then returns the precomputed slice for that step. FUSED_DRIVE=1 turns it on (fast path only).
"""
import weakref

import numpy as np

import fastkernels
from cells import ExcitatoryGroup, LeanBank
from packed_neuron import _flow_matrix

ACTIVE = None          # (FusedDrive, r) during a step's excitatory phase
_REGISTRY = weakref.WeakKeyDictionary()
FIELDS = ("src", "fast", "def0", "gain", "elig", "pre")
LEARN = __import__("os").environ.get("FUSED_LEARN", "1") == "1"   # traces and plasticity fused too (note 117)


_GPU_OK = None


def gpu_available():
    """A CUDA GPU CuPy can use (checked once)."""
    global _GPU_OK
    if _GPU_OK is None:
        try:
            import cupy as cp
            _GPU_OK = cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            _GPU_OK = False
    return _GPU_OK


def for_brain(brain):
    fz = _REGISTRY.get(brain)
    if fz is None:
        fz = _REGISTRY[brain] = FusedDrive(brain)
    return fz


def _eligible(b):
    return (isinstance(b, LeanBank) and b.wave_gate is None and isinstance(b.fast, np.ndarray)
            and b.fast.dtype == np.float32 and b.def0.dtype == np.float32 and b.gain.dtype == np.float32
            and b.d.dtype == np.int8 and b.src.dtype == np.int32
            and (b.conductance_floor is None or b.conductance_floor.dtype == np.float32))


class FusedDrive:
    def __init__(self, brain):
        # the synapse passes on the GPU (note 120): default since note 121 when a CUDA GPU is usable; SYN_GPU=0 = CPU
        use_gpu = __import__("os").environ.get("SYN_GPU", "1") == "1" and gpu_available()
        self.banks, self.purkinje = [], set()
        for g in brain.g.values():
            if isinstance(g, ExcitatoryGroup):
                for b in (g.basal, g.apical):
                    if b is not None and _eligible(b):
                        if use_gpu and g.c.family == "purkinje":
                            continue   # with the GPU, Purkinje banks keep the CPU path (their learning is mid-step)
                        self.banks.append(b)
                        if g.c.family == "purkinje":
                            self.purkinje.add(id(b))   # its learning reads traces mid-step: never deferred
        K = len(self.banks)
        shp = [b.src.shape for b in self.banks]
        self.size = np.array([n * nb * ns for n, nb, ns in shp], np.int64)
        self.L = np.array([b.d.shape[0] for b in self.banks], np.int64)
        self.nb = np.array([s[1] for s in shp], np.int64)
        self.ns = np.array([s[2] for s in shp], np.int64)
        nout = np.array([n * nb for n, nb, _ in shp], np.int64)
        self.syn_off = np.concatenate([[0], np.cumsum(self.size)[:-1]]).astype(np.int64)
        self.out_off = np.concatenate([[0], np.cumsum(nout)[:-1]]).astype(np.int64)
        dsz = self.size * self.L
        self.d_off = np.concatenate([[0], np.cumsum(dsz)[:-1]]).astype(np.int64)
        tot, totd = int(self.size.sum()), int(dsz.sum())
        self.src = np.empty(tot, np.int32)
        self.fast = np.empty(tot, np.float32)
        self.def0 = np.empty(tot, np.float32)
        self.gain = np.empty(tot, np.float32)
        self.floor = np.zeros(tot, np.float32)
        self.tarr = np.ones(tot, np.float32)
        self.d = np.empty(totd, np.int8)
        self.elig = np.empty(tot, np.float32)
        self.pre = np.empty(tot, np.float32)
        self.thal = np.zeros(tot, np.bool_)
        self.tag = np.zeros(int(nout.sum()), np.float32)
        self.bo = np.ones(int(nout.sum()), np.float32)
        self.ncell = np.array([s[0] for s in shp], np.int64)
        self.row_off = np.concatenate([[0], np.cumsum(self.ncell)[:-1]]).astype(np.int64)
        self.post = np.zeros(int(self.ncell.sum()), np.float32)
        self.plast = np.zeros(int(self.ncell.sum()), np.float32)
        self.maxsyn = int((self.nb * self.ns).max()) if K else 1
        self.index = {}
        self.jobs = {}
        self.xs = np.empty(tot, np.float32)
        self.out = np.empty(int(nout.sum()), np.float32)
        # tasks of about equal synapse counts, ~16 per core, so the cores finish together (cells differ ~100x)
        import numba
        target = max(1, int(self.size.sum()) // (16 * max(1, numba.config.NUMBA_NUM_THREADS)))
        tb, t0, t1 = [], [], []
        for k, (n, nb, ns) in enumerate(shp):
            per = max(1, target // max(1, nb * ns))
            for s0 in range(0, n, per):
                tb.append(k), t0.append(s0), t1.append(min(n, s0 + per))
        self.task_bank, self.task_r0, self.task_r1 = (np.array(x, np.int64) for x in (tb, t0, t1))
        self.has_f = np.zeros(K, np.bool_)
        self.Lmax = int(self.L.max()) if K else 1
        self.views = {}
        self.gpu = None
        for k, b in enumerate(self.banks):
            self._pack(k, b, everything=True)
        if use_gpu and self.banks:
            from fused_gpu import GPUState
            try:
                self.gpu = GPUState(self)
            except Exception as exc:   # e.g. not enough GPU memory: stay on the CPU path
                import warnings
                warnings.warn(f"GPU synapse passes unavailable ({type(exc).__name__}: {exc}); using the CPU")
                self.gpu = None

    def _view(self, arr, k, shape, levels=False):
        if levels:
            o, n = self.d_off[k], self.size[k] * self.L[k]
        else:
            o, n = self.syn_off[k], self.size[k]
        return arr[o:o + n].reshape(shape)

    def _pack(self, k, b, everything=False):
        """Copy any replaced array of bank k into its slice and point the bank at the slice (and, with the GPU,
        upload the changed slices)."""
        shape = b.src.shape
        changed = []
        for name in FIELDS:
            cur = getattr(b, name)
            v = self.views.get((k, name))
            if everything or cur is not v:
                v = self._view(getattr(self, name), k, shape)
                v[...] = cur
                setattr(b, name, v)
                self.views[(k, name)] = v
                changed.append(name)
        v = self.views.get((k, "d"))
        if everything or b.d is not v:
            v = self._view(self.d, k, b.d.shape, levels=True)
            v[...] = b.d
            b.d = v
            self.views[(k, "d")] = v
            changed.append("d")
        fl = b.conductance_floor
        self.has_f[k] = fl is not None
        if fl is not None:
            v = self.views.get((k, "floor"))
            if everything or fl is not v:
                v = self._view(self.floor, k, shape)
                v[...] = fl
                b.conductance_floor = v
                self.views[(k, "floor")] = v
                changed.append("floor")
        n, nb, _ = shape
        th = b.thalamic_afferents
        if everything or th is not self.views.get((k, "thal_src")):
            self.views[(k, "thal_src")] = th
            if th is not None:
                self._view(self.thal, k, shape)[...] = th
                changed.append("thal")
        if b.branch_tags:
            v = self.views.get((k, "tag"))
            if everything or b.tag is not v:
                v = self.out_view(self.tag, k)
                v[...] = b.tag
                b.tag = v
                self.views[(k, "tag")] = v
                changed.append("tag")
        if not everything and changed and getattr(self, "gpu", None) is not None:
            self.gpu.upload(k, changed)
        self.index[id(b)] = k
        self.views[id(b)] = (self.out[self.out_off[k]:self.out_off[k] + n * nb].reshape(n, nb),
                             self.xs[self.syn_off[k]:self.syn_off[k] + self.size[k]].reshape(shape))

    def out_view(self, arr, k):
        n, nb = int(self.ncell[k]), int(self.nb[k])
        return arr[self.out_off[k]:self.out_off[k] + n * nb].reshape(n, nb)

    def learn_pass(self):
        """Every deferred trace and plasticity update of this step in one parallel call (note 117)."""
        if not self.jobs:
            return
        K = len(self.banks)
        do_trace, do_mod = np.zeros(K, np.bool_), np.zeros(K, np.bool_)
        tdecay, toffset, fs, factor, coop = (np.zeros(K) for _ in range(5))
        has_open, hetero, has_thal = (np.zeros(K, np.bool_) for _ in range(3))
        frange, tscale = np.zeros(K), np.zeros(K)
        for k, job in self.jobs.items():
            b = self.banks[k]
            r0, n = self.row_off[k], self.ncell[k]
            if "post" in job:
                do_trace[k] = True
                tdecay[k], toffset[k] = float(b.t.elig_decay), float(b.t.post_offset)
                self.post[r0:r0 + n] = job["post"]
            if "mod" in job:
                plasticity, fac, cp, bo, ts, k_at = job["mod"]
                do_mod[k] = True
                factor[k], coop[k], frange[k], tscale[k] = fac, cp, float(b.t.fast_range), ts
                fs[k] = float(np.float32(b.t.fast_decay ** k_at)) if k_at else 1.0
                self.plast[r0:r0 + n] = plasticity
                has_open[k] = bo is not None
                if bo is not None:
                    self.out_view(self.bo, k)[...] = bo
                hetero[k] = bool(b.heterosynaptic)
                has_thal[k] = b.thalamic_afferents is not None
        if self.gpu is not None and __import__("os").environ.get("SYN_GPU_LEARN", "1") == "0":
            # debug (note 120): the GPU's input, the CPU's learning pass
            import cupy as cp
            self.xs[...] = cp.asnumpy(self.gpu.xs)
            self.gpu.to_host()
            fastkernels.fused_learn(self.task_bank, self.task_r0, self.task_r1, self.nb, self.ns, self.syn_off,
                                    self.out_off, self.row_off, self.maxsyn, do_trace, tdecay, toffset, self.post,
                                    self.xs, self.elig, self.pre, do_mod, fs, factor, self.plast, coop, has_open,
                                    self.bo, hetero, has_thal, self.thal, frange, tscale, self.fast, self.tag)
            for name in ("fast", "elig", "pre", "tag"):
                self.gpu.dev[name][...] = cp.asarray(getattr(self, name))
        elif self.gpu is not None:
            check = __import__("os").environ.get("SYN_GPU_CHECK", "0") == "1"
            if check:   # debug (note 120): the CPU learning pass on the same state, compared bank by bank
                import cupy as cp
                self.gpu.to_host()
                self.xs[...] = cp.asnumpy(self.gpu.xs)
                ref = {n: getattr(self, n).copy() for n in ("fast", "elig", "pre", "tag")}
                fastkernels.fused_learn(self.task_bank, self.task_r0, self.task_r1, self.nb, self.ns, self.syn_off,
                                        self.out_off, self.row_off, self.maxsyn, do_trace, tdecay, toffset, self.post,
                                        self.xs, ref["elig"], ref["pre"], do_mod, fs, factor, self.plast, coop,
                                        has_open, self.bo, hetero, has_thal, self.thal, frange, tscale, ref["fast"],
                                        ref["tag"])
            self.gpu.learn(do_trace, tdecay, toffset, do_mod, fs, factor, coop, has_open, hetero, has_thal, frange,
                           tscale)
            if __import__("os").environ.get("SYN_GPU_POISON", "0") == "1":   # debug: stale host reads show as NaN
                for n in ("fast", "elig", "pre", "tag"):
                    getattr(self, n)[...] = np.nan
            if check:
                self.gpu.to_host()
                for n in ("fast", "elig", "pre", "tag"):
                    for k in range(len(self.banks)):
                        sl = self.gpu._slice(n, k)
                        dlt = float(np.max(np.abs(getattr(self, n)[sl] - ref[n][sl]))) if sl.stop > sl.start else 0.0
                        if dlt > 1e-4:
                            print(f"GPU CHECK {n} bank {k} (nb {self.nb[k]} ns {self.ns[k]} trace {do_trace[k]} "
                                  f"mod {do_mod[k]} coop {coop[k]} open {has_open[k]} hetero {hetero[k]} "
                                  f"thal {has_thal[k]}): max diff {dlt:.3g}", flush=True)
        else:
            fastkernels.fused_learn(self.task_bank, self.task_r0, self.task_r1, self.nb, self.ns, self.syn_off,
                                    self.out_off, self.row_off, self.maxsyn, do_trace, tdecay, toffset, self.post,
                                    self.xs, self.elig, self.pre, do_mod, fs, factor, self.plast, coop, has_open,
                                    self.bo, hetero, has_thal, self.thal, frange, tscale, self.fast, self.tag)
        for k, job in self.jobs.items():
            if "mod" in job:
                b = self.banks[k]
                b.fast_k = getattr(b, "fast_k", 0) - job["mod"][5]   # the decay ticks that came after plasticity
                if job.get("oneshot") is not None:
                    if self.gpu is not None:
                        self.gpu.download(k, ["pre"])
                    b.oneshot(job["oneshot"](b))
        self.jobs = {}

    def flush(self, bank):
        """Run this bank's deferred trace now (before some code reads its traces)."""
        k = self.index.get(id(bank))
        job = self.jobs.get(k) if k is not None else None
        if job and "post" in job:
            post = job.pop("post")
            if self.gpu is not None:
                self.gpu.download(k, ["elig", "pre"])
                self.gpu.download_xs(k)
            fastkernels.trace(bank.elig, bank.pre, self.views[id(bank)][1], post, float(bank.t.elig_decay),
                              float(bank.t.post_offset))
            if self.gpu is not None:
                self.gpu.upload(k, ["elig", "pre"])

    def run(self, r, ach):
        """Compute every packed bank's drive from r; make LeanBank.drive(r) return it for this step."""
        global ACTIVE
        K = len(self.banks)
        a0 = np.empty(K, np.float64)
        F = np.zeros((K, self.Lmax), np.float64)
        fscale = np.empty(K, np.float64)
        qstep = np.empty(K, np.float64)
        wmax = np.empty(K, np.float64)
        norm = np.empty(K, np.float64)
        tmode = np.zeros(K, np.int64)
        tscal = np.ones(K, np.float32)
        for k, b in enumerate(self.banks):
            self._pack(k, b)
            if b.ach_suppress is not None:   # as Brain._update sets it before compute
                b.transmit = 1.0 - b.ach_suppress * ach
            Fk = _flow_matrix(b.t, b.pending)[0]
            a0[k] = float(Fk @ b.M[:, 0])
            F[k, :len(Fk)] = np.asarray(Fk, np.float64)
            fscale[k] = float(np.float32(b.t.fast_decay ** getattr(b, "fast_k", 0)))
            qstep[k], wmax[k], norm[k] = float(b.qstep), float(b.t.w_max), float(b.norm)
            tr = b.transmit
            if tr is None:
                tmode[k] = 0
            elif np.ndim(tr) == 0:
                tmode[k], tscal[k] = 1, np.float32(tr)
            else:
                tmode[k] = 2
                self._view(self.tarr, k, b.src.shape)[...] = tr
                if self.gpu is not None:
                    self.gpu.upload(k, ["tarr"])
        if self.gpu is not None:
            self.gpu.drive(r, a0, F, fscale, qstep, wmax, norm, tmode, tscal)
            ACTIVE = (self, r)
            return
        fastkernels.fused_drive(self.task_bank, self.task_r0, self.task_r1, r, self.nb, self.ns, self.size, self.syn_off, self.out_off,
                                self.d_off, self.L, self.src, self.fast, fscale, self.def0, self.d, self.gain,
                                tmode, tscal, self.tarr, self.syn_off, self.has_f, self.floor, a0,
                                F.astype(np.float32), qstep, wmax, norm, self.out, self.xs)
        ACTIVE = (self, r)


def defer_trace(bank, xs, post):
    """Defer this bank's trace to the step's learning pass, if it is packed and xs is its fused input."""
    a = ACTIVE
    if a is None or not LEARN:
        return False
    fz = a[0]
    v = fz.views.get(id(bank))
    if v is None or xs is not v[1] or id(bank) in fz.purkinje or not isinstance(post, np.ndarray) \
            or post.dtype != np.float32:
        return False
    fz.jobs.setdefault(fz.index[id(bank)], {})["post"] = post
    return True


def defer_modulate(bank, plasticity, factor, coop, bo, tag_scale, oneshot):
    """Defer this bank's plasticity (fast path) to the step's learning pass. Only with lazy decay: with eager decay
    the tick after plasticity would already have decayed the weights before the deferred update."""
    a = ACTIVE
    if a is None or not LEARN or __import__("os").environ.get("LAZY_DECAY", "1") != "1":
        return False
    fz = a[0]
    if id(bank) not in fz.index or id(bank) in fz.purkinje:
        return False
    job = fz.jobs.setdefault(fz.index[id(bank)], {})
    job["mod"] = (plasticity, factor, coop, bo, tag_scale, getattr(bank, "fast_k", 0))
    job["oneshot"] = oneshot
    return True


def pull(bank):
    """With the GPU: bring this bank's GPU-owned state to the CPU (before CPU code reads it)."""
    for fz in list(_REGISTRY.values()):
        k = fz.index.get(id(bank))
        if k is not None and fz.gpu is not None:
            fz.gpu.download(k, ["fast", "elig", "pre", "tag"])


def push(bank):
    """With the GPU: send this bank's state back after CPU code changed it in place."""
    for fz in list(_REGISTRY.values()):
        k = fz.index.get(id(bank))
        if k is not None and fz.gpu is not None:
            fz._pack(k, bank)
            fz.gpu.upload(k, ["fast", "elig", "pre", "tag"])


def to_host(brain):
    """With the GPU: all GPU-owned synapse state to the CPU (before sleep or saving)."""
    fz = _REGISTRY.get(brain)
    if fz is not None and fz.gpu is not None:
        fz.gpu.to_host()


def to_device(brain):
    """With the GPU: everything back to the GPU (after sleep or saving changed it in place)."""
    fz = _REGISTRY.get(brain)
    if fz is not None and fz.gpu is not None:
        for k, b in enumerate(fz.banks):
            fz._pack(k, b)
        fz.gpu.to_device()


def flush(bank):
    a = ACTIVE
    if a is not None:
        a[0].flush(bank)


def learn_pass():
    a = ACTIVE
    if a is not None:
        a[0].learn_pass()


def precomputed(bank, r):
    """The fused drive of this bank for this step, or None."""
    a = ACTIVE
    if a is None or r is not a[1]:
        return None
    return a[0].views.get(id(bank))


def end_step():
    global ACTIVE
    ACTIVE = None
