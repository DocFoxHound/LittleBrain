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
FIELDS = ("src", "fast", "def0", "gain")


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
        self.banks = [b for g in brain.g.values() if isinstance(g, ExcitatoryGroup)
                      for b in (g.basal, g.apical) if b is not None and _eligible(b)]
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
        for k, b in enumerate(self.banks):
            self._pack(k, b, everything=True)

    def _view(self, arr, k, shape, levels=False):
        if levels:
            o, n = self.d_off[k], self.size[k] * self.L[k]
        else:
            o, n = self.syn_off[k], self.size[k]
        return arr[o:o + n].reshape(shape)

    def _pack(self, k, b, everything=False):
        """Copy any replaced array of bank k into its slice and point the bank at the slice."""
        shape = b.src.shape
        for name in FIELDS:
            cur = getattr(b, name)
            v = self.views.get((k, name))
            if everything or cur is not v:
                v = self._view(getattr(self, name), k, shape)
                v[...] = cur
                setattr(b, name, v)
                self.views[(k, name)] = v
        v = self.views.get((k, "d"))
        if everything or b.d is not v:
            v = self._view(self.d, k, b.d.shape, levels=True)
            v[...] = b.d
            b.d = v
            self.views[(k, "d")] = v
        fl = b.conductance_floor
        self.has_f[k] = fl is not None
        if fl is not None:
            v = self.views.get((k, "floor"))
            if everything or fl is not v:
                v = self._view(self.floor, k, shape)
                v[...] = fl
                b.conductance_floor = v
                self.views[(k, "floor")] = v
        n, nb, _ = shape
        self.views[id(b)] = (self.out[self.out_off[k]:self.out_off[k] + n * nb].reshape(n, nb),
                             self.xs[self.syn_off[k]:self.syn_off[k] + self.size[k]].reshape(shape))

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
        fastkernels.fused_drive(self.task_bank, self.task_r0, self.task_r1, r, self.nb, self.ns, self.size, self.syn_off, self.out_off,
                                self.d_off, self.L, self.src, self.fast, fscale, self.def0, self.d, self.gain,
                                tmode, tscal, self.tarr, self.syn_off, self.has_f, self.floor, a0,
                                F.astype(np.float32), qstep, wmax, norm, self.out, self.xs)
        ACTIVE = (self, r)


def precomputed(bank, r):
    """The fused drive of this bank for this step, or None."""
    a = ACTIVE
    if a is None or r is not a[1]:
        return None
    return a[0].views.get(id(bank))


def end_step():
    global ACTIVE
    ACTIVE = None
