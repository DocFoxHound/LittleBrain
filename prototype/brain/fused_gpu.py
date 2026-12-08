"""The fused synapse passes on the GPU (note 120, speed plan 2 phase 2; opt-in `SYN_GPU=1`).

The packed synapse state of fused.FusedDrive (note 117) is mirrored on the GPU, which owns the parts the passes change
(fast weights, eligibility and input traces, branch tags, the input copy). Per step only the rates and per-bank
settings go up and the branch inputs come down (a few MB). The CPU keeps the cascade (d), wiring and seed defaults
and uploads a bank's slice whenever they change (detected by fused's re-packing); sleep and saving copy the GPU's
state back first (to_host) and up again after (to_device). Same arithmetic as the CPU kernels, but the GPU sums in a
different order, so results agree to float rounding, not bit for bit. Exact mode never uses it.
"""
import numpy as np

import cupy as cp

_DRIVE = r'''
extern "C" __global__ void drive(const float* r, const int* bb, const long long* syn_off, const long long* out_off,
    const long long* d_off, const int* nsk, const int* Lk, const long long* size_k, const int* src, const float* fast,
    const double* fscale, const float* def0, const signed char* d, const float* gain, const int* tmode,
    const float* tscal, const float* tarr, const int* has_f, const float* floor, const double* a0,
    const float* F, int Lmax, const double* qstep, const double* wmax, const double* norm, float* out, float* xs,
    long long nbranch)
{
    long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= nbranch) return;
    int k = bb[warp];
    long long jl = warp - out_off[k];
    int ns = nsk[k], L = Lk[k];
    long long so = syn_off[k], S = size_k[k], base = jl * ns, dof = d_off[k];
    float fs = (float)fscale[k], a0k = (float)a0[k], qs = (float)qstep[k];
    double wm = wmax[k];
    int tm = tmode[k];
    double acc = 0.0;
    for (int s = lane; s < ns; s += 32) {
        long long loc = base + s, g = so + loc;
        float x = r[src[g]];
        xs[g] = x;
        double f = (double)(fast[g] * fs);
        if (f > wm) f = wm; else if (f < -wm) f = -wm;
        float c = 0.0f;
        for (int l = 0; l < L; l++) c += F[k * Lmax + l] * (float)d[dof + l * S + loc];
        double w = f + (double)(a0k * def0[g] + c * qs);
        if (has_f[k] && w < floor[g]) w = floor[g];
        w = w * gain[g];
        if (tm == 1) w = w * tscal[k]; else if (tm == 2) w = w * tarr[g];
        acc += w * x;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) out[warp] = (float)(acc * (double)(float)norm[k]);
}
'''

_LEARN = r'''
#define MAXNB 128
extern "C" __global__ void learn(const int* act_bank, const long long* act_cum, int nact,
    const int* nbk, const int* nsk, const long long* syn_off, const long long* out_off, const long long* row_off,
    const int* do_trace, const double* tdecay, const double* toffset, const float* post, const float* xs,
    float* elig, float* pre, const int* do_mod, const double* fs, const double* factor, const float* plast,
    const double* coop, const int* has_open, const float* bo, const int* hetero,
    const int* has_thal, const unsigned char* thal, const double* frange, const double* tscale,
    float* fast, float* tag)
{
    __shared__ float tot[MAXNB];
    __shared__ float st, sc;
    __shared__ int nt;
    long long cell = blockIdx.x;
    int lo = 0, hi = nact - 1;            // which active bank this cell belongs to
    while (lo < hi) { int mid = (lo + hi) / 2; if (act_cum[mid + 1] <= cell) lo = mid + 1; else hi = mid; }
    int k = act_bank[lo];
    long long i = cell - act_cum[lo];
    int nb = nbk[k], ns = nsk[k], nsyn = nb * ns;
    long long base = syn_off[k] + i * nsyn, ob = out_off[k] + i * nb, row = row_off[k] + i;
    if (do_trace[k]) {
        float dec = (float)tdecay[k], p = (float)toffset[k] + post[row];
        for (int t = threadIdx.x; t < nsyn; t += blockDim.x) {
            long long g = base + t;
            float x = xs[g];
            elig[g] = elig[g] * dec + x * p;
            pre[g] = pre[g] * dec + x;
        }
    }
    if (!do_mod[k]) return;
    __syncthreads();
    float f32 = (float)factor[k], pl = plast[row], cp_ = (float)coop[k];
    for (int b = threadIdx.x; b < nb; b += blockDim.x) tot[b] = 0.0f;
    if (threadIdx.x == 0) { st = 0.0f; sc = 0.0f; nt = 0; }
    __syncthreads();
    if (coop[k] != 0.0) {
        for (int t = threadIdx.x; t < nsyn; t += blockDim.x) {
            float e = elig[base + t];
            if (e > 0.05f) atomicAdd(&tot[t / ns], f32 * pl * e);
        }
        __syncthreads();
    }
    if (hetero[k]) {
        for (int t = threadIdx.x; t < nsyn; t += blockDim.x) {
            float e = elig[base + t], dl = f32 * pl * e;
            if (coop[k] != 0.0 && e > 0.05f) dl += cp_ * tot[t / ns];
            if (has_open[k]) dl *= bo[ob + t / ns];
            if (has_thal[k] && thal[base + t]) { atomicAdd(&st, dl); atomicAdd(&nt, 1); }
            else atomicAdd(&sc, dl);
        }
        __syncthreads();
    }
    double mt = 0.0, mc = 0.0, m = 0.0;
    if (hetero[k]) {
        if (has_thal[k]) { mt = (double)st / (nt > 1 ? nt : 1); mc = (double)sc / ((nsyn - nt) > 1 ? (nsyn - nt) : 1); }
        else m = (double)sc / nsyn;
    }
    float fsk = (float)fs[k];
    double fr = frange[k];
    for (int t = threadIdx.x; t < nsyn; t += blockDim.x) {
        long long g = base + t;
        float e = elig[g], dl = f32 * pl * e;
        if (coop[k] != 0.0 && e > 0.05f) dl += cp_ * tot[t / ns];
        if (has_open[k]) dl *= bo[ob + t / ns];
        if (hetero[k]) dl = (float)(dl - (has_thal[k] ? (thal[g] ? mt : mc) : m));
        double f = (double)(fast[g] * fsk + dl);
        if (f > fr) f = fr; else if (f < -fr) f = -fr;
        fast[g] = (float)f;
    }
    float tsc = (float)tscale[k];
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float mx = 0.0f;
        for (int s = 0; s < ns; s++) { float e = elig[base + b * ns + s]; if (s == 0 || e > mx) mx = e; }
        float tg = tag[ob + b] + tsc * mx;
        tag[ob + b] = fminf(fmaxf(tg, 0.0f), 1.0f);
    }
}
'''

OWNED = ("fast", "elig", "pre", "tag")            # changed by the GPU passes
MIRRORED = ("src", "def0", "gain", "floor", "d", "thal", "tarr") + OWNED


class GPUState:
    def __init__(self, fz):
        self.fz = fz
        self.dev = {name: cp.asarray(getattr(fz, name)) for name in MIRRORED}
        self.xs = cp.zeros(fz.xs.size, cp.float32)
        self.out = cp.zeros(fz.out.size, cp.float32)
        nbr = fz.out.size
        bb = np.empty(nbr, np.int32)
        for k in range(len(fz.banks)):
            o, n = int(fz.out_off[k]), int(fz.ncell[k] * fz.nb[k])
            bb[o:o + n] = k
        self.bb = cp.asarray(bb)
        c = lambda a, t: cp.asarray(np.asarray(a, t))
        self.syn_off, self.out_off, self.d_off = c(fz.syn_off, np.int64), c(fz.out_off, np.int64), c(fz.d_off, np.int64)
        self.row_off, self.size_k = c(fz.row_off, np.int64), c(fz.size, np.int64)
        self.nbk, self.nsk, self.Lk = c(fz.nb, np.int32), c(fz.ns, np.int32), c(fz.L, np.int32)
        self.post = cp.zeros(fz.post.size, cp.float32)
        self.plast = cp.zeros(fz.plast.size, cp.float32)
        self.bo = cp.ones(fz.bo.size, cp.float32)
        self.k_drive = cp.RawKernel(_DRIVE, "drive")
        self.k_learn = cp.RawKernel(_LEARN, "learn")
        if int(fz.nb.max()) > 128:
            raise ValueError("a packed bank has more than 128 branches (the GPU learning kernel's limit)")

    def _slice(self, name, k):
        fz = self.fz
        if name == "d":
            o, n = int(fz.d_off[k]), int(fz.size[k] * fz.L[k])
        elif name in ("tag",):
            o, n = int(fz.out_off[k]), int(fz.ncell[k] * fz.nb[k])
        else:
            o, n = int(fz.syn_off[k]), int(fz.size[k])
        return slice(o, o + n)

    def upload(self, k, names):
        for name in names:
            sl = self._slice(name, k)
            self.dev[name][sl] = cp.asarray(getattr(self.fz, name)[sl])

    def download(self, k, names):
        for name in names:
            sl = self._slice(name, k)
            getattr(self.fz, name)[sl] = cp.asnumpy(self.dev[name][sl])

    def download_xs(self, k):
        sl = self._slice("src", k)
        self.fz.xs[sl] = cp.asnumpy(self.xs[sl])

    def to_host(self):
        for name in OWNED:
            getattr(self.fz, name)[...] = cp.asnumpy(self.dev[name])

    def to_device(self):
        for name in MIRRORED:
            self.dev[name][...] = cp.asarray(getattr(self.fz, name))

    def drive(self, r, a0, F, fscale, qstep, wmax, norm, tmode, tscal):
        """One upload per number type (note 122: the per-array uploads were ~100 tiny transfers per step)."""
        fz = self.fz
        K = len(fz.banks)
        rd = cp.asarray(r)
        f64 = cp.asarray(np.stack([fscale, a0, qstep, wmax, norm]))
        f32 = cp.asarray(np.concatenate([tscal.astype(np.float32), F.astype(np.float32).ravel()]))
        i32 = cp.asarray(np.stack([tmode.astype(np.int32), fz.has_f.astype(np.int32)]))
        nbr = fz.out.size
        threads = 256
        blocks = (nbr * 32 + threads - 1) // threads
        D = self.dev
        self.k_drive((blocks,), (threads,), (
            rd, self.bb, self.syn_off, self.out_off, self.d_off, self.nsk, self.Lk, self.size_k, D["src"], D["fast"],
            f64[0], D["def0"], D["d"], D["gain"], i32[0], f32[:K], D["tarr"], i32[1], D["floor"], f64[1],
            f32[K:], np.int32(F.shape[1]), f64[2], f64[3], f64[4], self.out, self.xs, np.int64(nbr)))
        fz.out[...] = cp.asnumpy(self.out)

    def learn(self, do_trace, tdecay, toffset, do_mod, fs, factor, coop, has_open, hetero, has_thal, frange, tscale):
        fz = self.fz
        act = np.where(do_trace | do_mod)[0].astype(np.int32)
        if not act.size:
            return
        cum = np.concatenate([[0], np.cumsum(fz.ncell[act])]).astype(np.int64)
        rows = cp.asarray(np.stack([fz.post, fz.plast]))      # per-cell inputs in one upload (note 122)
        if has_open.any():
            self.bo[...] = cp.asarray(fz.bo)
        f64 = cp.asarray(np.stack([tdecay, toffset, fs, factor, coop, frange, tscale]))
        i32 = cp.asarray(np.stack([do_trace, do_mod, has_open, hetero, has_thal]).astype(np.int32))
        ia = cp.asarray(np.concatenate([act.astype(np.int64), cum]))
        D = self.dev
        self.k_learn((int(cum[-1]),), (128,), (
            ia[:act.size].astype(cp.int32), ia[act.size:], np.int32(act.size), self.nbk, self.nsk, self.syn_off,
            self.out_off, self.row_off, i32[0], f64[0], f64[1], rows[0], self.xs, D["elig"], D["pre"], i32[1],
            f64[2], f64[3], rows[1], f64[4], i32[2], self.bo, i32[3], i32[4], D["thal"], f64[5], f64[6],
            D["fast"], D["tag"]))
