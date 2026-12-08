"""
Compiled inner loops (note 79, plan phase 0: speed). Same arithmetic as the numpy code they replace, done in one pass
over each cell's synapses on all CPU cores, without building temporary arrays. Sums run in a different order, so
results differ from numpy in about the 7th significant digit. LITTLEBRAIN_FAST=0 uses the original numpy code.
"""

import os

import numpy as np

ENABLED = os.environ.get("LITTLEBRAIN_FAST", "1") == "1"

try:
    from numba import njit, prange
except ImportError:   # numba missing: everything falls back to numpy
    ENABLED = False

if ENABLED:
    @njit(parallel=True, cache=True)
    def lean_drive(r, src, fast, fast_scale, def0, d, gain, transmit, has_transmit, floor, has_floor, a0, F, qstep, wmax,
                   norm, out, xs):
        """Branch drive of a lean synapse bank, and the inputs seen (for learning traces).
        w = clip(fast * fast_scale) + a0 * def0 + qstep * sum_l F[l] * d[l]   (LeanBank._signed_weights; fast_scale =
        decay^k for decay deferred by LeanBank.tick, note 116)
        w = max(w, floor) ; w *= gain ; w *= transmit             (SynapseBank.weights / drive)
        out[i, b] = norm * sum_s w * r[src]"""
        n, nb, ns = src.shape
        L = d.shape[0]
        for i in prange(n):
            for b in range(nb):
                acc = np.float32(0.0)
                for s in range(ns):
                    x = r[src[i, b, s]]
                    xs[i, b, s] = x
                    f = fast[i, b, s] * np.float32(fast_scale)
                    if f > wmax:
                        f = wmax
                    elif f < -wmax:
                        f = -wmax
                    c = np.float32(0.0)
                    for l in range(L):
                        c += np.float32(F[l]) * np.float32(d[l, i, b, s])
                    w = f + (np.float32(a0) * def0[i, b, s] + c * np.float32(qstep))
                    if has_floor and w < floor[i, b, s]:
                        w = floor[i, b, s]
                    w = w * gain[i, b, s]
                    if has_transmit:
                        w = w * transmit[i, b, s]
                    acc += w * x
                out[i, b] = acc * np.float32(norm)

    @njit(parallel=True, cache=True)
    def fused_drive(task_bank, task_r0, task_r1, r, nbk, nsk, size_k, syn_off, out_off, d_off, Lk, src, fast, fscale,
                    def0, d, gain, tmode, tscal, tarr, t_off, has_f, floor, a0, F, qstep, wmax, norm, out, xs):
        """lean_drive for every packed bank at once (note 117, speed plan S3): one parallel pass over all their cells.
        The arithmetic per synapse is lean_drive's, in the same order and types, so results are bit-identical. Each
        bank's settings are read once per cell into locals (read inside the inner loop, they were reloaded for every
        synapse: the compiler cannot assume them unchanged while out/xs are written). F arrives as float32 (the same
        values lean_drive casts to), so nothing is allocated per cell. Work is split into tasks of about equal synapse
        counts (cells differ ~100x in synapses: cortical vs cerebellar granule), so the cores finish together."""
        for task in prange(task_bank.size):
          k = task_bank[task]
          for i in range(task_r0[task], task_r1[task]):
            nb = nbk[k]
            ns = nsk[k]
            L = Lk[k]
            S = size_k[k]
            so = syn_off[k]
            do = d_off[k]
            to = t_off[k]
            oo = out_off[k]
            fs = np.float32(fscale[k])
            wm = wmax[k]
            a0k = np.float32(a0[k])
            qs = np.float32(qstep[k])
            nk = np.float32(norm[k])
            tm = tmode[k]
            ts = tscal[k]
            hf = has_f[k]
            for b in range(nb):
                acc = np.float32(0.0)
                base = (i * nb + b) * ns
                for s in range(ns):
                    loc = base + s
                    g = so + loc
                    x = r[src[g]]
                    xs[g] = x
                    f = fast[g] * fs
                    if f > wm:
                        f = wm
                    elif f < -wm:
                        f = -wm
                    c = np.float32(0.0)
                    for l in range(L):
                        c += F[k, l] * np.float32(d[do + l * S + loc])
                    w = f + (a0k * def0[g] + c * qs)
                    if hf and w < floor[g]:
                        w = floor[g]
                    w = w * gain[g]
                    if tm == 1:
                        w = w * ts
                    elif tm == 2:
                        w = w * tarr[to + loc]
                    acc += w * x
                out[oo + i * nb + b] = acc * nk

    @njit(parallel=True, cache=True)
    def fused_learn(task_bank, task_r0, task_r1, nbk, nsk, syn_off, out_off, row_off, maxsyn,
                    do_trace, tdecay, toffset, post, xs, elig, pre,
                    do_mod, fs, factor, plast, coop, has_open, bo, hetero, has_thal, thal, frange, tscale, fast, tag):
        """trace (then modulate_lean, with the deferred decay applied first) for every bank with work this step, in one
        parallel pass (note 117). Per bank and synapse the arithmetic is fastkernels.trace's and modulate_lean's, in
        the same order and types: bit-identical to calling them bank by bank."""
        for task in prange(task_bank.size):
            k = task_bank[task]
            if not do_trace[k] and not do_mod[k]:
                continue
            nb = nbk[k]
            ns = nsk[k]
            so = syn_off[k]
            oo = out_off[k]
            ro = row_off[k]
            delta = np.empty(maxsyn, np.float32)
            for i in range(task_r0[task], task_r1[task]):
                if do_trace[k]:
                    p = np.float32(toffset[k]) + post[ro + i]
                    for b in range(nb):
                        for s in range(ns):
                            g = so + (i * nb + b) * ns + s
                            x = xs[g]
                            elig[g] = elig[g] * np.float32(tdecay[k]) + x * p
                            pre[g] = pre[g] * np.float32(tdecay[k]) + x
                if not do_mod[k]:
                    continue
                base = so + i * nb * ns
                f32 = np.float32(factor[k])
                for b in range(nb):
                    for s in range(ns):
                        delta[b * ns + s] = f32 * plast[ro + i] * elig[base + b * ns + s]
                if coop[k] != 0.0:
                    for b in range(nb):
                        tot = np.float32(0.0)
                        for s in range(ns):
                            if elig[base + b * ns + s] > 0.05:
                                tot += delta[b * ns + s]
                        for s in range(ns):
                            if elig[base + b * ns + s] > 0.05:
                                delta[b * ns + s] += np.float32(coop[k]) * tot
                if has_open[k]:
                    for b in range(nb):
                        for s in range(ns):
                            delta[b * ns + s] *= bo[oo + i * nb + b]
                if hetero[k]:
                    if has_thal[k]:
                        st = np.float32(0.0)
                        sc = np.float32(0.0)
                        nt = 0
                        for b in range(nb):
                            for s in range(ns):
                                if thal[base + b * ns + s]:
                                    st += delta[b * ns + s]
                                    nt += 1
                                else:
                                    sc += delta[b * ns + s]
                        mt = st / max(nt, 1)
                        mc = sc / max(nb * ns - nt, 1)
                        for b in range(nb):
                            for s in range(ns):
                                delta[b * ns + s] -= mt if thal[base + b * ns + s] else mc
                    else:
                        m = np.float32(0.0)
                        for b in range(nb):
                            for s in range(ns):
                                m += delta[b * ns + s]
                        m = m / (nb * ns)
                        for b in range(nb):
                            for s in range(ns):
                                delta[b * ns + s] -= m
                fsk = np.float32(fs[k])
                fr = frange[k]
                for b in range(nb):
                    mx = np.float32(0.0)
                    for s in range(ns):
                        g = base + b * ns + s
                        f = fast[g] * fsk + delta[b * ns + s]
                        if f > fr:
                            f = fr
                        elif f < -fr:
                            f = -fr
                        fast[g] = f
                        e = elig[g]
                        if s == 0 or e > mx:
                            mx = e
                    tg = tag[oo + i * nb + b] + np.float32(tscale[k]) * mx
                    tag[oo + i * nb + b] = min(max(tg, np.float32(0.0)), np.float32(1.0))

    @njit(cache=True)
    def _sig32(x):
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))

    @njit(cache=True)
    def cell_compute(d, da, has_ap, bthr, sbonus, bgain, bopen, bnorm, anorm, sst, dend, ext, tuft, apmode, apgain,
                     apdrive, bacg, cthr, pv, inh_gain, trn, vol, gain, adapt, baseline, burstg, h, prevd, allow_burst,
                     slope, scale, thr, purk, cf, ais, spikes_out, soma_out, out):
        """ExcitatoryGroup.compute after the synaptic drive, one cell at a time (note 123): branch spikes and sums,
        apical gating, BAC firing, PV/SST/TRN/volume inhibition, adaptation, relay bursts, the rate sigmoid,
        complex spikes and the axon-initial-segment veto. Same order of operations, in float32."""
        n, nb = d.shape
        na = da.shape[1]
        f1 = np.float32(1.0)
        for i in range(n):
            acc = np.float32(0.0)
            for b in range(nb):
                x = d[i, b]
                sp = f1 if x > bthr else np.float32(0.0)
                br = (max(x, np.float32(0.0)) + np.float32(sbonus) * sp) * bgain[i, b] * bopen[i, b]
                spikes_out[i, b] = sp * bopen[i, b]
                acc += br
            basal = np.float32(bnorm) * acc / (f1 + np.float32(0.3) * sst[i] + np.float32(1.5) * dend[i]) + ext[i]
            apical = np.float32(0.0)
            if has_ap:
                s = np.float32(0.0)
                for b in range(na):
                    s += da[i, b]
                apical = max(np.float32(anorm) * s + tuft[i], np.float32(0.0)) * np.float32(apmode) / (
                    f1 + np.float32(2.0) * sst[i])
            soma = basal * (f1 + np.float32(apgain) * apical) + np.float32(apdrive) * apical
            if bacg != 0.0:
                soma = soma + np.float32(bacg) * np.float32(cthr) * _sig32(np.float32(4.0) * (apical - f1)) * _sig32(
                    np.float32(4.0) * (basal / np.float32(cthr) - np.float32(0.5)))
            soma = soma / (f1 + np.float32(0.5) * pv[i]) - inh_gain[i] * pv[i] - np.float32(2.0) * trn[i]
            soma = soma / (f1 + vol[i]) - vol[i]
            soma = soma * np.float32(gain) - adapt[i] + np.float32(baseline)
            if burstg != 0.0:
                v = soma - thr[i]
                lo = f1 if v < np.float32(-0.5) else np.float32(0.0)
                h[i] += np.float32(0.1) * (lo * np.float32(allow_burst) - h[i])
                soma = soma + np.float32(burstg) * h[i] * max(soma - prevd[i], np.float32(0.0))
                if soma > thr[i]:
                    h[i] *= np.float32(0.5)
                prevd[i] = soma
            soma_out[i] = soma
            o = _sig32(np.float32(slope) * scale[i] * (soma - thr[i]))
            if purk:
                o = max(o, cf[i])
            out[i] = o / (f1 + np.float32(3.0) * ais[i])

    @njit(cache=True)
    def cell_update(target, rate, alpha, adapt, adecay, acoef, learn_bt, bt, spikes, edecay, own_rule, thr, thr_lr,
                    trate, avg_rate, tau, homeo, soma, mean, var, scale, slope_ratio, cap, log_rule, ravg, eta):
        """ExcitatoryGroup.update (no wave mask; the synaptic traces stay with the caller) followed by
        Brain._homeostasis (note 123), one cell at a time, same order of operations, float32."""
        f32 = np.float32
        n = rate.size
        for i in range(n):
            rate[i] += f32(alpha) * (target[i] - rate[i])
            adapt[i] = f32(adecay) * adapt[i] + f32(acoef) * rate[i]
            if own_rule:
                thr[i] += f32(thr_lr) * (rate[i] - f32(trate))
            avg_rate[i] += f32(tau) * (rate[i] - avg_rate[i])
        if learn_bt:
            for i in range(n):
                for b in range(bt.shape[1]):
                    bt[i, b] = f32(edecay) * bt[i, b] + spikes[i, b]
        if homeo:
            for i in range(n):
                m = f32(0.98) * mean[i] + f32(0.02) * soma[i]
                v = f32(0.98) * var[i] + f32(0.02) * (soma[i] - m) * (soma[i] - m)
                mean[i] = m
                var[i] = v
                std = np.sqrt(v) + f32(1e-3)
                sc = f32(slope_ratio) / std
                if cap > 0.0 and sc > f32(cap):
                    sc = f32(cap)
                scale[i] = sc
                if log_rule:
                    av = ravg[i] + f32(0.02) * (rate[i] - ravg[i])
                    ravg[i] = av
                    err = np.log((av + f32(0.2) * f32(trate)) / (f32(1.2) * f32(trate)))
                    if err > f32(3.0):
                        err = f32(3.0)
                    elif err < f32(-3.0):
                        err = f32(-3.0)
                    thr[i] += f32(eta) * (std + f32(0.05)) * f32(0.4) * err
                else:
                    above = f32(1.0) if soma[i] > thr[i] else f32(0.0)
                    thr[i] += f32(eta) * (std + f32(0.05)) * (above - f32(trate))

    @njit(parallel=True, cache=True)
    def trace(elig, pre, xs, post, decay, offset):
        """In place: elig = elig*decay + xs*(offset+post) ; pre = pre*decay + xs   (SynapseBank.trace)"""
        n, nb, ns = xs.shape
        for i in prange(n):
            p = np.float32(offset) + post[i]
            for b in range(nb):
                for s in range(ns):
                    x = xs[i, b, s]
                    elig[i, b, s] = elig[i, b, s] * np.float32(decay) + x * p
                    pre[i, b, s] = pre[i, b, s] * np.float32(decay) + x

    @njit(parallel=True, cache=True)
    def modulate_lean(fast, elig, plasticity, factor, coop, has_open, branch_open, hetero, has_thal, thal,
                      fast_range, tag_scale, tag):
        """In place, one cell at a time (SynapseBank.modulate for lean banks with branch tags):
        delta = factor * plasticity * elig ; branch cooperativity ; branch gating ; heterosynaptic balance (separately
        for thalamic afferents) ; fast = clip(fast + delta) ; tag[i,b] = clip(tag + tag_scale * max_s elig)"""
        n, nb, ns = elig.shape
        for i in prange(n):
            delta = np.empty((nb, ns), np.float32)
            for b in range(nb):
                for s in range(ns):
                    delta[b, s] = np.float32(factor) * plasticity[i] * elig[i, b, s]
            if coop != 0.0:
                for b in range(nb):
                    tot = np.float32(0.0)
                    for s in range(ns):
                        if elig[i, b, s] > 0.05:
                            tot += delta[b, s]
                    for s in range(ns):
                        if elig[i, b, s] > 0.05:
                            delta[b, s] += np.float32(coop) * tot
            if has_open:
                for b in range(nb):
                    for s in range(ns):
                        delta[b, s] *= branch_open[i, b]
            if hetero:
                if has_thal:
                    st = np.float32(0.0)
                    sc = np.float32(0.0)
                    nt = 0
                    for b in range(nb):
                        for s in range(ns):
                            if thal[i, b, s]:
                                st += delta[b, s]
                                nt += 1
                            else:
                                sc += delta[b, s]
                    mt = st / max(nt, 1)
                    mc = sc / max(nb * ns - nt, 1)
                    for b in range(nb):
                        for s in range(ns):
                            delta[b, s] -= mt if thal[i, b, s] else mc
                else:
                    m = np.float32(0.0)
                    for b in range(nb):
                        for s in range(ns):
                            m += delta[b, s]
                    m = m / (nb * ns)
                    for b in range(nb):
                        for s in range(ns):
                            delta[b, s] -= m
            for b in range(nb):
                mx = np.float32(0.0)
                for s in range(ns):
                    f = fast[i, b, s] + delta[b, s]
                    if f > fast_range:
                        f = fast_range
                    elif f < -fast_range:
                        f = -fast_range
                    fast[i, b, s] = f
                    e = elig[i, b, s]
                    if s == 0 or e > mx:
                        mx = e
                t = tag[i, b] + np.float32(tag_scale) * mx
                tag[i, b] = min(max(t, np.float32(0.0)), np.float32(1.0))
