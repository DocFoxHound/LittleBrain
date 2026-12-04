"""Fast path vs exact path, group by group (note 115, S0).

    BRAIN=vision python check_fast_equiv.py <brain file> step [steps=1]     # one brain step from an identical state
    BRAIN=vision python check_fast_equiv.py <brain file> [turns=3] [game=shape]   # whole turns (diverges: see below)

Two copies of one brain play the same turns, one with the compiled fast path (fastkernels.ENABLED) and one with the
original numpy code. After each turn: per group, the largest difference in firing rates and in fast synaptic weights.
A speed change is acceptable when it keeps these at the size the fast path already has (float rounding, ~1e-6 per
step), not when it introduces a new, larger difference in some group. Prints JSON lines.

Use "step" mode to judge a change: over whole turns the two copies diverge chaotically even for rounding-level
differences (competing cells in DG and CA3 pick different winners by the second turn, note 115), while their
choices stay the same; that divergence says nothing about the change itself.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
np.seterr(over="ignore")

import fastkernels                             # noqa: E402
from backend import to_host                    # noqa: E402
from run_signal_game import Brain, BrainAgent  # noqa: E402
from games import REGISTRY                     # noqa: E402


def banks(grp):
    try:
        return list(grp.banks())
    except Exception:
        return []


def compare(bf, be):
    rates, weights = {}, {}
    for key in bf.g:
        rf, re_ = np.asarray(to_host(bf.g[key].rate), np.float64), np.asarray(to_host(be.g[key].rate), np.float64)
        rates[key] = float(np.max(np.abs(rf - re_))) if rf.size else 0.0
        w = 0.0
        for x, y in zip(banks(bf.g[key]), banks(be.g[key])):
            for z in (x, y):
                if hasattr(z, "_sync_fast"):
                    z._sync_fast()   # apply deferred decay before comparing (note 116)
            if getattr(x, "fast", None) is not None:
                w = max(w, float(np.max(np.abs(np.asarray(to_host(x.fast), np.float64) - np.asarray(to_host(y.fast), np.float64)))))
        weights[key] = w
    return rates, weights


def one_step(path, steps):
    """The same inputs (a shape picture through the retina), learning on with dopamine, from one saved state."""
    from retina import Retina
    from games import ShapeGame
    bf = Brain.load(path, quiet=True)
    be = copy.deepcopy(bf)
    img = ShapeGame(0).picture("square", 0.4, 0.55, 0.16, 0.9)
    for s in range(steps):
        for b, fast in ((bf, True), (be, False)):
            fastkernels.ENABLED = fast
            eye = getattr(b, "_bench_eye", None) or Retina(b)
            b._bench_eye = eye
            quiet = {k: np.zeros(len(b.pos[k]), np.float32) for k in b.spec.inputs}
            b.step({**quiet, **eye(img)}, learn=True, ach=0.6, dopamine=0.3)
        fastkernels.ENABLED = True
        rates, weights = compare(bf, be)
        worst = sorted(rates.items(), key=lambda kv: -kv[1])[:5]
        print(json.dumps(dict(step=s + 1, rate_diff_median=float(np.median(list(rates.values()))),
                              rate_diff_max=max(rates.values()), weight_diff_max=max(weights.values()),
                              worst_groups={k: float(f"{v:.3g}") for k, v in worst})))


def main():
    path = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "step":
        return one_step(path, int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    turns = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    game = sys.argv[3] if len(sys.argv) > 3 else "shape"
    if not fastkernels.ENABLED:
        print(json.dumps({"error": "the fast path is off (LITTLEBRAIN_FAST=0 or numba missing)"}))
        return
    bf = Brain.load(path, quiet=True)
    be = copy.deepcopy(bf)
    gf, ge = REGISTRY[game](seed=0), REGISTRY[game](seed=0)
    af, ae = BrainAgent(bf, gf.n_actions, seed=0, learn=True), BrainAgent(be, ge.n_actions, seed=0, learn=True)
    of, oe = gf.reset(), ge.reset()
    for t in range(turns):
        fastkernels.ENABLED = True
        act_f = af.begin_turn(of)
        of, r, d, info = gf.step(act_f)
        af.episode_over = bool(d)
        af.finish_turn(r, info)
        fastkernels.ENABLED = False
        act_e = ae.begin_turn(oe)
        oe, r, d, info = ge.step(act_e)
        ae.episode_over = bool(d)
        ae.finish_turn(r, info)
        fastkernels.ENABLED = True
        rates, weights = compare(bf, be)
        worst = sorted(rates.items(), key=lambda kv: -kv[1])[:5]
        print(json.dumps(dict(turn=t + 1, same_choice=bool(act_f == act_e),
                              rate_diff_median=float(np.median(list(rates.values()))),
                              rate_diff_max=max(rates.values()), weight_diff_max=max(weights.values()),
                              worst_groups={k: round(v, 6) for k, v in worst})))


if __name__ == "__main__":
    main()
