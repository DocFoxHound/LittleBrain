"""Speed benchmark (note 115, S0): seconds per decision and where they go.

    BRAIN=vision python bench_speed.py <brain file> [decisions=8] [game=shape]

Times, per decision: vision (retina + edge cells), and inside the brain's steps: synaptic input (drive), fast-weight
decay (tick), eligibility traces (trace), plasticity (modulate); "rest of the step" is everything else in a brain
step (the Python bookkeeping over groups, cell updates, homeostasis); "agent" is what the agent does outside the brain
steps. Each part is timed at its outermost call only (no double counting). Prints one JSON line.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
np.seterr(over="ignore")

import cells                                   # noqa: E402
import retina                                  # noqa: E402
from federation import Brain as FedBrain       # noqa: E402
from run_signal_game import Brain, BrainAgent  # noqa: E402
from games import REGISTRY                     # noqa: E402

TOTALS, DEPTH, COUNTS = {}, {}, {}


def timed(cls, name, bucket):
    """Wrap cls.name so its time (outermost call per bucket only) adds to TOTALS[bucket]."""
    orig = cls.__dict__.get(name)
    if orig is None:
        return

    def wrapper(*a, **k):
        if DEPTH.get(bucket, 0):
            return orig(*a, **k)
        DEPTH[bucket] = 1
        t0 = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            TOTALS[bucket] = TOTALS.get(bucket, 0.0) + time.perf_counter() - t0
            COUNTS[bucket] = COUNTS.get(bucket, 0) + 1
            DEPTH[bucket] = 0
    setattr(cls, name, wrapper)


for cls in (cells.SynapseBank, cells.LeanBank):
    timed(cls, "drive", "drive")
    timed(cls, "trace", "trace")
    timed(cls, "modulate", "plasticity")
    timed(cls, "tick", "decay")
timed(cells.ExcitatoryGroup, "modulate", "plasticity")
timed(cells.ExcitatoryGroup, "tick", "decay")
timed(retina.Retina, "__call__", "vision")
timed(FedBrain, "step", "brain steps")


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    game = sys.argv[3] if len(sys.argv) > 3 else "shape"
    b = Brain.load(path, quiet=True)
    g = REGISTRY[game](seed=0)
    a = BrainAgent(b, g.n_actions, seed=0, learn=True)
    obs = g.reset()
    for _ in range(2):   # warm-up (compilation, caches)
        act = a.begin_turn(obs)
        obs, r, done, info = g.step(act)
        a.episode_over = bool(done)
        a.finish_turn(r, info)
    TOTALS.clear(), COUNTS.clear()
    t0 = time.perf_counter()
    for _ in range(n):
        act = a.begin_turn(obs)
        obs, r, done, info = g.step(act)
        a.episode_over = bool(done)
        a.finish_turn(r, info)
    total = time.perf_counter() - t0
    per = {k: v / n for k, v in TOTALS.items()}
    steps = per.get("brain steps", 0.0)
    inner = sum(per.get(k, 0.0) for k in ("drive", "decay", "trace", "plasticity"))
    out = dict(brain=Path(path).name, neurons=int(sum(len(v) for v in b.pos.values())), game=game, decisions=n,
               seconds_per_decision=round(total / n, 3),
               brain_steps_per_decision=round(COUNTS.get("brain steps", 0) / n, 1),
               split={"vision": round(per.get("vision", 0.0), 3),
                      "drive": round(per.get("drive", 0.0), 3), "decay": round(per.get("decay", 0.0), 3),
                      "trace": round(per.get("trace", 0.0), 3), "plasticity": round(per.get("plasticity", 0.0), 3),
                      "rest of the step": round(steps - inner, 3),
                      "agent": round(total / n - steps - per.get("vision", 0.0), 3)},
               group_updates_skipped=round(getattr(b, "lod_skipped", 0) / max(getattr(b, "lod_total", 0), 1), 3))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
