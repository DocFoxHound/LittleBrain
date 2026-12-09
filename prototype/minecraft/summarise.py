"""Summarise an mc_play MC_LOG file by where the gold started: python summarise.py <log.jsonl> [...]"""
import json
import sys

import numpy as np

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    ang = np.array([r["start_angle"] for r in rows]); ok = np.array([r["reached"] for r in rows])
    half = np.arange(len(rows)) >= len(rows) // 2
    parts = [f"all {ok.mean():.2f} (first half {ok[~half].mean():.2f}, second {ok[half].mean():.2f})"]
    for lo, hi, label in ((0, 50, "in view"), (50, 100, "side"), (100, 181, "behind")):
        m = (ang >= lo) & (ang < hi)
        if m.any():
            parts.append(f"{label} {ok[m].mean():.2f} (n {m.sum()}; 2nd half {ok[m & half].mean() if (m & half).any() else float('nan'):.2f})")
    print(f"{path.split('/')[-1]}: " + " | ".join(parts))
