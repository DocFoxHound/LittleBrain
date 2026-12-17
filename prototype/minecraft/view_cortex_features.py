"""Visual-area activity for stored Minecraft views (Phase B, note 169): each view shown to a frozen brain for its look
steps; the pooled rates of its visual sources (the striatum's visual input, before running averages) are the features."""
import sys, time, numpy as np
sys.path.insert(0, "prototype"); sys.path.insert(0, "prototype/brain"); sys.path.insert(0, "prototype/minecraft")
np.seterr(over="ignore")
from run_signal_game import Brain, BrainAgent
import striatal_projection as sp
from backend import to_host

def features(brain_path, imgs, n_actions=39, seed=0, log_every=200):
    b = Brain.load(brain_path, quiet=True)
    a = BrainAgent(b, n_actions, seed=seed, learn=False)
    keys = sp.visual_sources(b)
    out = []
    t0 = time.time()
    for i, im in enumerate(imgs):
        a.choose(im.astype(np.float32))
        parts = [to_host(b._pool("TH.core"))] + ([to_host(sp._readout_pool(b, k)) for k in keys] if keys else [])
        out.append(np.concatenate([np.asarray(p, np.float32).ravel() for p in parts]))
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(imgs)} views, {(time.time() - t0) / (i + 1):.2f} s each", flush=True)
    return np.stack(out), keys

if __name__ == "__main__":
    brain, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else None
    d = np.load(src)
    imgs = d["imgs"][:n] if n else d["imgs"]
    F, keys = features(brain, imgs)
    np.savez_compressed(dst, F=F, labels=d["labels"][:len(F)], **({"scene": d["scene"][:len(F)]} if "scene" in d else {}))
    print("features", F.shape, "sources", keys)
