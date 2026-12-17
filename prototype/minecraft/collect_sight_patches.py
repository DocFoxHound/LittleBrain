"""Patches of visible things for learning to recognise what each is (Phase B, note 169).

    MC_SIGHT=1 MC_PRESET=a python prototype/minecraft/collect_sight_patches.py N_VIEWS OUT.npz [SEED]
"""
import sys, time, numpy as np
sys.path.insert(0, "prototype/minecraft"); sys.path.insert(0, "prototype"); sys.path.insert(0, "prototype/brain")
from server import Server
from mc_craft import CraftWorld, ACTIONS, FRONT_KINDS
from seeing import patch_features
import mc_curriculum as mc
n_views, out, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
rng = np.random.default_rng(seed)
lessons = [L for L in mc._ALL if L["name"] in ("stone anywhere, out of reach", "one resource anywhere", "all four scattered",
           "a step in the way", "starting in a pit", "a trench in the way", "a wall in the way (around it)", "any of them",
           "around a wall", "everything around, mixed kits", "turned away from the stone")]
lessons += [L for L in mc.BRIDGE if "junk" in L["name"]]
moves = [ACTIONS.index(a) for a in ("turn left", "turn right", "turn left a little", "turn right a little", "forward",
                                     "forward", "sneak forward", "step back")]
s = Server(); g = CraftWorld(s, seed=seed)
F, Y, Dd, views = [], [], [], 0
t0 = time.time()
try:
    while views < n_views:
        L = lessons[rng.integers(len(lessons))]
        goals = L.get("goals") or ("cobblestone", "coal", "raw_iron", "oak_log")
        Le = dict(L)
        if "scatter" in L and L["scatter"] is None:
            Le["scatter"] = ("stone", "coal_ore", "iron_ore", "oak_log")[rng.integers(4)],
        g.set_lesson(**{k: v for k, v in Le.items() if k not in ("name", "cap", "goals", "goal", "demo", "mark", "each")},
                     goal=str(goals[rng.integers(len(goals))]))
        obs = g.reset()
        for _ in range(12):
            cells, names = g.sight_cells(g.last)
            for (cell, d, sx, sy, sz), name in zip(cells, names):
                F.append(patch_features(obs.image, sx, sy, sz)); Y.append([int(name == k) for k in FRONT_KINDS]); Dd.append(d)
            views += 1
            obs, _, done, _ = g.step(int(rng.choice(moves)))
            if done:
                break
        if views % 300 < 12:
            print(f"  {views} views, {len(F)} patches, {(time.time() - t0) / max(1, views):.2f} s a view", flush=True)
finally:
    g.close(); s.stop()
Yn = np.array(Y, np.int8)
np.savez_compressed(out, F=np.array(F, np.float32), Y=Yn, D=np.array(Dd, np.float32))
print("views", views, "patches", len(F), "kinds", dict(zip(FRONT_KINDS, Yn.mean(0).round(3))))
