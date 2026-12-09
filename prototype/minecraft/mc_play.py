"""Play a Minecraft task with a LittleBrain brain (note 127): python mc_play.py <brain file> <episodes> [seed]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "brain"))
np.seterr(over="ignore")
from run_signal_game import Brain, BrainAgent   # noqa: E402
from server import Server                        # noqa: E402
from mc_games import ReachGold                    # noqa: E402

path, episodes = sys.argv[1], int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
s = Server()
import os
va = os.environ.get('MC_VIEW_ANGLE')
g = ReachGold(s, seed=seed, view_angle=float(va) if va else None, radius=(2.0, float(os.environ.get('MC_MAX_DIST', '5'))))
b = Brain.load(path, quiet=True)
a = BrainAgent(b, g.n_actions, seed=seed, learn=True)
log, t0 = [], time.perf_counter()
try:
    obs = g.reset()
    while len(log) < episodes:
        act = a.begin_turn(obs)
        obs, r, done, info = g.step(act)
        a.episode_over = bool(done)
        a.finish_turn(r, info)
        if done:
            log.append((bool(info["correct"]), info["steps"]))
            if len(log) % 10 == 0:
                last = log[-10:]
                print(json.dumps(dict(episodes=len(log), reached=round(float(np.mean([x[0] for x in last])), 2),
                                      steps=round(float(np.mean([x[1] for x in last])), 1),
                                      minutes=round((time.perf_counter() - t0) / 60, 1))), flush=True)
            obs = g.reset()
finally:
    g.close(); s.stop()
