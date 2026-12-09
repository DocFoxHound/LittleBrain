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
import signal
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # stopping the run stops its server too (the finally below)
s = Server()
import os
va = os.environ.get('MC_VIEW_ANGLE')
g = ReachGold(s, seed=seed, view_angle=float(va) if va else None, radius=(2.0, float(os.environ.get('MC_MAX_DIST', '5'))),
              fov=float(os.environ.get('MC_FOV', '70')), turn_degrees=float(os.environ.get('MC_TURN', '22.5')))
RANDOM = os.environ.get('MC_RANDOM') == '1'   # random play on the same episodes (a baseline)
rand = np.random.default_rng(seed + 99)
b = Brain.load(path, quiet=True)
a = BrainAgent(b, g.n_actions, seed=seed, learn=True)
a.orient_actions = (g.action_names.index("turn left"), g.action_names.index("turn right"))   # for the orienting reflex
log, t0 = [], time.perf_counter()
import os
detail = open(os.environ["MC_LOG"], "w") if os.environ.get("MC_LOG") else None
counts, blocked, looks = np.zeros(g.n_actions, int), 0, []
on_gold, visible = 0, 0
try:
    obs = g.reset()
    while len(log) < episodes:
        gxs = g.gold_screen_x(g.last)
        act = int(rand.integers(g.n_actions)) if RANDOM else a.begin_turn(obs)
        if gxs is not None and not RANDOM:
            visible += 1
            if getattr(a, "attended", None) is not None and abs(a.attended[0] - gxs) < 0.12:
                on_gold += 1
        before = g.last["pos"]
        obs, r, done, info = g.step(act)
        counts[int(act)] += 1
        if int(act) in (0, 3) and np.hypot(g.last["pos"][0] - before[0], g.last["pos"][2] - before[2]) < 0.2:
            blocked += 1   # a forward move that went nowhere (into a wall)
        if getattr(a, "gaze_choices", None):
            looks.append(a.gaze_choices[-1][0])
        if not RANDOM:
            a.episode_over = bool(done)
            a.finish_turn(r, info)
        if done:
            log.append((bool(info["correct"]), info["steps"]))
            if detail:
                detail.write(json.dumps(dict(episode=len(log), reached=bool(info["correct"]), steps=info["steps"],
                                             actions=counts.tolist(), blocked=blocked,
                                             final_distance=round(info["distance"], 2),
                                             start_angle=round(info["start_angle"], 1),
                                             eye_on_gold=round(on_gold / visible, 2) if visible else None,
                                             template=[round(float(v), 3) for v in getattr(b, "attn_template", [])],
                                             looked=round(float(np.mean(looks)), 2) if looks else None)) + "\n")
                detail.flush()
            counts[:], blocked, looks = 0, 0, []
            on_gold, visible = 0, 0
            if len(log) % 10 == 0:
                last = log[-10:]
                print(json.dumps(dict(episodes=len(log), reached=round(float(np.mean([x[0] for x in last])), 2),
                                      steps=round(float(np.mean([x[1] for x in last])), 1),
                                      minutes=round((time.perf_counter() - t0) / 60, 1))), flush=True)
            cur = os.environ.get("MC_CURRICULUM")   # "20:30": the first 20 episodes with the gold within 30° of facing
            if cur:
                n_, ang_ = cur.split(":")
                g.view_angle = float(ang_) if len(log) < int(n_) else None
            obs = g.reset()
finally:
    g.close(); s.stop()
