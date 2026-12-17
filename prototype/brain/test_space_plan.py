"""Tests for the spatial planner (note 158)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import space_plan as sp  # noqa: E402

ALL = dict(walk=1.0, step_up=1.0, drop=1.0, gap_jump=1.5, bridge=1.5, step_build=1.5, pillar=1.5)


def room(n=9, h=6):
    """A flat floor (y = 0 solid), walls round the edge; the body stands at y = 1. Array [x, y, z], origin (0, 0, 0)."""
    s = np.zeros((n, h, n), bool)
    s[:, 0, :] = True
    s[0, :, :] = s[-1, :, :] = s[:, :, 0] = s[:, :, -1] = True
    return s


def space(s, pos=(2.5, 1.0, 4.5), yaw=-math.pi / 2, blocks=6, targets=None):
    # yaw -pi/2 faces +x (facing is (-sin yaw, -cos yaw))
    return dict(origin=(0, 0, 0), solid=s, pos=pos, yaw=yaw, blocks=blocks, targets=targets or {})


def test_walk_up_to_a_block():
    s = room(); s[6, 1, 4] = True
    st = sp.plan(space(s, targets={"stone": (6, 1, 4)}), ("front", "stone"), ALL)
    assert sp.names(st) == ["forward", "forward", "forward", "face"], sp.names(st)
    assert sp.first_action(space(s), st) == "forward"


def test_turn_first_when_facing_away():
    s = room(); s[6, 1, 4] = True
    sp_ = space(s, yaw=math.pi / 2, targets={"stone": (6, 1, 4)})   # facing -x
    st = sp.plan(sp_, ("front", "stone"), ALL)
    assert sp.first_action(sp_, st) in ("turn left", "turn right")


def test_around_a_wall():
    s = room(); s[6, 1, 4] = True
    s[4, 1:3, 2:7] = True                                          # a wall across the way, two high
    st = sp.plan(space(s, targets={"stone": (6, 1, 4)}), ("front", "stone"), dict(walk=1.0))
    assert st is not None and "jump forward" not in sp.names(st)


def test_step_up():
    s = room(); s[6, 2, 4] = True; s[4:7, 1, 4] = True            # a raised strip, stone on it
    st = sp.plan(space(s, targets={"stone": (6, 2, 4)}), ("front", "stone"), dict(walk=1.0, step_up=1.0))
    assert "jump forward" in sp.names(st), sp.names(st)


def test_gap_jump_and_bridge():
    s = room(); s[7, 1, 4] = True
    s[4, 0, 1:8] = False                                          # a one-wide trench
    st = sp.plan(space(s, targets={"stone": (7, 1, 4)}), ("front", "stone"), dict(walk=1.0, gap_jump=1.5))
    assert "jump forward" in sp.names(st), sp.names(st)
    s[4:6, 0, 1:8] = False                                        # two wide: no jump, a bridge
    st = sp.plan(space(s, targets={"stone": (7, 1, 4)}), ("front", "stone"), dict(walk=1.0, gap_jump=1.5))
    assert st is None
    st = sp.plan(space(s, targets={"stone": (7, 1, 4)}), ("front", "stone"), dict(walk=1.0, gap_jump=1.5, bridge=1.5))
    assert sp.names(st).count("place block") >= 1, sp.names(st)


def test_up_two_on_flat():
    s = room()
    # with steps only, two up on flat ground cannot be done (the second step would float); one up can
    assert sp.plan(space(s), ("up", 2), dict(walk=1.0, step_up=1.0, step_build=1.5)) is None
    st = sp.plan(space(s), ("up", 1), dict(walk=1.0, step_up=1.0, step_build=1.5))
    assert sp.names(st) == ["place block", "jump forward"], sp.names(st)
    st = sp.plan(space(s), ("up", 2), dict(walk=1.0, pillar=1.5))
    assert sp.names(st) == ["pillar up", "pillar up"], sp.names(st)
    assert sp.plan(space(s, blocks=0), ("up", 2), dict(walk=1.0, pillar=1.5)) is None


def test_go_to_a_cell_and_explore_target():
    s = room(); s[4, 1:3, 2:7] = True                              # a wall across
    st = sp.plan(space(s), ("at", (6, 4)), dict(walk=1.0))
    assert st is not None and sp.names(st).count("forward") >= 4, sp.names(st)
    rng = np.random.default_rng(0)
    c = sp.explore_target(space(s), set(), rng, near=2, far=4)
    assert c is not None and sp.Space(space(s)).stand(c[0], 1, c[1])


def test_unknown_target():
    assert sp.plan(space(room()), ("front", "stone"), ALL) is None


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1
    print(f"{n} passed")
