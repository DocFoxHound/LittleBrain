"""Planning moves through space (note 158; backlog C5 of note 152).

The rule planner sees the world as facts about what is just ahead ("a step ahead", "the route to the stone goes
ahead"); climbing, bridging and getting around are about where things are. This module plans over a map of the place:
where the body can stand, and how each move changes that, as a body schema (walk, step up, drop, jump a gap, place a
block in a gap or as a step, pillar up). The map is a stand-in for what vision and the memory of places build (the
hippocampal map; `spatial.py` is the brain's sense of heading and position); which moves may be used, and what each
costs, comes from the brain's learned rules: a move is usable once the brain has learned that it works, and costs its
expected number of tries.

`plan(space, goal, moves)` returns a list of steps or None; `first_action(space, steps)` the action to take now.
`space` is a dict from the world: `origin` (x, y, z) of `solid` (a bool array [x, y, z]), the body's `pos` and `yaw`,
`blocks` carried, and `targets` {kind: (x, y, z)} (things seen or remembered).
"""
import heapq
import math

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def turn_toward(yaw, d):
    """The turn that faces direction d (a grid step), or None when already facing it."""
    fx, fz = -math.sin(yaw), -math.cos(yaw)
    ang = math.degrees(math.atan2(fx * d[1] - fz * d[0], fx * d[0] + fz * d[1]))   # + is to the right
    if abs(ang) <= 10:
        return None
    if abs(ang) <= 30:
        return "turn right a little" if ang > 0 else "turn left a little"
    return "turn right" if ang > 0 else "turn left"


class Space:
    def __init__(self, space):
        self.ox, self.oy, self.oz = space["origin"]
        self.solid_ = space["solid"]

    def solid(self, x, y, z, placed=()):
        if (x, y, z) in placed:
            return True
        i, j, k = x - self.ox, y - self.oy, z - self.oz
        s = self.solid_
        if 0 <= i < s.shape[0] and 0 <= j < s.shape[1] and 0 <= k < s.shape[2]:
            return bool(s[i, j, k])
        return True   # outside the map: a wall

    def free(self, x, y, z, placed=()):
        return not self.solid(x, y, z, placed)

    def stand(self, x, y, z, placed=()):
        return self.solid(x, y - 1, z, placed) and self.free(x, y, z, placed) and self.free(x, y + 1, z, placed)


def plan(space, goal, moves, limit=6000):
    """Steps to the goal: ("front", kind) is to stand next to that thing (at foot or head height) facing it; ("up", n)
    to stand n blocks higher. `moves` maps a move kind to its cost (expected tries); a kind missing is not usable:
    walk, step_up, drop, gap_jump, bridge, step_build, pillar. A step is ("go", direction, action), ("pillar",) or
    ("face", direction)."""
    sp = Space(space)
    px, py, pz = space["pos"]
    start = (int(math.floor(px)), int(math.floor(py + 0.01)), int(math.floor(pz)))
    blocks = int(space.get("blocks", 0))
    if goal[0] == "front":
        target = (space.get("targets") or {}).get(goal[1])
        if target is None:
            return None
        tx, ty, tz = target
    elif goal[0] == "at":   # to stand at a cell (x, z): exploring (note 172)
        ax, az = goal[1]
    else:
        y_goal = start[1] + int(goal[1])

    def at_goal(c):
        x, y, z = c
        if goal[0] == "up":
            return y >= y_goal
        if goal[0] == "at":
            return (x, z) == (ax, az)
        if abs(x - tx) + abs(z - tz) == 1 and y - 1 <= ty <= y + 2:
            # (from one below the feet to one above the head: all within reach; the top of a stone column seen over a
            # wall was out of the planner's reach at feet or head only; note 172)
            return (tx - x, tz - z)   # the direction to face
        return False

    # Dijkstra over (cell, blocks placed); a change of direction costs a turn
    tie = 0
    # facing as it does now (to the nearest axis), so a plan that turns costs more: re-planned each step, paths of the
    # same length otherwise alternate (a zigzag round a wall)
    fx, fz = -math.sin(space["yaw"]), -math.cos(space["yaw"])
    facing0 = (int(math.copysign(1, fx)), 0) if abs(fx) >= abs(fz) else (0, int(math.copysign(1, fz)))
    q = [(0.0, tie, start, frozenset(), facing0, [])]
    done = set()
    while q and len(done) < limit:
        cost, _, c, placed, facing, steps = heapq.heappop(q)
        if (c, placed) in done:
            continue
        done.add((c, placed))
        g = at_goal(c)
        if g:
            return steps + [("face", g)] if goal[0] == "front" else steps
        x, y, z = c
        left = blocks - len(placed)
        nxt = []
        for d in DIRS:
            nx, nz = x + d[0], z + d[1]
            turn = 0.0 if facing in (None, d) else (2.0 if facing == (-d[0], -d[1]) else 1.0)
            if sp.stand(nx, y, nz, placed):
                if "walk" in moves:
                    nxt.append(((nx, y, nz), placed, d, [("go", d, "forward")], moves["walk"] + turn))
                if (goal[0] == "up" and "step_build" in moves and left > 0 and len(placed) < 6
                        and sp.free(nx, y + 2, nz, placed) and sp.free(x, y + 2, z, placed)):
                    # a block placed ahead as a step, and up onto it
                    nxt.append(((nx, y + 1, nz), placed | {(nx, y, nz)}, d,
                                [("go", d, "place block"), ("go", d, "jump forward")],
                                moves["step_build"] + moves.get("step_up", 1.0) + turn))
            elif sp.stand(nx, y + 1, nz, placed) and sp.free(x, y + 2, z, placed):
                if "step_up" in moves:
                    nxt.append(((nx, y + 1, nz), placed, d, [("go", d, "jump forward")], moves["step_up"] + turn))
            elif sp.free(nx, y, nz, placed) and sp.free(nx, y + 1, nz, placed):
                if "drop" in moves:
                    for dy in (1, 2):   # a drop of one or two
                        if sp.stand(nx, y - dy, nz, placed):
                            nxt.append(((nx, y - dy, nz), placed, d, [("go", d, "forward")], moves["drop"] + dy + turn))
                            break
                if sp.free(nx, y - 1, nz, placed):   # no floor ahead: a gap
                    if "gap_jump" in moves and sp.stand(nx + d[0], y, nz + d[1], placed):
                        nxt.append(((nx + d[0], y, nz + d[1]), placed, d, [("go", d, "jump forward")],
                                    moves["gap_jump"] + turn))
                    if "bridge" in moves and left > 0 and len(placed) < 6:
                        nxt.append(((nx, y, nz), placed | {(nx, y - 1, nz)}, d,
                                    [("go", d, "place block"), ("go", d, "sneak forward")],
                                    moves["bridge"] + moves.get("walk", 1.0) + turn))
        if "pillar" in moves and left > 0 and len(placed) < 6 and sp.free(x, y + 2, z, placed):
            nxt.append(((x, y + 1, z), placed | {(x, y, z)}, facing, [("pillar",)], moves["pillar"]))
        for n, p2, f2, s2, w in nxt:
            if (n, p2) not in done:
                tie += 1
                heapq.heappush(q, (cost + w, tie, n, p2, f2, steps + s2))
    return None


def explore_target(space, visited, rng, near=4, far=8):
    """A place to go and look from (note 172): a cell one can stand in, near..far blocks away, not among the places
    visited lately, preferring the far ones; None if there is none."""
    sp = Space(space)
    px, py, pz = space["pos"]
    x0, y0, z0 = int(math.floor(px)), int(math.floor(py + 0.01)), int(math.floor(pz))
    options = []
    for dx in range(-far, far + 1):
        for dz in range(-far, far + 1):
            d = math.hypot(dx, dz)
            c = (x0 + dx, z0 + dz)
            if near <= d <= far and c not in visited and sp.stand(c[0], y0, c[1]):
                options.append((d, c))
    if not options:
        return None
    options.sort()
    far_ = [c for d, c in options if d >= options[-1][0] - 2]
    return far_[int(rng.integers(len(far_)))]


def names(steps):
    out = []
    for s in steps:
        out.append("pillar up" if s[0] == "pillar" else ("face" if s[0] == "face" else s[2]))
    return out


def first_action(space, steps):
    """The action to take now: turn to face the first step's direction if not facing it, else its action (None when
    the plan is only "face" and it already faces the thing)."""
    for s in steps:
        if s[0] in ("go", "face"):
            t = turn_toward(space["yaw"], s[1])
            if t:
                return t
        if s[0] == "face":
            continue
        return "pillar up" if s[0] == "pillar" else s[2]
    return None
