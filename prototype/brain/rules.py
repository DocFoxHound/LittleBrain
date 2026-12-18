"""Rules of action (note 138): what each action needs and what it gives, learned from how the plain facts (what is
carried, what stands around) change, and a plan made backward from a goal through them.

A rule's effect is the change the action made when it did something (the commonest one seen); what it uses up is
what it needs. Needs that are not used up (a table standing nearby) are learned from surprises: when the rule said
the action would work and it did not, whatever every success had and this attempt lacked becomes a need; a later
success without it drops it again. One success teaches a rule, and spare items do not matter, so the rules hold for
every goal. Planning works backward from the goal (what makes it, what that needs, what makes those ...), as people
reason about recipes; the plan's first step biases the basal ganglia's choice (the agent), as the planner did. In
the brain: the prefrontal cortex and hippocampus holding a model of what actions do (a schema), and means-ends
reasoning over it.
"""
from collections import Counter

# facts about where things are (note 145): what is in reach or seen, and the ground ahead
SPATIAL = ("front_", "seen_", "way_clear", "step_ahead", "wall_ahead", "drop_ahead", "elevation",   # (height too, note 146)
           "mem_", "table_near", "furnace_near",   # where a thing is remembered, and what stands near (note 147)
           "path_")   # which way the route to it goes (note 148)

import numpy as np

KEEP = 20   # successes and failures remembered per action


_CONTEXT = {}   # per model, what it is told each step but does not keep (not saved): the map, the action names


def set_context(model, **kw):
    """Tell a rule model about this step's surroundings (note 158): `space` (the map of the place) and `action_names`."""
    _CONTEXT.setdefault(id(model), {}).update(kw)


def _ctx(model):
    return _CONTEXT.get(id(model), {})


class _Plan(list):
    """A plan with its cost (note 157): steps, each 1 plus twice how often it failed among the tries that met its needs."""
    cost = 0.0


def _with_cost(steps, cost):
    p = _Plan(steps)
    p.cost = cost
    return p


class RuleModel:
    def __init__(self, n_actions):
        self.k = int(n_actions)
        self.succ = {}    # action -> [(facts before, change)]
        self.fail = {}    # action -> [facts before]
        self.extra = {}   # action -> {fact: least level}: needs learned from surprises
        self.tries = np.zeros(self.k, np.float32)
        self.wins = np.zeros(self.k, np.float32)   # tries that did something (note 140)
        self.tried_in = {}   # (action, what was at hand) -> tries (note 140)

    # ------------------------------------------------------------------ learning
    @staticmethod
    def at_hand(facts):
        """What is at hand: the kinds of things carried and standing near (not how many)."""
        return tuple(sorted(k for k, v in facts.items() if v > 0))

    def observe(self, before, a, after):
        a = int(a)
        if getattr(self, "tried_in", None) is None:
            self.tried_in = {}
        key = (a, self.at_hand(before))
        self.tried_in[key] = self.tried_in.get(key, 0) + 1
        if a >= len(self.tries):
            self.tries = np.concatenate([self.tries, np.zeros(a + 1 - len(self.tries), np.float32)])
        self.tries[a] += 1
        keys = set(before) | set(after)
        change = {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in keys}
        change = {k: d for k, d in change.items() if d != 0}
        before = {k: int(v) for k, v in before.items()}
        if change:
            if getattr(self, "wins", None) is None or len(self.wins) < len(self.tries):
                self.wins = np.concatenate([getattr(self, "wins", np.zeros(0, np.float32)),
                                            np.zeros(len(self.tries) - len(getattr(self, "wins", [])), np.float32)])
            self.wins[a] += 1
            self.succ.setdefault(a, []).append((before, change))
            # the last KEEP successes of each kind of result (note 141: mining coal and logs pushed the cobblestone
            # and iron examples out of a single list of 20)
            kind = lambda c: tuple(sorted(k for k, d in c.items() if d > 0))
            mine = kind(change)
            same = [i for i, (_, c) in enumerate(self.succ[a]) if kind(c) == mine]
            if len(same) > KEEP:
                import os
                if os.environ.get("RULE_DIVERSE", "0") == "1":
                    # a varied memory (note 152): drop the example most like the new one, not the oldest, so examples
                    # from other situations survive (the last 20 cobblestones all came from bridging, with dirt in
                    # hand, and "4 blocks carried" became a need for mining stone)
                    def alike(b1, b2):
                        keys = set(b1) | set(b2)
                        return sum(b1.get(k, 0) == b2.get(k, 0) for k in keys) / max(1, len(keys))
                    # the most redundant example goes: the one with the closest twin among the others (dropping the
                    # one most like the new example let each new rare example replace the last; note 153)
                    def twin(i):
                        return max(alike(self.succ[a][i][0], self.succ[a][j_][0]) for j_ in same if j_ != i)
                    j = max(same, key=twin)
                    del self.succ[a][j]
                else:
                    del self.succ[a][same[0]]
            ex = self.extra.get(a, {})
            for k in [k for k, v in ex.items() if before.get(k, 0) < v]:
                del ex[k]   # a success without it: not needed
        else:
            if self.applicable(before, a):
                # a surprise: what every success had and this lacked becomes a need
                least = {}
                for b, _ in self.succ.get(a, []):
                    for k in set(least) | set(b):
                        least[k] = min(least.get(k, b.get(k, 0)), b.get(k, 0))
                lacking = {k: v for k, v in least.items() if v > 0 and before.get(k, 0) < v}
                around = {k: v for k, v in lacking.items() if k.endswith("_near")}
                if around and __import__("os").environ.get("RULE_BLAME_AROUND", "0") == "1":
                    # blame what is missing around first (note 140): a need that is not used up is usually a place
                    # (a table, a furnace); taking everything the few successes had made junk needs (a stone shovel
                    # "needing" 4 torches)
                    lacking = around
                if lacking:
                    self.extra.setdefault(a, {}).update(lacking)
            self.fail.setdefault(a, []).append(before)
            import os
            if os.environ.get("RULE_DIVERSE", "0") == "1" and len(self.fail[a]) > 3 * KEEP:
                # a varied memory of failures too (note 159): the oldest of the most common kind (by what was carried)
                # goes, so a rare test survives (crafting with the planks and sticks but no table, which failed, was
                # pushed out by crafting tries that lacked ingredients, and the table never became a need)
                sig = lambda b: frozenset(k for k, v in b.items() if v > 0 and not k.startswith(SPATIAL))
                groups = Counter(sig(b) for b in self.fail[a])
                big = max(groups.values())
                j = next(i for i, b in enumerate(self.fail[a]) if groups[sig(b)] == big)
                del self.fail[a][j]
            else:
                self.fail[a] = self.fail[a][-3 * KEEP:]

    def effect(self, a):
        s = self.succ.get(int(a))
        if not s:
            return None
        common = Counter(tuple(sorted(c.items())) for _, c in s).most_common(1)[0][0]
        return dict(common)

    def needs(self, a):
        eff = self.effect(a)
        if eff is None:
            return None
        need = {k: -d for k, d in eff.items() if d < 0}
        for k, v in self.extra.get(int(a), {}).items():
            need[k] = max(need.get(k, 0), v)
        return need

    def applicable(self, facts, a):
        need = self.needs(a)
        return need is not None and all(facts.get(k, 0) >= v for k, v in need.items())

    def apply(self, facts, a):
        out = dict(facts)
        for k, d in (self.effect(a) or {}).items():
            out[k] = max(0, out.get(k, 0) + d)
            if k.endswith("_near"):
                out[k] = min(out[k], 1)
        return out

    def novelty(self, facts=None):
        """The pull toward an action (note 140): with what is at hand now, it fades with the tries made with the same
        things at hand, and overall with its successes; an action tried with less at hand is new again with more
        (having made sticks, every tool is worth a try). (Counting every try gave up on crafts first tried when they
        could not work; favouring what had never worked starved the crafts that make their ingredients.)"""
        wins = getattr(self, "wins", None)
        if facts is None or wins is None or len(wins) != len(self.tries):
            return 1.0 / np.sqrt(1.0 + self.tries)
        hand = self.at_hand(facts)
        here = np.array([self.tried_in.get((a, hand), 0) for a in range(len(self.tries))], np.float32)
        return 1.0 / np.sqrt((1.0 + here) * (1.0 + wins))

    # ------------------------------------------------------------------ rules by outcome (note 141)
    # With RULE_OUTCOMES=1 a rule is (action, what it brings about): what mining gives depends on what is in front and
    # what is carried. Its effect is the commonest change among the tries that brought the item about; its needs are
    # what it uses up and, chosen greedily, what was always there when it brought the item about and missing in the
    # most tries that did not (the needs that explain the failures; few junk needs, which a single surprise added).
    def _tries(self, a, item=None):
        out = list(self.succ.get(a, [])) + [(b, {}) for b in self.fail.get(a, [])]
        import os
        if item is not None and item.endswith("_tier") and os.environ.get("RULE_EFFECT") == "common":
            # a tier can rise only from below the level the action makes (note 166: wooden pickaxes made while a stone
            # one was held "failed" to raise the tier, 1 time in 17, so crafting one was not trusted to give a pickaxe)
            lv = Counter(b.get(item, 0) + c.get(item, 0) for b, c in self.succ.get(a, []) if c.get(item, 0) > 0)
            if lv:
                top = lv.most_common(1)[0][0]
                out = [(b, c) for b, c in out if b.get(item, 0) < top]
        return out

    def effect_for(self, a, item):
        hits = [c for _, c in self.succ.get(a, []) if c.get(item, 0) > 0]
        if not hits:
            return None
        import os
        if os.environ.get("RULE_EFFECT") == "common":
            # what the action (nearly) always changed, change by change: the most common exact change carried what
            # happened alongside (a route moving while crafting; dirt used by pillaring, from the bridging lessons, when
            # a block of any kind is used; note 155)
            # Things carried keep the most common exact change (fuel is used now and then: a coal smelts eight), except
            # a particular item used now and then when a kind it belongs to is always used (a block of any kind)
            mode = dict(Counter(tuple(sorted(c.items())) for c in hits).most_common(1)[0][0])
            out = {}
            for k in set().union(*hits):
                vals = [c.get(k, 0) for c in hits]
                v, n = Counter(vals).most_common(1)[0]
                if k == item:
                    out[k] = Counter(x for x in vals if x > 0).most_common(1)[0][0]
                elif k.startswith(SPATIAL):
                    if v != 0 and n >= 0.8 * len(hits):
                        out[k] = v
                elif k in mode:
                    out[k] = mode[k]
            kinds = [k for k, d in out.items() if k.endswith("_carried") and d < 0]
            for k, d in list(out.items()):
                if d < 0 and not k.endswith("_carried") and not k.startswith(SPATIAL) and kinds:
                    # (shown not needed by doing it twice with a block of that kind, without using this one)
                    if sum(c.get(k, 0) >= 0 and any(c.get(q, 0) < 0 for q in kinds) for c in hits) >= 2:
                        del out[k]
            return out
        return dict(Counter(tuple(sorted(c.items())) for c in hits).most_common(1)[0][0])

    def _as_product(self, a, item):
        """For a tier, the tool the action makes (note 166): a tier is a summary of the tools held, and a way to it is
        judged as a way to make that tool (a wooden pickaxe was made 6 times of 6, but raised the tier from none only
        once: the rest were made with a better pickaxe held, and the tier rule had too little evidence to plan)."""
        import os
        if not item.endswith("_tier") or os.environ.get("RULE_EFFECT") != "common":
            return item
        made = Counter(k for _, c in self.succ.get(a, []) if c.get(item, 0) > 0
                       for k, d in c.items() if d > 0 and k != item and not k.startswith(SPATIAL)
                       and not k.endswith(("_tier", "_carried")))
        return made.most_common(1)[0][0] if made else item

    def needs_for(self, a, item):
        prod = self._as_product(a, item)
        if prod != item:
            return self.needs_for(a, prod)
        eff = self.effect_for(a, item)
        if eff is None:
            return None
        need = {k: -d for k, d in eff.items() if d < 0}
        import os
        if os.environ.get("RULE_EFFECT") == "common":
            # what goes out of view, off the route or out of mind is a change in where it looks, not a thing used up
            # (note 155: pillaring "used up" the stone in view)
            need = {k: v for k, v in need.items() if not k.startswith(("seen_", "path_", "mem_"))}
        moves = {int(x) for x in os.environ.get("RULE_MOVE_ACTIONS", "").split(",") if x}
        if item.startswith("front_") and int(a) in moves:
            # moving forward brings a thing into reach only if it is seen ahead (note 147: a rule learned from a few
            # tries had no needs, and the bot sneaked forward with the stone behind it); with a sense of route, only
            # if the way to it goes ahead (note 148: around a wall, the thing is not straight ahead)
            kind = item[len("front_"):]
            need[("path_" + kind + "_ahead") if os.environ.get("MC_ROUTES") == "1" else ("seen_" + kind)] = 1
        tries = self._tries(a, item)
        hits = [b for b, c in tries if c.get(item, 0) > 0]
        misses = [b for b, c in tries if c.get(item, 0) <= 0]
        keys = set().union(*hits) if hits else set()
        # what (nearly) always was there: the level 90% of the tries that brought the item about had, so one odd
        # observation does not wipe out a real need (note 142: one log recorded with nothing in front made "a log in
        # front" lose to a junk need)
        # (a fact missing from an older memory, from before it was sensed, is unknown there, not 0; note 145)
        always = {}
        for k in keys:
            known = sorted(b[k] for b in hits if k in b)
            if len(known) >= 3:
                always[k] = known[int(0.1 * len(known))]
                if k.endswith("_tier") and os.environ.get("RULE_EFFECT") == "common":
                    # a tool tier: the lowest that worked at least twice (note 165: four stones mined with a wooden
                    # pickaxe among 37 with a stone one were below the 10% level, and stone "needed" a stone pickaxe)
                    c_ = Counter(known)
                    ok_lv = [lv for lv in sorted(c_) if c_[lv] >= 2]
                    if ok_lv:
                        always[k] = ok_lv[0]
        always = {k: v for k, v in always.items() if v > 0 and k not in need}
        KINDED = ("path_", "mem_", "seen_", "front_")
        if os.environ.get("RULE_EFFECT") == "common":
            # where one kind of thing is, in view, in reach, on a route or in memory, does not depend on where other
            # kinds are (note 156: sneaking up to stone "needed the route to an oak log on the left", and the plan
            # turned away from the stone straight ahead); a climb on no kind of thing at all
            mine = None
            if item.startswith(KINDED):
                mine = item.split("_", 1)[1]
                if item.startswith("path_"):
                    mine = mine.rsplit("_", 1)[0]
            def same_kind(k):
                if not k.startswith(KINDED):
                    return True
                if mine is None:
                    return not item.startswith(SPATIAL)
                rest = k.split("_", 1)[1]
                return rest == mine or rest.startswith(mine + "_")
            always = {k: v for k, v in always.items() if same_kind(k)}
            need = {k: v for k, v in need.items() if same_kind(k) or k == item}
        if os.environ.get("RULE_EFFECT") == "common":
            # a thing carried and not used up is not what the action needs: a tool's part is its tier, an ingredient
            # is used up (note 160: a furnace held in every crafting lesson, and one stray failure, made planks and
            # sticks "need a furnace", and a pickaxe from logs had no plan)
            carried = lambda k: (not k.startswith(SPATIAL) and not k.endswith(("_tier", "_carried", "_level"))
                                 and k != "hungry")
            always = {k: v for k, v in always.items() if not carried(k)}
        if os.environ.get("RULE_EFFECT") == "common" and not item.startswith(("path_", "mem_", "seen_", "front_")):
            # where a thing was remembered, and which way the route to it went, are for getting there, not for acting
            # (note 155: mining "needed" the route to the stone ahead, jumping up a step too)
            always = {k: v for k, v in always.items() if not k.startswith(("path_", "mem_"))}
        if item.startswith(SPATIAL):
            # what comes into reach or view depends on where things are, not on what is carried (note 143: a walk
            # that fell short, the distance unseen, was "explained" by a pickaxe that happened to differ)
            always = {k: v for k, v in always.items() if k.startswith(SPATIAL)}
        import os
        if os.environ.get("RULE_NEEDS", "explain") == "necessary":
            # a need is what the action (almost) never worked without (note 144): among the tries that had what it
            # uses up, those lacking k brought the item about at most a tenth as often as those with it, seen in at
            # least two tries; outcomes that need several tries (a pig takes 2-3 hits) do not make junk needs, and
            # what was merely always around (never tried without) is not taken as needed
            # one at a time, each tested among the tries that met the needs chosen so far (comparing over all tries
            # took a failure for another reason, e.g. the wrong block in front, as evidence)
            for _ in range(6):
                base = [(b, c.get(item, 0) > 0) for b, c in tries if all(b.get(k, 0) >= v for k, v in need.items())]
                best = None
                for k, lv in sorted(always.items()):
                    if k in need:
                        continue
                    with_ = [hit for b, hit in base if b.get(k, 0) >= lv]
                    without = [hit for b, hit in base if b.get(k, 0) < lv]
                    if len(without) >= 2 and with_ and np.mean(with_) > 0 and np.mean(without) <= 0.1 * np.mean(with_):
                        score = (np.mean(without), -len(without), not k.endswith("_tier"))
                        if best is None or score < best[0]:
                            best = (score, k, lv)
                if best is None:
                    break
                need[best[1]] = best[2]
            return need
        for _ in range(6):
            # the tries the needs so far would allow but that did not bring the item about
            open_ = [b for b in misses if all(b.get(k, 0) >= v for k, v in need.items())]
            if not open_ or not always:
                break
            # the need that explains the most failures; on a tie, the more general one, a tier ("any pickaxe") over a
            # particular tool (note 143: "a wooden pickaxe" had been picked, and a stone one in hand was not enough)
            lacks = lambda b, k: k in b and b[k] < always[k]   # (unknown in an older memory: not counted, note 145)
            best = max(always, key=lambda k: (sum(lacks(b, k) for b in open_),
                                              k.endswith(("_tier", "_carried"))))   # any food carried, too (note 144)
            if sum(lacks(b, best) for b in open_) == 0:
                break
            if (os.environ.get("RULE_EFFECT") == "common" and sum(lacks(b, best) for b in open_) < 2
                    and any(lacks(b, best) for b in hits)):
                # one failure is weak evidence against a success without it (note 160: one stray failed stick with no
                # furnace held, while one of 40 sticks was made without one, made sticks "need a furnace", and a wooden
                # pickaxe from logs had no plan); present in every success, one failure is enough
                break
            need[best] = always.pop(best)
        if os.environ.get("RULE_EFFECT") == "common" and hits:
            # seen, where every success had it within reach too: within reach (note 173: with the brain's own vision
            # both come together, the learner took "iron ore seen" for mining raw iron, and the plan mined from afar)
            for k in [k for k in need if k.startswith("seen_")]:
                fk = "front_" + k[len("seen_"):]
                if fk not in need and sum(b.get(fk, 0) > 0 for b in hits) >= 0.9 * len(hits):
                    del need[k]
                    need[fk] = 1
        acts_on_front = os.environ.get("RULE_EFFECT") == "common" and any(k.startswith("front_") for k in need)
        if os.environ.get("RULE_PLACE_INSURE") == "1" and not item.startswith(SPATIAL) and len(hits) >= 5 \
                and not acts_on_front:
            # (opt-in on its own, note 159: it cannot tell a table needed from a furnace always beside it)
            # untested, but always there, and something it can bring about (note 159): every iron shovel crafted had a
            # table near; it was never tried without one, so no failure showed the need, and with the table held, not
            # placed, the plan never placed it. Cheap insurance: a place flag present in every success, never absent
            # in any try, with a trusted way of making it
            for k in set.intersection(*[set(b) for b in hits]):
                if (k in need or not k.startswith(SPATIAL) or k.startswith(KINDED)
                        or not all(b.get(k, 0) == 1 for b in hits)
                        or any(b.get(k, 0) < 1 for b, _ in tries
                               if k in b and all(b.get(q, 0) >= v for q, v in need.items()))):
                    # (a try without it tests it only if it had the rest: tries lacking the sticks too did not)
                    continue
                if any(self.needs_for(p_, k) is not None and sum(c.get(k, 0) > 0 for _, c in self._tries(p_)) >= 2
                       for p_ in self._producers(k)):
                    need[k] = 1
        if os.environ.get("RULE_EFFECT") == "common" and len(hits) >= 3 and any(k.startswith("front_") for k in need):
            # (only for an action on the thing in front: tools matter for mining and fighting, not for jumping, which
            # had "needed a stone pickaxe"; note 163)
            # a tool tier never tested below what every success had (note 159: every raw iron came with a stone
            # pickaxe; no try with a wooden one and the ore in front was kept, so mining iron "needed" no pickaxe, and
            # the ore was broken with a wooden one for nothing): the lowest tier seen, if a tool of it can be made
            for k in set.intersection(*[set(b) for b in hits]):
                if not k.endswith("_tier") or k in need:
                    continue
                lv = min(b.get(k, 0) for b in hits)
                if lv <= 0 or any(b.get(k, 0) < lv for b, _ in tries
                                  if k in b and all(b.get(q, 0) >= v for q, v in need.items())):
                    continue
                prods = self._producers(k)
                # (not when the thing got is an ingredient of the tool of that tier: every stone had been mined with a
                # stone pickaxe, and "mining stone needs a stone pickaxe", which needs stone, left no plan; note 164)
                circular = False   # (decided below, with the tiers each tool reaches)
                if prods and not circular:
                    need[k] = lv
        if os.environ.get("RULE_EFFECT") == "common" and not item.startswith(SPATIAL) and not acts_on_front \
                and not _ctx(self).get("_no_share"):
            for k in self._shared_place_needs(a):
                if k not in need and all(b.get(k, 0) >= 1 for b in hits) and not any(
                        b.get(k, 0) < 1 for b, _ in tries if k in b and all(b.get(q, 0) >= v for q, v in need.items())):
                    need[k] = 1
        if os.environ.get("RULE_EFFECT") == "common":
            # a tier the thing got is an ingredient of cannot be needed to get it, whatever made it a need (note 164):
            # one tier lower
            def level(p_, k):
                lv_ = Counter(b.get(k, 0) + c.get(k, 0) for b, c in self.succ.get(p_, []) if c.get(k, 0) > 0)
                return lv_.most_common(1)[0][0] if lv_ else 0
            for k in [k for k in need if k.endswith("_tier")]:
                reach = [p_ for p_ in self._producers(k) if level(p_, k) >= need[k]]
                # (circular only if every tool that reaches the tier needs the thing: a wooden pickaxe reaches the
                # tier stone needs without stone)
                if reach and all(item in (self.needs_for(p_, k) or {}) for p_ in reach):
                    if need[k] > 1:
                        need[k] -= 1
                    else:
                        del need[k]
        if acts_on_front:
            # an action on the thing in front (mining, attacking) needs that thing in front, not the place around it
            # (note 159: mining iron "needed a wall ahead", from lessons with the ore in the walls; mining a log "a table
            # near"); ground and nearness facts go
            need = {k: v for k, v in need.items() if not k.startswith(SPATIAL) or k.startswith(KINDED)}
        if (os.environ.get("RULE_EFFECT") == "common" and item.startswith(SPATIAL) and not item.startswith(KINDED)
                and not item.endswith("_near")):
            # (for the ground and height, not for getting a thing into view or reach: those have their route; note 156)
            # a sense read now and then from an odd angle keeps a real need under the 90% level (note 155: a jump up
            # worked from a step 44 times of 73, "a wall" 20; with a step 69% of tries, without 20%): when the rule
            # works less than half the time, a place fact most of its successes had is a need if it at least doubles
            # how often it works
            for _ in range(2):
                base = [(b, c.get(item, 0) > 0) for b, c in tries if all(b.get(k, 0) >= v for k, v in need.items())]
                if len(base) < 6 or np.mean([h for _, h in base]) >= 0.5:
                    break
                best = None
                for k in set().union(*hits) if hits else ():
                    if (k in need or not k.startswith(SPATIAL) or k.startswith(("path_", "mem_")) or not same_kind(k)
                            or k.endswith("_near")):
                        continue
                    # (in at least a fifth of its successes: a running jump onto a step reads a clear way at the jump;
                    # note 156)
                    if sum(b.get(k, 0) > 0 for b in hits) < max(3, 0.2 * len(hits)):
                        continue
                    w = [h for b, h in base if b.get(k, 0) > 0]; wo = [h for b, h in base if b.get(k, 0) <= 0]
                    if len(w) >= 3 and len(wo) >= 3 and np.mean(w) >= 0.5 and np.mean(w) >= 2 * np.mean(wo):
                        if best is None or np.mean(w) > best[0]:
                            best = (np.mean(w), k)
                if best is None:
                    break
                need[best[1]] = 1
        return need

    def _apply_for(self, facts, a, item):
        out = dict(facts)
        import os
        scan = {int(x) for x in os.environ.get("RULE_SCAN_ACTIONS", "").split(",") if x}
        if int(a) in scan and os.environ.get("RULE_TURN_FORGETS") == "1":
            # a turn changes what is in front: what was in view or in reach is no longer known to be (note 150: a plan
            # turned away from the trench edge "to clear the way" and still expected the stone in view)
            for k in list(out):
                if k.startswith(("front_", "seen_", "path_")) and k != item:
                    out[k] = 0
        for k, d in (self.effect_for(a, item) or {}).items():
            if k.endswith("_tier") and d > 0 and os.environ.get("RULE_EFFECT") == "common":
                # a tier is a level, not a count (note 161: a second wooden pickaxe "raised" the tier to stone's, and a
                # plan for iron crafted one): the level the action's successes ended at
                lv = Counter(b.get(k, 0) + c.get(k, 0) for b, c in self.succ.get(a, []) if c.get(k, 0) > 0)
                out[k] = max(out.get(k, 0), lv.most_common(1)[0][0] if lv else d)
                continue
            out[k] = max(0, out.get(k, 0) + d)
            if k.endswith("_near") or k.startswith("front_"):
                out[k] = min(out[k], 1)
        return out

    # ------------------------------------------------------------------ planning
    def plan(self, facts, goal, limit=60, amount=None):
        """Actions that get one more of `goal` than there is now (or `amount` in all: a height to climb to, note 146),
        by working backward from it; None if no plan."""
        if goal is None or goal == "none":
            return None
        facts = {k: int(v) for k, v in facts.items()}
        target = max(int(amount), facts.get(goal, 0) + 1) if amount is not None else facts.get(goal, 0) + 1
        out = self._achieve(facts, goal, target, (), [limit])
        return None if out is None else out[0]

    def _outcomes(self):
        import os
        return os.environ.get("RULE_OUTCOMES", "0") == "1"

    def _producers(self, item):
        found = []
        for a in self.succ:
            eff = self.effect_for(a, item) if self._outcomes() else self.effect(a)
            if eff and eff.get(item, 0) > 0:
                found.append(a)
        return found

    def _route_by_turn(self, facts, item):
        if not self._producers(item):
            return True
        kind = item[len("path_"):].rsplit("_", 1)[0]
        if any(facts.get(f"path_{kind}_{s}", 0) for s in ("left", "right", "behind")):
            return True   # a way to it known, another way: turn toward it
        known = facts.get(f"seen_{kind}", 0) or any(v and k.startswith(f"mem_{kind}_") for k, v in facts.items())
        return not known   # nothing seen or remembered: look round; else no way to it yet: build one

    def _shared_place_needs(self, a):
        """Place needs (a table near, ...) that most sibling actions (the same first word: "craft ...") have learned from
        failures (note 161): an iron sword crafted 4 times, always at a table and never tested without one, is assumed to
        need it as the other crafts do; a furnace, a need of no craft, does not spread. Cached per model until it learns
        more."""
        names = _ctx(self).get("action_names") or []
        if a >= len(names):
            return set()
        ver = float(np.sum(self.tries)) if self.tries is not None else 0.0
        cache = _ctx(self).get("_share")
        if cache is None or cache[0] != ver:
            cache = (ver, {})
            set_context(self, _share=cache)
        group = names[a].split(" ")[0]
        if group not in cache[1]:
            set_context(self, _no_share=True)
            try:
                count, n = Counter(), 0
                for b_ in self.succ:
                    if b_ >= len(names) or names[b_].split(" ")[0] != group:
                        continue
                    hits = Counter(k for _, c in self.succ[b_] for k, d in c.items() if d > 0)
                    if not hits:
                        continue
                    it = hits.most_common(1)[0][0]
                    nd = self.needs_for(b_, it) or {}
                    n += 1
                    for k in nd:
                        if k.endswith("_near"):
                            count[k] += 1
                cache[1][group] = {k for k, c in count.items() if n >= 3 and c >= max(2, 0.5 * n)}
            finally:
                set_context(self, _no_share=False)
        return cache[1][group]

    def _space_moves(self):
        """The moves the spatial planner may use (note 158), from what has been learned: a move is usable once its rule
        has worked at least twice, and costs its expected number of tries; walking and dropping are innate."""
        import os
        names = _ctx(self).get("action_names") or []
        idx = {n_: i for i, n_ in enumerate(names)}

        def rate(act, item, modelled):
            a = idx.get(act)
            if a is None or a not in self.succ:
                return None
            nd = self.needs_for(a, item) if self._outcomes() else self.needs(a)
            if nd is None:
                return None
            # how often it worked where the planner would use it: given what is carried, and the place needs the map
            # checks (a gap for a bridge); a place need it does not check (a wall to pillar against) is left out, so its
            # failures elsewhere count
            nd = {k: v for k, v in nd.items() if not k.startswith(SPATIAL) or k in modelled}
            tr = [c for b, c in self._tries(a) if all(b.get(k, 0) >= v for k, v in nd.items())]
            ok = sum(c.get(item, 0) > 0 for c in tr)
            return None if ok < 2 else ok / max(1, len(tr))
        out = {"walk": 1.0, "drop": 1.0}
        ground = {"step_ahead", "way_clear", "drop_ahead", "edge_with_blocks"}
        for kind, act, item in (("step_up", "jump forward", "elevation"), ("gap_jump", "jump forward", "elevation"),
                                ("bridge", "place block", "way_clear"), ("step_build", "place block", "step_ahead"),
                                ("pillar", "pillar up", "elevation")):
            p = rate(act, item, set() if kind == "pillar" else ground)
            if p:
                out[kind] = 1.0 / max(0.05, p)
        return out

    def _achieve_space(self, facts, item, n):
        """Getting a thing into reach, or getting up, by a plan over the map of the place (note 158)."""
        import os
        space = _ctx(self).get("space")
        names = _ctx(self).get("action_names")
        if space is None or not names or os.environ.get("RULE_SPACE") != "1":
            return None
        import space_plan
        if item.startswith("front_"):
            goal = ("front", item[len("front_"):])
        elif item == "elevation":
            goal = ("up", max(1, n - facts.get(item, 0)))
        else:
            return None
        steps = space_plan.plan(space, goal, self._space_moves())
        if steps is None:
            return None
        first = space_plan.first_action(space, steps)
        if first is None or first not in names:
            return None
        rest = [s for s in space_plan.names(steps)[1:] if s != "face" and s in names]
        plan = [names.index(first)] + [names.index(s) for s in rest]
        f = dict(facts)
        if item.startswith("front_"):
            f = {k: (0 if k.startswith("front_") else v) for k, v in f.items()}
        f[item] = max(n, f.get(item, 0))
        return _with_cost(plan, float(len(plan))), f

    def _achieve(self, facts, item, n, stack, budget):
        if facts.get(item, 0) >= n:
            return [], facts
        import os
        if item.startswith("front_") or item == "elevation":
            got = self._achieve_space(facts, item, n)
            if got is not None:
                return got
            space_ = _ctx(self).get("space")
            if (item.startswith("front_") and isinstance(space_, dict) and os.environ.get("RULE_SPACE") == "1"
                    and item[len("front_"):] not in (space_.get("targets") or {})
                    and os.environ.get("RULE_SEARCH_ACTION") is not None):
                # nothing of that kind seen or remembered: look round for it (note 173: a brain that learned with its
                # own vision had no routes for these kinds, its "walk up to it" never trusted, and no plan at all, so
                # it never even looked round)
                f = {k: (0 if k.startswith("front_") else v) for k, v in facts.items()}
                f[item] = 1
                return [int(os.environ["RULE_SEARCH_ACTION"])], f
        search = os.environ.get("RULE_SEARCH_ACTION")
        if (search is not None and item.startswith("front_") and os.environ.get("RULE_APPROACH") == "1"
                and ("seen_" + item[len("front_"):]) in facts):
            # with things seen at a distance (note 143): in reach is got by the learned rules (walking up to what is
            # seen ahead), and seeing it by the search (turn and look)
            pass
        elif search is not None and (item.startswith(("front_", "seen_"))
                                     or (item.startswith("path_") and self._route_by_turn(facts, item))):
            # (a route too, when it goes another way: turning toward it is the innate orienting turn; and when nothing
            # is seen or remembered, a look round. The learned turns for routes carried junk needs and failed a route
            # behind (note 154). When the thing is known but no way to it exists, the learned rules make one: a block
            # placed over a trench or against a ledge; note 155)
            # (a route too when nothing is learned for it, note 148: before the learned turns, it undid walls)
            # getting a kind of block in front is a search, not a rule (what a turn brings into view depends on the
            # layout; its learned "needs" were junk): turn and look, re-planning each step (note 141); a stand-in
            # for visual search
            f = {k: (0 if k.startswith("front_") else v) for k, v in facts.items()}
            f[item] = 1
            # with a memory of places (note 147): the orienting turn goes toward where it is remembered (or, with a
            # sense of route, toward where the way to it goes; note 148)
            kind = item.split("_", 1)[1]
            if item.startswith("path_"):
                kind = kind.rsplit("_", 1)[0]
            right = os.environ.get("RULE_SEARCH_RIGHT")
            if right is not None and (facts.get(f"path_{kind}_right", 0)
                                      or (not any(facts.get(f"path_{kind}_{s}", 0) for s in ("left", "behind"))
                                          and facts.get(f"mem_{kind}_right", 0))):
                return [int(right)], f
            return [int(search)], f
        # (with effects read by change, a tier is guarded by its level: getting a stone pickaxe needs stone, which needs
        # a wooden pickaxe, a lower level of the same tier, not a loop; note 166)
        key_ = (item, n) if (item.endswith("_tier") and os.environ.get("RULE_EFFECT") == "common") else item
        if key_ in stack or len(stack) > 10 or budget[0] <= 0:
            return None
        budget[0] -= 1
        options = self._producers(item)
        if os.environ.get("RULE_APPROACH") == "1" and item.startswith(SPATIAL):
            # turning is for scanning, not a way to bring a thing into reach (what it brings depends on the layout):
            # in reach comes from walking up to what is seen (note 143)
            scan = {int(x) for x in os.environ.get("RULE_SCAN_ACTIONS", "").split(",") if x}
            if item.startswith(("front_", "seen_")):
                # (with a memory of places, turning may bring a thing into view: "turn right, when it is remembered
                # on the right"; note 147)
                options = [a_ for a_ in options if a_ not in scan]
            moves = {int(x) for x in os.environ.get("RULE_MOVE_ACTIONS", "").split(",") if x}
            if moves:   # only moving brings a thing into reach or view (crafts "had", from misread senses); for the
                # ground ahead, turning too (facing a clear way)
                build = {int(x) for x in os.environ.get("RULE_BUILD_ACTIONS", "").split(",") if x}
                ground = not item.startswith(("front_", "seen_"))   # the ground ahead: turning, building, digging too
                options = [a_ for a_ in options if a_ in moves or (ground and (a_ in scan or a_ in build))]
        approach = os.environ.get("RULE_APPROACH_ACTION")
        if (approach is not None and item.startswith("front_") and not options
                and os.environ.get("RULE_APPROACH") == "1"):
            # nothing learned yet for bringing it into reach: an innate approach (note 143), as the search is innate:
            # step toward it if it is seen ahead, else turn and look first
            seen = "seen_" + item[len("front_"):]
            f = dict(facts)
            plan = []
            if not f.get(seen, 0) and search is not None:
                plan.append(int(search))
                f = {k: (0 if k.startswith(("front_", "seen_")) else v) for k, v in f.items()}
                f[seen] = 1
            plan.append(int(approach))
            f[item] = 1
            return plan, f
        oc = self._outcomes()
        needs = (lambda a: self.needs_for(a, item)) if oc else self.needs
        apply = (lambda f, a: self._apply_for(f, a, item)) if oc else self.apply
        ok_ = (lambda f, a: all(f.get(k, 0) >= v for k, v in (needs(a) or {}).items())) if oc else self.applicable
        # fewest needs missing first; with outcomes, then the most reliable (digging up the table to get one, which
        # works only when facing it, lost to crafting one)
        def cost(a):
            miss = sum(max(0, v - facts.get(k, 0)) for k, v in (needs(a) or {}).items())
            if not oc:
                return miss
            # reliability among the tries that met its needs (note 146: over all tries, placing a block looked
            # unreliable from the times it was tried with no block in hand, and a chance "step back" won)
            nd = needs(a) or {}
            it_ = self._as_product(a, item)
            tr = [(b, c) for b, c in self._tries(a, it_) if all(b.get(k, 0) >= v for k, v in nd.items())]
            ok = sum(c.get(it_, 0) > 0 for _, c in tr)
            return miss + 2.0 * (1.0 - ok / max(1, len(tr)))
        def unrel(a):
            nd = needs(a) or {}
            it_ = self._as_product(a, item)
            tr = [c for b, c in self._tries(a, it_) if all(b.get(k, 0) >= v for k, v in nd.items())]
            return 1.0 - sum(c.get(it_, 0) > 0 for c in tr) / max(1, len(tr))
        whole = oc and os.environ.get("RULE_PLAN_COST") == "1"
        if oc and len(options) > 1:
            # a way of making something must have worked at least twice, or half the times its needs were met (note
            # 147: one cobblestone that came during a sneak, a late pickup, made "sneak forward" a cheap way to get it)
            def trusted(a):
                nd = needs(a) or {}
                it_ = self._as_product(a, item)
                tr = [c for b, c in self._tries(a, it_) if all(b.get(k, 0) >= v for k, v in nd.items())]
                ok = sum(c.get(it_, 0) > 0 for c in tr)
                if os.environ.get("RULE_EFFECT") == "common":
                    # (twice, and at least a fifth of the time: crafting a table "made" a log 3 times in 40, from a late
                    # inventory update, and that plan kept the brain from ever trying to mine a log; note 165)
                    # (and never on one success: "placing a furnace made a log", once, from a late update)
                    return ok >= 2 and ok / max(1, len(tr)) >= 0.2
                return ok >= 2 or (tr and ok / len(tr) >= 0.5)
            kept = [a for a in options if trusted(a)]
            options = kept if (whole or os.environ.get("RULE_EFFECT") == "common") else (kept or options)
            # (no untrusted fallback with whole-plan costs, note 157, or with effects read by change, note 165)
        options.sort(key=cost)
        best = None
        for a in options:
            plan, f, ok = [], dict(facts), True
            pc = 0.0
            relaxed = set()
            for _ in range(20):
                if f.get(item, 0) >= n:
                    break
                for _ in range(4):   # meeting one need can use up another: check all again
                    missing = [(k, v) for k, v in needs(a).items() if f.get(k, 0) < v and k not in relaxed]
                    # what must be in front is found last, just before the action (note 142: searching first, then
                    # making a tool elsewhere, turned the bot away and back for a whole episode)
                    missing.sort(key=lambda kv: kv[0].startswith(SPATIAL))
                    if not missing:
                        break
                    for k, v in missing:
                        sub = self._achieve(f, k, v, stack + (key_,), budget)
                        if sub is None and k.endswith("_tier") and os.environ.get("RULE_EFFECT") == "common":
                            # no way to the tool it needs: make do with the tool at hand, at a cost (note 164: "stone
                            # needs a stone pickaxe", which needs stone, left no plan; trying with a wooden one works,
                            # and if it does not, the failure says so)
                            relaxed.add(k)
                            pc += 3.0
                            continue
                        if sub is None:
                            ok = False
                            break
                        pc += getattr(sub[0], "cost", len(sub[0]))
                        plan, f = plan + sub[0], sub[1]
                    if not ok:
                        break
                if not ok or not all(f.get(k_, 0) >= v_ for k_, v_ in (needs(a) or {}).items() if k_ not in relaxed):
                    ok = False
                    break
                f = apply(f, a)
                plan.append(a)
                pc += 1.0 / max(0.05, 1.0 - unrel(a))   # the expected number of tries (note 157)
            if ok and f.get(item, 0) >= n:
                if not whole:
                    return plan, f
                # the cheapest whole plan, not the first that works (note 157: "sneak forward until a step appears,
                # turn, jump" beat "turn, walk up": the jump was reliable, the sneak that was to make its step was not)
                if best is None or pc < best[0]:
                    best = (pc, plan, f)
        if best is not None:
            return _with_cost(best[1], best[0]), best[2]
        return None
