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

import numpy as np

KEEP = 20   # successes and failures remembered per action


class RuleModel:
    def __init__(self, n_actions):
        self.k = int(n_actions)
        self.succ = {}    # action -> [(facts before, change)]
        self.fail = {}    # action -> [facts before]
        self.extra = {}   # action -> {fact: least level}: needs learned from surprises
        self.tries = np.zeros(self.k, np.float32)

    # ------------------------------------------------------------------ learning
    def observe(self, before, a, after):
        a = int(a)
        if a >= len(self.tries):
            self.tries = np.concatenate([self.tries, np.zeros(a + 1 - len(self.tries), np.float32)])
        self.tries[a] += 1
        keys = set(before) | set(after)
        change = {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in keys}
        change = {k: d for k, d in change.items() if d != 0}
        before = {k: int(v) for k, v in before.items()}
        if change:
            self.succ.setdefault(a, []).append((before, change))
            self.succ[a] = self.succ[a][-KEEP:]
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
                if lacking:
                    self.extra.setdefault(a, {}).update(lacking)
            self.fail.setdefault(a, []).append(before)
            self.fail[a] = self.fail[a][-KEEP:]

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

    def novelty(self):
        return 1.0 / np.sqrt(1.0 + self.tries)

    # ------------------------------------------------------------------ planning
    def plan(self, facts, goal, limit=60):
        """Actions that get one more of `goal` than there is now, by working backward from it; None if no plan."""
        if goal is None or goal == "none":
            return None
        facts = {k: int(v) for k, v in facts.items()}
        out = self._achieve(facts, goal, facts.get(goal, 0) + 1, (), [limit])
        return None if out is None else out[0]

    def _producers(self, item):
        found = []
        for a in self.succ:
            eff = self.effect(a)
            if eff and eff.get(item, 0) > 0:
                found.append(a)
        return found

    def _achieve(self, facts, item, n, stack, budget):
        if facts.get(item, 0) >= n:
            return [], facts
        if item in stack or len(stack) > 10 or budget[0] <= 0:
            return None
        budget[0] -= 1
        options = self._producers(item)
        # fewest needs missing first
        options.sort(key=lambda a: sum(max(0, v - facts.get(k, 0)) for k, v in (self.needs(a) or {}).items()))
        for a in options:
            plan, f, ok = [], dict(facts), True
            for _ in range(20):
                if f.get(item, 0) >= n:
                    break
                for _ in range(4):   # meeting one need can use up another: check all again
                    missing = [(k, v) for k, v in self.needs(a).items() if f.get(k, 0) < v]
                    if not missing:
                        break
                    for k, v in missing:
                        sub = self._achieve(f, k, v, stack + (item,), budget)
                        if sub is None:
                            ok = False
                            break
                        plan, f = plan + sub[0], sub[1]
                    if not ok:
                        break
                if not ok or not self.applicable(f, a):
                    ok = False
                    break
                f = self.apply(f, a)
                plan.append(a)
            if ok and f.get(item, 0) >= n:
                return plan, f
        return None
