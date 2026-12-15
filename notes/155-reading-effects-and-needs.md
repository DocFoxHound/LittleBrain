# 155: Reading what an action does and needs, without its side effects (Phase A, second full run)

*2026-12-14. Phase A of note 152, continued.*

## The second full run (note 154's fixes, walking lessons repeated)
147 minutes. Up from the first run: raw iron from a wooden pickaxe 0/10 → 10/10; stone anywhere 1/6 → 5/6; one
resource anywhere 4/12 → 10/12; all four scattered 5/20 → 14/20; a pig at a distance 2/6 → 6/6; terrain on the second
pass 10/12, turned away 6/8. **Down**: climbing a two-high ledge 0/8 (was 6-8/8) and bridging on its own 0/8 both passes
(was 7/8).

## Diagnosis (replays and the rules)
1. **Routes by the orienting turn threw away building.** The brain had learned that a block placed over a trench or
   against a ledge makes a way where there was none, and note 154 got every route by the turn. Now: the orienting turn
   when the route goes another way, a look round when nothing is seen or remembered, and the learned rules when the
   thing is known but no way to it exists (`_route_by_turn`).
2. **Side effects read as effects and needs.** The effect of an action was the single most common exact change, with
   everything that happened alongside it; and whatever went from 1 to 0 became a need. With the route sense in every
   lesson: crafting a stone pickaxe "needed the route to the stone ahead", mining "needed the route", pillaring "needed
   dirt and the stone in view", jumping up "needed a wall ahead and the route to stone".
3. **A noisy sense kept a real need under the 90% level.** Jumps up worked from a step 44 times of 73 and "from a wall"
   20 (read at an angle); with a step ahead they worked 69% of tries, without 20%; no need, so the plan against a
   two-high ledge was "jump, jump".

## The correction (`RULE_EFFECT=common`, opt-in)
- **Effects change by change**: a change in place or view counts if it came with at least 80% of the successes; things
  carried keep the most common change (fuel is used now and then: one coal smelts eight), except a particular item
  shown not needed by two successes that used another of its kind (a block of any kind).
- **What goes out of view, off a route or out of mind is not used up**: not a need. Routes and memories are not needs
  of actions on things carried (they are for getting there), only of getting into view or reach.
- **A second chance for place needs**: when a rule about place works less than half the time, a place fact that most of
  its successes had is a need if it at least doubles how often the rule works.

Rules of the run's brain after the correction: mine → cobblestone needs stone in front; stone pickaxe: 3 cobblestone, 2
sticks; furnace: 8 cobblestone; smelt iron: raw iron and coal; cook pork: pork, coal, a furnace near; attack a pig: a pig
in front; place a block for a step: a block and a clear way; jump up: a step ahead. (Pillaring still needs dirt: this
brain pillared up once, with dirt.)

| lesson (the run's brain, played on) | before | routes fixed | effects read by change | and the second chance |
|---|---|---|---|---|
| a step: up one | | 1/6 | 3/6 | 5/6 |
| flat ground: up one / up two | | 0/6, 0/8 | 3/6, 1/8 | 3/6, **8/8** |
| at a two-high ledge / a ledge | 0/8, 0/8 | 0/8, 0/8 | 0/8, 0/8 | **6/8**, 3/8 |
| turned away | 6/8 | 7/8 | 7/8 | 7/8 |
| round a wall / again | 0/6, 0/6 | 0/6, 0/6 | 4/6, 5/6 | 4/6, 4/6 |
| bridging: at the edge / a wide trench / mixed | 0/8, 0/8, 4/9 | 0/8, 0/8, 2/9 | 1/8, 0/8, 1/9 | **5/8**, 2/8, 4/9 |
| terrain: step, pit, trench, wall; any | 6, 5, 0, 0 of 6; 10/12 | 5, 6, 0, 0; 5/12 | 6, 5, 1, 2; 9/12 | 5, 6, 2, 4; **11/12** |

Next: the full Phase A run again with this on from the start.
