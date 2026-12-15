# 157: The skill suite, the fourth Phase A run, and the limit of planning over facts

*2026-12-15. Owner: "make sure we're following the plan and just proceed through it". Phase A of note 152.*

## The skill suite (note 152 section 10)
`prototype/minecraft/skill_suite.py BRAIN [SEED]` plays one lesson per skill with learning off (`MC_LEARN=0`, the
`suite` lesson set in `mc_curriculum.py`, `SUITE_MARKS`) and writes `BRAIN.suite.md` and `.suite.json`: each skill
against its mark. About 40 minutes.

## The fourth full run (note 156's corrections; 146 minutes)
The best so far. Second pass: terrain any 12/12, step 6/6, trench 6/6; turned away 8/8, round a wall 6/6 and 6/6.
First pass: bridging 8/8, 7/8, mixed 8/9; raw iron from wooden 10/10. Weak: stone anywhere 0/6 both passes, climbing up
two 2-3 of 8, ledge 0-3 of 8, bridging 3/8 on the second pass.

**Skill suite (learning off, seed 100): 3 of 11** (step 6/6, pit 6/6, round a wall 6/6; crafting tree 0.74, every
recipe 0.79, mixed kits 0.65, scattered 0.75, hungry with pigs 0.33, trench 0.33, up two 0.50, bridging 0.38).

## Two planner corrections, and what they showed (opt-in)
Replays: with the stone on its right, the plan was "sneak forward (until a step appears), turn right, jump, mine": the
planner took the first option that gave any plan, ranked only by its last step; the jump was reliable, the sneak that
was to make its step was not (13 of 118). Stuck, it explored by crafting torches and shovels.
- `RULE_PLAN_COST=1`: the cheapest whole plan, each step costing its expected number of tries (1 / how often it worked
  when its needs were met); no fallback to untrusted ways of making a thing.
- `RULE_EXPLORE_NEEDS=1`: stuck, explore among the ways of making what the stuck plan needs.

Suite with both (first version, step cost 1 + 2 x failure rate): **4 of 11**: trench 0.33 → 1.00, hungry with pigs
0.33 → 0.67, scattered 0.75 → 0.85, crafting tree 0.74 → 0.84; but **climbing up two 0.50 → 0.00, bridging 0.38 → 0.00**.

## The limit: planning over facts, without space
The building plans the cheapest-plan search finds are chains like "place a block, turn right, pillar up, strafe right,
pillar up" (up two on flat ground) or "place a block, strafe left, turn right, turn right, jump, mine" (across a
trench): learned one-step rules for facts like "a wall ahead" or "the route to the stone ahead", which turns and strafes
do bring about now and then in a walled room. The greedy search had found no plan there, and the innate links (place
at an edge, jump when wanting up) did the work.

Each correction since note 153 has moved the failure rather than removed it. The rule learner and planner see the world
as a bag of facts about what is just ahead; climbing, bridging and getting around are about **where things are**:
"walk to the edge, place, step onto it, again", "a pillar works anywhere", "the stone is three blocks past the trench".
This is backlog item **C5** (the planner has no spatial model), which note 152 named the most important correction after
Phase B. The evidence says it comes first: the Phase A gate cannot be met with fact planning alone.

Decision: `RULE_PLAN_COST` and `RULE_EXPLORE_NEEDS` stay opt-in (better finding, worse building). Next: C5, a spatial
model (note 158), before going on with Phase A.
