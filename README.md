# LittleBrain

![The earlier 14,656-neuron LittleBrain playing the foraging game](docs/screenshots/full-brain-forage.png)

> **AI agents and new contributors: start with [AGENTS.md](AGENTS.md)**: setup, how the brain works, ground rules, baselines to reproduce, and the next tasks.

A small brain built from simulated human neuron types, heading toward a tool for watching game characters learn. (Formerly "Memory Philosophy": working notes toward a decision-making "brain", a system of specialized parts that
learn together, with a language model as only one of those parts.)

*Started 2026-10-27. This is a living document; the aim is still being found.*

## Run the full brain

```sh
python -m venv .venv
.venv/bin/python -m pip install numpy==2.5.4 pygame-ce==2.5.8
.venv/bin/python prototype/viz/brainview.py
```

The viewer opens the foraging game with 18,944 neurons across 187 populations. The first run calibrates the brain and develops it for two simulated days. To change tasks, pass `--game signal`, `danger`, `delayed`, or `timing`. The command-line runners and external game bridge use the same full brain by default. Development, learning and scheduled sleep run on CPU with the dependencies above.

[Regional verification](notes/56-regional-verification.md) · [Recovery provenance and earlier game results](notes/48-full-brain-reconstruction.md) · [Scaling rules](docs/scaling.md) · [Connect an external game](notes/45-game-bridge.md)

## Working thesis

A large language model is like one brain region (language cortex, or a hippocampus
trained on everything) asked to do the work of a whole brain. It can get remarkably
close, and may even have some form of experience, but it is not a whole being.

A living brain is many specialized organs, each learning in its own way and at its
own speed, reacting to the same situation from its own angle, then combining into
one response. Emotion in particular seems to come from deeper, older structures and
from global chemical signals that spread one region's "overreaction" to all the
others.

**Aim:** build and *raise* something that can feel its emotions and understand them the
way we do, so it can relate to people on a more genuine level.

- It starts like a baby: a few instincts (drives, reflexes, a cry) and almost no knowledge.
- It has a **body** in a 2D or 3D world and a **caregiver** who looks after it.
- Its specialized parts each use the learning method that suits them, but all of them experience everything together from the start.
- Language is not pre-loaded. It grows out of cries into sounds into words, through interaction.
- This is expected to be a slow project: faster than raising a child, but not quick.

## 🗺️ Roadmap (agreed 2026-10-28)
1. ✅ Fix the learning rules (note 16)
2. ✅ Research columns, long-range connections, and brain waves (note 17). Adopted: long-range connections up to 20%, set by neuron class and layer (IT / PT / CT; feedforward from the surface to basal branches, feedback from deep layers to apical branches), and the wave ideas, to be tested in simulation.
   - ✅ Packed neuron updated to the v2 learning rules (1,051 bytes per neuron, behavior matches).
3. ✅ Expand each neuron type to behave as closely as possible to its real counterpart, **including its layer and projection class** (note 18; cortical, thalamic and dentate types done)
4. ✅ First wiring test (note 19): a small piece of cortex (two areas plus a thalamus) with local + long-range rules and inhibition; **run the wave simulation here** (waves on/off, direction as mode, wave-ordered prefetch)
5. ✅ Organize the chosen structure into brain regions (note 21; percentages per region, `prototype/brain/regions.py`)
6. ✅ Refine how each type learns; retool how specific neurons cluster and learn (note 22)
7. The reconstructed reference game brain connected 120 populations before the regional expansion. [Reconstruction measurements](notes/48-full-brain-reconstruction.md)
   - ⚠️ Brain-level memory scores were a timing artifact (note 26). **2026-11-17:** honest tests added, and cortex area A made reliable (note 28); no memory yet.
8. Scheduled sleep replays recent sensory activity, consolidates synapses and replaces a small fraction of eligible partners. Longer-term effects of replay and richer dreaming remain open experiments.

**Status (2026-11-22):** working through the [Minecraft plan](notes/78-minecraft-plan.md); phases 0, 2, 3, 4 and N1 done; 1, L1 partly; 5 nearly met; next: phase 6. See [note 86](notes/86-plan-status.md).

### New end goal (2026-11-17)
A tool that plugs this brain into small simulated games, to see how characters learn under different inputs and
environments, plus a desktop visualizer of what the neurons are doing and tools to inspect and edit what was
learned. Order: (1) make the brain learn, measured honestly; (2) game interface + a first tiny game (✅ notes 29-30: the character learns, ~0.7 correct vs 0.25 chance);
(3) desktop visualizer (✅ note 31); (4) analysis and editing tools.

## ⭐ Current focus: neurons first
- **[Neuron catalog](notes/12-neuron-catalog.md):** the six neuron types (workhorse, core, hub, transient, inhibitory, modulatory), each based on a real human neuron. This is where the build starts.
- **[Our neuron](notes/13-our-neuron.md):** the workhorse (pyramidal) template, designed with lessons from the fly mushroom body. Code in [`prototype/`](prototype/); run `python3 prototype/demo_single_neuron.py`.
- **[Shrinking the neuron](notes/14-neuron-memory.md):** packed version at about 1 KB per neuron (9–12× smaller), same behavior. Next: a GPU kernel.
- **[Memory tiers](notes/15-memory-tiers.md):** results of six parallel experiments, and the tiered-brain design. **Next: fix the learning rules (consolidate amount learned, sparser learning), then add columns.**
- **Next priority after neurons: a robust dream system, including a falling-asleep method** that shuts parts of the brain down in stages and lets it reflect while doing so (see [note 09](notes/09-sleep.md)).

## Notes

1. [Storing information](notes/01-information-storage.md): trinary states, compression, what "the same" means
2. [How AIs make decisions](notes/02-decision-making.md): RL, world models, diffusion, LLM agents
3. [Emotion and soul](notes/03-emotion-and-soul.md): affective computing, appraisal, consciousness
4. [The modular brain](notes/04-modular-brain.md): split brain, the interpreter, modular AI
5. [Brain map → models](notes/05-brain-map.md): what kind of model could stand in for each region
6. [Brain regions](notes/06-brain-regions.md): the neuroscience reference: what each part does, how it learns, what's built in at birth
7. [When parts learn](notes/07-when-parts-learn.md): maturation, critical periods, what "turns on" a region
8. [Learning while acting](notes/08-learning-while-acting.md): continual learning, and our first hypotheses
9. [Sleep](notes/09-sleep.md): wake/sleep cycle, graded memory tiers, consolidation, dreaming
10. [Layered personality](notes/10-personality-layers.md): changing without forgetting who you were
11. [Small dynamic network](notes/11-small-dynamic-network.md): neuron types, cascade synapses, rewiring on a fixed memory budget
12. [Neuron catalog](notes/12-neuron-catalog.md): the six neuron types and their human counterparts
13. [Our neuron](notes/13-our-neuron.md): workhorse neuron design and first results
14. [Shrinking the neuron](notes/14-neuron-memory.md): 32 bits per synapse, about 1 KB per neuron, same behavior
15. [Memory tiers](notes/15-memory-tiers.md): six experiments on VRAM + RAM + SSD, and the recommended tiered brain
16. [Learning rules v2](notes/16-learning-rules-v2.md): dose-aware consolidation, firing-gated learning, need-gated rewiring
17. [Columns, long-range connections, and waves](notes/17-connectivity-and-waves.md): research and design ideas
18. [Neuron types, built](notes/18-neuron-types.md): 12 human cell types with signature-behavior tests
19. [First wiring test](notes/19-wiring-test.md): a thalamus and two cortical areas; long-range connections and waves
20. [Which pathway carries recall?](notes/20-recall-routes.md): lesion tests; recall is distributed, long-range learning is key
21. [Brain regions: cell makeup](notes/regions/): researched neuron types and percentages per region, with sources
22. [Brain regions, organized](notes/21-brain-regions-built.md): 89 cell types, 31 signature tests, every region's makeup in code
23. [Learning by region](notes/22-learning-by-region.md): per-region rules; one neuron holds two eras of life on different branches
24. [Federated brain](notes/23-federated-brain.md): regions wired together as data; hippocampus wired but not yet helping
25. [Synapse budget per cell type](notes/regions/synapse-budget.md): biological synapse counts, three suites
26. [Lean neuron plan, results](notes/24-lean-neuron-plan.md): precision, sizes, seeded choice, suites, the official synapse scale
27. [The brain on lean neurons](notes/25-lean-brain.md): port results; brain-to-brain variance; GPU; fly brains
28. [Fixing the hippocampus](notes/26-hippocampus.md): why it did nothing (7 causes), fixes, first hippocampal memory
32. [Raising the ceiling](notes/30-raising-the-ceiling.md): the striatum had learned every answer; one look was too noisy. Looking longer: ~0.7 correct (chance 0.25)
31. [The first game](notes/29-first-game.md): game interface, basal ganglia action loop, a character that learns which button goes with which picture (~2x chance)
30. [Making the cortex listen to its input](notes/28-reliable-cortex.md): honest reliability + memory tests; why L2/3 ignored L4 and went silent after sleep; symmetric homeostasis
29. [Physical neurons](notes/27-physical-neurons.md): building neurons from materials (plastic ion neurons, silver nanowire webs) instead of simulating them; project paused on hardware
33. [The desktop viewer](notes/31-viewer.md): a side view of the brain, live; level of detail by brain size; game-agnostic
34. [Dopamine cells and the amygdala](notes/32-dopamine-and-amygdala.md): the brain makes its own prediction-error dopamine; the amygdala learns danger, but avoidance needs a relief signal
35. [LittleBrain license](notes/33-mit-license.md)
36. [Linux desktop release](notes/34-desktop-release.md) covers the packaged viewer and its launch check.
37. [Store description and screenshots](notes/35-store-media.md)
38. [Game Bridge v1](notes/45-game-bridge.md)
39. [Game control layouts](notes/46-game-controls.md)
40. [LittleBrainWorld design](notes/47-littlebrainworld-design.md)
41. [Full-brain reconstruction and verification](notes/48-full-brain-reconstruction.md)
42. [Slow regional outputs](notes/49-slow-regional-outputs.md)
43. [Region-by-region wiring and response audit](notes/50-regional-audit.md)
44. [Basal ganglia inhibition of thalamic relay cells](notes/51-thalamic-brakes.md)
45. [Restore cortical input to the pontine timing relay](notes/52-pontine-cortical-input.md)
46. [Admit cerebellar input to the mediodorsal relay](notes/53-cerebellar-input-md.md)
47. [Keep Purkinje teaching and inhibitory inputs active during timing](notes/54-purkinje-timing-inputs.md)
48. [Dentate input to CA3 after development](notes/55-hippocampal-transmission.md)
49. [Verification after the regional wiring repairs](notes/56-regional-verification.md)
50. [Connection plan compared with the game brain](notes/57-connection-plan-audit.md)
51. [Holding a cue across two blank turns](notes/58-frontal-cue-retention.md)
52. [Restore local recurrent support for a held frontal cue](notes/59-local-frontal-maintenance.md)
53. [Excitatory transmission from dentate granule cells](notes/60-mossy-conductance.md)
54. [Entorhinal island-cell inhibition through CA1](notes/61-island-feedforward-inhibition.md)
55. [Pontine collaterals reach deep cerebellar output](notes/62-pontine-collateral.md)
56. [Regional placement budgets at reference scale](notes/63-placement-budget.md)
57. [Thalamic excitation of striosomes](notes/64-thalamic-striosome-input.md)
58. [Reference-scale regional placements](notes/65-regional-placements.md)
59. [Expanded reference brain verification](notes/66-expanded-reference-verification.md)
60. [Full-brain store page](notes/67-full-brain-store-page.md)
61. [Data-only brain checkpoints](notes/68-data-only-checkpoints.md)
62. [Build-time research kernels](notes/69-build-time-research-kernels.md)
63. [A 100,000-neuron brain with human proportions](notes/70-human-proportion-100k.md): `BRAIN=human100k`; mostly granule cells and cortex; learns as well as the reference
64. [Finer maps for some structures](notes/71-fine-maps.md): 16×16 / 32×32 maps alongside the 8×8 brain; reference bit-identical
65. [A real retina, LGN streams and the vision brain](notes/72-retina.md): ON/OFF, colour, transient and direction-selective cells, fovea; `BRAIN=vision`
66. [V1 edge detectors from retinal waves](notes/73-v1-edges-from-waves.md): waves + a critical period roughly double edge-tuned V1 input cells (3 seeds); about half of real V1
67. [Colour and motion games, and routing learning through vision](notes/74-colour-motion-and-the-learning-route.md): learning reads visual cortex; closing the critical period stopped play from scrambling vision; colour learned via colour relays (3 seeds), not yet via V1 L2/3
68. [Like-to-like wiring, MT and the ventral stream](notes/75-visual-hierarchy.md): V2, V4, IT, MT; colour learned through visual cortex on 3 seeds; motion via MT; shape not yet
69. [Eye movements](notes/76-eye-movements.md): superior colliculus and saccades that land on the target
70. [A readout the striatum can use](notes/77-striatal-readout.md): rescaled input and stable adult visual cortex; motion learned on 3 seeds, signal and colour up
71. **[Plan: a brain that can learn to play Minecraft, and shipping it](notes/78-minecraft-plan.md)**: phases 0-9 (credit across steps, spatial maps, world model and look-ahead, goals, object vision, sleep, Minecraft connection, training, templates)
72. [Phase 0: groundwork](notes/79-phase0-groundwork.md): design stamps on saves, vision100k, compiled inner loops (vision brain 1.98 → 0.86 s per decision)
73. [Credit and harm across steps](notes/80-credit-across-steps.md): TD critic driving dopamine (bursts) and the habenula (pauses); avoids a slow poison on 3 seeds; key-door partly
74. [Hearing](notes/81-hearing.md): ear (cochlea, text as sound), auditory thalamus and cortex; syllables told apart; statistical learning: a hint
75. [Recognising objects anywhere: first attempt](notes/82-objects-anywhere-attempt.md): trace learning tried; not achieved yet
76. [Knowing where you are](notes/83-spatial-maps.md): head-direction and grid cells, homing game (home 0.73-0.82 vs 0.00-0.13 silenced); no place cells yet
77. [Place cells](notes/84-place-cells.md): dentate and CA3 place cells on every seed (31-43%); CA1 still inhibition-dominated
78. [V1 edge cells](notes/85-edge-cells.md): fixed edge stage (shape decodable 0.68-0.72 from it); what still blocks shape learning
79. [Where we are in the plan](notes/86-plan-status.md): status of every phase and track against note 78 (paused 2026-11-22)
80. [V4 orientation pooling and readout scale](notes/87-v4-pooling-and-readout-scale.md): separate readout scales (motion up on 3 seeds, now default); V4 feature wiring opt-in; shape still at chance
81. [Visual layer 4 listens to its input](notes/88-feedforward-layer4.md): colour 0.48-0.49 and motion 0.38-0.44 on 3 seeds (both up); shape still at chance
82. [Recognising shapes anywhere: where the signal is lost](notes/89-shape-research.md): shape reaches the striatum (0.65) but spread over ~200 noisy features; the learner can't find it from a few hundred trials
83. [Competitive learning in IT](notes/90-competitive-it.md): IT learns where objects are and how bright, not what they are
84. [Pooled edge cells](notes/91-pooled-edge-cells.md): shape learned above chance on every seed for the first time (0.42-0.58); costs colour and motion; opt-in
85. [Keeping colour and motion while adding shape](notes/92-readout-attention.md): per-source scales and learned attention tried; the cost is irrelevant inputs, not yet solved
86. [Separate striatal territories](notes/93-striatal-territories.md): shape 0.52-0.60 and motion 0.42-0.52 together on 3 seeds; colour still ~0.1 below
87. [Shape without the colour/motion cost](notes/94-shape-without-the-cost.md): pooled cells read only by the striatum + territories: shape 0.51-0.66, colour/motion within noise of the same brains
88. [Shape recognition becomes part of the vision brain](notes/95-shape-default.md): new defaults; phase 5 nearly met
89. [A world model and look-ahead: the detour](notes/96-world-model-detour.md): detour solved within a few trials on 3 seeds; habit and hippocampus-silenced brains never find it
90. [Revaluation](notes/97-revaluation.md): the planner switches to the still-wanted food within 1-2 trials; habit and hippocampus-silenced brains don't
91. [Finishing phase 3](notes/98-phase3-complete.md): third seed, prefrontal lesion (never switches), latent learning not met, no cost in other games, homing perfect
92. [Curiosity, and the world model becomes the default](notes/99-curiosity-and-default.md): revaluation from the first test episode; latent learning on 2 of 3 seeds; phase 3 closed
93. [Crafting, first attempt](notes/100-crafting-first-attempt.md): goals and a world model on what is seen; not yet working (the visual state code is too blurry)
94. [The visual system sized by a resolution target](notes/101-vision-sized-by-resolution.md): VISION_TARGET (720p, 4K, ...), vision exempt from the human proportions, a foveated eye that handles 720p frames
95. [Goals and routines: crafting solved](notes/102-goals-and-routines.md): 4-step chain 1.00 on 3 seeds, practised decisions ~17 → ~11 brain steps, PFC silenced can't hold the goal
96. [Does the 720p eye see finer detail?](notes/103-720p-detail.md): yes (detail game 0.37-0.38 vs chance for today's eye); a bigger visual cortex buys nothing measurable yet
97. [The 720p eye becomes the vision default](notes/104-720p-default.md): 57,984 neurons; motion and fine detail better, the rest within noise
98. [Learning in sleep: first attempt](notes/105-sleep-replay-attempt.md): reverse sequence replay with TD; no gain over an awake rest (overlapping state codes)
99. [Eye movements were scrambling vision](notes/106-eye-movements-scramble-vision.md): the same picture looked new every time; off by default (key-door 0.65 → 1.0)
100. [Learning in sleep works once vision is stable](notes/107-sleep-replay-works.md): replay into the critic speeds learning over an awake rest (seeds 0, 2; seed 1 at ceiling)
101. [Checking phases 1, 5 and 6](notes/108-phases-1-6-checked.md): phase 1 met (dopamine moves to the chain's start; danger regression fixed), phase 6 met where it can show, phase 5 not met
102. [Reward-shaped category cells](notes/109-category-cells.md): shape 0.58-0.63 (was 0.36-0.54), opt-in; phase 5 nearly met
103. [Looking at the object](notes/110-looking-at-the-object.md): the still eye was phase 5's obstacle; accurately aimed saccades (opt-in) give shape 0.72-0.75 but cost key-door, signal and detail
104. [Learned gaze and planner weight](notes/111-learned-gaze-and-planner-weight.md): learned gaze passes phases 1 and 5 together but slows the 5-step chain (opt-in); planner weight 20 fixes the detour regression from TD
105. [Gaze-aware vision and repeated buttons](notes/112-gaze-aware-vision-and-repeated-buttons.md): a spatiotopic map (opt-in); phase 1 fails when a button repeats at consecutive steps (input centring); no centring fixes it and breaks nothing tested
106. [One default brain passes phases 1-6](notes/113-one-default-brain.md): learned, gaze-aware eye movements, no input centring and per-button baselines become the vision defaults
107. [Vision sweep and brain size](notes/114-vision-sweep-and-brain-size.md): more visual cells don't help (1080p slightly); what a brain of up to 1M neurons costs to build and run
108. [Speed plan](notes/115-speed-plan.md): where a decision's time goes, and three phases to make the brain several times faster
109. [Speed S0-S2](notes/116-speed-s0-s2.md): benchmark and equivalence tools, an exact vision cache, lazy decay; the brain's dopamine never reaches zero (phasic dopamine opt-in)
110. [Speed S3, fused input](notes/117-speed-s3-fused-input.md): every bank's synaptic input in one bit-identical parallel call; synaptic input is memory-bound
111. [Synapses per cell cap](notes/118-synapses-per-cell-cap.md): scaled brains keep today's synapses per cell; the 200k brain 2.17 -> 1.50 s per decision, phases still met
112. [Speed plan 2](notes/119-speed-plan-2.md): strategies A-E (GPU synapse passes, fewer looking steps, cell-work port, fewer bytes per synapse, opt-ins)
113. [Speed plan 2 status](notes/120-speed-plan-2-status.md): the look settles by step ~10; GPU synapse passes built (opt-in, unmeasured); capped 1M brain passes key-door
114. [GPU default](notes/121-gpu-default.md): the synapse passes run on the GPU by default; today's brain 0.66 s per decision
115. [Channels and uploads](notes/122-speed-channels-uploads.md): vectorised channel gathering and bundled GPU uploads; 0.60 s per decision
116. [Cell kernels](notes/123-speed-cell-kernels.md): the per-group cell work compiled; 0.54 s per decision
117. [Opt-ins checked](notes/124-opt-ins-checked.md): phasic dopamine and sensory idling pass key-door, shape and the sleep test on single runs; 0.51 s per decision
118. [Speed defaults](notes/125-speed-defaults.md): 12-step look, phasic dopamine and sensory idling by default; today's brain 0.37 s per decision, capped 1M 1.52 s
119. [Minecraft setup](notes/126-minecraft-setup.md): a local 26.1 training server and a bot that moves; the browser-based first-person view failed
120. [Minecraft eyes and first task](notes/127-minecraft-eyes-first-task.md): our own GPU renderer with Minecraft's textures (0.3 ms per frame); reach-the-gold-block task; the first run did not learn
121. [Reach-the-gold runs](notes/128-minecraft-reach-gold-runs.md): the brain walks to gold it can see (0.88) but never learned to search for it (0.00 when behind); a world-model overflow fixed
122. [Minecraft vision bottleneck](notes/129-minecraft-vision-bottleneck.md): the brain's visual input barely says where the gold is, so it cannot learn to turn toward it
123. [Priority map](notes/130-minecraft-priority-map.md): neither the colliculus nor a bottom-up priority map aims the eye at the gold (no yellow channel; the coloured walls out-shout it)
124. [Learned attention](notes/131-learned-attention.md): the eye learns to find the gold (yellow template, attention on it 0.44); turning toward it not yet learned
125. [Orienting reflex](notes/132-orienting-reflex.md): an innate turn toward attended, template-matching things; reach-the-gold 0.42 (random ~0.32; behind 0.31 vs 0.08)
126. [Minecraft curriculum](notes/133-minecraft-curriculum.md): reaching and short crafting learned (planks, sticks 0.95); a 7-step pickaxe and anything from a tree not yet
127. [Pickaxe backwards](notes/134-pickaxe-backwards.md): taught backwards with a sense of how much is carried, the 7-step pickaxe from 3 logs is learned in 49 episodes (random ~0.06)
128. [Planner saved and situated](notes/135-planner-saved-and-situated.md): the planner is saved with the brain and knows what is in front and whether a table stands nearby; every pickaxe lesson learned in 20 episodes; mining still never tried
129. [Pickaxe from a tree](notes/136-pickaxe-from-a-tree.md): a planner over the situations met that values by the best action and replays backwards, exact counts, mining that reaches: the whole curriculum learned, a pickaxe from a tree anywhere ~0.6-0.7 (one run)
130. [Stone, and a change of approach](notes/137-stone-and-a-change-of-approach.md): the stone pickaxe at the stone learned, from 3 logs not; the exact-situation planner does not scale: learn the crafting tree as rules first (owner's idea), then tools, then raw materials
131. [Crafting sandbox and rules](notes/138-crafting-sandbox-and-rules.md): rules of action learned in play and a plan backward from the goal; most of the crafting tree in 15 episodes of play and 28 of goals (20 minutes)
132. [Where the time goes](notes/139-where-the-time-goes.md): a timer; fixed game waits removed and the brain's sleep sampling on the GPU (17 s → 1.8 s, identical result): 1.10 → 0.72 s a step
133. [Learning the crafting tree](notes/140-learning-the-crafting-tree.md): clean facts (from the server, once the room has settled), exploring with what is at hand, gathering variety: 39/57 goals, every goal with a correct rule made each time
134. [What tools are for](notes/141-what-tools-are-for.md): mining rules by outcome (stone and coal need a pickaxe, iron a stone one) and a raw-iron chain planned from a wooden pickaxe, 10/10
135. [Crafting gaps closed](notes/142-crafting-gaps-closed.md): every recipe found and right; the tree from raw materials 37/38; crafting and tools together, every goal from every kit 20/20
136. [Finding raw materials](notes/143-finding-raw-materials.md): resources out of reach seen, walked to and mined (learned approach, innate search); all four scattered 20/20
137. [Food and hunger](notes/144-food-and-hunger.md): hunger, pigs, a fight as a motor program, cooking, innate need-action links: hunting and eating learned, 33/35
138. [Terrain skills](notes/145-terrain-skills.md): ground senses, sneak, a running jump, frustration: steps and pits 6/6, trenches 4/6 learned; walls 0/6 (need a memory of where things are)
139. [Climbing with blocks](notes/146-climbing-with-blocks.md): place a block and jump onto it, pillar up: up one 6/6, up two 8/8 (flat and at a ledge)
140. [Navigation and finer movement](notes/147-navigation-and-finer-movement.md): a memory of places, a sense of route, strafing: round a wall 6/6, turned away 7-8/8; junk blocks for building
141. [Bridging](notes/148-bridging.md): crouch to the edge and place against the block underfoot: works as a motor program; not yet discovered by the brain (falls in first)
142. [Learned recognition](notes/149-learned-recognition.md): a readout of the eye's signals, taught in a looking phase, replaces the clean seen-ahead sense: finding still 6/6, 5/6, 12/12, 15/20
143. [Regression fixed; bridging by watching](notes/150-regression-fixed-bridging-by-watching.md): scans exempt from frustration (finding back to 6/6, 6/6, 12/12, 20/20); learning by watching a demonstrator: bridging 6/8 at the edge
144. [Ground from vision](notes/151-ground-from-vision.md): the ground ahead learned from vision (right 92-100% in play); in reach not yet; seen-ahead recognition does not carry over to new scenes
145. [The Minecraft plan](notes/152-minecraft-master-plan.md): the plan of record: end goals, phases A-H with objectives, steps and gates, a track for correcting the brain itself (process, backlog, log), a skill suite, and a cooperation track
146. [Varied memory; seeing in new scenes](notes/153-varied-memory-and-seeing-in-new-scenes.md): junk need after bridging traced to a recent-only memory; varied memory and a mine link (not yet enough for that brain); seen-ahead retrained on terrain (stone 0.24 to 0.76)
147. [Phase A, the first full run](notes/154-phase-a-first-run.md): one curriculum run from the brain before crafting; junk need gone; walking lessons need a second go; routes by the innate orienting turn (turned away 1/8 to 8/8)
148. [Reading effects and needs](notes/155-reading-effects-and-needs.md): side effects read as needs (crafting "needed" a route); effects read change by change; a second chance for noisy place needs; ledge 0/8 to 6/8, bridging 0/8 to 5/8
149. [Phase A, the third run; same-kind needs](notes/156-phase-a-third-run-same-kind.md): finding broke on the second pass from "needs the route to an oak log"; place needs only from the same kind of thing
150. [The skill suite; the limit of fact planning](notes/157-skill-suite-and-the-limit-of-fact-planning.md): suite runner; 4th run best so far but 3/11 skills; cheapest-plan search helps finding, breaks building: the planner needs space (C5)
151. [A spatial planner](notes/158-a-spatial-planner.md): moves planned over a map of the place, the moves learned; skill suite 3/11 to 6/11 (bridging 0.38 to 1.00, trench 0.33 to 1.00, scattered 0.75 to 1.00)
152. [Phase A fifth run; untested needs](notes/159-phase-a-fifth-run-and-tested-needs.md): movement solved (every movement skill at its mark); mining and crafting needs never tested; varied failure memory; tool tiers; suite 7/11
153. [Phase A sixth run](notes/160-phase-a-sixth-run.md): suite 8/11; two test-setup bugs (impossible recipes, hunger not taking); carried things not used up are not needs
154. [Phase A seventh run](notes/161-phase-a-seventh-run.md): strongest run (finding 20/20, hunting 6/6, movement solved); suite 7/11 on particular crafts; tiers as levels, shared place needs, the goal tried first
155. [Phase A eighth run](notes/162-phase-a-eighth-run.md): suite 8/11 (mixed kits, hunting pass); shovels never made: the goal-first pull fixed
156. [The Phase A gate, first try](notes/163-phase-a-gate-first-try.md): 11/11, 9/11, 6/11 on three seeds; climbing taught by watching; the fight follows a fleeing pig
157. [The Phase A gate, second try](notes/164-phase-a-gate-second-try.md): 8/11, 8/11, 9/11, steadier; a fresh start each try; making do with the tool at hand
158. [The Phase A gate, third try](notes/165-phase-a-gate-third-try.md): 10/11, 9/11, 9/11; the start kit arrived during the first action (junk ways to get logs); trust and tool tiers tightened
159. [The Phase A gate, fourth try](notes/166-phase-a-gate-fourth-try.md): 10/11, 7/11, 10/11; tiers guarded by level and judged by their tools; crafting rehearsed at the end
160. [The Phase A gate, fifth try](notes/167-phase-a-gate-fifth-try.md): 10/11 on every seed, each one try short of one mark
161. [Phase A done](notes/168-phase-a-done.md): accepted at 10/11 on every seed; `MC_PRESET=a` holds its settings; the Phase B order of work
162. [Phase B: seeing for itself](notes/169-phase-b-seeing-for-itself.md): the visual areas cannot yet tell blocks apart; attending to each visible thing (0.99 right), the brain's own memory of places; suite 8/11 with vision, every movement skill passing
163. [Memory by votes](notes/170-memory-by-votes.md): the brain's memory of places gathers votes over looks; mixed kits with vision 0.60 to 0.75
164. [Learning to see in play](notes/171-learning-to-see-in-play.md): recognition learns from what mining gives; safe once labelled by the block that broke, but too few examples to help yet
165. [Vision from the start](notes/172-vision-from-the-start.md): a curriculum with its own vision gave 6-7/11; mining now acts on what the brain sees; hidden is not gone; exploring for what walls hide
166. [Vision from the start, second try](notes/173-vision-from-the-start-2.md): 6/11, 7/11; look round when nothing is remembered; act on what is seen now; within reach over seen
167. [A brain that learned with its own eyes](notes/174-learning-with-its-own-eyes.md): vision from the start, 11/11 and 8/11 on the skill suite
168. [Phase C, the design](notes/175-phase-c-design.md): a generated world beside the training room; water, lava, mobs and night drawn; health, light and mob senses; lessons from a drop to a first night
169. [A generated world](notes/176-a-generated-world.md): a second local server with a generated world; water, lava, creatures and night drawn in the brain's eye
170. [The survival world](notes/177-the-survival-world.md): the crafting body in a generated world; health, night and hostile creature senses; fetch and zombie lessons
171. [Drives](notes/178-drives.md): goals chosen from needs (fight, climb out of reach at night or when threatened, keep watch, eat, gather blocks by day); nightfall 3/3 alive
172. [Seeing in the wild](notes/179-seeing-in-the-wild.md): the perched sense; recognition retrained on the generated world with a hidden layer; the first day from nothing got as far as a crafting table
38. [Reading list](reading-list.md)

## Parked for later 📌
- **Self-generated training before birth:** retinal waves, learning in the womb. Sleep and dreaming are now started in note 09; this part is still parked.

## Clarified so far
- Parts of the brain don't switch on and off. All are active and learning together; different parts become the main drivers at different times, depending on outside stimuli and internal processes.
- The system has to **learn and act at the same time, continuously.** Standard AI training doesn't do this, so it may need a new approach.
- **Emotion needs strong control over learning.** It decides how fast parts learn and which memories matter.
- **The AI needs to sleep.** Cheap learning while awake; expensive training, sorting and forgetting while asleep.
- **Personality must not be overwritten.** It can change, but old selves stay stored and reachable with the right context or reflection. New learning suppresses old learning rather than erasing it.
- **Response ≠ action.** Emotions fire automatically, but the system can choose how to act and which self to act from, including restoring an earlier self. Choosing costs effort, so it isn't done lightly.
- **Build human neurons, not fly neurons.** The fly mushroom body is a template for *lessons* (sparse coding, dopamine-gated learning, compartments), but every neuron must be based on a human counterpart.
- **Waves are dropped** (2026-10-28): imposed waves gave no benefit and wave-scheduling broke recall (note 19). Either we don't understand them, or they're an effect of the activity rather than a cause. The code remains but is off by default.
- **Hardware:** 8–16 GB graphics cards (current machine: RTX 4070 Laptop, 8 GB). A fixed neuron budget that is repurposed, never grown without limit.

## Open questions

- Does the language model only *speak* for the brain, or does it also help it think?
- How does the brain hand its *real* reasons to the LLM, so the LLM doesn't make up its own (the "interpreter" problem)?
- What does the system need to start with built in (drives, reflexes), and what must it learn?
- How do modules with different goals learn together without one wrecking the others?
- Does it need a body, meaning internal states to regulate, for emotion to mean anything?
- Where does "unknown" live? (See the true / false / unknown idea in note 1.)
- Should parts come online in stages, as in human development, or all at once?
- Who or what is the caregiver: a person, a scripted parent, another AI?
