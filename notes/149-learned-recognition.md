# 149: Learned recognition replaces the clean "seen ahead" sense, and the brain still finds resources

*2026-12-14. The third of the owner's "roll through all three": vision (replace the `seen_` stand-in, note 143).*

## Built (`prototype/brain/seeing.py`; `VISION_SEEN=learn|use` in the agent; saved with the brain)
- **Eye features** of the middle of the view (the 30% central strip, where "seen ahead" is defined): per cell of a 3 x 3
  grid, a histogram of each cone-opponent signal (red-green, blue-yellow, brightness), the spread of brightness and the
  edge energy (126 features).
- **A readout per kind of thing** (logs, stone, coal ore, iron ore), logistic, as category cells in IT learn from
  visual input; taught by the clean sense, which stands in for what walking up to a thing later confirms.
- **A looking phase** (`SeenReadout.fit`): 2100 labelled views collected by walking and turning among scattered
  resources (60 episodes, no brain), the classes balanced. Learning online during play (`learn`) was too slow and
  lopsided (a thing is seen in few views): right when there 0.00-0.45.
- `use`: the readout's guess replaces `seen_<kind>` before planning; the episode log records how often it agreed with
  the truth.

## Results
On views from episodes it never trained on (first 45 episodes trained, last 15 tested):
| | right when there | right when not |
|---|---|---|
| logs | 0.90 | 0.97 |
| coal ore | 0.91 | 0.95 |
| stone | 0.77 | 0.88 |
| iron ore | 0.66 | 0.80 |
(The cell means alone, 33 features: 0.61-0.83.) In play, the finding brain (note 143) with its own recognition in place
of the clean sense (`MC_LESSONS=find`, one run):
| lesson | own recognition | clean sense (note 143) | recognition right, there / not |
|---|---|---|---|
| stone straight ahead | 6/6 | 6/6 | 0.86 / 0.72 |
| stone anywhere | 5/6 | 6/6 | 0.83 / 0.95 |
| one resource anywhere | **12/12** | 12/12 | 0.97 / 0.94 |
| all four scattered | 15/20 | 20/20 | 0.86 / 0.80 |
Brain kept: `~/littlebrain-brains/minecraft-finding-with-seeing-2026-12-14.brain`.

## Still stand-ins
What is in reach (`front_`), the ground ahead, the memory of places and the routes are still clean senses; the features
are hand-chosen (the eye's signals, not the brain's cortex); the readout is trained offline on labelled views.
Also seen: in a learning pass from the navigation brain (note 147) with the teacher on, finding was worse than with the
finding brain (stone anywhere 1/6, one resource anywhere 5/12): something learned since has weakened finding; not yet
looked into.
