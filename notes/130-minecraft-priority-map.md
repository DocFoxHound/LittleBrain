# 130: Where the eye looks in Minecraft: neither the colliculus nor a priority map finds the gold

*2026-12-09. Owner's choice after note 129: an orienting reflex (the action system told where the eye looked), first
making sure the eye looks at the gold.*

## The colliculus's saccades (current default)
Gold visible at a random angle within ±40° (100° view), 100 views (`saccade_gold.py` style, offline):
| | saccade made | lands on the gold's side (chance 0.50) | mean horizontal miss |
|---|---|---|---|
| after a grey screen | 23 / 100 | 0.60 | 24% of the screen |
| after a turn | 42 / 100 | 0.62 | 17% |
The superior colliculus gets brightness changes and contrast (wall tops against the sky, the horizon), not colour.

## A priority map (`SACCADE_READ=priority`, opt-in)
`Retina._priority`: each retina channel (on, off, red-green on/off, blue) binned by where its cells look, its excess
over a wide surround, each normalised so a lone peak counts most (Itti & Koch), summed; the peak is the saccade
target (`PRIORITY_MIN`: how far it must stand out). Result: saccade every time, but on the gold's side 0.59, missing
by 36% of the screen. Two reasons:
- the retina has no yellow signal: its blue-yellow cells are blue-ON only (`RET.by`), so yellow is only an absence
  (real retinas also have yellow-ON, S-OFF, pathways);
- the room's walls (red, blue, lime wool, put there as landmarks) are more conspicuous than one gold block; bottom-up
  salience cannot know that the gold is the goal.
The orienting reflex itself is not built yet (it needs the eye to land on the target first).
