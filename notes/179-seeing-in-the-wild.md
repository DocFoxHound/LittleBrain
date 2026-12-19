# 179: Seeing in the wild, and the first day from nothing (not yet)

*2026-12-18. Phase C of note 175.*

## A first wild test (note 178's drives, from nothing, mid-afternoon)
Alive and unhurt into the night, but by luck: in 270 daytime steps it gathered nothing, and its "two blocks up" was a
hillside measured from where it began (no creature came). Two causes:
- **Safety**: elevation from the start's ground means nothing on a hill. The drive now climbs two from where it stands
  until **perched** (a new sense: no place within a step round it where a creature could stand).
- **Recognition**: the patch readout learned in the room had never seen grass and dirt hills at eye level; in the wild it
  called them logs (a "log" remembered at a grass block, mined for nothing, again and again).

## Recognition for the wild
Patches from the generated world (`collect_sight_patches.py` with `MC_WORLD=survival`, 3,000 views in plains and 1,500
near a forest, `MC_SPOT`), and a readout with a hidden layer (`seeing.TwoLayerReadout`, 64 units, the rare kinds weighted
up; a stand-in for IT combining simple features). Held out, found when there / right when not:
| readout | room | plains | forest |
|---|---|---|---|
| linear, room only | logs 1.00, stone 1.00 | logs 0.88/0.83, stone 0.99/0.76 | |
| linear, room + plains | | logs 0.92/0.93, stone 0.99/0.95 | |
| two-layer, room + plains + forest | logs 0.93/0.999, stone 0.98/0.997 | logs 0.57/0.996, stone 0.99/0.982 | logs 0.81/0.995 |

## The first day from nothing, near the forest (two-layer recognition, learning off)
Morning start, 1,100 steps. By step 50: logs mined, planks, sticks and a crafting table made. Then 500 steps with the
same inventory (no pickaxe made: it never placed the table, or never found stone it trusted); around step 600 the
inventory was gone and it stood 9 blocks up (it had died, likely a fall or drowning, and come back elsewhere); at night
it climbed (to 24 up) and died again at step 993. Not near the gate yet.

Open: why the wooden pickaxe was not made with the table in hand (placing it), what killed it by day, and keeping count
of deaths in the world (a death now ends a "survive" try only when seen at that step).
