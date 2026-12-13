# 148: Bridging (crouch to the edge, place against the block underfoot): the motor program works, not yet learned

*2026-12-14. Owner: "the character might need to crouch-walk to the edge to be able to see the surface on the other
side to place a block".*

The owner's point is the technique of bridging: at the very edge of a drop, crouched, the side of the block underfoot
is in view and reach, and a block placed against it extends the floor. Built (`mc_craft.py`): when there is no floor
ahead, "place block" crouch-walks to the edge (staying on the block underfoot) and places a junk block against its
side (bridge `place_against`); terrain `wide_trench` (three wide, too far to jump). Scripted: walk to the edge, place,
step onto it, place, walk across, mine: 2/2, two blocks each.

Learned (`MC_LESSONS=bridge`, from the navigation brain of note 147): **not yet**. A wide trench with junk blocks in
hand: 0/8 (the plan walks forward, the bot falls into the trench, 3 deep, and the episode cannot recover, so there is
no frustration and no exploration of placing at the edge); a step, a trench or a wide trench: 8/9 (jumping). What it
needs: a start at the edge (so the first try is not a fall), or an innate caution at edges (crouching where there is no
floor ahead), so that placing there is tried and the rule (place block → the way clear, a drop ahead) learned.

For climbing onto a ledge, pillaring (note 146) already works (8/8); a staircase against the ledge face would also need
placing against a face (now possible with `place_against`) and knowing where the bot is relative to the ledge.
