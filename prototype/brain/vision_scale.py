"""
How big the visual system is (note 101): set by a resolution target, not by the brain-wide human proportions.

The owner's rule: the rest of the brain keeps its human-proportion ruleset (human_scale.py); the visual system is
exempt and scales with the resolution it should see at. The eye is foveated, as a human's: at the centre of gaze one
receptor per pixel of the target frame, coarser toward the edges (the retina's warp, retina.GAMMA = 2), with eye
movements bringing the fovea to what matters. With that warp the foveal spacing is 2 / grid^2 of the field, so

    retina grid  = sqrt(2 x the target's longer side), rounded up to a multiple of 8   (720p: 56, 4K: 88)
    LGN grid     = half the retina's (each relay pools about 2 x 2 receptors), multiple of 8 (720p: 32, 4K: 48)
    V1           its input layers live on the LGN's map (cells grow with its area); its other layers and the
                 cortical expansion dial VISION_CELLS (V1 cells per relay; set from the size sweep, note 101)
    V2, V4, IT, MT  sized from V1 by human area proportions (VISUAL_PROPORTIONS), never below today's size

The visual system therefore grows with the square root of the resolution, as real eyes do (about a million
ganglion cells per eye, concentrated in the fovea). A uniform, camera-like sampling would need one receptor per
pixel everywhere (720p: ~0.9 million per channel), far beyond what this simulation can run.

  VISION_TARGET=720p | 1080p | 1440p | 4k | <W>x<H>
"""
import math
import os

TARGETS = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160),
           "2160p": (3840, 2160)}
# human visual cortex areas relative to V1 (approximate neuron counts / surface areas; Van Essen et al. 2001,
# Felleman & Van Essen 1991): V2 a bit smaller than V1, V4 and IT (TEO + TE) a few tenths, MT a few hundredths
VISUAL_PROPORTIONS = {"V2": 0.75, "V4": 0.3, "IT": 0.4, "MT": 0.05}
VISUAL_PREFIXES = ("A", "V2", "V4", "IT", "MT", "SC")


DEFAULT_TARGET = "720p"   # the vision brain's default since note 104 (VISION_TARGET=none: the original 32-cell eye)


def target():
    t = os.environ.get("VISION_TARGET", DEFAULT_TARGET).strip().lower()
    if t in ("", "none", "off"):
        return None
    if t in TARGETS:
        return TARGETS[t]
    w, h = t.split("x")
    return int(w), int(h)


def _up8(x):
    return int(8 * math.ceil(x / 8))


def grids(res):
    """(retina grid, LGN grid) for a target resolution (W, H)."""
    fine = _up8(math.sqrt(2 * max(res)))
    return fine, max(8, _up8(fine / 2))


def is_visual(key):
    from vision import RELAYS
    return key.split(".")[0] in VISUAL_PREFIXES or key in RELAYS


def proportion_areas(spec):
    """V2, V4, IT and MT sized from V1 by human proportions; never below their current size."""
    from dataclasses import replace
    from human_scale import cells_per_tile
    count = {}
    for g in spec.groups:
        area = g.key.split(".")[0]
        if g.ctype is not None and g.key not in spec.inputs:
            count[area] = count.get(area, 0) + g.per_tile * cells_per_tile(g)
    v1 = count.get("A", 0)
    out = []
    for g in spec.groups:
        area = g.key.split(".")[0]
        if area in VISUAL_PROPORTIONS and count.get(area) and g.ctype is not None:
            f = VISUAL_PROPORTIONS[area] * v1 / count[area]
            if f > 1:
                g = replace(g, per_tile=max(g.per_tile, int(round(g.per_tile * f))))
        out.append(g)
    spec.groups = out
    return spec


def scale_v1(spec, mid):
    """V1's layers that are not on the LGN's map (L5, L6, interneurons) grow with the LGN's area too."""
    from dataclasses import replace
    f = (mid / 16) ** 2
    if f <= 1:
        return spec
    spec.groups = [replace(g, per_tile=max(1, int(round(g.per_tile * f))))
                   if g.key.split(".")[0] == "A" and g.ctype is not None and getattr(g, "grid", 8) == 8 else g
                   for g in spec.groups]
    return spec
