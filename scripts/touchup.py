"""Hand finish of the full-body cut-out after the bust rows were spliced in from output/v3.

The bust rows of the cut-out are taken over from the reviewed bust frame (splice_top.py), so edge
fixes there cannot go into cutout.py's FINISH list (that list runs on the full frame, whose bust rows
are thrown away). They are applied here instead, with the same operations (cutout.finish), on the
spliced cut-out. Coordinates are in the upscaled frame (canvas minus the 120 px side / 240 px top pad).

usage: python3 touchup.py UPSCALED.png CUTOUT.png OUT.png [--pad-top 240] [--pad-side 120]
"""
import argparse
import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cutout import finish  # noqa: E402

# trace edges sit k px past the outline's centre: 2 px for the thin ~2 px outlines (A2, B2: the line and its
# outer anti-aliasing kept, the next pixel half), 2.5 px where the line is wider or soft (A3, C2) -- past
# that, a fully opaque pixel of background colour shows as a light rim on a dark background; short of it,
# the line's soft outer half is cut
TOUCH = [
    # --- left shoulder (A) ---
    # a faint wisp over the long pale strand that crosses towards the right lock: its upper edge has no
    # line, so the cut-out kept a ragged band of background colour above it, from the pointed lock on the left
    # to the right lock -> the edge follows the strand's faint top line (1.5 px above it) and then the
    # wisp's highlight (a smooth curve 2.5 px above it) up to the right lock's outline; everything above is
    # background, the wedge below it down to the strand's lower outline is hair
    ("clear", [(632.8, 1470.0), (631.9, 1476.0), (631.2, 1482.0), (630.5, 1488.0), (630.2, 1494.0), (629.9, 1500.0),
               (629.7, 1506.0), (629.6, 1512.0), (629.7, 1518.0), (629.9, 1524.0), (629.9, 1530.8), (632.0, 1527.5),
               (636.0, 1524.0), (640.0, 1520.5), (644.0, 1517.1), (648.0, 1513.6), (652.0, 1510.1), (656.0, 1506.6),
               (660.0, 1503.2), (664.0, 1499.7), (670.0, 1494.5), (676.0, 1489.4), (682.0, 1484.2), (688.0, 1479.1),
               (694.0, 1474.7), (700.0, 1470.5), (706.0, 1466.4), (712.0, 1462.2), (718.0, 1457.9), (724.0, 1453.6),
               (730.0, 1449.3), (736.0, 1444.9), (742.0, 1440.4), (748.0, 1435.9), (754.0, 1431.4), (760.0, 1426.8),
               (766.4, 1421.9), (766.9, 1418.4), (768.4, 1412.4), (769.9, 1406.4), (771.3, 1400.4), (772.3, 1396.0),
               (676.0, 1396.0), (676.0, 1466.0), (632.8, 1466.0)]),
    ("paint", [(676.0, 1489.4), (682.0, 1484.2), (688.0, 1479.1), (694.0, 1474.7), (700.0, 1470.5), (706.0, 1466.4),
               (712.0, 1462.2), (718.0, 1457.9), (724.0, 1453.6), (730.0, 1449.3), (736.0, 1444.9), (742.0, 1440.4),
               (748.0, 1435.9), (754.0, 1431.4), (760.0, 1426.8), (766.4, 1421.9), (767.0, 1425.9), (765.4, 1431.9),
               (763.8, 1437.9), (762.1, 1443.9), (760.5, 1449.9), (758.7, 1455.9), (757.2, 1462.1), (750.7, 1465.7),
               (742.7, 1470.6), (734.7, 1475.5), (726.7, 1480.4), (718.7, 1485.3), (710.7, 1490.2), (702.7, 1495.1),
               (694.7, 1500.0), (686.7, 1504.9), (678.7, 1509.8), (676.0, 1511.4)]),
    # the long loop strand below it: a 4-13 px band of background colour stuck to its inner (right) outline
    ("trace", [(580, 1596), (572, 1608), (564, 1620), (557, 1632), (552, 1644), (546, 1656), (541, 1668),
               (537, 1680), (535, 1686), (534, 1690)], 1, 2.0, 12),
    ("clear", [(538.3, 1683), (563.6, 1683), (558.0, 1685.8), (554.0, 1687.8), (550.0, 1689.8), (546.0, 1691.8),
               (542.0, 1693.8), (538.0, 1695.8), (535.6, 1697.5), (536.0, 1692), (536.6, 1688)]),     # ... and in the pocket's corner below it
    # the see-through pocket further down: its left edge wandered from 2 to 8 px off the lock's outline
    # (down to where the lock's outline meets the strand below; stopping short at 1912 left a 4 px step)
    ("trace", [(538, 1792), (531, 1800), (526, 1808), (520, 1816), (516, 1824), (512, 1832), (508, 1840),
               (505, 1848), (502, 1856), (498, 1864), (495, 1872), (493, 1880), (491, 1888), (491, 1896),
               (492, 1904), (493, 1912), (494, 1920), (495, 1926), (496, 1930)], 1, 2.5, 5),
    # the gap between the outer strand and the lock below the shoulder stopped 10 px short of the point where
    # their outlines meet, leaving a blunt blob of background colour -> the gap runs on to that point
    ("clear", [(388.8, 1818), (390.8, 1816), (394.8, 1812), (399.8, 1808), (403.0, 1805.5), (401.7, 1808),
               (399.2, 1812), (397.2, 1816), (396.8, 1818)]),
    # --- left side, lower outer strands (B) ---
    # the wide pale outer strand: a long crescent inside it, enclosed by its inner line and the lock's
    # outline, was cut out as a slit, splitting it into two thin strands -> one translucent strand again
    ("fill", (176, 2290), (140, 2105, 260, 2375)),
    # the loop below: the pocket's left edge 1-4 px off the lock's outline, row by row
    ("trace", [(112.2, 2526), (109.7, 2534), (107.7, 2542), (105.9, 2550), (104.7, 2558), (103.9, 2566),
               (103.6, 2574), (103.6, 2582), (104.0, 2590), (105.0, 2598), (106.9, 2606), (109.0, 2614),
               (111.6, 2622), (114.4, 2630), (117.5, 2638), (121.1, 2646), (125.5, 2654), (130.9, 2662),
               (137.0, 2670), (144.9, 2678), (154.2, 2686)], 1, 2.0, 5),
    # --- right shoulder (C) ---
    # the pocket left of the long curved strand: its left edge 2-5 px off the lock's outline
    ("trace", [(2176, 1458), (2179, 1464), (2182, 1470), (2185, 1476), (2188, 1482), (2190, 1488), (2193, 1494),
               (2195, 1500), (2197, 1506), (2198.5, 1512), (2200, 1518), (2201, 1524), (2203, 1530), (2204, 1536),
               (2204, 1572), (2203, 1584), (2202, 1590), (2201, 1596), (2200, 1602)], 1, 2.5, 5),
    # the thin strand that splits off the curved strand: two lines ~7 px apart in the source, merged by the
    # upscaler into one line further down, so the strand thinned from 8 px to 2 px -> 9 px all the way
    # (1.5 px past its left line, 7.5 px to the right of it)
    ("trace", [(2282, 1595), (2283, 1600), (2284, 1605), (2285, 1610), (2286, 1615), (2286, 1625), (2287, 1630),
               (2287, 1655), (2286, 1662), (2285.5, 1664)], -1, 1.5, 3),     # (below: the strand it joins)
    ("trace", [(2282, 1595), (2283, 1600), (2284, 1605), (2285, 1610), (2286, 1615), (2286, 1625), (2287, 1630),
               (2287, 1655), (2286, 1662), (2285, 1668), (2284.5, 1672)], 1, 7.5, 3),
    # --- shoes ---
    # right shoe (left in the picture), outer side of the instep strap where its right outline starts: the
    # strap was cut 1-3 px short for 6 rows, with a half-transparent slit through it -> strap as drawn
    ("paint", [(1377.0, 7306.0), (1382.5, 7306.0), (1382.5, 7312.0), (1377.0, 7312.0)]),
]


# feet (upscaled frame x0, y0, x1, y1): the light highlights on the lavender straps are close to the background
# colour, so the cut-out left 1-3 px half-transparent slits inside the straps (dark specks on a dark background)
SLIT_BOX = (1050, 7150, 1850, 7720)


def close_slits(alpha, C, I, box, bg_d=0.08):
    """Inside box: pixels below full alpha with opaque neighbours on both sides (left/right or up/down) ->
    opaque, drawn colour; for opaque pixels 2 px away (2-3 px slits) only where the colour is clearly not the
    background's. The silhouette's own soft edge has opaque pixels on one side only and stays as it is."""
    x0, y0, x1, y1 = box
    a = alpha[y0:y1, x0:x1]
    op = a >= 0.98
    both = {}
    for d in (1, 2):
        both[d] = np.zeros_like(op)
        for dx, dy in ((d, 0), (0, d)):
            fwd = np.zeros_like(op)
            bwd = np.zeros_like(op)
            fwd[dy:, dx:] = op[:op.shape[0] - dy, :op.shape[1] - dx]
            bwd[:op.shape[0] - dy, :op.shape[1] - dx] = op[dy:, dx:]
            both[d] |= fwd & bwd
    Ib = I[y0:y1, x0:x1]
    B = np.median(Ib[a == 0], axis=0)
    m = ~op & (both[1] | (both[2] & (np.linalg.norm(Ib - B, axis=2) > bg_d)))
    a[m] = 1.0
    C[y0:y1, x0:x1][m] = Ib[m]
    return int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upscaled")
    ap.add_argument("cutout")
    ap.add_argument("out")
    ap.add_argument("--pad-top", type=int, default=240)
    ap.add_argument("--pad-side", type=int, default=120)
    a = ap.parse_args()
    I = np.asarray(Image.open(a.upscaled).convert("RGB"), np.float32) / 255.0
    cut = np.asarray(Image.open(a.cutout).convert("RGBA"), np.float32) / 255.0
    H, W = I.shape[:2]
    core = np.s_[a.pad_top:a.pad_top + H, a.pad_side:a.pad_side + W]
    alpha, C = finish(cut[core][..., 3], cut[core][..., :3], I, TOUCH)
    n_slit = 0
    for _ in range(4):                    # a closed pixel can enclose its neighbour: until nothing changes
        n = close_slits(alpha, C, I, SLIT_BOX)
        n_slit += n
        if n == 0:
            break
    print("strap slits closed px", n_slit)
    out = cut.copy()
    out[core][..., :3] = C
    out[core][..., 3] = alpha
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(a.out)
    d = np.abs(out[..., 3] - cut[..., 3]) > 1 / 255
    print("touch-up: alpha changed px", int(d.sum()), "saved", a.out)


if __name__ == "__main__":
    main()
