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
BG_LOWER = (199, 201, 240)          # the flat background of the upscaled lower body (source/05's)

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
    # the long crescent between the thin outer strand's inner line and the lock's outline is background (the
    # same colour as the background around the figure, in the source as well): see-through from where the
    # two lines part (row 2096) to where they meet again (row 2363), its edges 1.5 px past the strand's
    # line and 1 px past the lock's (both thin; the lock's is light and 1-2 px wide, so 2 px past it left
    # a light rim of background colour) (the bust cut-out's slit stopped 22 rows short at the top and left
    # a band of background colour on the strand's side and a few half-transparent specks on the lock's side)
    ("slit", [(264.0, 2094), (255.7, 2096), (247.0, 2100), (240.2, 2104), (233.9, 2108), (227.2, 2112), (221.1, 2116),
              (215.3, 2120), (209.8, 2124), (204.1, 2128), (191.1, 2138), (183.1, 2146), (175.7, 2154), (169.2, 2162),
              (164.0, 2170), (159.5, 2178), (156.2, 2186), (154.1, 2194), (152.4, 2202), (151.4, 2210), (150.9, 2218),
              (150.5, 2226), (150.5, 2234), (151.1, 2242), (152.1, 2250), (153.8, 2258), (155.9, 2266), (158.4, 2274),
              (161.4, 2282), (165.3, 2290), (169.6, 2298), (174.5, 2306), (180.2, 2314), (187.0, 2322), (194.8, 2330),
              (204.2, 2338), (209.4, 2342), (214.0, 2346), (218.3, 2350), (223.4, 2354), (226.9, 2356), (231.1, 2358),
              (235.9, 2360), (241.4, 2362), (250.5, 2364)],
             [(264.0, 2094), (262.3, 2096), (260.4, 2098), (258.5, 2100), (256.6, 2102), (254.8, 2104), (253.0, 2106),
              (251.2, 2108), (249.4, 2110), (247.6, 2112), (245.7, 2114), (243.8, 2116), (242.0, 2118), (240.1, 2120),
              (236.7, 2124), (233.2, 2128), (225.0, 2138), (219.0, 2146), (213.6, 2154), (208.6, 2162), (203.6, 2170),
              (199.1, 2178), (195.1, 2186), (191.9, 2194), (189.2, 2202), (187.0, 2210), (185.3, 2218), (183.7, 2226),
              (182.3, 2234), (181.8, 2242), (182.0, 2250), (183.1, 2258), (184.8, 2266), (186.7, 2274), (188.9, 2282),
              (191.4, 2290), (195.0, 2298), (199.2, 2306), (203.9, 2314), (209.2, 2322), (215.4, 2330), (222.4, 2338),
              (226.2, 2342), (230.4, 2346), (234.8, 2350), (239.2, 2354), (243.8, 2358), (248.3, 2362), (250.5, 2364)],
     1.5, 1.0),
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
    # --- ankles ---
    # the ankle bows' inner tails hang beside the leg with a 6-15 px strip of background between them, from
    # the ankle frill's lower outline down to where the matte opened the gap (row ~7080): the matte kept it
    # opaque in the background colour (a pale blue strip beside the ribbon) -> keyed out between the
    # tail's outline and the leg's (right leg in the picture's left half, then the left leg)
    ("key", [(1155.7, 6927.0), (1160.0, 6927.5), (1164.0, 6927.5), (1168.0, 6927.6), (1171.0, 6928.5), (1173.0, 6930.0),
             (1174.3, 6932.0), (1174.1, 6940.0), (1174.1, 6946.0), (1172.7, 6952.0), (1171.2, 6958.0), (1169.9, 6964.0),
             (1169.1, 6970.0), (1168.4, 6976.0), (1167.5, 6982.0), (1166.4, 6988.0), (1165.4, 6994.0), (1164.8, 7000.0),
             (1162.5, 7006.0), (1162.9, 7012.0), (1162.8, 7018.0), (1162.4, 7024.0), (1161.8, 7030.0), (1161.0, 7036.0),
             (1160.3, 7042.0), (1159.6, 7048.0), (1158.7, 7054.0), (1157.8, 7060.0), (1157.1, 7066.0), (1156.7, 7072.0),
             (1156.1, 7078.0), (1155.6, 7084.0), (1140.6, 7084.0), (1142.1, 7078.0), (1143.5, 7072.0), (1144.8, 7066.0),
             (1145.9, 7060.0), (1146.9, 7054.0), (1147.9, 7048.0), (1148.9, 7042.0), (1149.6, 7036.0), (1149.9, 7030.0),
             (1150.3, 7024.0), (1150.8, 7018.0), (1151.3, 7012.0), (1152.0, 7006.0), (1152.8, 7000.0), (1153.1, 6994.0),
             (1153.4, 6988.0), (1153.6, 6982.0), (1153.9, 6976.0), (1154.7, 6970.0), (1155.8, 6964.0), (1156.6, 6958.0),
             (1156.9, 6952.0), (1157.6, 6946.0), (1158.5, 6940.0), (1158.6, 6936.0), (1157.6, 6934.0), (1155.8, 6930.0)],
     BG_LOWER, 0.2),
    ("key", [(1726.0, 6928.5), (1732.0, 6928.0), (1736.0, 6928.0), (1739.5, 6929.0), (1739.5, 6936.0), (1740.4, 6938.0),
             (1740.5, 6940.0), (1740.9, 6942.0), (1741.1, 6944.0), (1741.3, 6946.0), (1741.9, 6952.0), (1742.4, 6958.0),
             (1743.3, 6964.0), (1744.3, 6970.0), (1745.1, 6976.0), (1745.4, 6982.0), (1745.8, 6988.0), (1746.1, 6994.0),
             (1746.8, 7000.0), (1747.3, 7006.0), (1747.8, 7012.0), (1748.3, 7018.0), (1748.9, 7024.0), (1749.2, 7030.0),
             (1749.5, 7036.0), (1750.2, 7042.0), (1751.1, 7048.0), (1752.0, 7054.0), (1753.0, 7060.0), (1741.1, 7060.0),
             (1740.4, 7054.0), (1739.7, 7048.0), (1738.9, 7042.0), (1738.1, 7036.0), (1737.3, 7030.0), (1736.7, 7024.0),
             (1736.0, 7018.0), (1736.1, 7012.0), (1736.3, 7006.0), (1734.6, 7000.0), (1733.5, 6994.0), (1732.7, 6988.0),
             (1730.5, 6982.0), (1730.1, 6976.0), (1729.8, 6970.0), (1729.4, 6964.0), (1728.1, 6958.0), (1726.7, 6952.0),
             (1725.0, 6946.0), (1724.5, 6944.0), (1724.0, 6942.0), (1723.6, 6940.0), (1723.2, 6938.0), (1723.0, 6936.0),
             (1724.0, 6934.0), (1725.6, 6932.0)],
     BG_LOWER, 0.2),
    # ... and the narrow tip of the V between each bow's two tails (apex at row ~6963), above where it opens.
    # The polygons follow the dark outlines, so only the outlines' own soft edges and the upscaler's faint
    # light band under the frill's outline are inside with the background: colours up to 0.2 from the
    # background's count as background (at 0.12 that band was left half opaque, with holes); the soft edges
    # are unmixed against their lines (kept as they were, they were a light rim on a dark background), the
    # band under the frill's outline, too faint for a line, goes
    ("key", [(1128.0, 6963.0), (1130.0, 6965.0), (1127.5, 6970.0), (1125.0, 6975.0), (1122.5, 6980.0), (1118.5, 6985.0),
             (1116.5, 6990.0), (1113.5, 6995.0), (1111.5, 7000.0), (1109.5, 7004.0), (1108.0, 7006.0), (1098.0, 7006.0),
             (1099.0, 7004.0), (1101.5, 7000.0), (1105.0, 6995.0), (1108.5, 6990.0), (1111.0, 6985.0), (1116.5, 6980.0),
             (1119.5, 6975.0), (1122.5, 6970.0), (1125.0, 6965.0)],
     BG_LOWER, 0.2),
    ("key", [(1771.0, 6963.0), (1774.0, 6965.0), (1777.5, 6970.0), (1780.5, 6975.0), (1783.5, 6980.0), (1787.0, 6985.0),
             (1790.5, 6990.0), (1794.5, 6995.0), (1798.0, 7000.0), (1800.5, 7005.0), (1790.0, 7005.0), (1787.0, 7000.0),
             (1786.0, 6995.0), (1782.0, 6990.0), (1780.0, 6985.0), (1777.0, 6980.0), (1775.0, 6975.0), (1772.0, 6970.0),
             (1770.0, 6965.0)],
     BG_LOWER, 0.2),
    # smaller unopened tips of open background gaps around the ankles, found inside a box (background-like
    # colours joined to the open background): the V between each bow's two outer loops, where the bow's
    # upper loop meets the frill, where the frill's top meets the leg, and the light rim along both legs'
    # inner outlines (between the legs, beside the straps)
    ("key", (1082, 6908, 1115, 6932), BG_LOWER, 0.2),
    ("key", (1792, 6912, 1825, 6938), BG_LOWER, 0.2),
    ("key", (1136, 6812, 1166, 6842), BG_LOWER, 0.2),
    ("key", (1735, 6812, 1765, 6842), BG_LOWER, 0.2),
    ("key", (1170, 6748, 1200, 6780), BG_LOWER, 0.2),
    ("key", (1702, 6748, 1732, 6780), BG_LOWER, 0.2),
    ("key", (1360, 6932, 1385, 7062), BG_LOWER, 0.2),
    ("key", (1515, 6932, 1540, 7062), BG_LOWER, 0.2),
    # ... and where the strips and V tips above go on as gaps the matte had opened, so their edges match
    ("key", (1133, 7078, 1163, 7130), BG_LOWER, 0.2),
    ("key", (1733, 7054, 1763, 7110), BG_LOWER, 0.2),
    ("key", (1090, 6998, 1114, 7030), BG_LOWER, 0.2),
    ("key", (1784, 6998, 1808, 7030), BG_LOWER, 0.2),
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
