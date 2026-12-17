"""Step 2: background removal for a flat-colour background.

ISNet anime-seg gives the coarse matte; the background is grown from a per-pixel
background colour field up to the line art; inside an edge band the alpha is
re-solved by colour unmixing against the nearest strong neighbour (the outline)
and the background tint is removed from edge pixels (decontamination).

usage: python3 cutout.py UPSCALED.png ISNET.onnx OUT_CUTOUT.png [--sheer SHEER.png] [--pad-top 240 --pad-side 120]
"""
import argparse
import os
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image


def isnet_mask(rgb: np.ndarray, model: str) -> np.ndarray:
    H, W, _ = rgb.shape
    s = 1024 / max(H, W)
    h, w = int(round(H * s)), int(round(W * s))
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    inp = np.zeros((1024, 1024, 3), np.float32)
    ph, pw = (1024 - h) // 2, (1024 - w) // 2
    inp[ph:ph + h, pw:pw + w] = small
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    m = sess.run(None, {"img": inp.transpose(2, 0, 1)[None]})[0][0, 0][ph:ph + h, pw:pw + w]
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def isnet_mask_tall(rgb: np.ndarray, model: str, fade=(3700, 3760)) -> np.ndarray:
    """A full-body frame is much taller than the 3:4 bust frame the hand-tuned rules were made
    on. ISNet sees a whole image at 1024 px, so run it on 3:4 windows at the bust frame's scale:
    the top one is the bust frame, the next starts just above `fade` (or is the bottom one), and
    if the frame is taller still, a last one ends at the bottom. Neighbouring windows are
    cross-faded over `fade` rows, then over 60 rows in the middle of their overlap."""
    H, W, _ = rgb.shape
    win = int(round(W * 4 / 3))
    if H <= win:
        return isnet_mask(rgb, model)
    starts = [0, min(fade[0] - 60, H - win)]
    if starts[-1] + win < H:
        starts.append(H - win)
    assert starts[1] <= fade[0] and fade[1] <= win, "fade rows outside the first two windows"
    m = isnet_mask(rgb[:win], model)
    m = np.concatenate([m, np.zeros((H - win, W), np.float32)])
    for j in range(1, len(starts)):
        s0 = starts[j]
        if j == 1:
            f0, f1 = fade
        else:
            mid = (s0 + starts[j - 1] + win) // 2
            f0, f1 = mid - 30, mid + 30
        win_m = isnet_mask(rgb[s0:s0 + win], model)
        t = np.clip((np.arange(s0, s0 + win) - f0 + 0.5) / (f1 - f0), 0, 1)[:, None]
        m[s0:s0 + win] = m[s0:s0 + win] * (1 - t) + win_m * t
    return m


def bg_field(I: np.ndarray, known: np.ndarray, step: int = 8) -> np.ndarray:
    """Smooth per-pixel background colour from known background pixels (push-pull at 1/step)."""
    H, W, _ = I.shape
    small = cv2.resize(I, (W // step, H // step), interpolation=cv2.INTER_AREA)
    w = (cv2.resize(known.astype(np.float32), (W // step, H // step), interpolation=cv2.INTER_AREA) > 0.99)
    c, wt = small * w[..., None], w.astype(np.float32)
    pyr = [(c, wt)]
    while max(c.shape[:2]) > 1:
        h, wd = c.shape[:2]
        c = cv2.resize(c, ((wd + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA) * 4
        wt = cv2.resize(wt, ((wd + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA) * 4
        pyr.append((c, wt))
    c, wt = pyr[-1]
    est = np.where((wt > 1e-6)[..., None], c / np.maximum(wt, 1e-6)[..., None], small[w].mean(0))
    for c, wt in reversed(pyr[:-1]):
        up = cv2.resize(est, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        k = np.clip(wt, 0, 1)[..., None]
        est = c / np.maximum(wt, 1e-6)[..., None] * k + up * (1 - k)
    est = cv2.GaussianBlur(est.astype(np.float32), (0, 0), 4)
    return cv2.resize(est, (W, H), interpolation=cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upscaled")
    ap.add_argument("isnet")
    ap.add_argument("out")
    ap.add_argument("--pad-top", type=int, default=240)
    ap.add_argument("--pad-side", type=int, default=120)
    ap.add_argument("--save-debug", default=None)
    ap.add_argument("--sheer", default=None, help="mask PNG of sheer garments (background shows through)")
    a = ap.parse_args()

    I = np.asarray(Image.open(a.upscaled).convert("RGB"), np.float32) / 255.0
    m = isnet_mask_tall(I, a.isnet)
    sheer = None
    if a.sheer and os.path.exists(a.sheer):
        sheer = np.asarray(Image.open(a.sheer)) > 127
    bgmask, B, dist = hard_background(I, m, sheer)
    alpha, C = soft_edge(I, bgmask, B, dist, sheer)
    C = retouch(C, I, RETOUCH)
    alpha, C = finish(alpha, C, I, FINISH)

    H, W = alpha.shape
    out = np.zeros((H + a.pad_top, W + 2 * a.pad_side, 4), np.float32)
    out[a.pad_top:, a.pad_side:a.pad_side + W, :3] = C
    out[a.pad_top:, a.pad_side:a.pad_side + W, 3] = alpha
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(a.out)
    print("saved", a.out, out.shape[1], "x", out.shape[0])
    if a.save_debug:
        np.savez_compressed(a.save_debug, isnet=m.astype(np.float16), alpha=alpha.astype(np.float16),
                            B=B[::8, ::8].astype(np.float16))


# Upscale artefacts: marks that are a faint smudge in the 960x1280 source but that the
# upscaler drew as hard dark lines (upscaled-frame boxes x0, y0, x1, y1).
# An optional 5th item is a line segment ((xa, ya), (xb, yb)) to keep: pixels within 1.2 px of it
# (in x) are left alone, e.g. the outline a mark hangs from.
RETOUCH = [
    # fold mark hanging from the sleeve edge above the right cuff, up to the edge line
    (2604, 3046, 2614, 3072, ((2611.5, 3043), (2601.5, 3053))),
]


# Hand finishing of edges the rules leave torn (upscaled frame), where a filled strand's side line
# ends in a step or ragged teeth:
#   ("edge", (xa, ya), (xb, yb), side, deg): a near-vertical edge of a solid lock. (xa, ya)-(xb, yb)
#     is a guide line inside the lock; on each row the edge is found by walking from it towards
#     `side` (-1 left, +1 right) to the first pixel with alpha < 0.5. A polynomial of degree `deg`
#     in y is fitted to those edge points and the edge is redrawn on it (anti-aliased): dents
#     are filled with the drawn colour, teeth sticking out (<= 4 px) are cleared.
#   ("taper", ya, yb, base, side[, "set"]): a strand running along a line ends bluntly. `base` is 3
#     points (x, y) on the outer edge of that line; the strand's width past it, measured on row ya,
#     shrinks along a cosine to nothing at row yb (yb may be above ya). Only cuts unless "set",
#     which also fills the wedge (drawn colour) so a band starts without a ledge.
#   ("fill", seed, box): a hole enclosed by hair or cloth (the alpha < 0.5 region at `seed`, which must not
#     reach the border of `box`) is filled with the drawn colour, its anti-aliased rim included.
#   ("gap", left, right[, depth[, sub[, back]]]): a background gap between two strands, each side given as
#     (x, y) points of its edge (x = last hair pixel + 0.5 + the part of the next pixel the line covers,
#     joined by straight lines between the points; either list may be empty).
#     Where both sides are given the gap between them is cleared, elsewhere 5 px past the one edge;
#     on the hair side the pixels back to the first opaque one (<= `back` px, default 8), and at least
#     `depth` px, get the drawn colour. `sub` > 1 averages the coverage over that many sub-rows, for
#     edges that run at a shallow angle.
#   ("clear", polygon): the polygon becomes transparent (anti-aliased, 4x supersampled).
#   ("paint", polygon): the polygon becomes hair in the drawn colour (anti-aliased; only ever raises alpha).
#   ("trace", guide, side, k, w): a gap's edge re-cut along the dark outline it lies against. On each row
#     between the first and last guide point the outline's centre is found (the local minimum of the
#     lightness nearest to the guide polyline, within 4 px and at least 0.03 below the lightest pixel
#     there, to a tenth of a pixel), smoothed down the rows, and the edge is
#     put `k` px past it towards `side` (+1: the gap is to the right). From the centre to `w` px past the
#     edge the pixels get the coverage of that edge: hair is filled back with the drawn colour, the
#     gap cleared, so the strand keeps the same width along the whole line. The half-covered edge pixel
#     takes the colour of its neighbour on the line's side (no light rim of background colour).
#   ("key", polygon or box, background_rgb, t1): a pocket of the flat background enclosed by the figure and
#     too narrow for the matte (kept opaque in the background colour). The polygon is drawn along the dark
#     outlines around the pocket; given a box (x0, y0, x1, y1) instead, the pocket is found: colours below
#     0.75 t1 from the background's joined to the open background, with the upscaler's lone lighter specks
#     inside it and the light pixels right beside it, plus 2 px around for the outlines' soft edges. In it:
#     a colour at least t1 from the background's is figure and stays, unless it sits on the pocket's side
#     of a line and has under 0.6 of the line's contrast (then it is that line's soft edge). The soft
#     edges and the pocket's own pixels are unmixed against the most figure-like pixel within 2 px (for
#     the pocket's pixels only if that is a clear line, 2 t1 or more from the background): alpha = the
#     projection of the colour on the line's colour minus the background (below 0.08 none), colour = the
#     line's. Further from a line, or next to a faint smudge only, it is background (no grey specks from
#     the upscaler's ringing). Fully inside, this replaces what the matte had left there (it half opened
#     some pockets, leaving light half-opaque pixels); at the polygon's edge and for the figure alpha is
#     only lowered. Bits left apart from the figure go.
#   ("slit", left_guide, right_guide, k[, k_right]): a see-through gap between two outlines that part and meet again
#     (a crescent of background inside the hair). Both outlines' centres are found as for "trace"; the gap
#     runs from `k` px past the left one's centre to `k` px short of the right one's, `k` taken across the
#     line (so wider along a row where the line runs at a slant), on 4 sub-rows. From each centre to its
#     edge the pixels are hair in the drawn colour, the half-covered edge pixel takes its outline's colour,
#     and where the two edges cross (the tips) there is no gap.
FINISH = [
    # moon-pin strand: the long gap between it and the lock inside it had a background-coloured blob in its
    # top corner, a ragged inner edge on the thin strand (half-transparent light pixels, a notch, a kink)
    # and a flat bottom -> one gap from corner to corner, its left side on the inner lock's outline, its
    # right side on the thin strand's outline at the top and its smoothed edge below, both ends pointed
    ("gap", [(1821.0, 369.5), (1819.8, 370.5), (1819.2, 372), (1819.4, 373.5), (1820.0, 375), (1820.9, 376),
             (1821.9, 377), (1822.5, 378), (1824.0, 381), (1825.8, 384), (1827.8, 387), (1829.9, 390),
             (1831.8, 393), (1833.6, 396), (1835.5, 399), (1837.3, 402), (1839.1, 405), (1840.8, 408),
             (1842.6, 411), (1844.4, 414), (1846.2, 417), (1848.0, 420), (1849.8, 423), (1851.5, 426),
             (1853.2, 429), (1854.7, 432), (1856.3, 435), (1857.8, 438), (1859.3, 441), (1860.7, 444),
             (1862.2, 447), (1863.5, 450), (1864.8, 453), (1866.1, 456), (1867.4, 459), (1868.8, 462),
             (1870.0, 465), (1871.4, 468), (1872.9, 471), (1874.4, 474), (1875.7, 477), (1877.1, 480),
             (1878.4, 483), (1879.7, 486), (1881.1, 489), (1882.4, 492), (1883.6, 495), (1884.8, 498),
             (1885.9, 501), (1887.1, 504), (1888.4, 507), (1889.6, 510), (1890.9, 513), (1892.7, 516),
             (1894.9, 519), (1897.1, 522), (1899.5, 525), (1901.9, 528), (1904.5, 531), (1907.4, 534),
             (1910.5, 537), (1914.9, 541), (1916.0, 542), (1917.0, 543), (1918.0, 544), (1919.3, 545),
             (1921.6, 546), (1924.3, 547), (1926.8, 548), (1929.0, 549), (1930.6, 549.8)],
            [(1821.0, 369.5), (1822.5, 370), (1824.2, 371), (1825.5, 372), (1827.7, 374), (1830.0, 376),
             (1831.9, 378), (1834.1, 380), (1835.5, 382), (1836.9, 384), (1839.8, 387), (1843.6, 390),
             (1847.2, 393), (1850.9, 396), (1854.0, 399), (1857.0, 402), (1859.9, 405), (1862.7, 408),
             (1865.4, 411), (1868.0, 414), (1870.5, 417), (1872.8, 420), (1875.0, 423), (1876.9, 426),
             (1878.7, 429), (1880.3, 432), (1881.7, 435), (1882.9, 438), (1884.1, 441), (1885.2, 444),
             (1886.3, 447), (1887.4, 450), (1888.6, 453), (1889.8, 456), (1891.1, 459), (1892.4, 462),
             (1893.7, 465), (1895.0, 468), (1896.3, 471), (1897.7, 474), (1899.1, 477), (1900.6, 480),
             (1902.2, 483), (1904.0, 486), (1905.8, 489), (1907.8, 492), (1909.8, 495), (1911.8, 498),
             (1913.8, 501), (1915.7, 504), (1917.6, 507), (1919.3, 510), (1920.9, 513), (1922.4, 516),
             (1923.7, 519), (1924.8, 522), (1925.7, 525), (1926.5, 528), (1927.1, 531), (1927.6, 534),
             (1928.0, 537), (1928.6, 540), (1929.2, 543), (1929.8, 546), (1930.3, 548), (1930.6, 549.8)], 0, 4),
    # V-shaped gap over the right shoulder: both side lines redrawn on the drawn outlines from where they
    # meet (its tip was filled with background colour, the thin strand on the left had lost its right
    # half and outline, the strand on the right its outline); the thin strand's right side fades out
    # into its left line at the bottom, the right edge runs into the soft edge further down
    ("gap", [(2286.9, 1579), (2287.5, 1583), (2288.1, 1587), (2288.8, 1591), (2289.5, 1595), (2290.3, 1599),
             (2291.0, 1603), (2291.7, 1607), (2292.4, 1611), (2293.1, 1615), (2293.6, 1619), (2293.7, 1622),
             (2293.7, 1625), (2293.4, 1628), (2292.9, 1631), (2292.2, 1634), (2291.4, 1637), (2290.5, 1640),
             (2289.7, 1643), (2289.1, 1646), (2288.5, 1649), (2288.2, 1652), (2288.4, 1657), (2288.7, 1660),
             (2288.9, 1663), (2288.9, 1666), (2288.8, 1669), (2289.0, 1672), (2289.6, 1674)],
            [(2287.1, 1579), (2289.1, 1583), (2291.2, 1587), (2293.4, 1591), (2295.5, 1595), (2297.6, 1599),
             (2299.7, 1603), (2301.6, 1607), (2303.5, 1611), (2305.2, 1615), (2306.9, 1619), (2308.5, 1623),
             (2310.1, 1627), (2311.6, 1631), (2313.2, 1635), (2314.7, 1639), (2316.2, 1643), (2317.7, 1647),
             (2319.2, 1651), (2320.7, 1655), (2322.0, 1659), (2323.2, 1663), (2324.2, 1667), (2324.9, 1671),
             (2325.0, 1676)], 6, 4),
    # the same thin strand further down: its tip narrows along a long cosine into the drawn line it
    # ends in (it had stopped in a step), the line keeps its measured width down to the lock below
    # (it had thinned to 1 px), and the background-coloured blob in the corner where it meets that
    # lock's outline is cleared
    # (left of the line everything back to the background is cleared, nothing is filled back)
    ("gap", [(2271.5, 1612), (2271.5, 1655.4), (2255.6, 1655.6), (2256.0, 1656), (2257.6, 1657), (2259.5, 1658),
             (2261.3, 1659), (2263.0, 1660), (2265.0, 1661), (2266.1, 1662), (2267.7, 1663), (2269.4, 1664),
             (2272.5, 1666), (2275.7, 1668), (2278.9, 1670), (2280.6, 1671), (2282.3, 1672), (2283.2, 1672.6)],
            [(2283.9, 1612), (2284.5, 1615), (2285.0, 1618), (2285.2, 1621), (2285.4, 1624), (2285.6, 1627),
             (2285.8, 1630), (2285.9, 1633), (2285.9, 1636), (2286.0, 1639), (2286.0, 1642), (2286.0, 1645), (2286.0, 1648), (2286.0, 1651),
             (2286.1, 1654), (2286.0, 1657), (2285.7, 1660), (2285.2, 1663), (2284.4, 1666), (2283.7, 1669),
             (2283.4, 1671), (2283.2, 1672.6)], 0, 4, 0),
    # strand above the right shoulder: taper its blunt end into the outline instead of a square cut
    ("taper", 1356, 1406, [(2104, 1360), (2127, 1384), (2150, 1405)], 1),
    # lower-right strand tip: its right edge runs along the highlight and then onto the outer outline
    # that starts beside it (it had been cut off there)
    ("gap", [(2721.9, 2206), (2723.6, 2210), (2725.1, 2214), (2726.8, 2218), (2729.0, 2222), (2731.4, 2226),
             (2733.4, 2230), (2734.8, 2234), (2735.9, 2238), (2736.7, 2242), (2737.4, 2246), (2738.1, 2250),
             (2738.8, 2254), (2739.4, 2258), (2739.9, 2262), (2740.4, 2266), (2740.8, 2270), (2741.1, 2274)],
            [], 6),
    # lower right: the gap between two locks stopped in a round end -> smooth left side, then both sides
    # on the drawn outlines down to the point where the diagonal and the vertical outline meet
    ("gap", [(2722.4, 2522), (2727.2, 2526), (2731.2, 2530), (2734.8, 2534), (2738.2, 2538), (2741.4, 2542),
             (2744.7, 2546), (2748.0, 2550), (2751.3, 2554), (2754.7, 2558), (2758.0, 2562), (2761.3, 2566),
             (2764.3, 2570), (2767.2, 2574), (2769.8, 2578), (2772.3, 2582), (2774.5, 2586), (2776.7, 2590),
             (2779.1, 2594), (2781.2, 2597)],
            [(2775.3, 2540), (2776.3, 2544), (2777.3, 2548), (2778.1, 2552), (2778.8, 2556), (2779.4, 2560),
             (2780.0, 2564), (2780.5, 2568), (2780.9, 2572), (2781.3, 2576), (2781.6, 2580), (2781.7, 2584),
             (2781.7, 2588), (2781.5, 2592), (2781.0, 2596), (2780.8, 2597)]),
    # left curl: the inside of the see-through lock is background colour -> fill it like other such locks,
    # and redraw the tip of the outside gap beside it between the two outlines
    ("fill", (215, 2370), (185, 2335, 265, 2400)),
    ("gap", [(198.6, 2330), (201.8, 2333), (204.6, 2336), (207.6, 2339), (211.8, 2342), (215.7, 2345), (218.6, 2348),
             (222.0, 2351), (225.8, 2354), (231.2, 2357), (236.0, 2359), (238.5, 2360), (241.4, 2361), (245.5, 2362)],
            [(212.0, 2330), (214.7, 2333), (218.0, 2336), (221.7, 2339), (224.9, 2342), (228.0, 2345), (231.2, 2348),
             (234.4, 2351), (237.6, 2354), (240.8, 2357), (244.3, 2360), (244.9, 2361), (245.5, 2362)]),
    # right shoulder, outer thin strand over the long lock: a faint see-through shade between the two had
    # been kept in lumps (an opaque wedge with a round hole, half-transparent blobs on the thin strand's
    # inner side) -> one gap from the point where the two strands part, its left side on the long lock's
    # outline and its right side on the thin strand's inner edge (where the shade fades to background)
    ("gap", [(2369.0, 1728.5), (2368.0, 1729.5), (2366.9, 1731), (2366.4, 1733), (2366.7, 1735), (2367.6, 1737),
             (2369.5, 1739), (2372.0, 1741), (2375.0, 1743), (2377.9, 1745), (2381.6, 1748), (2386.4, 1751),
             (2391.1, 1754), (2395.7, 1757), (2400.2, 1760), (2404.4, 1763), (2408.4, 1766), (2412.2, 1769),
             (2415.8, 1772), (2419.3, 1775), (2422.8, 1778), (2426.4, 1781), (2430.1, 1784), (2433.8, 1787),
             (2437.4, 1790), (2440.8, 1793), (2444.0, 1796), (2447.0, 1799), (2449.8, 1802), (2452.3, 1805),
             (2454.7, 1808), (2457.0, 1811), (2459.1, 1814), (2461.0, 1817), (2462.8, 1820), (2464.4, 1823),
             (2465.9, 1826), (2467.3, 1829), (2468.7, 1832), (2469.9, 1835), (2471.0, 1838), (2472.1, 1841),
             (2473.1, 1844), (2474.0, 1847), (2474.8, 1850), (2475.6, 1853), (2476.3, 1856), (2476.9, 1859),
             (2477.5, 1862), (2478.0, 1865), (2478.5, 1868), (2478.9, 1871), (2479.2, 1874), (2479.5, 1877),
             (2479.7, 1880), (2479.9, 1883), (2480.0, 1886), (2480.2, 1889), (2480.4, 1892), (2480.7, 1895),
             (2481.1, 1898), (2481.7, 1901), (2482.4, 1904), (2483.4, 1907), (2484.4, 1910), (2485.4, 1913),
             (2486.4, 1916), (2487.3, 1919), (2488.0, 1922), (2488.4, 1925)],
            [(2369.0, 1728.5), (2372.0, 1729), (2374.8, 1730), (2378.0, 1731), (2380.4, 1732), (2382.8, 1733),
             (2387.2, 1735), (2392.6, 1738), (2398.2, 1741), (2403.8, 1744), (2409.4, 1747), (2414.9, 1750),
             (2420.2, 1753), (2425.3, 1756), (2430.1, 1759), (2434.4, 1762), (2438.5, 1765), (2442.5, 1768),
             (2446.4, 1771), (2450.3, 1774), (2454.5, 1777), (2458.8, 1780), (2463.3, 1783), (2468.1, 1786),
             (2473.0, 1789), (2477.9, 1792), (2482.5, 1795), (2486.8, 1798), (2490.7, 1801), (2494.2, 1804),
             (2497.3, 1807), (2500.0, 1810), (2502.3, 1813), (2504.3, 1816), (2506.1, 1819), (2507.6, 1822),
             (2509.1, 1825), (2510.5, 1828), (2511.8, 1831), (2513.2, 1834), (2514.6, 1837), (2516.0, 1840),
             (2517.4, 1843), (2518.7, 1846), (2520.1, 1849), (2521.5, 1852), (2522.8, 1855), (2524.1, 1858),
             (2525.3, 1861), (2526.5, 1864), (2527.6, 1867), (2528.7, 1870), (2529.7, 1873), (2530.7, 1876),
             (2531.5, 1879), (2532.3, 1882), (2532.9, 1885), (2533.6, 1888), (2534.1, 1891), (2534.6, 1894),
             (2535.1, 1897), (2535.6, 1900), (2536.0, 1903), (2536.5, 1906), (2536.9, 1909), (2537.4, 1912),
             (2537.8, 1915), (2538.4, 1918), (2538.9, 1921), (2539.5, 1924)], 4, 4),
    # the same thin strand's outer outline had been cut off past a background-coloured pixel beside the
    # highlight (a notch in its upper edge) -> edge back on the outline's outer side
    ("gap", [(2387.6, 1720), (2392.1, 1722), (2396.4, 1724), (2400.6, 1726), (2404.8, 1728), (2408.8, 1730),
             (2412.7, 1732), (2416.6, 1734), (2420.3, 1736), (2424.0, 1738), (2427.5, 1740), (2430.9, 1742),
             (2434.3, 1744), (2437.5, 1746), (2440.6, 1748), (2443.6, 1750), (2446.5, 1752), (2449.3, 1754),
             (2452.0, 1756), (2454.6, 1758), (2456.6, 1760)], [], 0, 4),
    # full-body frame, right side of the long train: a see-through pocket of the sheer train that ISNet
    # calls background would leave the fold beside it hanging as a loose strip -> a closed pocket there is
    # cloth (skipped when there is none)
    ("fill", (2250, 4650), (2100, 3880, 2380, 5330)),
]


def line_centres(I, guide, ox=0, oy=0):
    """Subpixel centre of a dark outline, row by row, near a guide polyline [(x, y), ...]: the darkest
    local minimum of the (slightly blurred) brightness within 4 px of the guide, refined by a parabola,
    smoothed along the line (Gaussian, sigma 3 rows). Returns (rows, centres) or None (off the frame,
    or the line was not found)."""
    H, W = I.shape[:2]
    g = np.array(sorted(guide, key=lambda q: q[1]), np.float64) - (ox, oy)
    ys = np.arange(int(np.ceil(g[0, 1])), int(np.floor(g[-1, 1])) + 1)
    if ys[0] < 0 or ys[-1] >= H:
        return None
    gx = np.interp(ys, g[:, 1], g[:, 0])
    x0, x1 = max(int(gx.min()) - 8, 1), min(int(gx.max()) + 9, W - 1)
    Lb = cv2.GaussianBlur(np.ascontiguousarray(I[ys[0]:ys[-1] + 1, x0 - 1:x1 + 1].mean(2)), (0, 0), 0.8)
    cx = np.full(len(ys), np.nan)
    for j, x in enumerate(gx):
        row = Lb[j]
        win = range(int(round(x)) - 4, int(round(x)) + 5)
        top = max(row[c - x0 + 1] for c in win)
        cand = [c for c in win if row[c - x0 + 1] <= row[c - x0] and row[c - x0 + 1] <= row[c - x0 + 2]
                and row[c - x0 + 1] < top - 0.03]
        if not cand:
            continue
        c = min(cand, key=lambda c: (abs(c - x), row[c - x0 + 1]))
        a, b, d = row[c - x0], row[c - x0 + 1], row[c - x0 + 2]
        cx[j] = c + (0.5 * (a - d) / (a - 2 * b + d) if a - 2 * b + d > 1e-6 else 0)
    ok = ~np.isnan(cx)
    if ok.sum() < 2:
        return None
    cx = np.interp(ys, ys[ok], cx[ok])
    r = 9                                 # Gaussian, sigma 3 rows; ends extended as straight lines
    ext = np.concatenate([2 * cx[0] - cx[r:0:-1], cx, 2 * cx[-1] - cx[-2:-r - 2:-1]])
    ker = np.exp(-0.5 * (np.arange(-r, r + 1) / 3.0) ** 2)
    return ys, np.convolve(ext, ker / ker.sum(), "valid")


def finish(alpha, C, I, ops, ss=4, ox=0, oy=0, reach=14, tooth=4):
    alpha, C = alpha.copy(), C.copy()
    H, W = alpha.shape
    touched = np.zeros((H, W), bool)
    for op in ops:
        if op[0] == "edge":
            _, (xa, ya), (xb, yb), side, deg = op
            xa, xb, ya, yb = xa - ox, xb - ox, ya - oy, yb - oy
            if not (0 <= ya and yb < H):
                continue
            ys = np.arange(ya, yb + 1)
            xg = np.round(xa + (xb - xa) * (ys - ya) / (yb - ya)).astype(int)
            xe = []
            for y, x in zip(ys, xg):
                k = 0
                while k < reach and 0 <= x + side * (k + 1) < W and alpha[y, x + side * (k + 1)] >= 0.5:
                    k += 1
                xe.append(x + side * k + side * 0.5)
            fit = np.polyval(np.polyfit(ys, np.array(xe, np.float64), deg), ys)
            for y, x, xf in zip(ys, xg, fit):
                lo, hi = sorted((x, int(np.floor(xf)) + side * (tooth + 1)))
                xs = np.arange(max(lo, 0), min(hi, W - 1) + 1)
                cov = np.clip(side * (xf - xs) + 0.5, 0, 1)   # 1 on the hair side of the fitted edge
                cov[cov > 0.98], cov[cov < 0.02] = 1, 0
                old = alpha[y, xs]
                grow = cov > old + 1e-3
                C[y, xs[grow]] = I[y, xs[grow]]
                alpha[y, xs] = cov
                touched[y, max(lo - 3, 0):min(hi + 4, W)] = True
        elif op[0] == "gap":
            _, lp, rp, *opt = op
            depth = opt[0] if opt else 0
            nsub = opt[1] if len(opt) > 1 else 1      # sub-rows per row, for edges that run at a shallow angle
            back = opt[2] if len(opt) > 2 else 8      # how far the hair side may be filled back
            sides = [(sd, np.array(sorted(pts, key=lambda q: q[1]), np.float64) - (ox, oy))
                     for sd, pts in ((1, lp), (-1, rp)) if pts]
            ya = int(np.ceil(min(q[0, 1] for _, q in sides)))
            yb = int(np.floor(max(q[-1, 1] for _, q in sides)))
            for y in range(max(ya, 0), min(yb, H - 1) + 1):
                t = y + (np.arange(nsub) + 0.5) / nsub - 0.5
                xb = {sd: np.interp(t, q[:, 1], q[:, 0]) for sd, q in sides if q[0, 1] <= y <= q[-1, 1]}
                if 1 in xb and -1 in xb:
                    m = xb[-1] < xb[1]
                    xb[1][m] = xb[-1][m] = (xb[1][m] + xb[-1][m]) / 2
                p0 = int(np.floor(xb[1].min() + 0.5)) if 1 in xb else int(np.ceil(xb[-1].min() - 0.5)) - tooth
                p1 = int(np.ceil(xb[-1].max() - 0.5)) if -1 in xb else int(np.floor(xb[1].max() + 0.5)) + tooth
                xs = np.arange(max(p0, 0), min(p1, W - 1) + 1)
                cov = np.zeros((nsub, len(xs)))
                if 1 in xb:
                    cov += np.clip(xb[1][:, None] - xs + 0.5, 0, 1)
                if -1 in xb:
                    cov += np.clip(xs - xb[-1][:, None] + 0.5, 0, 1)
                cov = np.minimum(cov, 1).mean(0)
                cov[cov > 0.98], cov[cov < 0.02] = 1, 0
                grow = cov > alpha[y, xs] + 1e-3
                C[y, xs[grow]] = I[y, xs[grow]]
                alpha[y, xs] = cov
                for sd in xb:                     # back to the opaque hair on that side
                    x = p0 - 1 if sd == 1 else p1 + 1
                    for k in range(back):
                        if not 0 <= x < W or (k >= depth and alpha[y, x] >= 0.98):
                            break
                        C[y, x], alpha[y, x] = I[y, x], 1
                        x -= sd
                touched[y, max(p0 - 9, 0):min(p1 + 10, W)] = True
        elif op[0] == "fill":
            _, (sx, sy), (bx0, by0, bx1, by1) = op
            sx, sy, bx0, bx1, by0, by1 = sx - ox, sy - oy, bx0 - ox, bx1 - ox, by0 - oy, by1 - oy
            if not (0 <= bx0 and 0 <= by0 and bx1 <= W and by1 <= H):
                continue
            sub = (alpha[by0:by1, bx0:bx1] < 0.5).astype(np.uint8)
            _, labf = cv2.connectedComponents(sub, connectivity=8)
            k = labf[sy - by0, sx - bx0]
            hole = labf == k
            if k == 0 or hole[0].any() or hole[-1].any() or hole[:, 0].any() or hole[:, -1].any():
                continue                          # not an enclosed hole
            rim = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            sl = np.s_[by0:by1, bx0:bx1]
            grow = rim & (alpha[sl] < 1)
            C[sl][grow] = I[sl][grow]
            alpha[sl][grow] = 1
            touched[sl] |= rim
        elif op[0] == "taper":
            # narrow a strand to nothing along the outer edge of the line it runs into: full width at
            # row ya, nothing at row yb (either order), base = 3 points (x, y) on that edge, side = +1 / -1
            # where the strand lies past the base; mode "min" only cuts, "set" also fills the wedge
            _, ya, yb, base, side, *mode = op
            fill = mode == ["set"]
            ya, yb = ya - oy, yb - oy
            if not (0 <= min(ya, yb) and max(ya, yb) < H):
                continue
            pb = np.polyfit([q[1] - oy for q in base], [q[0] - ox for q in base], 2)
            xb0 = int(round(np.polyval(pb, ya)))
            w0 = 0
            while w0 < 4 * reach and 0 <= xb0 + side * (w0 + 1) < W and alpha[ya, xb0 + side * (w0 + 1)] >= 0.5:
                w0 += 1
            for y in range(ya, yb + (1 if yb > ya else -1), 1 if yb > ya else -1):
                t = (y - ya) / (yb - ya)
                xbase = np.polyval(pb, y)
                xt = xbase + side * (w0 * 0.5 * (1 + np.cos(np.pi * t)) + 0.5)
                xs = np.round(xbase).astype(int) + side * np.arange(-1, w0 + tooth + 2)
                xs = xs[(xs >= 0) & (xs < W)]
                cov = np.clip(side * (xt - xs) + 0.5, 0, 1)
                cov[cov > 0.98], cov[cov < 0.02] = 1, 0
                if fill:
                    grow = cov > alpha[y, xs] + 1e-3
                    C[y, xs[grow]] = I[y, xs[grow]]
                    alpha[y, xs] = cov
                else:
                    alpha[y, xs] = np.minimum(alpha[y, xs], cov)
                touched[y, xs.min():xs.max() + 1] = True
        elif op[0] == "key":
            # a pocket of the flat background enclosed by the figure, too narrow for the matte (see the notes
            # above FINISH): figure = colour at least t1 from the background's; the pocket's pixels and the
            # outlines' soft edges are unmixed against a clear line within 2 px, further in it is background
            _, poly, bgc, t1 = op
            B = np.array(bgc, np.float32) / 255
            if len(poly) == 4 and np.isscalar(poly[0]):
                # a box instead of a polygon: the pocket is found -- background-like colours (below 0.75 t1, not
                # yet transparent) joined to the open background; around it only the outlines' soft edges change
                x0, y0, x1, y1 = (int(round(v)) for v in (poly[0] - ox, poly[1] - oy, poly[2] - ox, poly[3] - oy))
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                    continue
                sl = np.s_[y0:y1, x0:x1]
                Ib = I[sl]
                dist = np.linalg.norm(Ib - B, axis=2)
                seed = alpha[sl] <= 0.02
                n_, cc_ = cv2.connectedComponents((seed | (dist < 0.75 * t1)).astype(np.uint8), connectivity=4)
                keep_ = np.zeros(n_, bool)
                keep_[np.unique(cc_[seed])] = True
                keep_[0] = False
                pocket = keep_[cc_]
                # lighter specks of the upscaler's inside it belong to it too
                pocket = (cv2.morphologyEx(pocket.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0) \
                    & ((dist < t1) | pocket) & ~seed
                # and so do light pixels right beside it (the figure's own light colours lie behind an outline)
                cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
                pocket |= (cv2.dilate(pocket.astype(np.uint8), cross) > 0) & (dist < t1) & ~seed
                # and the upscaler's lone specks inside it (lighter than the background, so 'figure' by distance):
                # 3 of the 4 neighbours open
                for _ in range(2):
                    op_ = (pocket | seed).astype(np.float32)
                    k4 = cv2.filter2D(op_, -1, cross.astype(np.float32), borderType=cv2.BORDER_CONSTANT) - op_
                    pocket |= (k4 >= 3) & (dist < 0.35) & ~seed
                cov = cv2.dilate(pocket.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
            else:
                pocket = None
                pts = np.array(poly, np.float64) - (ox, oy)
                x0, y0 = np.floor(pts.min(0)).astype(int) - 4
                x1, y1 = np.ceil(pts.max(0)).astype(int) + 5
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                    continue
                m = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
                cv2.fillPoly(m, [np.round((pts - (x0, y0)) * ss).astype(np.int32)], 255)
                cov = cv2.resize(m.astype(np.float32) / 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
                sl = np.s_[y0:y1, x0:x1]
                Ib = I[sl]
                dist = np.linalg.norm(Ib - B, axis=2)
            h_, w_ = dist.shape
            # the most figure-like pixel within 2 px: for a pixel at an outline's soft edge, the line's centre
            dp = np.pad(dist, 2, constant_values=-1)
            Ip = np.pad(Ib, ((2, 2), (2, 2), (0, 0)))
            best, F = np.full((h_, w_), -1.0, np.float32), np.zeros_like(Ib)
            for dy in range(5):
                for dx in range(5):
                    dd = dp[dy:dy + h_, dx:dx + w_]
                    up = dd > best
                    best[up] = dd[up]
                    F[up] = Ip[dy:dy + h_, dx:dx + w_][up]
            FB = F - B
            a = np.clip(((Ib - B) * FB).sum(2) / np.maximum((FB * FB).sum(2), 1e-6), 0, 1)
            a[a < 0.08] = 0                       # the background's own faint noise
            fig = dist >= t1
            if pocket is not None:
                fig &= ~pocket
            a[~fig & (best < 2 * t1)] = 0         # no clear line within 2 px: background (faint smudges go)
            # a figure pixel on the pocket's side of a clearly darker line is that line's soft edge (a mix of
            # the line and the background): unmixed too, so it does not stay as an opaque light rim
            bgside = (~fig & (cov > 0)) if pocket is None else pocket
            side = cv2.dilate(bgside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            soft = fig & side & (dist < 0.6 * best)  # well under the line's own contrast: its soft edge
            keep = fig & ~soft
            if pocket is not None:
                keep |= ~fig & ~pocket            # light colours of the figure around a found pocket stay
            a[keep] = 1
            ak = 1 - cov * (1 - a)
            # fully inside, the estimate replaces what the matte left (where it had half opened the pocket it
            # left half-opaque pixels in the background's light colour); elsewhere alpha is only lowered
            redo = (cov >= 0.99) & ~keep
            new_ = np.where(redo, ak, np.minimum(alpha[sl], ak))
            # bits left apart from the figure by the unmixing go
            n_, cc_ = cv2.connectedComponents((new_ > 0).astype(np.uint8), connectivity=8)
            solid_ = np.zeros(n_, bool)
            solid_[cc_[new_ >= 0.98]] = True
            new_[~solid_[cc_] & (cov > 0)] = 0
            mix = (np.abs(new_ - alpha[sl]) > 1e-3) & (new_ > 0) & ~keep
            C[sl][mix] = F[mix]
            alpha[sl] = new_
            touched[sl] |= cov > 0
        elif op[0] == "slit":
            # a see-through gap between two outlines that meet at both ends (a crescent of background inside
            # the hair): transparent from k px past the left outline's centre to k px short of the right
            # one's (k across the line: more along a row where the line runs at a slant), from each centre to
            # its edge opaque in the drawn colour, the half-covered edge pixel in its outline's colour; no gap
            # where the two edges cross (the outlines merge at the tips)
            _, gl, gr, *ks = op
            kl, kr = ks if len(ks) == 2 else ks * 2
            lcl, lcr = line_centres(I, gl, ox, oy), line_centres(I, gr, ox, oy)
            if lcl is None or lcr is None:
                continue
            nsub = 4
            edges = []
            for sd, k, (ys_, cs_) in ((1, kl, lcl), (-1, kr, lcr)):
                kk = k * np.sqrt(1 + np.gradient(cs_) ** 2)
                edges.append((ys_, cs_, cs_ + sd * kk))
            (yl, cl_, el_), (yr, cr_, er_) = edges
            for y in range(max(yl[0], yr[0]), min(yl[-1], yr[-1]) + 1):
                t = y + (np.arange(nsub) + 0.5) / nsub - 0.5
                el, er = np.interp(t, yl, el_), np.interp(t, yr, er_)
                er = np.maximum(er, el)
                xs = np.arange(max(int(np.floor(np.interp(y, yl, cl_))), 0),
                               min(int(np.ceil(np.interp(y, yr, cr_))), W - 1) + 1)
                if len(xs) == 0:
                    continue
                gap = np.clip(np.minimum(xs + 0.5, er[:, None]) - np.maximum(xs - 0.5, el[:, None]), 0, 1).mean(0)
                cov = 1 - gap
                cov[cov > 0.98], cov[cov < 0.02] = 1, 0
                grow = cov > alpha[y, xs] + 1e-3
                C[y, xs[grow]] = I[y, xs[grow]]
                part = (cov > 0) & (cov < 1)
                mid = (el.mean() + er.mean()) / 2
                nb = np.where(xs[part] < mid, xs[part] - 1, xs[part] + 1)
                C[y, xs[part]] = I[y, np.clip(nb, 0, W - 1)]
                alpha[y, xs] = cov
                touched[y, max(xs.min() - 3, 0):min(xs.max() + 4, W)] = True
        elif op[0] == "trace":
            _, guide, side, k, w = op
            lc = line_centres(I, guide, ox, oy)
            if lc is None:
                continue
            ys, cs = lc
            nsub = 4
            for j, y in enumerate(ys):
                t = y + (np.arange(nsub) + 0.5) / nsub - 0.5
                c = np.interp(t, ys, cs)
                e = c + side * k
                lo = min(c.min(), (e + side * w).min())
                hi = max(c.max(), (e + side * w).max())
                xs = np.arange(max(int(np.floor(lo)), 0), min(int(np.ceil(hi)), W - 1) + 1)
                xs = xs[side * (xs - c.mean()) >= -0.5]
                cov = np.clip(side * (e[:, None] - xs) + 0.5, 0, 1).mean(0)
                cov[cov > 0.98], cov[cov < 0.02] = 1, 0
                grow = cov > alpha[y, xs] + 1e-3
                C[y, xs[grow]] = I[y, xs[grow]]
                # the edge pixel itself lies past the line, mostly over background: it takes the drawn colour
                # of the pixel next to it on the line's side, so the soft edge is the outline's, not a light rim
                part = (cov > 0) & (cov < 1)
                inner = np.clip(xs[part] - side, 0, W - 1)
                C[y, xs[part]] = I[y, inner]
                alpha[y, xs] = cov
                touched[y, max(xs.min() - 3, 0):min(xs.max() + 4, W)] = True
        else:
            kind, poly = op
            pts = np.array(poly, np.float64) - (ox, oy)
            x0, y0 = np.floor(pts.min(0)).astype(int) - 2
            x1, y1 = np.ceil(pts.max(0)).astype(int) + 3
            if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
                continue
            m = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
            cv2.fillPoly(m, [np.round((pts - (x0, y0)) * ss).astype(np.int32)], 255)
            cov = cv2.resize(m.astype(np.float32) / 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            sl = np.s_[Y0:Y1, X0:X1]
            cv_ = cov[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
            if kind == "paint":
                grow = cv_ > alpha[sl] + 1e-3
                C[sl][grow] = I[sl][grow]
                alpha[sl] = np.maximum(alpha[sl], cv_)
            else:
                alpha[sl] = np.minimum(alpha[sl], 1 - cv_)
            touched[sl] = True
    # crumbs the redrawn edges cut off from the figure
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha > 0.01).astype(np.uint8), connectivity=8)
    crumb = (st[:, cv2.CC_STAT_AREA] <= 4) & (np.bincount(lab[touched], minlength=n) > 0)
    crumb[0] = False
    alpha[crumb[lab]] = 0
    return alpha, C


def retouch(C, I, boxes, thr=0.025, sigma=3.0, pad=10):
    """Paint over the dark line pixels (darker than the 9 px median) inside each box with the
    smoothed colour of the clean pixels around them (on the mark's side of a kept line)."""
    L = I.mean(2)
    dark = cv2.medianBlur((L * 255).astype(np.uint8), 9).astype(np.float32) / 255 - L > thr
    C = C.copy()
    H, W = L.shape
    total = 0
    for box in boxes:
        x0, y0, x1, y1 = box[:4]
        X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)
        yy, xx = np.mgrid[Y0:Y1, X0:X1]
        inbox = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
        dk = dark[Y0:Y1, X0:X1]
        mask = (cv2.dilate((dk & inbox).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inbox
        valid = ~(cv2.dilate(dk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if len(box) > 4:
            (xa, ya), (xb, yb) = box[4]
            off = xx - (xa + (xb - xa) * (yy - ya) / (yb - ya))
            mask &= np.abs(off) > 1.2
            side = np.sign(off[mask].mean()) if mask.any() else 1
            mask &= np.sign(off) == side
            valid &= (np.sign(off) == side) & (np.abs(off) > 2.5)
        if not mask.any():
            continue
        sub = C[Y0:Y1, X0:X1]
        v = valid.astype(np.float32)
        num = cv2.GaussianBlur(sub * v[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(v, (0, 0), sigma)[..., None]
        fill = num / np.maximum(den, 1e-4)
        sub[mask] = fill[mask]
        total += int(mask.sum())
    print("retouched upscale artefact px", total)
    return C


def hard_background(I, m, sheer=None, neck=3):
    """Pixels that are pure background -> (bgmask, per-pixel background colour B, distance to B)."""
    # background colour: the flat background still has a faint glow / gradient,
    # so model it per pixel (smooth field from clearly-background pixels)
    d0 = (m < 0.02)
    B = np.median(I[d0], axis=0)
    Bf = bg_field(I, d0)
    Is = cv2.bilateralFilter(I, 9, 0.04, 3)          # JPEG blocks / upscale noise
    dist = np.linalg.norm(Is - Bf, axis=2)
    print("background", (B * 255).round(1), "bg px", int(d0.sum()),
          "field range", (Bf.reshape(-1, 3).min(0) * 255).round(1), (Bf.reshape(-1, 3).max(0) * 255).round(1))

    # --- hard background map -------------------------------------------------
    # 1) seeds: flat regions within a tight distance of the local bg colour that
    #    touch the image border, or enclosed gaps ISNet also calls background
    bgc = (dist < 0.035).astype(np.uint8)
    r = 2
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(bgc, ker)     # erosion closes 1-4 px gaps in the line art
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    H, W = dist.shape
    keep = np.zeros(n, bool)
    msum = np.bincount(lab.ravel(), weights=m.ravel(), minlength=n)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            keep[i] = True                       # outside background
        elif area > 150 and msum[i] / area < 0.5:
            keep[i] = True                       # enclosed gap ISNet also calls background
    seed = keep[lab] & (lab > 0)
    # 2) grow the seeds through background-ish pixels (glow next to the hair,
    #    soft upscale fringes) but never across drawn lines
    Ib = cv2.GaussianBlur(I, (0, 0), 1.0)
    gx = cv2.Sobel(Ib, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(Ib, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.dilate((np.sqrt((gx ** 2 + gy ** 2).sum(2)) / 4 > 0.03).astype(np.uint8), np.ones((3, 3))) > 0
    dom = ((dist < 0.07) & ~edge).astype(np.uint8)
    n2, lab2 = cv2.connectedComponents(dom, connectivity=4)
    hit = np.zeros(n2, bool)
    hit[np.unique(lab2[seed & (dom > 0)])] = True
    hit[0] = False
    full = hit[lab2] | seed
    # through a passage narrower than 2*neck+1 px (a small gap in a faint outline) the
    # background may only flood what ISNet also calls background: a pale lock behind the gap
    # stays foreground (it was left with a bg blotch inside), a gap between strands does not
    pas = cv2.erode(dom | seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * neck + 1, 2 * neck + 1)))
    n2, lab2 = cv2.connectedComponents(pas, connectivity=4)
    hit = np.zeros(n2, bool)
    hit[np.unique(lab2[seed & (pas > 0)])] = True
    hit[0] = False
    grown = hit[lab2] | seed
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for _ in range(neck + 1):         # give back the rim the erosion took
        grown = (cv2.dilate(grown.astype(np.uint8), cross) > 0) & full
    n2, lab2 = cv2.connectedComponents((full & ~grown).astype(np.uint8), connectivity=8)
    msum = np.bincount(lab2.ravel(), weights=m.ravel(), minlength=n2)
    cnt = np.bincount(lab2.ravel(), minlength=n2)
    back = msum / np.maximum(cnt, 1) < 0.5
    back[0] = False
    print("bg behind narrow gaps kept as foreground px", int((~back[lab2] & (lab2 > 0)).sum()))
    grown |= back[lab2]
    # 3) gaps between hair strands that ISNet calls foreground: flat, local-bg
    #    coloured pockets enclosed by line art. Kept inside sheer garments
    #    (sleeves, ribbon tail, skirt), where the background shows through the fabric.
    if sheer is None:
        sheer = np.zeros((H, W), bool)
    sd = cv2.blur(Is, (9, 9))
    tex = np.sqrt(np.maximum(cv2.blur(Is ** 2, (9, 9)) - sd ** 2, 0).sum(2))
    n3, lab3, st3, _ = cv2.connectedComponentsWithStats(dom & (~grown).astype(np.uint8), connectivity=4)
    dsum = np.bincount(lab3.ravel(), weights=dist.ravel(), minlength=n3)
    tsum = np.bincount(lab3.ravel(), weights=tex.ravel(), minlength=n3)
    ssum = np.bincount(lab3.ravel(), weights=sheer.ravel().astype(np.float64), minlength=n3)
    gap = np.zeros(n3, bool)
    for i in range(1, n3):
        area = st3[i, cv2.CC_STAT_AREA]
        if area > 300 and dsum[i] / area < 0.03 and tsum[i] / area < 0.02 and ssum[i] / area < 0.5:
            gap[i] = True
    grown |= gap[lab3] & (lab3 > 0)
    print("bg grown px", int((grown & ~seed).sum()), "strand gaps", int(gap.sum()))
    bgmask = grown.astype(np.uint8)
    for _ in range(r + 1):          # cover the eroded rim, only through bg-coloured pixels
        bgmask = (cv2.dilate(bgmask, np.ones((3, 3), np.uint8)) & bgc) | bgmask
    return bgmask.astype(bool), Bf, dist


def faint_zone(bgmask, dist, sheer=None, hi=0.14, r=2, thin=14.0, feather=6):
    """Weight (0..1) of the faint-hair treatment: wisps, strand fringes, bg-coloured slivers.

    Faint = foreground within `hi` of the local background colour. Weight 1 on faint pieces
    the background reaches without squeezing through a gap narrower than 2r+1 px (an outline
    gap must not let a pale, outlined lock in) and that are thin (max depth <= `thin` px);
    pockets enclosed by outlines and wide pale locks are left alone. Where such a piece runs
    on into other faint pixels the weight fades out over `feather` px along them, so there is
    no hard border between treated and untreated parts.
    """
    H, W = dist.shape
    if sheer is None:
        sheer = np.zeros((H, W), bool)
    faint = (~bgmask) & (dist < hi) & ~sheer
    U = (bgmask | faint).astype(np.uint8)
    core = cv2.erode(U, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab = cv2.connectedComponents(core, connectivity=4)
    hit = np.zeros(n, bool)
    hit[np.unique(lab[(core > 0) & bgmask])] = True
    hit[0] = False
    reach = hit[lab]
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for _ in range(r + 1):
        reach = (cv2.dilate(reach.astype(np.uint8), cross) > 0) & (U > 0)
    Z = reach & faint
    n, lab = cv2.connectedComponents(Z.astype(np.uint8), connectivity=4)
    dbg = cv2.distanceTransform((~bgmask).astype(np.uint8), cv2.DIST_L2, 3)
    depth = np.zeros(n)
    np.maximum.at(depth, lab[Z], dbg[Z])
    keep = depth <= thin
    keep[0] = False
    w = keep[lab].astype(np.float32)
    for _ in range(feather):
        w = np.maximum(w, np.where(faint, cv2.dilate(w, cross) - 1.0 / (feather + 1), 0))
    return w


def stroke_cores(dist, bgmask, near=16, s=1.2, rmin=0.02, dmin=0.045, strong=0.15):
    """Centre pixels of thin strokes near the background -> (strong, faint) bool masks.

    A stroke is a ridge of the contrast map d (Hessian at scale s), centre pixels only.
    Connected strokes with mean d >= `strong` are drawn lines (strand outlines and
    highlights); fainter ones are barely visible marks in the source.
    """
    g = cv2.GaussianBlur(dist.astype(np.float32), (0, 0), s)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    lmin = (dxx + dyy) / 2 - np.sqrt(((dxx - dyy) / 2) ** 2 + dxy ** 2)
    ridge = np.maximum(-lmin, 0) * s * s
    dbg = cv2.distanceTransform((~bgmask).astype(np.uint8), cv2.DIST_L2, 3)
    # the centre of the line only: its anti-aliased sides keep their unmixing alpha
    centre = dist >= 0.75 * cv2.dilate(dist.astype(np.float32), np.ones((3, 3), np.uint8))
    core = (ridge > rmin) & (dist > dmin) & (dbg <= near) & centre
    n, lab = cv2.connectedComponents(core.astype(np.uint8), connectivity=8)
    cnt = np.bincount(lab.ravel(), minlength=n)
    mean = np.bincount(lab.ravel(), weights=dist.ravel(), minlength=n) / np.maximum(cnt, 1)
    ok = mean >= strong
    ok[0] = False
    weak = ~ok
    weak[0] = False
    return ok[lab], weak[lab]


def stroke_alpha(dist, bgmask, lo=0.03, hi=0.08, **kw):
    """Alpha for drawn thin strokes (outline / highlight lines of loose strands) near the
    background: opaque once clearly off the background colour (d >= hi), fading below that,
    so a pale strand line stays continuous where its contrast dips. 0 off strokes.
    """
    core, _ = stroke_cores(dist, bgmask, **kw)
    return np.where(core, ((dist - lo) / (hi - lo)).clip(0, 1), 0).astype(np.float32)


def strand_fill(I, B, dist, bgmask, W=14, near=24, cos_max=-0.3):
    """Body of thin loose strands drawn as a dark outline + a light highlight line whose fill is
    the background colour: pixels lying between a dark and a light hair-coloured stroke (on
    opposite sides, gap <= W px) near the silhouette. Returns a bool mask (strokes of filled
    strands included).
    """
    from scipy import ndimage as ndi
    H, W_ = dist.shape
    dbg = cv2.distanceTransform((~bgmask).astype(np.uint8), cv2.DIST_L2, 3)
    core = stroke_alpha(dist, bgmask) > 0.3
    sg = (I - B) @ np.array([0.299, 0.587, 0.114], np.float32)
    # only hair-coloured strokes pair up: the pink skin edge of a finger and the outline of the next
    # finger would otherwise fill the background between fingers
    core &= (I[..., 0] - I[..., 2]) <= 0.02
    dk, lt = core & (sg < 0), core & (sg >= 0)
    yy, xx = np.mgrid[0:H, 0:W_]
    idx = np.empty((2, H, W_), np.int32)
    dD = ndi.distance_transform_edt(~dk, return_indices=True, indices=idx)
    vdy, vdx = idx[0] - yy, idx[1] - xx
    dL = ndi.distance_transform_edt(~lt, return_indices=True, indices=idx)
    vly, vlx = idx[0] - yy, idx[1] - xx
    dot = (vdx * vlx + vdy * vly).astype(np.float32)
    between = (dD + dL <= W) & (dot < cos_max * dD * dL) & (dbg <= near)
    between = cv2.morphologyEx(between.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    # the strokes bounding a filled body belong to it
    touch = cv2.dilate(between.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return between | (core & touch)


def soft_edge(I, bgmask, B, dist, sheer=None, R=4, rad=3, cos_min=0.7, boost=0.9, speck=600,
              blur_sigma=1.2, lo=0.05, hi=0.12, piece=400, strokes=True, fill=5, bay=250, pair=14, faint_marks=True, crisp=(0.2, 0.6), hole=40, notch=7, bump=5, slit=150, crisp_pair=True, crisp_blur=1.0, spur=5):
    """Alpha and decontaminated colour in a band of R px next to the background.

    Each edge pixel is unmixed against the strongest pixel within `rad` px that lies in the same
    colour direction from the background (the dark outline for outlined edges, the hair/skin
    colour for unlined ones): alpha = projection of (I - B) on (F - B). Unmixing against a far
    interior colour instead turns dark outlines transparent, because they lie on the other side
    of the background colour.
    Faint unlined hair next to the background (see faint_zone) gets a smooth alpha ramp on its
    contrast instead of the hard background cut, which broke it into patches.
    """
    H, W, _ = I.shape
    dbg = cv2.distanceTransform((~bgmask).astype(np.uint8), cv2.DIST_L2, 3)
    band = (~bgmask) & (dbg <= R)
    wzone = faint_zone(bgmask, dist, sheer)
    Z = wzone > 0
    work = band | Z
    ys, xs = np.nonzero(work)
    Dp = I[ys, xs] - B[ys, xs]
    mp = np.linalg.norm(Dp, axis=1)
    best, bm = Dp.copy(), mp.copy()
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            if (dx == 0 and dy == 0) or dx * dx + dy * dy > rad * rad + 1:
                continue
            qy, qx = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
            Dq = I[qy, qx] - B[ys, xs]
            mq = np.linalg.norm(Dq, axis=1)
            cos = (Dq * Dp).sum(1) / np.maximum(mq * mp, 1e-6)
            ok = (cos > cos_min) & (mq > bm) & ~bgmask[qy, qx]
            best[ok], bm[ok] = Dq[ok], mq[ok]
    a_proj = (Dp * best).sum(1) / np.maximum(bm ** 2, 1e-6) / boost
    a_dist = (dist[ys, xs] - 0.015) / 0.05          # low contrast: unmixing is unreliable
    conf = ((bm - 0.04) / 0.08).clip(0, 1)
    alpha = np.ones((H, W), np.float32)
    alpha[bgmask] = 0
    a_band = np.zeros((H, W), np.float32)
    a_band[ys, xs] = (conf * a_proj + (1 - conf) * a_dist).clip(0, 1)
    alpha[band] = a_band[band]      # beyond the band (faint zone only) the old alpha is 1
    # pixels behind an (almost) opaque pixel, seen from the background, are opaque
    soft = (alpha < 0.9) & band
    reach = bgmask.copy()
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for _ in range(R + 2):
        reach |= (cv2.dilate(reach.astype(np.uint8), cross) > 0) & soft
    alpha[band & ~reach] = 1
    # faint zone: alpha follows the (smoothed) contrast; next to a strong outline in the same
    # colour direction the unmixing alpha is kept (thin anti-aliasing, no light fringe)
    ds = cv2.GaussianBlur(dist, (0, 0), 1.0)
    ramp = ((ds - lo) / (hi - lo)).clip(0, 1)
    wz = np.zeros((H, W), np.float32)
    wz[ys, xs] = 1 - ((bm - 0.14) / 0.08).clip(0, 1)
    aproj_img = np.zeros((H, W), np.float32)
    aproj_img[ys, xs] = a_proj.clip(0, 1)
    az = wz * ramp + (1 - wz) * aproj_img
    alpha[Z] = (wzone * az + (1 - wzone) * alpha)[Z]
    # a 1 px light seam between an outline and the fill behind it (or a faint fill behind
    # it) mixes the two, not the background: no transparent slit inside the outline
    cl = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    seam = (band | Z) & (cl > alpha + 0.05)
    alpha[seam] = cl[seam]
    # faint wisps close to the background colour: the hard background mask cuts their soft
    # gradient into a staircase -> blur alpha there (outlined edges stay crisp)
    lowc = np.zeros((H, W), bool)
    lowc[ys, xs] = conf < 0.5
    lowc &= band | Z
    lowc = cv2.dilate(lowc.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lowc &= cv2.dilate((~bgmask).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    alpha[lowc] = cv2.GaussianBlur(alpha, (0, 0), blur_sigma)[lowc]
    # thin strand strokes stay crisp and unbroken (the blur above halves a 2 px line)
    if strokes:
        alpha = np.maximum(alpha, stroke_alpha(dist, bgmask))
    # a small bay bitten into the soft, unlined edge of a pale lock (the background growth ran
    # into a low-contrast streak) is filled: concavities up to 2*fill px wide whose rim has no
    # outline. Gaps between outlined strands are left open.
    if fill:
        solid = (alpha >= 0.5).astype(np.uint8)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fill + 1, 2 * fill + 1))
        F = (cv2.morphologyEx(solid, cv2.MORPH_CLOSE, ker) > 0) & (solid == 0)
        nf, labf, stf, _ = cv2.connectedComponentsWithStats(F.astype(np.uint8), connectivity=8)
        if nf > 1:
            labd = cv2.dilate(labf.astype(np.float32), np.ones((5, 5), np.uint8)).astype(np.int32)
            ring = (labd > 0) & ~F & (solid > 0)
            rmax = np.zeros(nf)
            np.maximum.at(rmax, labd[ring], dist[ring])
            ok = (stf[:, cv2.CC_STAT_AREA] <= bay) & (rmax < 0.12)
            ok[0] = False
            fillm = ok[labf]
            alpha[fillm] = 1
            soft = cv2.dilate(fillm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            clg = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            alpha[soft] = np.maximum(alpha, clg)[soft]
    # thin strands drawn as outline + highlight with a background-coloured body: the body is hair
    if pair:
        sf = strand_fill(I, B, dist, bgmask, W=pair)
        # rounded, anti-aliased ends instead of a square cut where the pairing stops
        af = ((cv2.GaussianBlur(sf.astype(np.float32), (0, 0), 1.5) - 0.3) / 0.4).clip(0, 1)
        a_pre = alpha.copy()
        alpha = np.maximum(alpha, af)
        near_sf = cv2.dilate(sf.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    # barely visible marks floating in the background (a faint line in a gap between locks)
    # read as scratches once cut out: drop them where they are surrounded by background
    dropped = None
    if faint_marks:
        _, weak = stroke_cores(dist, bgmask)
        n3, lab3 = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
        if n3 > 1:
            reg = cv2.dilate(lab3.astype(np.float32), np.ones((5, 5), np.uint8)).astype(np.int32)
            ringm = (reg > 0) & (lab3 == 0)
            cnt3 = np.bincount(reg[ringm], minlength=n3)
            asum = np.bincount(reg[ringm], weights=alpha[ringm], minlength=n3)
            iso = asum / np.maximum(cnt3, 1) < 0.5
            iso[0] = False
            drop = iso[reg] & Z & (alpha < 1)
            alpha[drop] = 0
            dropped = drop
    # faint hair is either there or not: a wide half-transparent ramp reads as a ghost or a
    # smudge once cut out, so the faint zone's alpha is steepened to a 1-2 px transition
    if crisp:
        c0, c1 = crisp
        t = ((alpha - c0) / (c1 - c0)).clip(0, 1)
        sharp = Z | lowc
        if pair and crisp_pair:
            sharp = sharp | near_sf
        if crisp_blur:
            # the hard background cut leaves stair steps in faint hair; a light blur turns them into a
            # ramp so that the steepened edge follows a smooth contour
            sharp = cv2.dilate(sharp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ab = cv2.GaussianBlur(alpha, (0, 0), crisp_blur)
            t = ((ab - c0) / (c1 - c0)).clip(0, 1)
        alpha[sharp] = (t * t * (3 - 2 * t))[sharp]
    # a filled strand whose faint side line ends early keeps a narrow notch between the two,
    # which reads as a drip or a tear: notches narrower than `notch` px next to it are closed
    if pair and notch:
        # where the pairing stops the fill ends in a ragged edge; its teeth (narrower than `bump`
        # px, made of fill only — never of the strokes) are trimmed back first
        if bump:
            m = (alpha >= 0.5).astype(np.uint8)
            op = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bump, bump)))
            teeth = (m > 0) & (op == 0) & (alpha > a_pre + 0.3)
            alpha[teeth] = np.minimum(alpha, a_pre)[teeth]
        # only the solid part (alpha >= 0.5) is closed: scattered faint pixels must not merge into a blob
        cln = cv2.morphologyEx(alpha * (alpha >= 0.5), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (notch, notch)))
        alpha[near_sf] = np.maximum(alpha, cln)[near_sf]
    # where a faint line was dropped, the bit of it that stuck to the hair (solid, sometimes drawn
    # strongly) is left as a spike beside the strand: thin (< `spur` px), short (<= 80 px) solid
    # remnants touching the dropped line are removed too
    if spur and dropped is not None and dropped.any():
        near_d = cv2.dilate(dropped.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        m = (alpha >= 0.5).astype(np.uint8)
        op = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (spur, spur)))
        cand = (near_d & (m > 0) & (op == 0)).astype(np.uint8)
        n5, lab5, st5, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        touch = (cv2.dilate(dropped.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (cand > 0)
        # a remnant runs out to a free end inside the dropped line's surroundings; a lock or line
        # that leaves those surroundings is not a remnant
        edge = (cand > 0) & ~(cv2.erode(near_d.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        rm = ((np.bincount(lab5[touch], minlength=n5) > 0) & (st5[:, cv2.CC_STAT_AREA] <= 80)
              & (np.bincount(lab5[edge], minlength=n5) == 0))
        rm[0] = False
        rmm = rm[lab5]
        # with the faint fringe around it, which would otherwise stay as a ghost line
        rmm = (cv2.dilate(rmm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ((alpha < 0.5) | rmm)
        alpha[rmm] = 0
    # pin holes (<= hole px) and thin slits (<= slit px, at most 5-6 px wide) left between strokes
    # inside hair are closed
    if hole:
        hm0 = (alpha < 0.5).astype(np.uint8)
        n4, lab4, st4, _ = cv2.connectedComponentsWithStats(hm0, connectivity=4)
        tiny = st4[:, cv2.CC_STAT_AREA] <= hole
        if slit:
            dt = cv2.distanceTransform(hm0, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            from scipy import ndimage as ndi
            wmax = np.asarray(ndi.maximum(dt, lab4, index=np.arange(n4)), np.float32)
            tiny |= (st4[:, cv2.CC_STAT_AREA] <= slit) & (wmax <= 3.0)
        tiny[0] = False
        if tiny.any():
            hm = tiny[lab4]
            clh = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            hm = cv2.dilate(hm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            alpha[hm] = np.maximum(alpha, clh)[hm]
    alpha[alpha < 0.02] = 0
    alpha[alpha > 0.985] = 1

    # small pieces cut off from the figure: faint strokes in the background (stray lines,
    # wisp fragments) are dropped together with their soft rim
    solid = (alpha >= 0.5).astype(np.uint8)
    n1, lab1, st1, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n1 > 2:
        dmax1 = np.zeros(n1)
        np.maximum.at(dmax1, lab1.ravel(), dist.ravel())
        bad = (st1[:, cv2.CC_STAT_AREA] < piece) & (dmax1 < 0.2)
        bad[0] = False
        bad[np.argmax(st1[1:, cv2.CC_STAT_AREA]) + 1] = False
        badm = bad[lab1]
        rim = (cv2.dilate(badm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (alpha < 0.5)
        alpha[badm | rim] = 0
    # drop tiny detached specks (JPEG/upscale debris); keep small pieces of real line art
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
    dmax = np.zeros(n2)
    np.maximum.at(dmax, lab2.ravel(), np.where(alpha > 0, dist, 0).ravel())
    amax = np.zeros(n2)
    np.maximum.at(amax, lab2.ravel(), alpha.ravel())
    area = st2[:, cv2.CC_STAT_AREA]
    small = ((area < speck) & ~((area >= 40) & (dmax > 0.2))) | (amax < 0.5)
    small[0] = False
    small[np.argmax(area[1:]) + 1] = False
    alpha[small[lab2]] = 0

    # decontaminate: remove background tint from partially transparent pixels; the faintest
    # ones take the colour of the unmixing partner instead (outside the faint zone, whose
    # colour is solved exactly so the faint hair keeps its own tint over any background)
    Fn = I.copy()
    Fn[ys, xs] = B[ys, xs] + best
    rim = lowc & bgmask & ~Z
    if rim.any():
        Fp = cv2.dilate(np.where(band[..., None], Fn, 0).astype(np.float32), np.ones((5, 5), np.uint8))
        Fn[rim] = Fp[rim]
    with np.errstate(divide="ignore", invalid="ignore"):
        C = B + (I - B) / np.maximum(alpha, 1e-3)[..., None]
        Cz = B + (I - B) / np.maximum(alpha, 0.05)[..., None]
    C = C.clip(0, 1)
    w = ((alpha - 0.05) / 0.35).clip(0, 1)[..., None]
    C = w * C + (1 - w) * Fn.clip(0, 1)
    zc = (wzone * wz > 0.05) & (alpha > 0)
    C[zc] = Cz.clip(0, 1)[zc]
    C[alpha >= 0.999] = I[alpha >= 0.999]
    return alpha, C

if __name__ == "__main__":
    main()
