"""Step 9 of extend_lower_body.py: the lower body taken from the full-body reference picture.

source/06_ref_full_body_981x2576.png (transparent background) is a full-body drawing of the same
character in the same pose: from the head to the waist it lines up with source/01 under one similarity
transform (scale 1.0603, no rotation, offset -40.03 / -80.23 px; measured once with SIFT + RANSAC on the
bust, 924 of 997 matches inside 2 px). Below the waist it shows the outfit wanted for the lower body:
a long sheer lavender train falling in wavy cascades on both sides of the legs (gold piped hems, gold
stars and scrolls, a deep periwinkle lining behind the legs), gold chains with star charms beside the
legs, white frilled ankle cuffs with a lavender bow, and white platform heels with lavender ribbons
crossed over the instep. Its legs are longer than the ones drawn in steps 1-8, so the frame grows to
2640 rows.

The bust stays as it is (rows above 1262 of the step-8 frame, which are source/01 down to 1254), and so
do the frill's four curls that hang below it (FRILL_HEM) and the garter's charm:

  9a place    the reference into the frame by the transform above, its lower body moved up DY = 18 px
              (its garter sits that much lower than the bust's), premultiplied Lanczos (colour clamped
              to alpha, so the filter's ringing leaves no pale rim outside the outline)
  9b fit      a horizontal, per-row piecewise-linear warp: at the junction the train's outer edges are
              pulled in to the bust's silhouette (x 115 / 822) and the thighs onto the step-8 thighs;
              the pull fades out by row Y_EDGE (edges) / Y_LEG (thighs). The chains' columns and the
              frame edges stay put (the train's widest flares, 6-11 px past the frame, are pressed in)
  9c colour   the thighs' low-frequency colour matched to source/01's own thighs in rows YO (per-column
              gain), fading back to the reference's own colour by Y_COL
  9d join     over the flat background; the step-8 frame kept above YC (cross-fade over 20 rows) and in
              the curls (their columns from YC - 12 down to their lower edge). On the thighs' skin the
              original is kept only down to TH[0] and the reference takes over by TH[1]: the step-8 rows
              in between were drawn near-white (a pale band below the garter). The original garter charm
              is kept (the reference's smaller one under it is inpainted away)
  9e shape    the legs' silhouette: the reference's thighs taper fast below the garter and then run on as
              straight cylinders to the knee, its inner calves are straight. Between SH_Y0 and the knee the
              outer thigh lines are pulled 75 % of the way out to the straight garter-knee line plus a
              convex bulge (up to 4 px), the inner calves bulge 4 px into the gap (SH_CALF_ROWS). Each leg's
              row span is stretched onto its new span, outline and shading moving with it, and laid over the
              frame (legs only grow, nothing behind them is uncovered). Inner thigh edges, knees, ankles and
              feet stay
  9f shoes    smaller, sleeker shoes (the reference's are boxy: toe box and platform ~108 px wide under a
              ~75 px ankle, a 33 px platform). Each shoe is narrowed about its centre line (SHOE_C), row by
              row: from 1 above the shoe (SHOE_Y[0]) to SHOE_S[0] at its opening (SHOE_Y[1]), SHOE_S[1] at the
              platform's top (SHOE_P[0]) and SHOE_S[2] at its bottom (SHOE_P[1]), so the sole tapers towards
              the toe; the toe ornament (star and bow, SHOE_A px either side of the centre) keeps at least
              SHOE_PROT of its width, the shoe's sides take up the rest. The platform's rows are squeezed to
              SHOE_F of their height (the shoe ends that much higher). The flat background fills what is
              uncovered (a piecewise-linear map per row: background beside the shoes is stretched)

No model is used: the result depends only on the two pictures.

usage: python3 lower_from_ref.py STEP8.png REF.png OUT.png
       python3 lower_from_ref.py --shoes-only IN.png OUT.png      (9f alone, on a frame made without it)
"""
import sys
import numpy as np
import cv2
from PIL import Image

H, W = 2640, 960                           # output frame (the step-8 frame is 2280 rows)
T = np.array((199, 201, 240), np.float32)   # background
S_, TX, TY = 1.0603463756400862, -40.0267774, -80.2266954
DY = -18.0
YC = 1262                                   # first row taken from the reference
JL = 1300                                   # the thighs sit on the step-8 thighs down to here
TH = (1246, 1262)                           # thigh skin: the original above TH[0], the reference below TH[1]
YO = (1236, 1256)                           # original thigh rows the reference's thigh colour is matched to
Y_COL = 1462                                # ... the match fades out by here
Y_EDGE = 1460                               # the train's outer edges are the reference's own by here
Y_LEG = 1700                                # the thighs are the reference's own by here
# the horizontal fit: reference x (source knots) -> frame x at the junction; "f" fixed, "e" outer edge
# (fades by Y_EDGE), "l" thigh edge (fades by Y_LEG)
KNOTS = (
    (-8, 0, "f"), (55, 115, "e"), (234, 234, "f"),             # frame edge, train edge, left chain
    (346, 337, "l"), (477, 474, "l"), (496, 481, "l"), (628, 604, "l"),   # thighs (outer, inner) x2
    (735, 735, "f"), (917, 822, "e"), (971, 959, "f"),         # right chain, train edge, frame edge
)
CHARM = (1248, 1300, 380, 430)              # the garter charm below the garter (rows, columns)
# 9e leg shape: rows reshaped (the junction above, the feet below stay), the knee (narrowest row), how far
# the outer thigh line is pulled towards the straight junction-knee line, its extra convex bulge, the inner
# calf bulge (px) and its rows
SH_Y0, SH_Y1, SH_KNEE = 1290, 2230, 1690
SH_PULL, SH_THIGH, SH_CALF, SH_CALF_ROWS = 0.75, 4.0, 4.0, (1740, 2160)
# 9f shoes: centre lines (right shoe, left shoe), rows where the narrowing starts / reaches the opening,
# the platform's rows, width factors (opening, platform top, platform bottom), platform height factor,
# the toe ornament's half width and its least width factor, the half width mapped (past the widest row),
# and the columns that stay put (left of the feet, between them, right of them)
SHOE_C = (422.0, 544.0)
SHOE_Y = (2420, 2448)
SHOE_P = (2512, 2566)
SHOE_S = (0.88, 0.80, 0.70)
SHOE_F = 0.65
SHOE_A, SHOE_PROT, SHOE_HW = 24.0, 0.95, 60.0
SHOE_X = (340.0, 483.0, 626.0)


def ss(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ step-8 parts kept
def leg_mask(a, y0=1150, y1=2040, x0=280, x1=690):
    """Legs of the step-8 frame (skin colour, each row's span filled, outline included): bool HxW."""
    R, B = a[..., 0].astype(np.float32), a[..., 2].astype(np.float32)
    skin = (R - B > 4) & (R > 200)
    zone = np.zeros(skin.shape, bool)
    zone[y0:y1, x0:x1] = True
    m = cv2.morphologyEx((skin & zone).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m[:, 478:483] = 0                                    # the legs stand apart: split them at the centre line
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(m.shape, bool)
    for i in range(1, n):
        if st[i, 4] < 5000:
            continue
        c = lab == i
        for y in np.nonzero(c.any(1))[0]:
            xs = np.nonzero(c[y])[0]
            out[y, xs.min():xs.max() + 1] = True
    return cv2.dilate(out.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0


def grow_legs(m, a, y0, y1, split=480, reach=9, r_min=218):
    """Push each leg's per-row edges outward over light skin pixels (R > r_min) that the skin test
    missed (pinkish-lavender edge shading), at most `reach` px."""
    out = m.copy()
    R = a[..., 0].astype(np.int32)
    for lo, hi in ((0, split), (split, m.shape[1])):
        for y in range(y0, y1):
            xs = np.nonzero(m[y, lo:hi])[0]
            if not len(xs):
                continue
            l, r = xs.min() + lo, xs.max() + lo
            k = 0
            while k < reach and l - 1 >= lo and R[y, l - 1] > r_min:
                l -= 1
                k += 1
            k = 0
            while k < reach and r + 1 < hi and R[y, r + 1] > r_min:
                r += 1
                k += 1
            out[y, l:r + 1] = True
    return out


# The bust's frill turns its hem down into four curls that hang below YC: per column, the lower edge
# (just under the dark outline) of each curl in 8_tidy.png, (x, y).
FRILL_HEM = (
    ((113, 1262), (117, 1271), (123, 1277), (130, 1283.5), (140, 1290.5), (150, 1294.5), (160, 1295.5),
     (170, 1293.5), (180, 1290.5), (188, 1287.5), (195, 1280), (199, 1269.5), (201, 1262)),
    ((211, 1262), (212, 1297), (214, 1300.5), (216, 1311.5), (222, 1313.5), (235, 1314.5), (251.5, 1314.5),
     (252.5, 1273.5), (260, 1269.5), (270, 1265.5), (274, 1262)),
    ((654, 1262), (656, 1262), (660, 1269.5), (670, 1276.5), (680, 1282.5), (687, 1285.5), (690, 1285.5),
     (692, 1262)),
    ((716, 1262), (717, 1270.5), (725, 1276.5), (740, 1283.5), (750, 1286.5), (760, 1290.5), (770, 1294.5),
     (775, 1298.5), (778, 1301.5), (780, 1301.5), (790, 1296.5), (800, 1289.5), (808, 1281.5), (817, 1276.5),
     (822, 1267.5), (824, 1262)),
)


def frill_keep():
    """Coverage of the frill's curls from YC - 12 down (1 px anti-aliased lower edge)."""
    k = np.zeros((H, W), np.float32)
    y = np.arange(H, dtype=np.float32)[:, None]
    for pts in FRILL_HEM:
        px, py = np.array(pts, np.float32).T
        xs = np.arange(int(np.ceil(px[0])), int(np.floor(px[-1])) + 1)
        yf = np.interp(xs, px, py)
        k[:, xs] = np.maximum(k[:, xs], np.clip(yf[None, :] - y + 0.5, 0, 1))
    k = cv2.GaussianBlur(k, (0, 0), 0.6)
    k[YC - 12:YC] = k[YC]                    # the curls' columns are kept all the way up
    k[:YC - 12] = 0
    return k


# ------------------------------------------------------------------ 9a-9c
def place(ref_rgba):
    """9a + 9b: the reference in the frame, premultiplied RGBA float (0-1)."""
    r = ref_rgba.astype(np.float32) / 255
    r[..., :3] *= r[..., 3:4]
    pad = 16                                 # a wider frame first: the train flares a little past it
    M = np.array([[S_, 0, TX + pad], [0, S_, TY + DY]], np.float32)
    big = np.clip(cv2.warpAffine(r, M, (W + 2 * pad, H), flags=cv2.INTER_LANCZOS4,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0, 1)
    # Lanczos rings on both sides of the silhouette; with alpha clipped at 0 the colour's positive lobe
    # would be left with no alpha under it -> a pale rim 1-2 px outside the outline, lighter than the
    # background (the cut-out turns it into bluish specks). Premultiplied colour never exceeds alpha.
    big[..., :3] = np.minimum(big[..., :3], big[..., 3:4])
    y = np.arange(H, dtype=np.float32)
    we = 1 - ss((y - YC) / (Y_EDGE - YC))
    wl = 1 - ss((y - JL) / (Y_LEG - JL))
    xs = np.arange(W, dtype=np.float32)
    src = [k[0] for k in KNOTS]
    mapx = np.zeros((H, W), np.float32)
    for i in range(H):
        tk = [t if kind == "f" else s + (we[i] if kind == "e" else wl[i]) * (t - s) for s, t, kind in KNOTS]
        mapx[i] = np.interp(xs, tk, src) + pad
    mapy = np.repeat(y[:, None], W, 1)
    return cv2.remap(big, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def skin_mask(a, y0, y1, x0=300, x1=680):
    m = (a[..., 0] - a[..., 2] > 2) & (a[..., 0] > 200)
    m[:y0] = False
    m[y1:] = False
    m[:, :x0] = False
    m[:, x1:] = False
    return m


def match_legs(rgb, cur, legs_cur, band=YO, y0=YC, y_end=Y_COL):
    """9c: per-column colour gain that makes the reference's thighs look like the original's thighs in the
    rows `band` (source/01's own pixels, above the generated step-8 rows), full above y0 and fading out
    by y_end."""
    c = np.zeros_like(rgb)
    c[:cur.shape[0]] = cur
    lo = np.zeros(rgb.shape[:2], bool)
    lo[:cur.shape[0]] = legs_cur & skin_mask(c, *band)[:cur.shape[0]]
    lo = cv2.erode(lo.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lr_ = cv2.erode(skin_mask(rgb, *band).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gain = np.ones((W, 3), np.float32)
    have = np.zeros(W, bool)
    for x in range(W):
        o, r = lo[:, x], lr_[:, x]
        if o.sum() > 4 and r.sum() > 4:
            gain[x] = c[o, x].mean(0) / np.maximum(rgb[r, x].mean(0), 1)
            have[x] = True
    xs = np.arange(W)
    for ch in range(3):
        gain[:, ch] = np.interp(xs, xs[have], gain[have, ch])
    gain = cv2.GaussianBlur(gain[None], (0, 0), 8)[0]
    y = np.arange(H, dtype=np.float32)
    d = 1 - ss((y - y0) / (y_end - y0))
    m = cv2.dilate(skin_mask(rgb, band[0], y_end + 20).astype(np.uint8), np.ones((5, 5), np.uint8))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)
    return rgb * (1 + (gain[None] - 1) * (d[:, None, None] * m[..., None]))


def charm(a):
    """The garter charm in the CHARM box: what is not skin, pale skin included (the step-8 rows round the
    charm's lower half were drawn near-white): bool HxW."""
    y0, y1, x0, x1 = CHARM
    b = a[y0:y1, x0:x1].astype(np.float32)
    lum = b @ np.array([0.299, 0.587, 0.114], np.float32)
    skin = (b[..., 0] - b[..., 2] > -4) & (b[..., 0] > 225) & (lum > 215)
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = ~skin
    return m


# ------------------------------------------------------------------ 9e
def leg_edges(a):
    """Per row (SH_Y0 - 40 .. SH_Y1 + 40): outer_R, inner_R, inner_L, outer_L of the skin run holding each
    leg's centre line, followed from row to row (the train's pink trims beside the legs are never taken for
    leg), Gaussian-smoothed along y (sigma 6), widened by the outline (3 px). NaN elsewhere."""
    R, B = a[..., 0].astype(np.float32), a[..., 2].astype(np.float32)
    skin = np.zeros(a.shape[:2], np.uint8)
    y0, y1 = SH_Y0 - 40, SH_Y1 + 40
    skin[y0:y1, 300:700] = ((R - B > 4) & (R > 200))[y0:y1, 300:700]
    m = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    e = np.full((a.shape[0], 4), np.nan)
    cR, cL = 420.0, 540.0
    for y in range(y0, y1):
        d = np.diff(np.concatenate(([0], m[y].astype(np.int8), [0])))
        a_, b_ = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
        got = []
        for c in (cR, cL):
            k = np.nonzero((a_ <= c) & (b_ >= c))[0]
            got.append((a_[k[0]], b_[k[0]]) if len(k) else None)
        if got[0] and got[1] and got[0] != got[1]:
            e[y] = (got[0][0], got[0][1], got[1][0], got[1][1])
            cR, cL = (e[y, 0] + e[y, 1]) / 2, (e[y, 2] + e[y, 3]) / 2
    idx = np.arange(a.shape[0])
    k = np.exp(-0.5 * (np.arange(-18, 19) / 6.0) ** 2)
    k /= k.sum()
    for i in range(4):
        ok = ~np.isnan(e[:, i])
        f = np.interp(idx, idx[ok], e[ok, i])
        e[y0:y1, i] = np.convolve(np.pad(f, 18, mode="edge"), k, mode="valid")[y0:y1]
    e[:, 0] -= 3
    e[:, 1] += 3
    e[:, 2] -= 3
    e[:, 3] += 3
    return e


def reshape_legs(a):
    """9e: a more natural silhouette for the reference's legs, which taper fast below the junction and then
    run on as straight cylinders to the knee, with straight inner calves. Only outward moves, so nothing
    behind is uncovered: the outer thigh line is pulled towards the straight junction-knee line (SH_PULL)
    plus a convex bulge (SH_THIGH px), the inner calves bulge towards the gap (SH_CALF px). Each leg's row
    span is stretched linearly onto its new span (outline and shading move with it) and laid over the
    frame. The thighs' inner edges, the knees, ankles and feet stay. a: float HxWx3."""
    H_, W_ = a.shape[:2]
    E = leg_edges(a)
    y = np.arange(H_, dtype=np.float32)
    t = np.clip((y - SH_Y0) / (SH_KNEE - SH_Y0), 0, 1)
    on = ((y >= SH_Y0) & (y < SH_KNEE)).astype(np.float32)
    Tg = E.copy()
    for col, sgn in ((0, -1), (3, 1)):
        line = E[SH_Y0, col] + (E[SH_KNEE, col] - E[SH_Y0, col]) * t
        d = np.maximum(SH_PULL * sgn * (line - E[:, col]) + SH_THIGH * np.clip(np.sin(np.pi * t), 0, 1) ** 1.2, 0)
        Tg[:, col] = E[:, col] + sgn * np.nan_to_num(d) * on
    c0, c1 = SH_CALF_ROWS
    tc = np.clip((y - c0) / (c1 - c0), 0, 1)
    dI = SH_CALF * np.clip(np.sin(np.pi * tc ** 0.85), 0, 1) ** 1.5 * ((y >= c0) & (y <= c1))
    Tg[:, 1] = E[:, 1] + dI
    Tg[:, 2] = E[:, 2] - dI
    mapx = np.tile(np.arange(W_, dtype=np.float32), (H_, 1))
    alpha = np.zeros((H_, W_), np.float32)
    xs = np.arange(W_, dtype=np.float32)
    for r in range(SH_Y0, SH_Y1):
        for so, si, to, ti in ((E[r, 0], E[r, 1], Tg[r, 0], Tg[r, 1]), (E[r, 2], E[r, 3], Tg[r, 2], Tg[r, 3])):
            inside = (xs >= to - 1) & (xs <= ti + 1)
            mapx[r, inside] = so + (xs[inside] - to) * (si - so) / (ti - to)
            alpha[r] = np.maximum(alpha[r], np.clip(xs - to + 0.5, 0, 1) * np.clip(ti - xs + 0.5, 0, 1))
    mapy = np.repeat(y[:, None], W_, 1)
    warped = cv2.remap(a, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped * alpha[..., None] + a * (1 - alpha[..., None])


def slim_shoes(a):
    """9f: narrower shoes with a thinner, tapering platform (see the module notes). a: uint8 HxWx3 over the
    flat background; returns the same."""
    H_, W_ = a.shape[:2]
    p0, p1 = SHOE_P
    mapx = np.tile(np.arange(W_, dtype=np.float32), (H_, 1))
    mapy = np.repeat(np.arange(H_, dtype=np.float32)[:, None], W_, 1)
    x0, xm, x1 = SHOE_X
    cols = np.arange(int(x0), int(x1) + 1, dtype=np.float32)
    for y in range(SHOE_Y[0], H_):
        if y < p0:
            ys = float(y)
        elif y <= p0 + SHOE_F * (p1 - p0):
            ys = p0 + (y - p0) / SHOE_F
        else:
            ys = y + (1 - SHOE_F) * (p1 - p0)
        if ys <= SHOE_Y[1]:
            sc = 1 + (SHOE_S[0] - 1) * ss((ys - SHOE_Y[0]) / (SHOE_Y[1] - SHOE_Y[0]))
        elif ys <= p0:
            sc = SHOE_S[0] + (SHOE_S[1] - SHOE_S[0]) * (ys - SHOE_Y[1]) / (p0 - SHOE_Y[1])
        else:
            sc = SHOE_S[1] + (SHOE_S[2] - SHOE_S[1]) * min((ys - p0) / (p1 - p0), 1)
        # the toe ornament's rows (between the opening and the platform) keep its width
        w = ss((ys - (SHOE_Y[1] - 12)) / 10) * (1 - ss((ys - (p0 - 6)) / 10))
        si = sc + (max(sc, SHOE_PROT) - sc) * w
        ko, ks = [x0], [x0]
        for i, c in enumerate(SHOE_C):
            ko += [c - SHOE_HW * sc, c - SHOE_A * si, c + SHOE_A * si, c + SHOE_HW * sc]
            ks += [c - SHOE_HW, c - SHOE_A, c + SHOE_A, c + SHOE_HW]
            if i == 0:
                ko.append(xm)
                ks.append(xm)
        ko.append(x1)
        ks.append(x1)
        mapx[y, int(x0):int(x1) + 1] = np.interp(cols, ko, ks)
        mapy[y, int(x0):int(x1) + 1] = ys
    return cv2.remap(a, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ 9
def compose(cur, ref_rgba, save=lambda n, a: None):
    """cur: the step-8 frame (uint8 2280x960x3); ref_rgba: the reference (uint8 RGBA). Returns the
    step-9 frame (uint8 2640x960x3)."""
    legs = grow_legs(leg_mask(cur), cur, 1262, 2040)
    w = place(ref_rgba)
    rgb = w[..., :3] * 255 + T * (1 - w[..., 3:4])          # over the flat background
    save("9b_ref_placed.png", np.clip(rgb + 0.5, 0, 255).astype(np.uint8))
    rgb = match_legs(rgb, cur, legs)                          # 9c
    c = np.tile(T, (H, W, 1))
    c[:cur.shape[0]] = cur
    # the reference's own (smaller) garter charm goes: the original's charm is kept over it
    rc = cv2.dilate(charm(rgb).astype(np.uint8), np.ones((5, 5), np.uint8))
    rgb = cv2.inpaint(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), rc, 5, cv2.INPAINT_TELEA).astype(np.float32)
    y = np.arange(H, dtype=np.float32)
    k = (1 - np.clip((y - YC) / 20.0, 0, 1))[:, None] * np.ones((1, W), np.float32)
    # thigh skin: the step-8 rows between the original and the reference were drawn pale (a whitish band
    # below the garter) -> the original's skin down to TH[0], the colour-matched reference from TH[1]
    sk = np.zeros((H, W), bool)
    sk[:cur.shape[0]] = legs
    sk &= skin_mask(c, TH[0] - 12, YC + 24)
    sk = cv2.GaussianBlur(cv2.erode(sk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32),
                          (0, 0), 1.5)
    kt = np.clip((TH[1] - y) / (TH[1] - TH[0]), 0, 1)[:, None]
    k = k * (1 - sk) + np.minimum(k, kt) * sk
    ch = cv2.dilate(charm(c).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    ch = cv2.GaussianBlur(ch, (0, 0), 0.7)
    keep = np.maximum.reduce([k, frill_keep(), ch])[..., None]
    out = rgb * (1 - keep) + c * keep                          # 9d
    out = reshape_legs(out)                                     # 9e
    return slim_shoes(np.clip(out + 0.5, 0, 255).astype(np.uint8))    # 9f


def main():
    if sys.argv[1] == "--shoes-only":
        src, out = sys.argv[2:4]
        Image.fromarray(slim_shoes(np.asarray(Image.open(src).convert("RGB")))).save(out)
        print("saved", out)
        return
    step8, ref, out = sys.argv[1:4]
    cur = np.asarray(Image.open(step8).convert("RGB"))
    r = np.asarray(Image.open(ref).convert("RGBA"))
    Image.fromarray(compose(cur, r)).save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
