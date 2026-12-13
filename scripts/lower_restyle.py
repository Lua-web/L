"""Step 9 of extend_lower_body.py: restyle the lower outfit after the reference sheets (source/02-04).

The sheets show, under the white ruffled skirt, a long sheer train falling in cascading tiers on both
sides of the legs: deep periwinkle at the back, lavender and white chiffon in front, every tier ending in
pointed handkerchief tips (longest at the outer sides, about ankle high; shorter next to the legs), thin
gold edges, small sparkles, and gold chains with star charms hanging beside the legs. The shoes are white
platform heels with an ankle strap and a big pale lavender bow, over white frilled socks. Both are
redrawn here on top of the step-8 frame:

  9a train guide   the tiers (TIERS, back to front) drawn as sheer layers over each other from row YT:
                   fold shading and creases that gather towards the waist, a lighter turned-back rim and
                   a gold line along every pointed hem, wavy white side edges; the source's last rows
                   fade into them
  9b train pass    inpaint the crop rows 1180-2128 (feet left out): half scale strength 0.50 seed 3, then
                   full scale strength 0.35 seed 4, pasted with a 2 px feathered mask
  9c train clean   outside the tiers' union the frame is the step-8 legs on flat background (1 px
                   anti-aliased edge); the legs' own outline is put back and the 7 px strip round it
                   refilled from the cloth next to it (cloth only)
  9d train details drawn crisp after the model: the gold hem lines and white rims of every tier (as
                   much as the sheer tiers in front let through), small gold sparkles on the deep layers,
                   four gold chains with a cross-star charm and a small star each (CHAINS)
  9e shoes guide   the old boots and frill cleared; per foot a white frilled sock (frill + instep), a
                   white satin platform heel (toe box with a piped topline, platform with a gold sole
                   rim), an ankle strap with a big pale lavender bow (two loops, knot, two tails), a fine
                   gold chain V over the instep with a small star
  9f shoes pass    inpaint the feet crop at 2x, strength 0.40 seed 5; only the new silhouettes take the
                   model's pixels (anti-aliased), round them the background stays flat
  9g train lift    the faintest sheer parts inside the tiers are lifted towards pale white-lavender so
                   the cut-out's background flood stops at the train's edge; outside the tiers (off the
                   legs' outline) everything is background again. Last, the four curls the bust's frill
                   turns down below the train's first row (FRILL_HEM) are put back from step 8 on top

usage (step 9 alone, from a saved step-8 frame):
  python3 lower_restyle.py MODEL_DIR SOURCE.jpg STEP8.png OUT.png [WORK_DIR]
"""
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageFilter

H, W = 2280, 960
T = np.array((199, 201, 240), np.float32)


# ------------------------------------------------------------------ anti-aliased shapes
SS = 4                                              # supersampling


class Patch:
    """Coverage (0..1) of a shape on the frame grid, kept as the patch round its bounding box."""

    def __init__(self, a, x0, y0):
        self.a, self.x0, self.y0 = a, x0, y0

    def full(self):
        out = np.zeros((H, W), np.float32)
        h, w = self.a.shape
        ys, xs = slice(max(self.y0, 0), min(self.y0 + h, H)), slice(max(self.x0, 0), min(self.x0 + w, W))
        out[ys, xs] = self.a[ys.start - self.y0:ys.stop - self.y0, xs.start - self.x0:xs.stop - self.x0]
        return out


def _draw(pts, pad, fn):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    x0, y0 = int(np.floor(p[:, 0].min() - pad)), int(np.floor(p[:, 1].min() - pad))
    x1, y1 = int(np.ceil(p[:, 0].max() + pad)), int(np.ceil(p[:, 1].max() + pad))
    m = np.zeros(((y1 - y0) * SS, (x1 - x0) * SS), np.uint8)
    fn(m, (x0, y0))
    a = cv2.resize(m.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return Patch(a, x0, y0)


def _ss(pts, o):
    return np.round((np.asarray(pts, np.float64) - o) * SS).astype(np.int32)


def aa_poly(pts):
    return _draw(pts, 2, lambda m, o: cv2.fillPoly(m, [_ss(pts, o)], 1))


def aa_line(pts, width):
    return _draw(pts, width + 2, lambda m, o: cv2.polylines(m, [_ss(pts, o)], False, 1,
                                                             thickness=max(1, int(round(width * SS)))))


def aa_ellipse(c, ax, ang=0.0):
    r = max(ax) + 1

    def fn(m, o):
        cx, cy = (c[0] - o[0]) * SS, (c[1] - o[1]) * SS
        cv2.ellipse(m, (int(round(cx)), int(round(cy))), (max(1, int(round(ax[0] * SS))),
                                                          max(1, int(round(ax[1] * SS)))), ang, 0, 360, 1, -1)
    return _draw([(c[0] - r, c[1] - r), (c[0] + r, c[1] + r)], 1, fn)


def paint(im, p, col, k=1.0):
    """Blend colour col (3-vector or HxWx3) into im under coverage p (Patch or HxW) times k (scalar/HxW)."""
    if isinstance(p, Patch):
        h, w = p.a.shape
        y0, x0 = max(p.y0, 0), max(p.x0, 0)
        y1, x1 = min(p.y0 + h, H), min(p.x0 + w, W)
        if y1 <= y0 or x1 <= x0:
            return
        a = p.a[y0 - p.y0:y1 - p.y0, x0 - p.x0:x1 - p.x0]
        if not np.isscalar(k):
            a = a * k[y0:y1, x0:x1]
        else:
            a = a * k
        c = col[y0:y1, x0:x1] if np.ndim(col) == 3 else np.asarray(col, np.float32)
        sub = im[y0:y1, x0:x1]
        sub[:] = sub * (1 - a[..., None]) + c * a[..., None]
    else:
        a = np.clip(p * k, 0, 1)[..., None]
        im[:] = im * (1 - a) + np.broadcast_to(np.asarray(col, np.float32), im.shape) * a


def rim(a, width=1.0):
    """The ~width px band just inside the edge of coverage a (HxW)."""
    k = max(3, int(round(width * 2 + 1)))
    return np.clip(a - cv2.erode(a, np.ones((k, k), np.uint8)), 0, 1)


def star4(cx, cy, top, bot, side, inner):
    """A four-point (cross) star, longer below."""
    i = inner
    return [(cx, cy - top), (cx + i, cy - i), (cx + side, cy), (cx + i, cy + i), (cx, cy + bot),
            (cx - i, cy + i), (cx - side, cy), (cx - i, cy - i)]


def star5(cx, cy, r1, r2):
    ang = np.arange(10) * np.pi / 5 - np.pi / 2
    rad = np.where(np.arange(10) % 2 == 0, r1, r2)
    return [(cx + r * np.cos(a), cy + r * np.sin(a)) for r, a in zip(rad, ang)]


# ------------------------------------------------------------------ legs
def leg_mask(a, y0=1150, y1=2040, x0=280, x1=690):
    """Legs of the frame (skin colour, each row's span filled, outline included): bool HxW."""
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


# ------------------------------------------------------------------ 9a-9d, 9g train
YT = 1272                                   # first row of the tiers (the source's last rows fade into them)
Y_END = 2120                                # below the longest tips
# a tier hangs from row YT between its left edge (x a_top at YT -> a_bot at its corner tip) and its right
# edge (b_top -> b_bot); its hem is a row of n pointed tips from (a_bot, ya) to (b_bot, yb) (sag: extra
# drop in the middle) scooping up between two tips by amp x their gap; alpha: how much of what is behind
# it the sheer cloth hides; edges: its side edges that are seen (a: left, b: right)
TIERS = (
    # name     a_top a_bot b_top b_bot   ya    yb   sag  n  amp  colour           alpha edges seed
    ("back",    262, 250, 700, 712, 1800, 1800,  55,  9, 0.9, (150, 140, 228), 0.92, "",  11),
    ("L0",      122,  62, 372, 396, 2095, 1790,   0,  6, 1.0, (176, 164, 240), 0.75, "a", 12),
    ("R0",      586, 548, 821, 898, 1785, 2085,   0,  6, 1.0, (176, 164, 240), 0.75, "b", 13),
    ("L1",      118,  80, 368, 392, 1995, 1690,   0,  5, 1.0, (204, 196, 250), 0.55, "a", 14),
    ("R1",      590, 552, 822, 880, 1700, 1985,   0,  5, 1.0, (204, 196, 250), 0.55, "b", 15),
    ("L2",      114,  98, 362, 384, 1880, 1575,   0,  4, 0.9, (238, 234, 254), 0.40, "a", 16),
    ("R2",      596, 560, 823, 862, 1590, 1875,   0,  4, 0.9, (238, 234, 254), 0.40, "b", 17),
)
GOLD = np.array((222, 188, 116), np.float32)
GOLD_HI = np.array((250, 230, 160), np.float32)
GOLD_DK = np.array((170, 132, 76), np.float32)
GOLD_LINE = np.array((230, 200, 134), np.float32)     # the hem lines: a lighter, champagne gold
WHITE = np.array((250, 248, 255), np.float32)
P_TRAIN = ("masterpiece, best quality, layered sheer skirt, long train, handkerchief hem, pointed hem, cascading "
           "ruffles, translucent chiffon, white and lavender, periwinkle, gold trim, sparkles, starry, flowing "
           "fabric, pastel colors, soft shading, simple background, light purple background, anime")
N_TRAIN = ("lowres, blurry, deformed, text, watermark, 3d, realistic, dark, shadow, floor, bad anatomy, extra legs, "
           "extra feet, curtain rod, pole, solid color, nsfw")
TRAIN_BOX = (0, 1180, 960, 2128)
FEET_OFF = (335, 2004, 625, H)              # the feet are redrawn by 9e-9f: the train pass leaves them out


def tier_geom(spec):
    name, a_top, a_bot, b_top, b_bot, ya, yb, sag, n, amp, col, alpha, edges, seed = spec
    rng = np.random.RandomState(seed)
    u = np.linspace(0, 1, n + 1)
    u[1:-1] += rng.uniform(-0.25, 0.25, n - 1) / n
    xt = a_bot + (b_bot - a_bot) * u                       # tip x at the hem
    yt = ya + (yb - ya) * u + sag * np.sin(np.pi * u)
    yt[1:-1] += rng.uniform(-22, 22, n - 1)
    xtop = a_top + (b_top - a_top) * u                     # the folds' x at the top (gathered)
    ampl = amp * np.diff(xt) * rng.uniform(0.75, 1.2, n)
    cen = rng.uniform(0.35, 0.65, n)                       # where in each gap the hem is highest
    ph = rng.uniform(0, 6.3)

    def hem_f(x):
        x = np.asarray(x, np.float64)
        seg = np.clip(np.searchsorted(xt, x, side="right") - 1, 0, n - 1)
        s = np.clip((x - xt[seg]) / (xt[seg + 1] - xt[seg]), 0, 1)
        c = cen[seg]
        s2 = np.where(s < c, 0.5 * s / c, 0.5 + 0.5 * (s - c) / (1 - c))
        return yt[seg] + (yt[seg + 1] - yt[seg]) * s - ampl[seg] * (1 - np.abs(2 * s2 - 1) ** 2.2)

    y = np.arange(H, dtype=np.float64)
    wave = 3.5 * np.sin((y - YT) / 23.0 + ph) * np.clip((y - YT) / 80.0, 0, 1)    # the side edges flutter
    xa = a_top + (a_bot - a_top) * np.clip((y - YT) / (yt[0] - YT), 0, 1) ** 1.25 + wave
    xb = b_top + (b_bot - b_top) * np.clip((y - YT) / (yt[-1] - YT), 0, 1) ** 1.25 - wave
    k = np.clip((y[:, None] - YT) / (yt[None, :] - YT), 0, 1) ** 0.8
    xf = xtop[None, :] + (xt - xtop)[None, :] * k                  # the folds' x per row
    xf[:, 0], xf[:, -1] = xa, xb
    x = np.arange(W, dtype=np.float64)
    hem = hem_f(x)
    phase = np.zeros((H, W), np.float32)
    for r in range(YT - 12, Y_END):
        phase[r] = np.interp(x, xf[r], np.arange(n + 1))
    yy, xx = np.mgrid[0:H, 0:W]
    mask = (xx >= xa[:, None]) & (xx <= xb[:, None]) & (yy <= hem[None, :]) & (yy >= YT - 12)
    # coverage with a 1 px anti-aliased edge (sub-pixel distances to the hem and the side edges)
    cov = (np.clip(hem[None, :] - yy + 0.5, 0, 1) * np.clip(xx - xa[:, None] + 0.5, 0, 1)
           * np.clip(xb[:, None] - xx + 0.5, 0, 1)).astype(np.float32)
    cov[:YT - 12] = 0
    return dict(name=name, xf=xf, xt=xt, yt=yt, hem=hem, hem_f=hem_f, xa=xa, xb=xb, phase=phase, mask=mask,
                cov=cov, col=np.array(col, np.float32), alpha=alpha, edges=edges, n=n, seed=seed)


def train_tiers():
    geoms = [tier_geom(s) for s in TIERS]
    union = np.zeros((H, W), np.float32)
    for g in geoms:
        union = np.maximum(union, g["cov"])
    # how much of each tier the sheer tiers in front of it let through
    for i, g in enumerate(geoms):
        v = np.ones((H, W), np.float32)
        for f in geoms[i + 1:]:
            v *= 1 - f["alpha"] * f["cov"]
        g["vis"] = v
    return geoms, union


def train_guide(cur, keep, geoms):
    """cur: step-8 frame (uint8); keep: legs and the garter charm. Returns the guide (uint8) and the
    redraw mask (bool)."""
    base = cur.astype(np.float32).copy()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rows = (yy >= YT - 12) & (yy < Y_END)
    cloth = np.where(rows[..., None], T[None, None], base)
    for g in geoms:
        m = g["cov"][..., None]
        s = g["phase"] % 1.0
        ridge = np.cos(2 * np.pi * s)                      # 1 on the folds that end in the tips
        d = g["hem"][None, :] - yy                          # rows above the hem
        col = g["col"][None, None] + (np.sign(ridge) * np.abs(ridge) ** 0.6 * 14)[..., None]
        band = 5 + 8 * np.sin(np.pi * s)                    # the hem turned back, widest mid-gap
        rb = np.clip(1 - d / band, 0, 1)[..., None]
        col = col * (1 - rb * 0.7) + WHITE * rb * 0.7
        a = g["alpha"]
        new = cloth * (1 - a) + col * a
        for i in range(1, 2 * g["n"]):                     # creases up from the tips and the gaps' tops
            f = i / 2.0
            j = int(f)
            xf = g["xf"][:, j] if f == j else (g["xf"][:, j] + g["xf"][:, j + 1]) / 2
            ytip = g["yt"][j] if f == j else (g["yt"][j] + g["yt"][j + 1]) / 2
            fade = 0.35 + 0.65 * np.clip((yy[:, 0] - YT) / (ytip - YT), 0, 1) ** 1.5
            k = 0.6 if f == j else 0.32
            ln = np.clip(1.3 - np.abs(xx - xf[:, None]), 0, 1) * fade[:, None] * k
            new = new * (1 - ln[..., None]) + WHITE * ln[..., None]
            dk = np.clip(1.4 - np.abs(xx - xf[:, None] - 3.0), 0, 1) * fade[:, None] * k * 0.4
            new = new * (1 - dk[..., None]) + (g["col"] * 0.78) * dk[..., None]
        e = np.zeros((H, W), np.float32)
        if "a" in g["edges"]:
            e = np.maximum(e, np.clip(2.0 - np.abs(xx - g["xa"][:, None] - 1.0), 0, 1))
        if "b" in g["edges"]:
            e = np.maximum(e, np.clip(2.0 - np.abs(g["xb"][:, None] - xx - 1.0), 0, 1))
        new = new * (1 - e[..., None] * 0.8) + WHITE * e[..., None] * 0.8
        gl = np.clip(1.4 - np.abs(d - 0.7), 0, 1)[..., None]
        new = new * (1 - gl) + GOLD * gl
        cloth = cloth * (1 - m) + new * m
    img = base.copy()
    img[rows] = cloth[rows]
    for y in range(YT - 12, YT + 40):                       # the source's last rows fade into the tiers
        t = (y - (YT - 12)) / 52.0
        img[y] = base[y] * (1 - t) + img[y] * t
    img[keep] = base[keep]
    union = np.zeros((H, W), bool)
    for g in geoms:
        union |= g["mask"]
    old = (np.abs(base - T).max(2) > 8) & ~keep
    old[:YT] = False
    mask = ((cv2.dilate(union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            | (cv2.dilate(old.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)) & ~keep
    mask[:YT - 10] = False
    mask[Y_END:] = False
    x0, y0, x1, y1 = FEET_OFF
    mask[y0:y1, x0:x1] = False
    return np.clip(img + 0.5, 0, 255).astype(np.uint8), mask


def train_pass(sd, cur, g, m, seed=3, s1=0.50, s2=0.35):
    gi, mi = Image.fromarray(g), Image.fromarray((m * 255).astype(np.uint8))
    gc, mc = gi.crop(TRAIN_BOX), mi.crop(TRAIN_BOX)
    w, h = TRAIN_BOX[2] - TRAIN_BOX[0], TRAIN_BOX[3] - TRAIN_BOX[1]
    hw, hh = w // 2 // 8 * 8, h // 2 // 8 * 8                       # draft at half scale
    d = sd(gc.resize((hw, hh), Image.LANCZOS), mc.resize((hw, hh), Image.NEAREST), hw, hh, P_TRAIN, N_TRAIN, s1, seed)
    d = np.asarray(d.resize((w, h), Image.LANCZOS)).astype(np.float32)
    mf = np.asarray(mc.filter(ImageFilter.GaussianBlur(2))).astype(np.float32)[..., None] / 255
    base = np.asarray(gc).astype(np.float32) * (1 - mf) + d * mf
    base_u8 = np.clip(base + 0.5, 0, 255).astype(np.uint8)
    r = sd(Image.fromarray(base_u8), mc, w // 8 * 8, h // 8 * 8, P_TRAIN, N_TRAIN, s2, seed + 1)
    r = np.asarray(r.resize((w, h), Image.LANCZOS)).astype(np.float32)
    out = cur.astype(np.float32).copy()
    y0 = TRAIN_BOX[1]
    out[y0:y0 + h] = out[y0:y0 + h] * (1 - mf) + r * mf
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), base_u8


def train_clean(t, cur, legs, union):
    """Outside the tiers' union (rows YT+10..Y_END): the step-8 legs on flat background."""
    base = cur.astype(np.float32).copy()
    ld = cv2.dilate(legs.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    bg = ~ld
    bg[:YT + 10] = False
    bg[Y_END:] = False
    base[bg] = T
    w = union.copy()
    w[:YT + 10] = 1
    w[Y_END:] = 1
    out = t.astype(np.float32) * w[..., None] + base * (1 - w[..., None])
    x0, y0, x1, y1 = FEET_OFF                               # the feet stay as in step 8 (9e-9f redraw them)
    out[y0:y1, x0:x1] = cur[y0:y1, x0:x1]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def leg_edges(out, cur, legs, support=None, y0=YT - 10, y1=2000, ring=3, band=7, sigma=3.0):
    """Put back the legs' own outline (the step-8 pixels within `ring` px that are not background) and
    refill the strip round it (to `band` px) from the cloth next to it (normalised blur of the pixels
    outside the strip, within `support`)."""
    out = out.astype(np.float32).copy()
    curf = cur.astype(np.float32)
    L = legs.astype(np.uint8)
    R = cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1,) * 2)) > 0
    E = cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)) > 0
    rows = np.zeros(L.shape, bool)
    rows[y0:y1] = True
    valid = ~E if support is None else ~E & support
    valid = valid.astype(np.float32)
    num = cv2.GaussianBlur(out * valid[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(valid, (0, 0), sigma)[..., None]
    fill = num / np.maximum(den, 1e-4)
    s = sigma
    while (den[..., 0][E & ~R & rows] < 0.02).any() and s < 20:        # widen until every pixel has support
        s *= 1.5
        num = cv2.GaussianBlur(out * valid[..., None], (0, 0), s)
        den2 = cv2.GaussianBlur(valid, (0, 0), s)[..., None]
        weak = den < 0.02
        fill = np.where(weak, num / np.maximum(den2, 1e-4), fill)
        den = np.where(weak, den2, den)
    fill = np.where(den < 0.02, T, fill)                    # no cloth near (below the hem): background
    own = R & ((np.abs(curf - T).max(2) > 10) | legs)
    strip = E & ~own & rows
    out[strip] = fill[strip]
    rr = own & rows
    out[rr] = curf[rr]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# gold chains hanging over the train beside the legs, each with a small star on the way and a cross-star
# charm at its end: from (x0, y0) (the garter's end, the skirt's ruffled hem) to (x1, y1), bowing by sag
CHAINS = (
    # x0,   y0,   x1,   y1, sag, small star at
    (321, 1257, 323, 1598, 3.0, 0.52),          # from the garter, left of the viewer's left leg
    (233, 1268, 226, 1736, -4.0, 0.46),
    (640, 1262, 644, 1640, 3.0, 0.50),
    (752, 1282, 758, 1812, 4.0, 0.44),
)


def chain_path(x0, y0, x1, y1, sag, step=2.3):
    n = int(np.hypot(x1 - x0, y1 - y0) / step)
    t = np.linspace(0, 1, n + 1)
    cx, cy = (x0 + x1) / 2 + sag, (y0 + y1) / 2
    xs = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    ys = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    return xs, ys


def charm(im, cx, cy, gate, big=True):
    """A gold cross-star (top arm at cy), a lavender gem in the big one's centre."""
    top, bot, side, inner = (15, 19, 9.5, 2.6) if big else (5.5, 6.5, 4.0, 1.4)
    c = cy + top
    paint(im, aa_poly(star4(cx, c, top + 0.8, bot + 0.8, side + 0.8, inner + 0.5)), GOLD_DK, gate)
    paint(im, aa_poly(star4(cx, c, top, bot, side, inner)), GOLD, gate)
    paint(im, aa_poly([(cx, c - top + 1), (cx - inner + 0.3, c - inner), (cx - side + 1.2, c), (cx, c)]),
          GOLD_HI, gate)                                                # light on the upper-left facets
    if big:
        paint(im, aa_poly([(cx, c - 4.2), (cx + 3.0, c), (cx, c + 4.6), (cx - 3.0, c)]),
              np.array((160, 148, 236), np.float32), gate)
        paint(im, aa_ellipse((cx - 0.6, c - 1.0), (0.9, 0.9)), WHITE, gate)


def train_details(img, geoms, legs):
    """9d: gold hem lines, sparkles, chains and charms, drawn crisp on the cleaned train."""
    im = img.astype(np.float32).copy()
    gate = 1 - np.clip(cv2.GaussianBlur((cv2.dilate(legs.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                                        .astype(np.float32), (0, 0), 0.6), 0, 1)
    rng = np.random.RandomState(21)
    yy, xx = np.mgrid[0:H, 0:W]
    for g in geoms:
        vis = g["vis"] * gate
        # sparkles on the deep layers, seen through the tiers in front
        if g["name"] in ("back", "L0", "R0"):
            inside = g["mask"] & ((g["hem"][None, :] - yy) > 10) & (yy > YT + 120) & (vis > 0.3)
            ys, xs = np.nonzero(inside)
            for _ in range(60 if g["name"] == "back" else 34):
                i = rng.randint(len(ys))
                sx, sy = float(xs[i]), float(ys[i])
                r = rng.uniform(2.2, 5.0)
                col = GOLD_HI if rng.rand() < 0.75 else WHITE
                if r < 3.0:
                    paint(im, aa_ellipse((sx, sy), (0.8, 0.8)), col, vis * 0.9)
                else:
                    paint(im, aa_poly(star4(sx, sy, r, r, r * 0.7, r * 0.18)), col, vis * 0.9)
        # the hem's turned-back rim and gold line, and the white side edges
        x0 = int(np.floor(min(g["xt"][0], g["xt"][-1]))) + 1
        x1 = int(np.ceil(max(g["xt"][0], g["xt"][-1]))) - 1
        xs = np.arange(x0, x1 + 0.01, 0.25)
        hy = g["hem_f"](xs)
        paint(im, aa_line(np.stack([xs, hy - 1.9], 1), 1.2), WHITE, vis * 0.55)
        paint(im, aa_line(np.stack([xs, hy - 0.6], 1), 1.15), GOLD_LINE, vis * 0.95)
        for e, xe in (("a", g["xa"]), ("b", g["xb"])):
            if e in g["edges"]:
                ycor = int(g["yt"][0] if e == "a" else g["yt"][-1])
                # from the train's first row: the frill's curls (put back last) cover its top, and
                # without it the faint top of the side edge is lost to the cut-out
                ys_ = np.arange(YT - 10, ycor - 1)
                sgn = 1 if e == "a" else -1
                fade = np.clip((np.arange(H) - (YT - 12)) / 6.0, 0, 1)[:, None]
                paint(im, aa_line(np.stack([xe[ys_] + sgn * 1.2, ys_], 1), 1.3), WHITE, vis * 0.7 * fade)
    for x0, y0, x1, y1, sag, at in CHAINS:
        xs, ys = chain_path(x0, y0, x1, y1, sag)
        for i in range(len(xs)):
            ax = (1.5, 0.8) if i % 2 == 0 else (0.8, 1.25)
            ang = np.degrees(np.arctan2(ys[min(i + 1, len(xs) - 1)] - ys[max(i - 1, 0)],
                                        xs[min(i + 1, len(xs) - 1)] - xs[max(i - 1, 0)]))
            paint(im, aa_ellipse((xs[i] + 0.4, ys[i] + 0.4), (ax[0] + 0.3, ax[1] + 0.3), ang), GOLD_DK, gate * 0.6)
            paint(im, aa_ellipse((xs[i], ys[i]), ax, ang), GOLD if i % 2 == 0 else GOLD_HI, gate)
        k = int(round(at * (len(xs) - 1)))
        charm(im, xs[k], ys[k] - 2, gate, big=False)
        charm(im, x1, y1, gate, big=True)
    return np.clip(im + 0.5, 0, 255).astype(np.uint8)


TINT = np.array((18, 12, 10), np.float32)      # pale white-lavender: the direction faint cloth is lifted in
LIFT = 24.0                                     # minimum distance from the background (levels, RGB norm)


def train_lift(img, legs, union, cur):
    """9g: the cut-out's background flood grows through pixels within 0.07 of the background, so the
    train's faintest sheer parts would be cut away. Inside the tiers (legs out), pixels closer than LIFT
    to the background move away from it along the pale white-lavender axis only (their hue difference is
    kept; the lift fades in over the source's last rows). Outside the tiers, off the legs' own outline,
    rows YT+10..Y_END become background, and above them the rows that were background in step 8."""
    f = img.astype(np.float32)
    delta = f - T
    inside = (cv2.erode((union > 0.99).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~legs
    inside[:YT - 10] = False
    inside[Y_END:] = False
    u = TINT / np.linalg.norm(TINT)
    a = delta @ u
    r = delta - a[..., None] * u
    need = np.sqrt(np.maximum(LIFT ** 2 - (r ** 2).sum(2), 0))
    n = np.linalg.norm(delta, axis=2)
    m = np.maximum(need - np.abs(a), 0) * np.clip((45.0 - n) / 15.0, 0, 1)
    sigma = np.clip(1 + a / 6.0, -1, 1)
    lifted = T + r + (a + m * sigma)[..., None] * u
    w = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.0) * inside
    w *= np.clip((np.arange(H) - (YT - 10)) / 50.0, 0, 1)[:, None]     # fades in below the source's rows
    out = f * (1 - w[..., None]) + lifted * w[..., None]
    ring = cv2.dilate(legs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    outside = (union == 0) & ~ring
    outside[:YT - 10] = False
    outside[YT - 10:YT + 10] &= np.abs(cur[YT - 10:YT + 10].astype(np.float32) - T).max(2) < 8   # source rows: bg only
    outside[Y_END:] = False
    x0, y0, x1, y1 = FEET_OFF
    outside[y0:y1, x0:x1] = False
    out[outside] = T
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# The bust's frill turns its hem down into four curls that hang below YT-10, where the train pass starts:
# per column, the lower edge (just under the dark outline) of each curl in 8_tidy.png, (x, y). Above it the
# step-8 pixels come back on top of the train, so the curls are not cut flat and the train and its
# chains hang from under them.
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
    """Coverage of the frill's curls below YT-10 (1 px anti-aliased lower edge)."""
    k = np.zeros((H, W), np.float32)
    y = np.arange(H, dtype=np.float32)[:, None]
    for pts in FRILL_HEM:
        px, py = np.array(pts, np.float32).T
        xs = np.arange(int(np.ceil(px[0])), int(np.floor(px[-1])) + 1)
        yf = np.interp(xs, px, py)
        k[:, xs] = np.maximum(k[:, xs], np.clip(yf[None, :] - y + 0.5, 0, 1))
    k = cv2.GaussianBlur(k, (0, 0), 0.6)
    k[:YT - 10] = 0
    return k


def restore_frill(img, cur):
    k = frill_keep()[..., None]
    out = img.astype(np.float32) * (1 - k) + cur.astype(np.float32) * k
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 9e-9f shoes
FEET = (
    dict(ankle=(395, 431), side=-1),        # viewer's left (the character's right foot): ankle span, outward
    dict(ankle=(522, 559), side=1),
)
Y_FRILL = (2014, 2025)                      # the sock frill's band (scallops below it to ~2030)
Y_STRAP = (2030, 2040)
Y_VAMP = 2097                               # the vamp's topline at its sides
Y_PLAT = (2146, 2181)                       # the platform's front face
FEET_BOX = (330, 2014, 630, 2210)
SHOES_CROP = (300, 1960, 660, 2240)
SHADE = np.array((206, 198, 242), np.float32)
DEEP = np.array((170, 160, 228), np.float32)
LINE = np.array((116, 108, 180), np.float32)
SOCK = np.array((248, 247, 254), np.float32)
SOCK_SH = np.array((216, 210, 242), np.float32)
SOCK_LINE = np.array((176, 170, 220), np.float32)
BOW = np.array((214, 206, 252), np.float32)
BOW_DK = np.array((168, 154, 236), np.float32)
BOW_HI = np.array((244, 240, 255), np.float32)
BOW_LINE = np.array((134, 122, 200), np.float32)
P_SHOES = ("masterpiece, best quality, feet, standing, white platform high heels, platform shoes, white satin, "
           "ankle strap, big lavender ribbon bow at ankle, white frilled socks, gold chain, gold trim, soft shading, "
           "pastel colors, simple background, light purple background, anime")
N_SHOES = ("lowres, bad anatomy, extra feet, deformed, blurry, text, watermark, shadow, floor, reflection, boots, "
           "laces, lace-up, purple shoes, black shoes, sneakers, dark, 3d, realistic")


def old_shoes(cur):
    im = cur.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    lum = (R * 0.3 + G * 0.59 + B * 0.11) / 255
    sat = (im.max(2) - im.min(2)) / 255
    dist = np.linalg.norm(im - T, axis=2) / 255
    x0, y0, x1, y1 = FEET_BOX
    box = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    skin = (R - B > 4) & (R > 200)
    frill = (lum > 0.86) & (sat < 0.14) & (yy < 2040)
    shoe = box & (dist > 0.06) & ~skin & ~frill
    shoe = cv2.morphologyEx(shoe.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return shoe, frill & box


def side_curve(x0, x1, y0, y1, p, n=40):
    ys = np.linspace(y0, y1, n)
    return [(x0 + (x1 - x0) * ((y - y0) / (y1 - y0)) ** p, y) for y in ys]


def rrect(x0, y0, x1, y1, rt, rb, n=8):
    pts = []
    for (cx, cy, r, a0) in ((x0 + rt, y0 + rt, rt, np.pi), (x1 - rt, y0 + rt, rt, 1.5 * np.pi),
                            (x1 - rb, y1 - rb, rb, 0.0), (x0 + rb, y1 - rb, rb, 0.5 * np.pi)):
        for k in np.linspace(a0, a0 + 0.5 * np.pi, n):
            pts.append((cx + r * np.cos(k), cy + r * np.sin(k)))
    return pts


def sorted_ring(pts, cx, cy):
    """The points of a convex outline in order round (cx, cy)."""
    p = np.asarray(pts, np.float64)
    return p[np.argsort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))]


def platform_guide(cur):
    """9e. Returns the guide (uint8), the redrawn area (bool) and the new silhouettes' coverage."""
    base = cur.astype(np.float32).copy()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    old, frill_old = old_shoes(cur)
    R, B = base[..., 0], base[..., 2]
    skin = (R - B > 4) & (R > 200)
    gone = (cv2.dilate((old | frill_old).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (yy >= Y_FRILL[0] + 1)
    gone &= ~(skin & (yy < Y_FRILL[0] + 7))                 # the leg's end under the new frill stays
    base[gone] = T
    im = base.copy()
    sil = np.zeros((H, W), np.float32)
    for f in FEET:
        al, ar = f["ankle"]
        side = f["side"]
        ca = (al + ar) / 2
        ct = ca + side * 6                                   # the toes point a little outward
        # ---- shapes
        sock = aa_poly(side_curve(al, ct - 20, Y_FRILL[0] + 4, Y_VAMP + 14, 1.8)
                       + side_curve(ar, ct + 20, Y_FRILL[0] + 4, Y_VAMP + 14, 1.8)[::-1]).full()

        def toe_half(y):                                     # rounded toe: widest low down, round end
            if y < 2134:
                return 19.5 + 6.5 * np.sin(np.pi / 2 * np.clip((y - Y_VAMP) / 37.0, 0, 1))
            return 26 * np.sqrt(max(1 - ((y - 2134) / 20.0) ** 2, 0))

        def top_c(x):                                        # the vamp's topline dips mid-front
            return Y_VAMP + 9 * np.exp(-((x - ct) / 10.5) ** 2)
        ys = np.linspace(Y_VAMP, 2154, 30)
        toe = aa_poly([(ct - toe_half(y), y) for y in ys] + [(ct + toe_half(y), y) for y in ys[::-1]]
                      + [(x, top_c(x)) for x in np.linspace(ct + 19.5, ct - 19.5, 30)]).full()
        py0, py1 = Y_PLAT
        # platform: its front face widens a little to the sole, the sole's front edge bows out
        pl = rrect(ct - 27, py0, ct + 27, py1 - 3, 8, 2)
        pl = [(x + np.sign(x - ct) * 2.0 * np.clip((y - py0) / (py1 - py0), 0, 1), y) for x, y in pl]
        pl += [(ct + 29 - 3 * (1 - np.cos(k)) , py1 - 3 + 3 * np.sin(k)) for k in np.linspace(0, np.pi / 2, 4)]
        pl += [(ct - 29 + 3 * (1 - np.cos(k)), py1 - 3 + 3 * np.sin(k)) for k in np.linspace(np.pi / 2, 0, 4)]
        plat = aa_poly(sorted_ring(pl, ct, (py0 + py1) / 2)).full()
        strap = aa_poly([(al - 2.5, Y_STRAP[0]), (ar + 2.5, Y_STRAP[0]), (ar + 2.0, Y_STRAP[1]),
                         (al - 2.0, Y_STRAP[1])]).full()
        hw = (ar - al) / 2 + 13                              # the frill flares out
        frill = aa_poly([(ca - hw + 3, Y_FRILL[0] + 1), (ca + hw - 3, Y_FRILL[0] + 1),
                         (ca + hw, Y_FRILL[1]), (ca - hw, Y_FRILL[1])]).full()
        scx = np.linspace(ca - hw + 4, ca + hw - 4, 8)
        for i, sx in enumerate(scx):
            frill = np.maximum(frill, aa_ellipse((sx, Y_FRILL[1] + 0.5), (5.2, 4.2 + (i % 2) * 0.8)).full())
        # ---- paint: instep sock, toe box, platform, strap, chain, frill, bow
        k = np.clip(np.abs(xx - ca) / ((ar - al) / 2 + 10), 0, 1)
        sk = SOCK + (SOCK_SH - SOCK) * (k ** 2 * 0.8)[..., None]
        sk = sk + (SOCK_SH - SOCK) * (np.clip((yy - 2084) / 22.0, 0, 1) * 0.4)[..., None]   # in the vamp's shade
        paint(im, sock, sk)
        paint(im, rim(sock) * (1 - toe) * (yy > Y_STRAP[1]), SOCK_LINE)
        kt = np.clip(np.abs(xx - ct) / 25.0, 0, 1)
        body = WHITE + (SHADE - WHITE) * (kt ** 2.2)[..., None]
        body = body + (DEEP - WHITE) * (np.clip((yy - 2130) / 22.0, 0, 1) * 0.35 * (0.4 + 0.6 * kt))[..., None]
        hl = np.exp(-(((xx - (ct - side * 5)) / 6.5) ** 2 + ((yy - 2116) / 6.0) ** 2))
        body = body + (255 - body) * (hl * 0.8)[..., None]
        paint(im, toe, body)
        paint(im, rim(toe) * (yy > top_c(xx) + 1.5), LINE)
        paint(im, aa_line([(x, top_c(x) + 0.7) for x in np.linspace(ct - 20, ct + 20, 40)], 1.3).full() * toe,
              np.array((184, 172, 234), np.float32))                         # piped topline
        kp = np.clip((yy - py0) / (py1 - py0), 0, 1)
        kx = np.clip(np.abs(xx - ct) / 28.0, 0, 1)
        pc = WHITE + (SHADE - WHITE) * (kp ** 1.3 * 0.9)[..., None] + (DEEP - WHITE) * (kx ** 3 * 0.35)[..., None]
        paint(im, plat, pc)
        paint(im, plat * (np.abs(yy - (py0 + 1.5)) < 1.2) * (kx < 0.8), SHADE * 0.5 + DEEP * 0.5)  # the toe's seat
        paint(im, plat * ((yy > py1 - 4.2) & (yy <= py1 - 1.6)), GOLD)                        # gold sole rim
        paint(im, rim(plat), LINE)
        paint(im, strap, WHITE + (SHADE - WHITE) * (k ** 2 * 0.7)[..., None])
        paint(im, rim(strap), np.array((150, 140, 212), np.float32))
        for xs in (al + 4.5, ar - 4.5):                     # a fine gold chain V over the instep
            n = 22
            ang = np.degrees(np.arctan2(2104 - Y_STRAP[1], ct - xs))
            for i in range(n):
                t0 = (i + 0.5) / n
                px, py = xs + (ct - xs) * t0, Y_STRAP[1] + 1 + (2104 - Y_STRAP[1] - 1) * t0
                paint(im, aa_ellipse((px, py), (1.5, 0.8), ang + (0 if i % 2 else 90)),
                      GOLD if i % 2 == 0 else GOLD_HI, sock * 0.9)
        paint(im, aa_poly(star5(ct, 2104, 4.6, 1.9)), GOLD)
        paint(im, aa_poly(star5(ct, 2104, 3.2, 1.3)), GOLD_HI)
        # sock frill: white ruffle, lavender in the folds between the scallops
        fold = 0.5 + 0.5 * np.cos((xx - scx[0]) / (scx[1] - scx[0]) * 2 * np.pi)
        fc = WHITE + (SOCK_SH - WHITE) * ((1 - fold) * np.clip((yy - Y_FRILL[0]) / 12.0, 0, 1) * 0.9)[..., None]
        paint(im, frill, fc)
        paint(im, rim(frill), SOCK_LINE)
        for sx in (scx[:-1] + scx[1:]) / 2:
            paint(im, aa_line([(sx, Y_FRILL[1] + 3), (sx + 0.5, Y_FRILL[0] + 4)], 1.0), SOCK_LINE, frill * 0.6)
        # the bow, on the outer side of the strap: two tails, two loops, the knot
        bx, by = ((al + 3) if side < 0 else (ar - 3)), 2037
        bow = np.zeros((H, W), np.float32)
        for dx, dy in ((-12, 40), (7, 44)):
            tail = aa_poly([(bx - 3, by + 2), (bx + dx - 4.2, by + dy - 2), (bx + dx, by + dy - 7),
                            (bx + dx + 4.2, by + dy), (bx + 3, by + 2)]).full()
            paint(im, tail, BOW + (BOW_DK - BOW) * (np.clip((yy - by) / 40.0, 0, 1) * 0.55)[..., None])
            paint(im, rim(tail), BOW_LINE)
            bow = np.maximum(bow, tail)
        for sg, tilt in ((-1, -14), (1, 14)):
            lc = (bx + sg * 12.5, by - 4)
            loop = aa_ellipse(lc, (13.0, 9.0), tilt).full()
            sh = np.clip((yy - (lc[1] - 2)) / 9.0, 0, 1)
            paint(im, loop, BOW + (BOW_DK - BOW) * (sh * 0.6)[..., None])
            paint(im, loop * np.exp(-(((xx - (lc[0] - sg * 2)) / 5.5) ** 2 + ((yy - (lc[1] - 4)) / 2.4) ** 2)), BOW_HI)
            paint(im, aa_ellipse((lc[0] + sg * 2.0, lc[1] + 0.8), (6.5, 3.6), tilt), BOW_DK)
            paint(im, rim(loop), BOW_LINE)
            bow = np.maximum(bow, loop)
        knot = aa_ellipse((bx, by), (5.0, 5.4)).full()
        paint(im, knot, BOW_DK * 0.5 + BOW * 0.5)
        paint(im, rim(knot), BOW_LINE)
        paint(im, aa_ellipse((bx, by - 0.5), (1.8, 1.8)), GOLD_HI)
        sil = np.maximum.reduce([sil, sock, toe, plat, strap, frill, bow, knot])
    region = gone | (sil > 0)
    return np.clip(im + 0.5, 0, 255).astype(np.uint8), region, sil, base


def shoes_pass(sd, g, region, sil, base, seed=5, strength=0.40):
    """9f: the model redraws the feet crop at 2x; only the new silhouettes take its pixels."""
    x0, y0, x1, y1 = SHOES_CROP
    w, h = x1 - x0, y1 - y0
    mask = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gc = Image.fromarray(g[y0:y1, x0:x1])
    mc = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8))
    r = sd(gc.resize((w * 2, h * 2), Image.LANCZOS), mc.resize((w * 2, h * 2), Image.NEAREST), w * 2, h * 2,
           P_SHOES, N_SHOES, strength, seed)
    r = np.asarray(r.convert("RGB").resize((w, h), Image.LANCZOS)).astype(np.float32)
    out = base.astype(np.float32).copy()
    a = sil[y0:y1, x0:x1, None]
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + r * a
    out[:Y_FRILL[0] - 2] = g[:Y_FRILL[0] - 2]                # nothing changes above the frill (ankles)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 9
def restyle(sd, cur, src, save=lambda n, a: None):
    """cur: the step-8 frame (uint8 HxWx3); src: 01_original (unused, kept for the caller). Returns the
    step-9 frame."""
    legs = leg_mask(cur)
    charm_ = np.zeros_like(legs)
    charm_[1262:1322, 388:424] = True                        # the garter charm hangs over the train
    geoms, _ = train_tiers()
    g, m = train_guide(cur, legs | charm_, geoms)            # 9a
    save("9a_train_guide.png", g)
    t, draft = train_pass(sd, cur, g, m)                     # 9b
    save("9b_train_draft.png", draft)
    save("9b_train.png", t)
    return finish(sd, cur, t, save)


def finish(sd, cur, t, save=lambda n, a: None):
    """9c-9g on the train pass's output t."""
    legs = leg_mask(cur)
    geoms, union = train_tiers()
    t = train_clean(t, cur, legs, union)                     # 9c
    legs_g = grow_legs(legs, cur, 1262, 2040)
    t = leg_edges(t, cur, legs_g, support=union > 0.5, y1=Y_FRILL[0] + 2)
    save("9c_train_clean.png", t)
    t = train_details(t, geoms, legs_g)                      # 9d
    save("9d_train_details.png", t)
    sg, region, sil, base = platform_guide(t)                # 9e
    save("9e_shoes_guide.png", sg)
    out = shoes_pass(sd, sg, region, sil, base)              # 9f
    save("9f_shoes.png", out)
    out = train_lift(out, legs_g | (sil > 0), union, cur)    # 9g
    return restore_frill(out, cur)


def main():
    model_dir, src_path, step8_path, out_path = sys.argv[1:5]
    work = sys.argv[5] if len(sys.argv) > 5 else None
    save = (lambda n, a: Image.fromarray(a).save(os.path.join(work, n))) if work else (lambda n, a: None)
    if work:
        os.makedirs(work, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from extend_lower_body import Inpainter
    src = np.asarray(Image.open(src_path).convert("RGB"))
    cur = np.asarray(Image.open(step8_path).convert("RGB"))
    out = restyle(Inpainter(model_dir), cur, src, save)
    Image.fromarray(out).save(out_path)
    print("saved", out_path)


if __name__ == "__main__":
    main()
