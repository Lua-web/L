"""Step 9 of extend_lower_body.py: restyle the lower outfit so it matches the upper one.

The step-8 frame's train (a heavy lavender curtain) and lace-up purple ankle boots did not match the
light white-and-lavender chiffon of the dress above, nor the reference sheets (sheer layered train with
gold-edged hems; pale pumps, a lavender ribbon wrapped round the ankle, crossed over the instep and tied
in a bow, a gold star on the toe). Both are redrawn here on top of the step-8 frame:

  9a train guide   rows >= 1272 behind the legs: a long back layer (high-low hem, longest behind the
                   legs, ruffled band, gold trim) and a shorter whiter outer tier, both starting from the
                   source's own fold colours (rows 1262-1280 of 01_original); a few gold sparkles
  9b train pass    inpaint the crop rows 1180-2020: half scale strength 0.65 seed 3, then full scale
                   strength 0.40 seed 4, pasted with a 2 px feathered mask
  9c train clean   outside the new train shape the frame goes back to the step-8 legs on flat
                   background (the model drew grey bars where the old train had been beside the
                   ankles); the legs' own outline is put back and the 7 px strip round it refilled from
                   the cloth next to it
  9d shoes guide   pumps: the old toe box kept as the shoe's shape, an open instep showing the white sock,
                   the topline piped, lavender ribbon (ankle wrap, cross, bow with a gold knot), heel, a
                   clean five-point gold star; what is left of the old boots becomes background
  9e shoes pass    inpaint the feet crop at 2x, strength 0.42 seed 5, 1 px feathered mask; outside the
                   new silhouettes (1 px allowed for anti-aliasing) the background is flat again and the
                   sock frills are the step-8 pixels
  9f train lift    the faintest sheer parts of the train (a few levels off the background) are lifted
                   towards pale white-lavender, so the cut-out's background flood stops at the train's edge;
                   the light rim outside the hem trim, and the light strip beside the legs below the hem,
                   are flattened to background
  9g hem ends       where the hem passes behind a leg, its trim line is carried on to the leg's outline
                   (hand-picked list HEM_ENDS); the old frill tip left loose by the new shoes is cleared

usage (step 9 alone, from a saved step-8 frame):
  python3 lower_restyle.py MODEL_DIR SOURCE.jpg STEP8.png OUT.png [WORK_DIR]
"""
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

H, W = 2280, 960
T = np.array((199, 201, 240), np.float32)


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


# ------------------------------------------------------------------ 9a-9c, 9f train
YT = 1272                                   # first row the train is redrawn from (blend from YT - 10)
P_TRAIN = ("masterpiece, best quality, see-through skirt, layered skirt, long sheer train, white and lavender "
           "chiffon, frilled hem, ruffles, gold trim, sparkles, flowing fabric, pastel colors, soft shading, "
           "simple background, light purple background, anime")
N_TRAIN = ("lowres, blurry, deformed, text, watermark, 3d, realistic, dark, shadow, floor, bad anatomy, extra legs, "
           "extra feet, curtain, solid color, nsfw")
TRAIN_BOX = (0, 1180, 960, 2020)


def train_geometry():
    x = np.arange(W, dtype=np.float32)

    def xl(y):                              # outer edges flare a little towards the hem
        return np.interp(y, [YT, 1500, 1960], [116, 96, 70])

    def xr(y):
        return np.interp(y, [YT, 1500, 1960], [822, 842, 870])
    c = 470.0
    # long back layer: high-low hem (longest behind the legs), ruffled scallops
    hemA = (1830 + 120 * np.cos(np.clip((x - c) / 420.0, -1, 1) * np.pi / 2) + 15 * np.sin(x / 29.0)
            + 6 * np.sin(x / 11.0 + 1.0))
    # outer short tier: longest at the sides where the source's side layers hang, scallops
    hemB = (1500 + 85 * np.clip(np.abs(x - c) / 360.0, 0, 1) ** 1.5 + 13 * np.sin(x / 23.0 + 0.8)
            + 5 * np.sin(x / 9.0))
    return xl, xr, hemA, hemB


def train_shape():
    """The new train's area (with a 4-6 px margin), rows YT..2000."""
    xl, xr, hemA, _ = train_geometry()
    x = np.arange(W)
    new = np.zeros((H, W), bool)
    for y in range(YT, 2000):
        new[y] = (x >= xl(y) - 4) & (x <= xr(y) + 4) & (y <= hemA + 6)
    return new


def train_guide(cur, legs, src_rows):
    """cur: step-8 frame (uint8). Returns guide (uint8) and the redraw mask (bool)."""
    img = cur.astype(np.float32).copy()
    yy, xx = np.mgrid[0:H, 0:W]
    xl, xr, hemA, hemB = train_geometry()
    x = np.arange(W, dtype=np.float32)
    rng = np.random.RandomState(9)
    fold = (np.sin(x / 19.0) + 0.6 * np.sin(x / 7.3 + 1.0) + 0.4 * np.sin(x / 41.0 + 2.0)) / 2.0
    tex = src_rows.astype(np.float32).mean(0)                     # the source's last rows (fold colours)
    sheer = (tex[:, 2] - tex[:, 0] > 12) & (np.abs(tex - T).max(1) > 6)   # lavender cloth, not skin / bg
    idx = np.nonzero(sheer)[0]
    for ch in range(3):
        tex[:, ch] = np.interp(x, idx, tex[idx, ch])
    old = (np.abs(img - T).max(2) > 8) & ~legs
    old[:YT] = False
    for y in range(YT, 2000):
        row = np.repeat(T[None], W, 0)
        inside = (x >= xl(y)) & (x <= xr(y))
        a_in = inside & (y <= hemA)
        b_in = inside & (y <= hemB)
        depth = np.clip((y - YT) / 500.0, 0, 1)
        # long layer: source fold colours at the top -> lighter, softer lavender towards the hem
        baseA = tex * (1 - depth) + np.array((214, 207, 250), np.float32) * depth
        colA = baseA + (fold * 9)[:, None]
        dA = hemA - y
        rb = np.clip(dA / 18.0, 0, 1)[:, None]                                            # ruffle band
        ruff = np.array((242, 238, 254), np.float32) * (1 - rb) + np.array((200, 190, 244), np.float32) * rb
        colA = np.where((dA < 22)[:, None], ruff, colA)
        colA = np.where((dA < 2.5)[:, None], np.array((228, 200, 142), np.float32), colA)  # gold trim
        row[a_in] = colA[a_in] * 0.85 + T * 0.15
        # outer tier: whiter chiffon over it
        colB = np.array((228, 222, 251), np.float32) + (fold * 8)[:, None]
        tB = np.clip((y - YT) / 140.0, 0, 1)                   # continue the source's side layers first
        colB = colB * tB + (tex + (fold * 6)[:, None]) * (1 - tB)
        dB = hemB - y
        rb = np.clip(dB / 16.0, 0, 1)[:, None]
        ruff = np.array((248, 245, 255), np.float32) * (1 - rb) + np.array((208, 200, 246), np.float32) * rb
        colB = np.where((dB < 19)[:, None], ruff, colB)
        colB = np.where((dB < 2.5)[:, None], np.array((230, 202, 145), np.float32), colB)
        row[b_in] = colB[b_in] * 0.8 + row[b_in] * 0.2
        img[y] = row
    # a few small gold four-point sparkles on the long layer
    for _ in range(16):
        sx, sy = rng.randint(90, 870), rng.randint(1560, 1900)
        if sy > hemA[sx] - 30 or sy < hemB[sx] + 25 or legs[max(sy - 12, 0):sy + 12, max(sx - 12, 0):sx + 12].any():
            continue
        r = rng.randint(4, 7)
        star = (np.abs(xx - sx) * np.abs(yy - sy) < r * 0.9) & (np.abs(xx - sx) + np.abs(yy - sy) < r * 1.6)
        img[star] = (242, 218, 150)
    keep = legs.copy()
    img[keep] = cur[keep]
    img[:YT] = cur[:YT]
    for y in range(YT - 10, YT + 10):                              # cross-fade into the source rows
        t = (y - (YT - 10)) / 20.0
        img[y] = cur[y] * (1 - t) + img[y] * t
        img[y][keep[y]] = cur[y][keep[y]]
    new = np.zeros((H, W), bool)
    for y in range(YT, 2000):
        new[y] = (x >= xl(y) - 4) & (x <= xr(y) + 4) & (y <= hemA + 6)
    mask = (new | cv2.dilate(old.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)) & ~keep
    mask[:YT - 10] = False
    mask[2000:] = False
    return np.clip(img + 0.5, 0, 255).astype(np.uint8), mask


def train_pass(sd, cur, g, m, seed=3, s1=0.65, s2=0.40):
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


def train_clean(t, cur, legs):
    """Outside the new train shape: the step-8 legs on flat background (3 px feather)."""
    new = train_shape().astype(np.uint8)
    out_ = new == 0
    out_[:YT + 10] = False
    out_[2000:] = False
    base = cur.astype(np.float32).copy()
    ld = cv2.dilate(legs.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    base[out_ & ~ld] = T
    d = cv2.distanceTransform((new == 0).astype(np.uint8), cv2.DIST_L2, 3)     # distance to the new shape
    w = (np.clip(d / 3.0, 0, 1) * out_)[..., None]
    return np.clip(t.astype(np.float32) * (1 - w) + base * w + 0.5, 0, 255).astype(np.uint8)


def leg_edges(out, cur, legs, y0=YT - 10, y1=2000, ring=3, band=7, sigma=3.0):
    """Put back the legs' own outline (the step-8 pixels within `ring` px that are not background) and
    refill the strip round it (to `band` px) from the cloth next to it (normalised blur)."""
    out = out.astype(np.float32).copy()
    curf = cur.astype(np.float32)
    L = legs.astype(np.uint8)
    R = cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1,) * 2)) > 0
    E = cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)) > 0
    rows = np.zeros(L.shape, bool)
    rows[y0:y1] = True
    valid = (~E).astype(np.float32)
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
    own = R & ((np.abs(curf - T).max(2) > 10) | legs)
    strip = E & ~own & rows
    out[strip] = fill[strip]
    rr = own & rows
    out[rr] = curf[rr]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


TINT = np.array((18, 12, 10), np.float32)      # pale white-lavender: the direction faint cloth is lifted in
LIFT = 24.0                                     # minimum distance from the background (levels, RGB norm)


def train_lift(img, legs):
    """9f: the train's faintest sheer parts (within ~5 levels of the background on the right side and
    at the top) were cut away by the cut-out's background flood (it grows through pixels within 0.07 of
    the background). Inside the train - between its side edges and the drawn hem, legs excluded -
    pixels closer than LIFT to the background move away from it along the pale white-lavender axis only
    (their hue difference is kept, so faint noise is not turned into colour). The train's edges are its drawn hem trim and side outlines (so nothing outside them
    gets a pale rim); outside the train nothing changes."""
    f = img.astype(np.float32)
    xl, xr, hemA, _ = train_geometry()
    delta = f - T
    con = np.abs(delta).max(2)
    # the train's drawn edges: its hem trim (strong pixels, legs and their outline out) and side outlines
    strong = (con > 20) & ~(cv2.dilate(legs.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
    hem = np.full(W, -1.0, np.float32)
    for x in range(W):                                  # lowest strong pixel of each column near the hem
        lo, hi = YT, int(min(hemA[x] + 8, 1999))
        ys = np.nonzero(strong[lo:hi + 1, x])[0]
        if len(ys):
            hem[x] = lo + ys.max()
    ok = hem >= 0
    hem = ndi.median_filter(np.interp(np.arange(W), np.nonzero(ok)[0], hem[ok]), 7, mode="nearest")
    left = np.zeros(H, np.float32)
    right = np.full(H, W - 1, np.float32)
    drawn = con > 8                                     # the side outlines are faint: any drawn pixel
    for y in range(YT - 10, 2000):                      # outermost drawn pixel within 12 px of each side
        yc = max(y, YT)
        a0, b0 = int(xl(yc)), int(xr(yc))
        xs = np.nonzero(drawn[y, a0 - 12:a0 + 13])[0]
        left[y] = a0 - 12 + xs.min() if len(xs) else a0
        xs = np.nonzero(drawn[y, b0 - 12:b0 + 13])[0]
        right[y] = b0 - 12 + xs.max() if len(xs) else b0
    left[YT - 10:2000] = ndi.median_filter(left[YT - 10:2000], 7, mode="nearest")
    right[YT - 10:2000] = ndi.median_filter(right[YT - 10:2000], 7, mode="nearest")
    yy, xx = np.mgrid[0:H, 0:W]
    inside = ((xx >= left[:, None]) & (xx <= right[:, None]) & (yy <= hem[None, :]) & (yy >= YT - 10)
              & (yy < 2000) & ~legs)
    # move only along the pale-lavender axis u (the hue residual r is kept, never amplified): the
    # component a along u grows until |delta| reaches LIFT - lighter for pixels at or above the
    # background, darker for clearly darker ones (faint fold lines get a little stronger), unchanged
    # in between (sigma: +1 at a >= 0 -> -1 at a <= -12)
    u = TINT / np.linalg.norm(TINT)
    a = delta @ u
    r = delta - a[..., None] * u
    need = np.sqrt(np.maximum(LIFT ** 2 - (r ** 2).sum(2), 0))
    n = np.linalg.norm(delta, axis=2)
    m = np.maximum(need - np.abs(a), 0) * np.clip((45.0 - n) / 15.0, 0, 1)
    sigma = np.clip(1 + a / 6.0, -1, 1)
    lifted = T + r + (a + m * sigma)[..., None] * u
    w = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.0) * inside    # soft border, inwards only
    out = f * (1 - w[..., None]) + lifted * w[..., None]
    # a light 1-2 px rim the model left outside the hem trim and side outlines (the upscaler turns it into
    # an uneven pale band on the cut-out's edge): outside the train and off the legs' own outline (the
    # 3 px ring leg_edges put back), near-background pixels (within 6 levels; the model left a faint tint
    # below the hem between the legs) become the background, and lighter pixels next to them too: up to
    # 3 px (as step 8 did at the ankles), and all of the light strip leg_edges' blur left beside the legs
    # below the hem (it mixed in the cloth above the hem)
    L8 = legs.astype(np.uint8)
    ring = cv2.dilate(L8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    near = cv2.dilate(L8, np.ones((31, 31), np.uint8)) > 0      # the blur's reach: 15 px
    zone = np.zeros((H, W), bool)
    zone[YT - 10:2000] = True
    zone &= ~inside & ~ring
    d2 = out - T
    light = ((d2.mean(2) > 2.5) & (np.abs(d2).max(2) < 25)) & zone
    flat = (np.abs(d2).max(2) <= 6) & zone              # background, incl. the model's faint tint below the hem
    reach = flat.copy()
    for i in range(16):
        grow = (cv2.dilate(reach.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & light
        reach |= grow if i < 3 else grow & near
    out[flat | (reach & light)] = T
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), inside


# where the hem passes behind a leg the model let its trim line stop 1-10 px short of the leg's outline
# and left the cloth there hanging 2-5 rows lower, fading out without a line: on the cut-out a small
# step or a soft grey bump at each of the four junctions. Hand-picked list (like cutout.py's FINISH):
# columns x0..x1 (between the line's end and the leg outline) take the trim's profile from column
# `ref` over rows y0..y1, and rows y1+1..y2 below it become the background.
HEM_ENDS = (
    # x0,  x1, ref,   y0,   y1,   y2
    (387, 390, 386, 1944, 1953, 1958),      # left leg, outer side (white trim + line)
    (435, 440, 442, 1919, 1923, 1928),      # left leg, inner side
    (513, 522, 511, 1934, 1938, 1943),      # right leg, inner side (the line fades out from x 513)
    (563, 567, 568, 1940, 1945, 1950),      # right leg, outer side
)


# the step-8 frill's left tip beside the viewer's left ankle hung on the old boot's ribbon loop; with the
# new pumps it floats loose in the background (the cut-out drops it as a detached piece) -> background
STRAY = ((370, 388, 2015, 2022),)          # x0, x1, y0, y1 (inclusive)


def hem_ends(img):
    """9g: carry the hem trim on to the leg outline at the four junctions (HEM_ENDS) and clear the
    loose frill tip (STRAY)."""
    out = img.copy()
    for x0, x1, ref, y0, y1, y2 in HEM_ENDS:
        out[y0:y1 + 1, x0:x1 + 1] = img[y0:y1 + 1, ref:ref + 1]
        out[y1 + 1:y2 + 1, x0:x1 + 1] = T.astype(np.uint8)
    for x0, x1, y0, y1 in STRAY:
        out[y0:y1 + 1, x0:x1 + 1] = T.astype(np.uint8)
    return out


# ------------------------------------------------------------------ 9d-9e shoes
FRILL_Y = 2028          # bottom of the sock frill
TOE_Y = 2124            # the toe box starts here (the old shoe's vamp line)
# per shoe (viewer's left = character's right): instep centre x, outward side, ankle span under the frill,
# heel quad (top-left, top-right, bottom-left, bottom-right)
SHOES = (
    dict(cx=405, side=-1, ankle=(395, 431), heel=((432, 2146), (444, 2144), (436, 2176), (440, 2176))),
    dict(cx=548, side=1, ankle=(522, 559), heel=((507, 2144), (519, 2146), (511, 2176), (515, 2176))),
)
FEET_BOX = (330, 2014, 630, 2210)
P_SHOES = ("masterpiece, best quality, feet, standing, white high heels, pumps, lavender ribbon, criss-cross ribbon, "
           "ribbon bow at ankle, white frilled socks, gold star on shoe, soft shading, pastel colors, "
           "simple background, light purple background, anime")
N_SHOES = ("lowres, bad anatomy, extra feet, deformed, blurry, text, watermark, shadow, floor, reflection, boots, "
           "laces, lace-up, purple shoes, black shoes, dark, 3d, realistic")
SHOES_CROP = (300, 1960, 660, 2240)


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
    shoe = ndi.binary_fill_holes(shoe) & ~frill
    star = (R > 200) & ((R + G) / 2 - B > 22) & box
    return shoe, frill & box, star, lum


def _quad(a, b, c, d):
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, np.array([a, b, d, c], np.int32), 1)
    return m > 0


def pumps_guide(cur):
    """Returns the guide (uint8), the area it owns (old boots + new pieces) and the new silhouettes."""
    im = cur.astype(np.float32).copy()
    yy, xx = np.mgrid[0:H, 0:W]
    old, frill, star, lum = old_shoes(cur)
    v = old.astype(np.float32)
    # smooth shading taken from the old shoe (keeps the toe highlight, loses the lacing)
    ls = cv2.GaussianBlur(lum * v, (0, 0), 4) / np.maximum(cv2.GaussianBlur(v, (0, 0), 4), 1e-3)
    shade, light = np.array((184, 172, 230), np.float32), np.array((250, 248, 255), np.float32)
    navy, navy_hi = np.array((91, 108, 168), np.float32), np.array((132, 144, 204), np.float32)
    rib, rib_dk, gold = (184, 166, 232), (146, 126, 218), (240, 212, 140)
    sock_c, sock_sh = np.array((248, 247, 254), np.float32), np.array((212, 206, 238), np.float32)
    line_shoe, line_sock = (106, 104, 172), (172, 166, 214)

    def over(m, col, a=1.0):
        m = (np.asarray(m, np.float32) * a)[..., None]
        im[:] = im * (1 - m) + np.asarray(col, np.float32) * m

    region = np.zeros((H, W), bool)
    new_all = np.zeros((H, W), bool)
    bows = np.zeros((H, W), bool)
    n, lab = cv2.connectedComponents(old.astype(np.uint8))
    for sh in SHOES:
        cx, side = sh["cx"], sh["side"]
        ids = [i for i in range(1, n) if (lab == i).sum() > 500 and abs(np.nonzero(lab == i)[1].mean() - cx) < 60]
        s_old = lab == ids[0]
        region |= s_old
        r = np.nonzero(s_old[TOE_Y])[0]
        tl, tr = r.min(), r.max()
        al, ar = sh["ankle"]
        # foot (sock) from the frill down to the toe box, widening smoothly
        foot = np.zeros((H, W), bool)
        for y in range(FRILL_Y - 4, TOE_Y + 1):
            k = np.clip((y - (FRILL_Y + 30)) / (TOE_Y - FRILL_Y - 30), 0, 1) ** 1.6
            l, rr = al + (tl - al) * k, ar + (tr - ar) * k
            foot[y, int(round(l)):int(round(rr)) + 1] = True
        # pump: the old toe box + low sides; topline low at the instep, rising towards the sides
        half = max(cx - tl, tr - cx)
        top = TOE_Y - 2 - 30 * np.clip(np.abs(xx - cx) / half, 0, 1) ** 1.5
        shoe = (s_old & (yy >= TOE_Y)) | (foot & (yy >= top) & (yy < TOE_Y + 1))
        shoe = cv2.morphologyEx(shoe.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        sock = foot & ~shoe & (yy >= FRILL_Y - 4)
        heel = _quad(*sh["heel"]) & ~shoe
        vals = ls[s_old & (yy >= TOE_Y)]
        lo, hi = np.percentile(vals, 5), np.percentile(vals, 97)
        t = np.clip((ls - lo) / max(hi - lo, 1e-3), 0, 1) ** 0.8
        body = shade * (1 - t[..., None]) + light * t[..., None]
        side_k = np.clip(1 - np.abs(xx - cx) / (half + 4), 0, 1)
        body = body * (0.92 + 0.08 * side_k[..., None]) + shade * (0.08 * (1 - side_k[..., None]))
        k = np.clip(np.abs(xx - (al + ar) / 2) / ((ar - al) / 2 + 6), 0, 1) ** 2 * 0.85
        sk = sock_c * (1 - k[..., None]) + sock_sh * k[..., None]
        im[sock] = sk[sock]
        im[shoe] = body[shoe]
        im[heel] = navy
        im[heel & (np.abs(xx - (sh["heel"][0][0] + sh["heel"][1][0]) / 2) < 2.5) & (yy < 2178)] = navy_hi
        for x in range(tl - 12, tr + 12):                                  # sole edge
            c = np.nonzero(shoe[:, x])[0]
            if len(c):
                im[c.max() - 2:c.max() + 1, x] = navy
        st = star & s_old                                                  # a clean five-point star
        if st.sum() > 10:
            sy, sx = [float(q.mean()) for q in np.nonzero(st)]
            ang = np.arange(10) * np.pi / 5 - np.pi / 2
            rad = np.where(np.arange(10) % 2 == 0, 8.0, 3.4)
            for dr, col in ((0.0, (214, 172, 96)), (1.2, (246, 216, 132))):
                pts = np.stack([sx + (rad - dr) * np.cos(ang), sy + (rad - dr) * np.sin(ang)], 1)
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [np.round(pts * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
                im[m > 0] = col
        sil = shoe | sock | heel
        edge = sil & ~(cv2.erode(sil.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        im[edge & (shoe | heel)] = line_shoe
        im[edge & sock] = line_sock
        near_sock = cv2.dilate(sock.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        pipe = shoe & ~(cv2.erode(shoe.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & near_sock
        im[pipe] = (150, 136, 210)
        # ribbon: wrapped under the frill, then crossed over the instep down to the topline at the sides
        band = foot & (yy >= FRILL_Y + 2) & (yy < FRILL_Y + 9)
        over(band, rib)
        over(band & (yy >= FRILL_Y + 7), rib_dk, 0.6)
        ribbon = band.copy()
        for xa, xb in ((al + 3, cx + half * 0.62), (ar - 3, cx - half * 0.62)):
            yb = TOE_Y - 2 - 30 * min(abs(xb - cx) / half, 1) ** 1.5
            ya = FRILL_Y + 8
            for k2 in np.linspace(0, 1, 90):
                px, py = xa + (xb - xa) * k2, ya + (yb - ya) * k2
                m = (((xx - px) ** 2 + (yy - py) ** 2) < 7.0) & (sock | shoe)
                over(m, rib)
                ribbon |= m
            for k2 in np.linspace(0, 1, 90):
                px, py = xa + (xb - xa) * k2, ya + (yb - ya) * k2 + 2.0
                over((((xx - px) ** 2 + (yy - py) ** 2) < 1.1) & (sock | shoe), rib_dk, 0.45)
        # bow on the front of the ankle, a little outward
        bx, by = (al + ar) / 2 + side * 6, FRILL_Y + 5
        bow = np.zeros((H, W), bool)
        for sgn in (-1, 1):
            lx = bx + sgn * 11
            loop = (((xx - lx) / 11.0) ** 2 + ((yy - (by - 2)) / 7.0) ** 2) < 1
            over(loop, rib)
            over(loop & ~((((xx - lx) / 9.5) ** 2 + ((yy - (by - 2)) / 5.6) ** 2) < 1), rib_dk, 0.5)
            over(loop & ((((xx - lx) / 5.5) ** 2 + ((yy - (by - 2)) / 2.8) ** 2) < 1), rib_dk, 0.7)
            bow |= loop
            for k2 in range(18):
                tx, ty = bx + sgn * (3 + k2 * 0.45), by + 3 + k2
                tail = ((xx - tx) ** 2 + (yy - ty) ** 2) < 6.0
                over(tail, rib)
                bow |= tail
        knot = ((xx - bx) ** 2 + (yy - by) ** 2) < 18
        over(knot, rib_dk)
        over((np.abs(xx - bx) * np.abs(yy - by) < 3) & (np.abs(xx - bx) + np.abs(yy - by) < 6), gold)
        bow |= knot
        new_all |= sil | bow | ribbon
        bows |= bow
    region |= new_all
    gone = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # rest of the old boots
    gone &= ~new_all & ~frill & (yy >= FRILL_Y - 6)
    im[gone] = T
    region |= gone
    fr = frill & ~bows                                    # the sock frill stays on top (bows on top of it)
    im[fr] = cur.astype(np.float32)[fr]
    return np.clip(im + 0.5, 0, 255).astype(np.uint8), region, new_all, frill & ~bows


def shoes_pass(sd, g, region, new, frill, seed=5, strength=0.42):
    x0, y0, x1, y1 = SHOES_CROP
    w, h = x1 - x0, y1 - y0
    gf = g.astype(np.float32)
    mask = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gc = Image.fromarray(g[y0:y1, x0:x1])
    mc = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8))
    r = sd(gc.resize((w * 2, h * 2), Image.LANCZOS), mc.resize((w * 2, h * 2), Image.NEAREST), w * 2, h * 2,
           P_SHOES, N_SHOES, strength, seed)
    r = np.asarray(r.convert("RGB").resize((w, h), Image.LANCZOS)).astype(np.float32)
    mf = np.asarray(mc.filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32)[..., None] / 255
    out = gf.copy()
    out[y0:y1, x0:x1] = gf[y0:y1, x0:x1] * (1 - mf) + r * mf
    inside = cv2.dilate(new.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out[mask & ~inside] = T                                    # no halo round the shoes
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    out[frill] = g[frill]
    out[:FRILL_Y - 6] = g[:FRILL_Y - 6]                        # nothing changes above the frill (ankles)
    return out


# ------------------------------------------------------------------ 9
def restyle(sd, cur, src, save=lambda n, a: None):
    """cur: the step-8 frame (uint8 HxWx3); src: 01_original (uint8). Returns the step-9 frame."""
    legs = leg_mask(cur)
    charm = np.zeros_like(legs)
    charm[1262:1322, 388:424] = True                         # the garter charm hangs over the train
    g, m = train_guide(cur, legs | charm, src[1262:1280])     # 9a
    save("9a_train_guide.png", g)
    t, draft = train_pass(sd, cur, g, m)                     # 9b
    save("9b_train_draft.png", draft)
    save("9b_train.png", t)
    t = train_clean(t, cur, legs)                            # 9c
    legs_g = grow_legs(legs, cur, 1262, 2040)
    t = leg_edges(t, cur, legs_g)
    save("9c_train_clean.png", t)
    sg, region, new, frill = pumps_guide(t)                  # 9d
    save("9d_shoes_guide.png", sg)
    out = shoes_pass(sd, sg, region, new, frill)             # 9e
    save("9e_shoes.png", out)
    return hem_ends(train_lift(out, legs_g)[0])              # 9f, 9g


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
