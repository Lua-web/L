"""Step 4-6: per-layer pixels with underpaint, layered PSD, QA.

Each layer =
  core      : its exclusive visible pixels (label map)   -> original colour, alpha = cutout alpha
  spill     : 1 px anti-aliased edge over LOWER neighbours -> original colour, alpha = A * soft
  underpaint: hidden area under UPPER layers inside the part's extent
              -> colour diffused from the part's own pixels (no foreign colours), opaque
Because every visible contribution uses the original colour, the default composite
reproduces the cutout.

usage: python3 build_psd.py UPSCALED CUTOUT LABELS_DIR OUT_DIR [TAG=v3]
"""
import json
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer, Group
from psd_tools.constants import Tag, Compression

sys.path.insert(0, os.path.dirname(__file__))
from parts_masks import LAYERS, IDX, POLY, H, W, poly_mask, HAIR_KEYS  # noqa: E402

PAD_TOP, PAD_SIDE = 240, 120
CW, CH = W + 2 * PAD_SIDE, H + PAD_TOP

# ----------------------------------------------------------- hidden extents
EXT_POLY = {
    "face": [(1180, 560), (1300, 520), (1450, 500), (1600, 520), (1760, 560), (1845, 700), (1865, 900),
             (1850, 1000), (1800, 1065), (1700, 1150), (1600, 1212), (1500, 1236), (1400, 1212), (1300, 1150),
             (1200, 1065), (1148, 1000), (1135, 900), (1150, 700)],
    "white_R": [(1168, 872), (1210, 835), (1260, 815), (1320, 806), (1372, 814), (1402, 840), (1408, 870),
                (1382, 899), (1330, 913), (1270, 913), (1218, 899)],
    "white_L": [(1562, 852), (1600, 820), (1650, 806), (1712, 811), (1762, 834), (1798, 858), (1762, 886),
                (1712, 901), (1650, 906), (1600, 901), (1574, 881)],
    "neck": [(1325, 1080), (1665, 1080), (1690, 1500), (1300, 1500)],
    "body": [(1320, 1380), (1670, 1380), (1770, 1430), (1910, 1450), (2015, 1500), (2065, 1600), (2065, 1800),
             (2000, 2010), (1800, 2060), (1500, 2090), (1200, 2060), (950, 2010), (880, 1800), (880, 1600),
             (930, 1500), (1050, 1450), (1210, 1430)],
    "top": [(1120, 1790), (1890, 1790), (1860, 2100), (1805, 2200), (1795, 2475), (1195, 2475), (1185, 2200),
            (1130, 2100)],
    # behind the thighs (the skirt's back layers), split at the leg gap
    "skirt_back_R": [(1000, 2950), (1456, 2950), (1456, 3840), (980, 3840)],
    "skirt_back_L": [(1456, 2950), (1880, 2950), (1925, 3840), (1456, 3840)],
    "leg_R": [(1000, 3000), (1150, 2990), (1300, 3010), (1420, 3060), (1452, 3120), (1456, 3840), (985, 3840),
              (935, 3500), (940, 3250), (965, 3100)],
    "leg_L": [(1910, 3000), (1760, 2990), (1610, 3010), (1490, 3060), (1458, 3120), (1456, 3840), (1925, 3840),
              (1975, 3500), (1970, 3250), (1945, 3100)],
    "back_top": [(980, 140), (1920, 140), (2060, 400), (2110, 800), (2070, 1500), (830, 1500), (800, 800),
                (880, 400)],
}
DILATE_EXT = {  # extent = own pixels dilated by n px (inside upper layers)
    "hand_R": 70, "hand_L": 70, "band_R": 40, "band_L": 40, "choker": 30, "frill_up": 25,
    "ribbontail": 30,
    "hairbow": 15, "waistbow": 0, "garter": 10, "cuff_L": 0, "cuff_R": 0,
    # lower legs reach up under the thigh (knee) and down under the ankle frill / shoe top
    "calf_L": 70, "calf_R": 70, "sock_L": 12, "sock_R": 12,
}
# thin line art / small accessories get no underpaint
NO_UNDER = {"brow_L", "brow_R", "crease_L", "crease_R", "lashup_L", "lashup_R", "lashlow_L", "lashlow_R",
            "hilite_L", "hilite_R", "mouth", "earring_L", "earring_R", "moonpin", "ahoge", "neckbow", "waistbow",
            "cuff_L", "cuff_R", "chain_L", "chain_R", "anklebow_L", "anklebow_R", "toe_L", "toe_R", "garter_charm"}
SKIRT_REACH = {"skirt_panel": 140, "skirt_side_L": 150, "skirt_side_R": 150, "skirt_under_L": 160,
               "skirt_under_R": 160, "skirt_back_L": 150, "skirt_back_R": 150}
HAIR = set(HAIR_KEYS)
for _k in HAIR:                       # strand parts reach this far under the parts above them
    if _k.startswith("bangs_"):
        DILATE_EXT[_k] = 70
    elif _k.startswith("side_"):
        DILATE_EXT[_k] = 45
BACK_SIDE = {s: [k for k, *_ in LAYERS if k.startswith(f"back_{s}_")] for s in "LR"}
# silhouette of the back-hair mass hidden behind the body / arms / skirt
BACK_HIDDEN = [(900, 1250), (2000, 1250), (2200, 1450), (2380, 1800), (2500, 2200), (2560, 2600), (2500, 2950),
               (2250, 3080), (1450, 3120), (650, 3080), (400, 2950), (330, 2600), (390, 2200), (520, 1800),
               (700, 1450)]
SKIN = {"face", "neck", "body", "leg_L", "leg_R", "calf_L", "calf_R", "hand_L", "hand_R"}
IRIS = {"R": (1314, 862, 57, 47), "L": (1646, 857, 57, 45)}
ARM_PATH = {  # centre line (shoulder -> elbow -> wrist) and half widths, for the hidden arms
    "R": [((960, 1540), 72), ((870, 2000), 62), ((780, 2450), 55), ((610, 2830), 50), ((450, 3150), 45),
          ((380, 3260), 42)],
    "L": [((1930, 1540), 72), ((2020, 2000), 62), ((2110, 2450), 55), ((2280, 2830), 50), ((2440, 3150), 45),
          ((2510, 3260), 42)],
}


def poly(pts, shape=(H, W)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    return m.astype(bool)


def propagate(color, weight):
    """Smooth push-pull interpolation: fills unknown pixels from weighted known ones
    without the banding of a fixed set of blur radii."""
    c = color * weight[..., None]
    w = weight.astype(np.float32).copy()
    pyr = [(c, w)]
    while max(c.shape[:2]) > 1:
        h, wd = c.shape[:2]
        nh, nw = (h + 1) // 2, (wd + 1) // 2
        c = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA) * 4
        w = cv2.resize(w, (nw, nh), interpolation=cv2.INTER_AREA) * 4
        pyr.append((c, w))
    c, w = pyr[-1]
    tot = weight.sum()
    mean = (color * weight[..., None]).reshape(-1, 3).sum(0) / tot if tot > 0 else color.reshape(-1, 3).mean(0)
    est = np.where((w > 1e-6)[..., None], c / np.maximum(w, 1e-6)[..., None], mean)
    for c, w in reversed(pyr[:-1]):
        up = cv2.resize(est, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        wc = np.clip(w, 0, 1)[..., None]
        est = (c / np.maximum(w, 1e-6)[..., None]) * wc + up * (1 - wc)
    return est


def bbox_of(m, pad, shape=(H, W)):
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    return (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
            min(xs.max() + pad + 1, shape[1]), min(ys.max() + pad + 1, shape[0]))


def arm_mask(side):
    m = np.zeros((H, W), np.uint8)
    pts = ARM_PATH[side]
    for (p0, w0), (p1, w1) in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, 40):
            x = p0[0] + (p1[0] - p0[0]) * t
            y = p0[1] + (p1[1] - p0[1]) * t
            cv2.circle(m, (int(x), int(y)), int(w0 + (w1 - w0) * t), 1, -1)
    return m.astype(bool)


def main():
    up_path, cut_path, lab_dir, out_dir = sys.argv[1:5]
    tag = sys.argv[5] if len(sys.argv) > 5 else "v3"
    os.makedirs(out_dir, exist_ok=True)
    U = np.asarray(Image.open(up_path).convert("RGB"), np.float32) / 255.0
    Cp = np.asarray(Image.open(cut_path), np.float32) / 255.0
    Cc = Cp[PAD_TOP:PAD_TOP + H, PAD_SIDE:PAD_SIDE + W]
    C, A = Cc[..., :3].copy(), Cc[..., 3].copy()
    label = np.asarray(Image.open(os.path.join(lab_dir, "labels.png")))
    lum = C @ np.array([0.299, 0.587, 0.114], np.float32)
    solid = (A >= 0.99).astype(np.float32)

    allv = (label > 0).astype(np.float32)
    blur_all = cv2.GaussianBlur(allv, (0, 0), 0.8)
    yy, xx = np.mgrid[0:H, 0:W]

    bp = os.path.join(lab_dir, "behind.png")
    behind = np.asarray(Image.open(bp)) if os.path.exists(bp) else np.zeros((H, W), np.uint8)
    # hidden part of each back-hair wing (behind body / arms / skirt): split among the
    # wing's strand parts by nearest visible pixel, +24 px overlap into the neighbours
    back_cell = {}
    for s_ in "LR":
        region = poly(BACK_HIDDEN) & ((xx < 1474) if s_ == "R" else (xx >= 1426))
        keys = BACK_SIDE[s_]
        dts = []
        for k in keys:
            src = (label == IDX[k]) | (behind == IDX[k])
            dts.append(cv2.distanceTransform((~src).astype(np.uint8), cv2.DIST_L2, 5) if src.any()
                       else np.full((H, W), 1e9, np.float32))
        near = np.argmin(np.stack(dts), 0)
        del dts
        for j, k in enumerate(keys):
            cell = (region & (near == j)).astype(np.uint8)
            grow = cv2.dilate(cell, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))).astype(bool)
            back_cell[k] = grow & region

    # one shared colour field for every back-hair part, so the hidden fills of
    # neighbouring parts meet without a seam
    back_lab = np.isin(label, [IDX[k] for k in IDX if k.startswith("back_")]) | (behind > 0)
    bsrc = cv2.erode(back_lab.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (A > 0.99)
    bsrc &= C[..., 2] >= C[..., 0] - 0.02
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(bsrc.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_, bool)
    keep[1:] = st_[1:, cv2.CC_STAT_AREA] >= 3000
    back_fill = propagate(C, keep[lab_].astype(np.float32))
    del lab_

    # under the gold chains (each chain + 2 px): the outer sheer layer where the chain lies on it (the outer
    # layer's pixels with the chain's width bridged and enclosed holes filled, so a charm across the outer
    # layer's edge does not make it bulge), the lining of that side everywhere else
    from scipy import ndimage as ndi
    under_chain = {}
    for s_ in "LR":
        cpx = cv2.dilate((label == IDX["chain_" + s_]).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        out_ = cv2.morphologyEx((label == IDX["skirt_train_out_" + s_]).astype(np.uint8), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))).astype(bool)
        out_ = ndi.binary_fill_holes(out_)
        under_chain["skirt_train_out_" + s_] = cpx & out_
        under_chain["skirt_train_in_" + s_] = cpx & ~out_
    chain_any = np.isin(label, [IDX["chain_L"], IDX["chain_R"]])
    skirt_area = (poly_mask("skirt_zone") | poly_mask("skirt_back_R") | poly_mask("skirt_back_L")
                  | poly_mask("skirt_back_mid") | poly(EXT_POLY["skirt_back_R"]) | poly(EXT_POLY["skirt_back_L"]))
    skirt_area &= yy < 3700
    # the left / right halves of the under ruffle and of the back layers meet under the parts in front: one
    # shared colour field per pair, so their fills join without a seam
    PY0, PY1 = 2300, 3900
    pair_fill = {}
    for pre in ("skirt_under_", "skirt_back_"):
        src = np.isin(label[PY0:PY1], [IDX[pre + "L"], IDX[pre + "R"]]).astype(np.uint8)
        src = cv2.erode(src, np.ones((5, 5), np.uint8)).astype(bool) & (A[PY0:PY1] > 0.99)
        src &= lum[PY0:PY1] > cv2.blur(lum[PY0:PY1], (25, 25)) - 0.06
        pair_fill[pre] = propagate(C[PY0:PY1], src.astype(np.float32))

    # what the small accessories (they swing on their own) cover goes on in the layers under them:
    #  - toe ornament: the shoe below the shoe's opening line, which is fitted through the visible
    #    shoe / instep boundary on both sides of the ornament (the instep skin above it is the calf's 70 px)
    #  - ankle bow: the sock frill's rows run on sideways (up to 30 px, thin streaks opened away) under the
    #    knot; the calf, in the rows of the frill and the bow, fills the leg's outline (row span of the calf
    #    and the straps on it, bridged over the frill rows) and nothing outside it -- no skin out under the
    #    loops / tails or the frill's ruffle
    #  - garter charm: the band and ruffle closed under the knot and chain (the thigh is leg_R's polygon)
    under_acc, calf_cut, shoe_top = {}, {}, {}
    for s_ in "LR":
        toe = label == IDX["toe_" + s_]
        ys_, xs_ = np.nonzero(toe)
        ty0, ty1, tx0, tx1 = ys_.min(), ys_.max(), xs_.min(), xs_.max()
        win = np.zeros((H, W), bool)
        win[ty0 - 60:ty1 + 60, tx0 - 120:tx1 + 120] = True
        edge = (label == IDX["shoe_" + s_]) & np.roll(label == IDX["calf_" + s_], 1, axis=0) & win
        ey, ex = np.nonzero(edge)
        top = np.polyval(np.polyfit(ex, ey, 2), xx[0])
        shoe_top[s_] = top
        under_acc["shoe_" + s_] = toe & (yy >= top[None, :])
        bow = label == IDX["anklebow_" + s_]
        sock = label == IDX["sock_" + s_]
        ext_ = cv2.dilate(sock.astype(np.uint8), np.ones((1, 61), np.uint8)) & bow.astype(np.uint8)
        under_acc["sock_" + s_] = cv2.morphologyEx(ext_, cv2.MORPH_OPEN, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
        calf = label == IDX["calf_" + s_]
        shoe_ = label == IDX["shoe_" + s_]
        ys_ = np.nonzero((bow | sock).any(1))[0]
        by0, by1 = ys_.min(), ys_.max()
        lo = np.full(by1 - by0 + 1, np.nan)
        hi = np.full(by1 - by0 + 1, np.nan)
        for j_, y_ in enumerate(range(by0, by1 + 1)):
            r_ = np.nonzero(calf[y_] | shoe_[y_])[0]   # the straps lie on the leg
            if len(r_) and not sock[y_].any():
                lo[j_], hi[j_] = r_.min(), r_.max()
        ok = ~np.isnan(lo)
        ix = np.arange(len(lo))
        lo = ndi.minimum_filter1d(np.interp(ix, ix[ok], lo[ok]), 31)
        hi = ndi.maximum_filter1d(np.interp(ix, ix[ok], hi[ok]), 31)
        span = np.zeros((H, W), bool)
        for j_, y_ in enumerate(range(by0, by1 + 1)):
            span[y_, int(lo[j_]) - 2:int(hi[j_]) + 3] = True
        rows = (yy >= by0) & (yy <= by1)
        under_acc["calf_" + s_] = span & (sock | bow)
        calf_cut["calf_" + s_] = rows & ~span
    gc = label == IDX["garter_charm"]
    under_acc["garter"] = cv2.morphologyEx((label == IDX["garter"]).astype(np.uint8), cv2.MORPH_CLOSE,
                                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))).astype(bool) & gc
    # their colour: what shows on both sides of the accessory, carried across it along the drawn lines --
    # the garter row by row (band and ruffle run across), the shoe along its opening line (rim band, then
    # the white vamp). The sources keep 2 px off the accessory (its outline, the light ringing) and are
    # averaged over 9 px along each line, the result softened across the lines (sigma 2 px) so single rows
    # do not streak; a smooth spread from the nearest pixels instead makes a pale blob that breaks the band.
    acc_ids = [IDX[k] for k in ("anklebow_L", "anklebow_R", "toe_L", "toe_R", "garter_charm")]
    near_acc = cv2.dilate(np.isin(label, acc_ids).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    def across(part, acc, top, pad_y, pad_x):
        ys_, xs_ = np.nonzero(acc)
        fy0, fy1 = max(ys_.min() - pad_y, 0), min(ys_.max() + pad_y + 1, H)
        fx0, fx1 = max(xs_.min() - pad_x, 0), min(xs_.max() + pad_x + 1, W)
        xs = np.arange(fx0, fx1)
        tops = np.round(top[fx0:fx1]).astype(int)
        valid = part & (A > 0.99) & ~near_acc
        out = np.zeros((fy1 - fy0, fx1 - fx0, 3), np.float32)
        got = np.zeros((fy1 - fy0, fx1 - fx0), bool)
        t_of = yy[fy0:fy1, fx0:fx1] - tops[None, :]
        for t in range(int(t_of.min()), int(t_of.max()) + 1):
            ys = np.clip(tops + t, 0, H - 1)
            v = valid[ys, xs]
            if v.sum() < 2 or not (v[:len(v) // 2].any() and v[len(v) // 2:].any()):
                continue                    # needs the part on both sides
            vf = v.astype(np.float32)
            den = np.convolve(vf, np.ones(9, np.float32), "same")
            col = C[ys, xs] * vf[:, None]
            col = np.stack([np.convolve(col[:, ch], np.ones(9, np.float32), "same") for ch in range(3)], 1)
            col /= np.maximum(den, 1e-6)[:, None]
            row = np.stack([np.interp(xs, xs[v], col[v, ch]) for ch in range(3)], 1)
            hit = t_of == t
            out[hit] = np.broadcast_to(row[None], hit.shape + (3,))[hit]
            got |= hit
        gw = cv2.GaussianBlur(got.astype(np.float32), (1, 13), 0.1, sigmaY=2.0)
        out = cv2.GaussianBlur(out * got[..., None], (1, 13), 0.1, sigmaY=2.0) / np.maximum(gw, 1e-6)[..., None]
        want = cv2.dilate(acc.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)[fy0:fy1, fx0:fx1]
        return fy0, fy1, fx0, fx1, got & want, out

    acc_fill = {"garter": across(label == IDX["garter"], gc, np.zeros(W), 6, 40)}
    for s_ in "LR":
        acc_fill["shoe_" + s_] = across(label == IDX["shoe_" + s_], label == IDX["toe_" + s_], shoe_top[s_], 6, 90)

    layers = {}   # key -> (rgba float32 HxWx4 crop, (x0,y0))
    report = {}
    for k, ko, en, grp in LAYERS:
        i = IDX[k]
        core = label == i
        upper = (label > 0) & (label < i)
        # ---- extent of hidden part
        ext = np.zeros((H, W), bool)
        if k in EXT_POLY:
            ext |= poly(EXT_POLY[k])
        if k in SKIRT_REACH:
            # the skirt's parts reach under the parts above them (ribbon tails, hair, sleeves, the skirt
            # layers in front, for the back layers the legs) by this much, inside the skirt's area
            n = SKIRT_REACH[k]
            ext |= cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
                              ).astype(bool) & skirt_area
            if k.startswith("skirt_back_"):
                ext |= poly_mask(k)
            if k.startswith("skirt_under_"):
                # the under ruffle goes on up to the waist on its own side, under the panel and the flares
                ext |= poly_mask("skirt_zone") & ((xx < 1456) if k.endswith("_R") else (xx >= 1456))
        if k in ("sleeve_R", "sleeve_L"):
            ext |= poly_mask(k + "_zone")
        if k.startswith("iris_"):
            cx, cy, rx, ry = IRIS[k[-1]]
            ext |= (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0)
        if k.startswith("white_"):
            ext |= poly(EXT_POLY[k])
        if k.startswith("arm_"):
            ext |= arm_mask(k[-1])
        if k in back_cell:
            ext |= back_cell[k]
        if k.startswith("skirt_train_in_"):
            # the lining behind the legs: rows where it shows on both sides of a leg are bridged
            ext |= cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE,
                                    np.ones((1, 401), np.uint8)).astype(bool) & poly_mask("train_zone")
            # and it goes on under its side's outer sheer layer (up to 120 px), which can swing over it
            ext |= cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (241, 241))
                              ).astype(bool) & ((label == IDX["skirt_train_out_" + k[-1]]) | chain_any)
        if k in under_chain:
            ext |= under_chain[k]
        if k in DILATE_EXT and DILATE_EXT[k] > 0:
            n = DILATE_EXT[k]
            ext |= cv2.dilate(core.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))).astype(bool)
        if k in calf_cut:
            ext &= ~calf_cut[k]
        if k in under_acc:
            ext |= under_acc[k]
        ring = cv2.dilate(core.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        under = (ext | ring) & upper & ~core
        if k == "back_top":   # behind the whole head too (head turns)
            under = ext & (label > 0) & (label < i) & ~core
        beh = behind == i     # this strand seen through a sheer sleeve: real pixels, kept under the sleeve
        under |= beh & upper
        if k in NO_UNDER:
            under = np.zeros((H, W), bool)
        # mouth interior: painted, hidden by default
        if k == "mouthinner":
            m = np.zeros((H, W), np.uint8)
            cv2.ellipse(m, (1490, 1068), (54, 30), 0, 0, 180, 1, -1)
            cv2.ellipse(m, (1490, 1066), (60, 8), 0, 0, 360, 1, -1)
            under = m.astype(bool)

        box = bbox_of(core | under, 4)
        if box is None:
            report[k] = dict(visible=0, underpaint=0)
            continue
        x0, y0, x1, y1 = box
        sl = (slice(y0, y1), slice(x0, x1))
        c_core, c_under = core[sl], under[sl]
        rgba = np.zeros((y1 - y0, x1 - x0, 4), np.float32)

        # ---- underpaint colour
        if c_under.any():
            if k.startswith("arm_"):
                src = (label == IDX["hand_" + k[-1]]) | (label == IDX["body"])
                base = np.median(C[src & (A > 0.99)], axis=0)
                d = cv2.distanceTransform(c_under.astype(np.uint8) | 0, cv2.DIST_L2, 5)
                full = arm_mask(k[-1])[sl].astype(np.uint8)
                dd = cv2.distanceTransform(full, cv2.DIST_L2, 5)
                shade = np.clip(dd / 18.0, 0, 1)[..., None]
                edge = base * np.array([0.93, 0.86, 0.88])
                fillc = edge * (1 - shade) + base * shade
                del d
            elif k == "mouthinner":
                fillc = np.zeros((y1 - y0, x1 - x0, 3), np.float32) + np.array([0.55, 0.22, 0.32])
                tongue = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.ellipse(tongue, (1490 - x0, 1092 - y0), (34, 14), 0, 180, 360, 1, -1)
                fillc[tongue.astype(bool)] = np.array([0.91, 0.55, 0.60])
                teeth = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.ellipse(teeth, (1490 - x0, 1068 - y0), (46, 7), 0, 0, 180, 1, -1)
                fillc[teeth.astype(bool)] = np.array([0.98, 0.96, 0.98])
            elif k.startswith("back_"):
                fillc = back_fill[sl]
            elif k[:-1] in pair_fill:
                assert PY0 <= y0 and y1 <= PY1, (k, y0, y1)
                fillc = pair_fill[k[:-1]][y0 - PY0:y1 - PY0, x0:x1]
            else:
                er = cv2.erode(c_core.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                loc = cv2.blur(lum[sl], (25, 25))
                src = er & (lum[sl] > loc - 0.06) & (A[sl] > 0.99)
                if k in SKIN:
                    cs = C[sl]
                    src &= (cs[..., 0] - cs[..., 2] > 0.01) & (lum[sl] > 0.80)   # skin colours only
                if k in HAIR:
                    src |= beh[sl] & (A[sl] > 0.99)
                    cs = C[sl]
                    src &= cs[..., 2] >= cs[..., 0] - 0.02          # no gold / skin colours in hair fills
                    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(src.astype(np.uint8), connectivity=8)
                    keep = np.zeros(n_, bool)
                    keep[1:] = st_[1:, cv2.CC_STAT_AREA] >= 3000   # ignore stray islands
                    if keep.any():
                        src = keep[lab_]
                if (src & ~near_acc[sl]).sum() >= 30:
                    src &= ~near_acc[sl]     # not the light ringing / shadow round a small accessory
                if src.sum() < 30:
                    src = c_core & (A[sl] > 0.5)
                if src.sum() < 5:      # nothing of its own visible: borrow the local colours
                    src = (A[sl] > 0.99)
                fillc = propagate(C[sl], src.astype(np.float32))
                if k in acc_fill:
                    fy0, fy1, fx0, fx1, fm, fc = acc_fill[k]
                    oy0, oy1, ox0, ox1 = max(fy0, y0), min(fy1, y1), max(fx0, x0), min(fx1, x1)
                    if oy1 > oy0 and ox1 > ox0:
                        m_ = fm[oy0 - fy0:oy1 - fy0, ox0 - fx0:ox1 - fx0]
                        dst = fillc[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]
                        dst[m_] = fc[oy0 - fy0:oy1 - fy0, ox0 - fx0:ox1 - fx0][m_]
            rgba[..., :3][c_under] = fillc[c_under]
            rgba[..., :3][beh[sl]] = C[sl][beh[sl]]
            # soft 1 px outer edge on the underpaint so it never shows a jagged rim
            feather = np.clip(cv2.GaussianBlur((c_under | c_core).astype(np.float32), (0, 0), 0.8) * 2, 0, 1)
            if k == "mouthinner":
                rgba[..., 3][c_under] = feather[c_under]
            elif k.startswith("skirt_train_"):
                # sheer fabric: the hidden part keeps the train's own (see-through) opacity
                at = propagate(np.repeat(A[sl][..., None], 3, 2), (c_core & (A[sl] > 0.05)).astype(np.float32))[..., 0]
                rgba[..., 3][c_under] = (np.clip(at, 0, 1) * solid[sl] * feather)[c_under]
            else:
                rgba[..., 3][c_under] = (solid[sl] * feather)[c_under]

        # ---- visible core + 1px spill over lower neighbours
        rgba[..., :3][c_core] = C[sl][c_core]
        rgba[..., 3][c_core] = A[sl][c_core]
        soft = cv2.GaussianBlur(core.astype(np.float32)[sl], (0, 0), 0.8) / np.maximum(blur_all[sl], 1e-3)
        lower = (label[sl] > i)
        spill = lower & (soft > 0.02) & ~c_core & (solid[sl] > 0)
        rgba[..., :3][spill] = C[sl][spill]
        rgba[..., 3][spill] = np.clip(soft[spill], 0, 1) * A[sl][spill]
        # spill pixels that also carry underpaint keep the stronger alpha of the two
        both = spill & c_under
        rgba[..., 3][both] = np.maximum(rgba[..., 3][both], solid[sl][both])
        layers[k] = (rgba, (x0, y0))
        report[k] = dict(visible=int(c_core.sum()), underpaint=int(c_under.sum()))
        print(f"{ko:12s} vis {c_core.sum():8d}  under {c_under.sum():8d}  box {x1 - x0}x{y1 - y0}", flush=True)

    hidden = {"mouthinner"}

    # ------------------------------------------------------------ composite QA
    comp = np.zeros((H, W, 4), np.float32)
    for k, *_ in reversed(LAYERS):          # bottom -> top
        if k not in layers or k in hidden:
            continue
        rgba, (x0, y0) = layers[k]
        h, w = rgba.shape[:2]
        dst = comp[y0:y0 + h, x0:x0 + w]
        a = rgba[..., 3:4]
        out_a = a + dst[..., 3:4] * (1 - a)
        out_c = (rgba[..., :3] * a + dst[..., :3] * dst[..., 3:4] * (1 - a)) / np.maximum(out_a, 1e-6)
        dst[..., :3] = out_c
        dst[..., 3:4] = out_a
    ref = np.concatenate([C, A[..., None]], 2)
    m = A > 0.5
    err_rgb = np.abs(comp[..., :3] - ref[..., :3]).max(2)
    err_a = np.abs(comp[..., 3] - A)
    unassigned = int(((A > 0) & (label == 0)).sum())
    qa = dict(rgb_max_err_255=float(err_rgb[m].max() * 255), rgb_p999_err_255=float(np.percentile(err_rgb[m], 99.9) * 255),
              rgb_mean_err_255=float(err_rgb[m].mean() * 255), alpha_max_err_255=float(err_a.max() * 255),
              alpha_p999_err_255=float(np.percentile(err_a[A > 0], 99.9) * 255), unassigned_px=unassigned)
    # drawn pixels lost by the cutout: clearly not background colour (> 0.12 from the local
    # background) in the upscale, but (almost) transparent in the cutout -- e.g. outlines
    from cutout import bg_field
    known = cv2.erode((A == 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    diff = np.linalg.norm(U - bg_field(U, known), axis=2)
    qa["drawn_px_dropped"] = int(((diff > 0.12) & (A < 0.05)).sum())
    # outline check: centre pixels of drawn lines near the silhouette (outlines, loose strand
    # lines; d >= 0.08) that came out half transparent or worse
    from cutout import stroke_alpha
    line_c = stroke_alpha(diff, A == 0) >= 0.999
    qa["outline_centre_px"] = int(line_c.sum())
    qa["outline_centre_weak_px"] = int((line_c & (A < 0.7)).sum())
    print("QA", qa)

    # ------------------------------------------------------------------ PSD
    psd = PSDImage.new(mode="RGBA", size=(CW, CH), depth=8)

    def name(layer, ko, en):
        layer._record.name = en
        layer._record.tagged_blocks.set_data(Tag.UNICODE_LAYER_NAME, ko)

    def to_pil(rgba):
        return Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")

    GROUP_EN = {"머리장식": "HairAcc", "귀걸이": "Earrings", "앞머리": "FrontHair", "옆머리": "SideHair",
                "얼굴": "Face", "눈_L": "Eye_L", "눈_R": "Eye_R", "목장식": "Neckwear", "팔_L": "Arm_L",
                "팔_R": "Arm_R", "몸": "Body", "스커트": "Skirt", "다리": "Legs", "뒷머리": "BackHair",
                "뒷머리_L": "BackHair_L", "뒷머리_R": "BackHair_R", "스커트_뒤": "SkirtTrain"}
    # reference (hidden, bottom)
    ref_layer = PixelLayer.frompil(Image.fromarray((U * 255 + 0.5).astype(np.uint8)).convert("RGBA"), psd,
                                   "Reference", PAD_TOP, PAD_SIDE)
    name(ref_layer, "원본_업스케일 (참고)", "Reference")
    ref_layer.visible = False
    groups = {}

    def get_group(path):
        if path in groups:
            return groups[path]
        parts = path.split("/")
        parent = psd if len(parts) == 1 else get_group("/".join(parts[:-1]))
        g = Group.new(parent, GROUP_EN.get(parts[-1], parts[-1]))
        name(g, parts[-1], GROUP_EN.get(parts[-1], parts[-1]))
        groups[path] = g
        return g

    # psd-tools appends on top, so walk the list bottom -> top
    order = list(reversed(LAYERS))
    # make sure groups are created bottom -> top as well (first appearance from the bottom)
    for k, ko, en, grp in order:
        if k not in layers:
            continue
        rgba, (x0, y0) = layers[k]
        g = get_group(grp)
        lyr = PixelLayer.frompil(to_pil(rgba), g, en, y0 + PAD_TOP, x0 + PAD_SIDE)
        name(lyr, ko, en)
        if k in hidden:
            lyr.visible = False
    # merged image (what viewers without layer support show): psd-tools re-renders it from the
    # layers on save. It must stay transparent: PSDImage.new() sets a black background colour,
    # which flattens the preview onto opaque black, and the first extra channel only counts as
    # the composite's transparency when the layer count is stored negative (Photoshop's flag).
    psd.background_color = None
    psd._merged_alpha = True
    psd._record.image_data.compression = Compression.RLE
    psd_path = os.path.join(out_dir, f"Amane_Lua_Live2D_parts_{tag}.psd")
    psd.save(psd_path)
    print("saved", psd_path, os.path.getsize(psd_path) / 1e6, "MB")

    # -------------------------------------------------------------- previews
    np.save(os.path.join(lab_dir, "composite.npy"), (np.clip(comp, 0, 1) * 255).astype(np.uint8))
    json.dump(dict(qa=qa, layers=report), open(os.path.join(out_dir, "qa_report.json"), "w"),
              ensure_ascii=False, indent=1)
    make_previews(layers, comp, label, out_dir, hidden, tag)


def checker(h, w, s=16):
    yy, xx = np.mgrid[0:h, 0:w]
    c = (((yy // s) + (xx // s)) % 2).astype(np.float32)
    return (0.82 + 0.12 * c)[..., None].repeat(3, 2)


def over(rgba, bg):
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + bg * (1 - a)


def make_previews(layers, comp, label, out_dir, hidden, tag="v3"):
    font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 26)
    small = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 18)

    def render(keys_hide=()):
        out = np.zeros((H, W, 4), np.float32)
        for k, *_ in reversed(LAYERS):
            if k not in layers or k in hidden or k in keys_hide:
                continue
            rgba, (x0, y0) = layers[k]
            h, w = rgba.shape[:2]
            dst = out[y0:y0 + h, x0:x0 + w]
            a = rgba[..., 3:4]
            oa = a + dst[..., 3:4] * (1 - a)
            dst[..., :3] = (rgba[..., :3] * a + dst[..., :3] * dst[..., 3:4] * (1 - a)) / np.maximum(oa, 1e-6)
            dst[..., 3:4] = oa
        return out

    s = 0.25
    tw, th = int(W * s), int(H * s)
    bg = checker(th, tw, 10)

    def small_img(rgba):
        r = cv2.resize(rgba, (tw, th), interpolation=cv2.INTER_AREA)
        return over(r, bg)

    # part map
    rng = np.random.RandomState(7)
    cols = rng.uniform(0.15, 1.0, (len(LAYERS) + 1, 3)).astype(np.float32)
    cols[0] = 1
    pm = cols[label]
    pm = np.concatenate([pm, (label > 0)[..., None].astype(np.float32)], 2)
    panels = [
        ("합성 결과 (= 컷아웃)", small_img(comp)),
        ("파츠 지도", small_img(pm)),
        ("앞머리·옆머리·장식 숨김", small_img(render({"moonpin", "hairbow", "ribbontail", "earring_L", "earring_R",
                                              "ahoge"} | {k for k in HAIR if k.startswith(("bangs_", "side_"))}))),
        ("의상·소매 숨김", small_img(render({"cuff_L", "band_L", "sleeve_L", "cuff_R", "band_R", "sleeve_R",
                                       "waistbow", "frill_up", "top", "garter",
                                       "neckbow", "choker", "sock_L", "sock_R", "shoe_L", "shoe_R", "chain_L", "chain_R",
                                       "anklebow_L", "anklebow_R", "toe_L", "toe_R", "garter_charm"}
                                      | {k for k, *_ in LAYERS if k.startswith("skirt_")}
                                      | {k for k in HAIR if k.startswith("side_")}))),
        ("몸·팔·다리 아래 뒷머리만", small_img(render({k for k, *_ in LAYERS if not k.startswith("back_")}))),
    ]
    sheet = Image.new("RGB", (tw * len(panels) + 10 * (len(panels) + 1), th + 60), "white")
    d = ImageDraw.Draw(sheet)
    for j, (t, im) in enumerate(panels):
        x = 10 + j * (tw + 10)
        sheet.paste(Image.fromarray((im * 255).astype(np.uint8)), (x, 50))
        d.text((x, 10), t, fill=(0, 0, 0), font=font)
    sheet.save(os.path.join(out_dir, f"preview_overview_{tag}.png"))

    # every layer on its own (cropped to its box)
    cell = 300
    keys = [k for k, *_ in LAYERS if k in layers]
    cols_n = 8
    rows_n = (len(keys) + cols_n - 1) // cols_n
    sheet = Image.new("RGB", (cols_n * cell, rows_n * (cell + 50) + 60), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 14), f"아마네 루아 · Live2D 파츠 레이어 {tag} (위→아래 순서, 체크무늬=투명, 가려진 부분 밑칠 포함)",
           fill=(0, 0, 0), font=font)
    meta = {k: (ko, en) for k, ko, en, _ in LAYERS}
    for j, k in enumerate(keys):
        rgba, _ = layers[k]
        h, w = rgba.shape[:2]
        sc = min((cell - 12) / w, (cell - 12) / h)
        r = cv2.resize(rgba, (max(int(w * sc), 1), max(int(h * sc), 1)), interpolation=cv2.INTER_AREA)
        im = over(r, checker(r.shape[0], r.shape[1], 8))
        x = (j % cols_n) * cell
        y = 60 + (j // cols_n) * (cell + 50)
        sheet.paste(Image.fromarray((im * 255).astype(np.uint8)), (x + 6, y + 6))
        ko, en = meta[k]
        d.text((x + 6, y + cell + 2), ko + ("  (숨김)" if k in hidden else ""), fill=(0, 0, 0), font=small)
        d.text((x + 6, y + cell + 24), en, fill=(90, 90, 90), font=small)
        d.rectangle([x + 2, y + 2, x + cell - 2, y + cell + 46], outline=(220, 220, 220))
    sheet.save(os.path.join(out_dir, f"preview_layers_{tag}.png"))


if __name__ == "__main__":
    main()
