"""Step 3: exclusive visible-region label map for every PSD layer.

Inputs : upscaled RGB, cutout (padded), SAM masks from sam_jobs.py
Output : labels.png (uint8 index into LAYERS, 0 = transparent) + labels.json

Every pixel with alpha > 0 gets exactly one layer: the top-most layer (in PSD
order) whose mask contains it. Pixels no mask claims fall back to zone rules
(skin colour -> nearby skin part, inside garment outlines -> that garment,
anything else -> back hair, split by zones).
Coordinates are in the 2880x3840 upscaled frame.
"""
import json
import os
import sys
import numpy as np
import cv2
from PIL import Image

# (key, korean name, english name, group) in PSD order, top -> bottom
LAYERS = [
    ("moonpin", "머리장식_달핀", "Acc_MoonPin", "머리장식"),
    ("hairbow", "머리장식_리본매듭", "Acc_HairBow", "머리장식"),
    ("ribbontail", "머리장식_리본꼬리", "Acc_HairRibbonTail", "머리장식"),
    ("earring_L", "귀걸이_L", "Acc_Earring_L", "귀걸이"),
    ("earring_R", "귀걸이_R", "Acc_Earring_R", "귀걸이"),
    ("ahoge", "아호게", "Ahoge", "앞머리"),
    ("bangs_C", "앞머리_중앙", "Bangs_C", "앞머리"),
    ("bangs_L", "앞머리_좌", "Bangs_L", "앞머리"),
    ("bangs_R", "앞머리_우", "Bangs_R", "앞머리"),
    ("side_L", "옆머리_L", "SideHair_L", "옆머리"),
    ("side_R", "옆머리_R", "SideHair_R", "옆머리"),
    ("brow_L", "눈썹_L", "Brow_L", "얼굴"),
    ("brow_R", "눈썹_R", "Brow_R", "얼굴"),
    ("crease_L", "쌍꺼풀_L", "Crease_L", "얼굴/눈_L"),
    ("lashup_L", "윗속눈썹_L", "LashUpper_L", "얼굴/눈_L"),
    ("lashlow_L", "아랫속눈썹_L", "LashLower_L", "얼굴/눈_L"),
    ("hilite_L", "하이라이트_L", "Highlight_L", "얼굴/눈_L"),
    ("iris_L", "눈동자_L", "Iris_L", "얼굴/눈_L"),
    ("white_L", "흰자_L", "EyeWhite_L", "얼굴/눈_L"),
    ("crease_R", "쌍꺼풀_R", "Crease_R", "얼굴/눈_R"),
    ("lashup_R", "윗속눈썹_R", "LashUpper_R", "얼굴/눈_R"),
    ("lashlow_R", "아랫속눈썹_R", "LashLower_R", "얼굴/눈_R"),
    ("hilite_R", "하이라이트_R", "Highlight_R", "얼굴/눈_R"),
    ("iris_R", "눈동자_R", "Iris_R", "얼굴/눈_R"),
    ("white_R", "흰자_R", "EyeWhite_R", "얼굴/눈_R"),
    ("mouth", "입", "Mouth", "얼굴"),
    ("mouthinner", "입안", "MouthInner", "얼굴"),
    ("face", "얼굴", "Face", "얼굴"),
    ("neckbow", "목리본_보석", "Acc_NeckBow", "목장식"),
    ("choker", "초커", "Acc_Choker", "목장식"),
    ("cuff_L", "커프스_L", "Cuff_L", "팔_L"),
    ("band_L", "소매밴드_L", "SleeveBand_L", "팔_L"),
    ("sleeve_L", "소매_L", "Sleeve_L", "팔_L"),
    ("hand_L", "손_L", "Hand_L", "팔_L"),
    ("arm_L", "팔_L", "Arm_L", "팔_L"),
    ("cuff_R", "커프스_R", "Cuff_R", "팔_R"),
    ("band_R", "소매밴드_R", "SleeveBand_R", "팔_R"),
    ("sleeve_R", "소매_R", "Sleeve_R", "팔_R"),
    ("hand_R", "손_R", "Hand_R", "팔_R"),
    ("arm_R", "팔_R", "Arm_R", "팔_R"),
    ("waistbow", "허리리본", "Acc_WaistBow", "몸"),
    ("frill_up", "의상프릴_상", "Frill_Upper", "몸"),
    ("top", "상의", "Top", "몸"),
    ("neck", "목", "Neck", "몸"),
    ("body", "몸", "Body", "몸"),
    ("skirt_front", "의상프릴_하", "Frill_Lower", "스커트"),
    ("skirt_back", "스커트_뒷자락", "Skirt_Back", "스커트"),
    ("garter", "가터", "Acc_Garter", "다리"),
    ("leg_L", "다리_L", "Leg_L", "다리"),
    ("leg_R", "다리_R", "Leg_R", "다리"),
    ("back_up", "뒷머리_상", "BackHair_Upper", "뒷머리"),
    ("back_mid_L", "뒷머리_중_L", "BackHair_Mid_L", "뒷머리"),
    ("back_mid_R", "뒷머리_중_R", "BackHair_Mid_R", "뒷머리"),
    ("back_low_L", "뒷머리_하_L", "BackHair_Low_L", "뒷머리"),
    ("back_low_R", "뒷머리_하_R", "BackHair_Low_R", "뒷머리"),
]
IDX = {k: i + 1 for i, (k, *_) in enumerate(LAYERS)}

H, W = 3840, 2880
CX = 1450  # body centre line (x) in the upscaled frame

# ---------------------------------------------------------------- polygons
POLY = {
    # front-hair split lines follow the main partings of the bangs
    "bangs_R_zone": [(0, 0), (1415, 0), (1400, 300), (1360, 560), (1340, 760), (1335, 1000), (0, 1000)],
    "bangs_L_zone": [(1490, 0), (2880, 0), (2880, 1000), (1565, 1000), (1560, 760), (1545, 560), (1515, 300)],
    # face-framing part of the side locks (above the shoulder)
    "side_R_frame": [(1080, 640), (1262, 640), (1268, 1000), (1255, 1200), (1275, 1420), (1130, 1420),
                     (1065, 1150), (1045, 900)],
    "side_L_frame": [(1650, 640), (1870, 640), (1880, 900), (1860, 1150), (1830, 1420), (1730, 1420),
                     (1720, 1200), (1700, 1000)],
    # eyebrows (thin bands; the brow pixels inside are picked by darkness)
    "brow_R": [(1185, 682), (1370, 676), (1372, 722), (1185, 728)],
    "brow_L": [(1555, 676), (1770, 684), (1770, 730), (1555, 722)],
    # crease lines above the eyes
    "crease_R": [(1190, 770), (1380, 768), (1395, 815), (1190, 820)],
    "crease_L": [(1570, 768), (1770, 770), (1790, 812), (1570, 812)],
    # sclera (eye white) areas left/right of the iris
    "white_R": [(1192, 872), (1215, 856), (1240, 843), (1262, 834), (1262, 910), (1240, 903), (1215, 891)],
    "white_R2": [(1366, 833), (1385, 843), (1402, 862), (1386, 886), (1366, 898)],
    "white_L": [(1700, 826), (1730, 838), (1754, 858), (1746, 881), (1720, 894), (1700, 899)],
    "white_L2": [(1594, 832), (1594, 897), (1577, 870)],
    # lower lash bands
    "lashlow_R": [(1215, 880), (1400, 870), (1400, 935), (1215, 935)],
    "lashlow_L": [(1560, 870), (1790, 866), (1790, 925), (1560, 930)],
    # sheer trailing back skirt (left / right of the legs)
    "skirt_back_R": [(1000, 2900), (1010, 3440), (985, 3840), (330, 3840), (360, 3600), (440, 3330),
                     (560, 3150), (700, 2990), (820, 2930)],
    "skirt_back_L": [(1900, 2900), (1890, 3440), (1920, 3840), (2570, 3840), (2540, 3600), (2460, 3330),
                     (2340, 3150), (2200, 2990), (2080, 2930)],
    # lowest front ruffle tier and the back-skirt layers seen between/beside the legs
    "skirt_hem": [(940, 3250), (1960, 3250), (1960, 3445), (940, 3445)],
    "skirt_back_mid": [(940, 3400), (1980, 3400), (1980, 3840), (940, 3840)],
    # sleeve-band ruffle cluster (upper frill + bow band + lower ruffle)
    "band_R_zone": [(640, 1790), (1010, 1790), (1045, 1990), (1010, 2140), (880, 2130), (720, 2135), (615, 2065),
                    (650, 1960)],
    "band_L_zone": [(2260, 1790), (1890, 1790), (1855, 1990), (1890, 2140), (2020, 2130), (2180, 2135),
                    (2285, 2065), (2250, 1960)],
    # inner sheer layer between the sleeve hem and the cuff
    "sleeve_R_low": [(120, 2790), (330, 2880), (560, 2945), (800, 2925), (700, 2990), (560, 3150), (440, 3330),
                     (260, 3330), (150, 3150), (110, 2950)],
    "sleeve_L_low": [(2780, 2790), (2570, 2880), (2340, 2945), (2100, 2925), (2200, 2990), (2340, 3150),
                     (2460, 3330), (2640, 3330), (2750, 3150), (2790, 2950)],
    # garment outlines used to swallow SAM holes (sheer fabric showing hair)
    "sleeve_R_zone": [(700, 1960), (1060, 1980), (1130, 2400), (1150, 2800), (1140, 3110), (560, 3060),
                      (300, 3000), (130, 2850), (200, 2500), (420, 2150)],
    "sleeve_L_zone": [(2200, 1960), (1880, 1980), (1830, 2400), (1800, 2800), (1840, 3120), (2380, 3080),
                      (2620, 3000), (2800, 2860), (2720, 2500), (2480, 2150)],
    "skirt_zone": [(1180, 2440), (1780, 2440), (2050, 2700), (2240, 3000), (2240, 3390), (700, 3390),
                   (700, 3000), (900, 2700)],
    "face_zone": [(1150, 640), (1850, 640), (1860, 1050), (1700, 1180), (1500, 1240), (1300, 1180),
                  (1140, 1050)],
    "neck_zone": [(1300, 1130), (1700, 1130), (1720, 1460), (1280, 1460)],
    "body_zone": [(840, 1420), (2080, 1420), (2080, 1900), (840, 1900)],
    "leg_zone": [(870, 3300), (2000, 3300), (2000, 3840), (870, 3840)],
}


def poly_mask(name, shape=(H, W)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(POLY[name], np.int32)], 1)
    return m.astype(bool)


def load(d, name):
    p = os.path.join(d, name + ".png")
    return (np.asarray(Image.open(p)) > 127) if os.path.exists(p) else np.zeros((H, W), bool)


def clean(m, close=0, open_=0, fill=False, min_area=0):
    m = m.astype(np.uint8)
    if open_:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_, open_)))
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    if fill:
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        m = np.zeros_like(m)
        cv2.drawContours(m, cnt, -1, 1, -1)
    if min_area:
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[lab].astype(np.uint8)
    return m.astype(bool)


LAYERS_SMALL = ("brow_L", "brow_R", "crease_L", "lashup_L", "lashlow_L", "hilite_L", "iris_L", "white_L",
                "crease_R", "lashup_R", "lashlow_R", "hilite_R", "iris_R", "white_R", "mouth",
                "earring_L", "earring_R", "moonpin")


def nearest_label(label, where, allowed):
    """For pixels in `where`, the nearest label among `allowed` (by distance transform)."""
    best = np.zeros_like(label)
    bestd = np.full(label.shape, np.inf, np.float32)
    ys, xs = np.nonzero(where)
    if len(ys) == 0:
        return best
    y0, y1 = max(ys.min() - 300, 0), min(ys.max() + 300, label.shape[0])
    x0, x1 = max(xs.min() - 300, 0), min(xs.max() + 300, label.shape[1])
    sub = label[y0:y1, x0:x1]
    for a in allowed:
        src = (sub != a).astype(np.uint8)
        if src.all():
            continue
        d = cv2.distanceTransform(src, cv2.DIST_L2, 3)
        bd = bestd[y0:y1, x0:x1]
        upd = d < bd
        bd[upd] = d[upd]
        best[y0:y1, x0:x1][upd] = a
    return best


def merge_fragments(label, keep_small, min_area):
    out = label.copy()
    for v in np.unique(label):
        if v == 0 or v in keep_small:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats((label == v).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area >= min_area:
                continue
            x0, y0 = max(x - 2, 0), max(y - 2, 0)
            x1, y1 = min(x + w + 2, label.shape[1]), min(y + h + 2, label.shape[0])
            comp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
            ring = cv2.dilate(comp, np.ones((3, 3), np.uint8)).astype(bool) & ~comp.astype(bool)
            nb = out[y0:y1, x0:x1][ring]
            nb = nb[(nb != 0) & (nb != v)]
            if len(nb) == 0:
                continue
            out[y0:y1, x0:x1][comp.astype(bool)] = np.bincount(nb).argmax()
    return out


def main():
    up_path, cut_path, mask_dir, out_dir = sys.argv[1:5]
    pad_top, pad_side = 240, 120
    U = np.asarray(Image.open(up_path).convert("RGB"), np.float32) / 255.0
    C = np.asarray(Image.open(cut_path), np.uint8)
    A = C[pad_top:pad_top + H, pad_side:pad_side + W, 3].astype(np.float32) / 255.0
    fg = A > 0
    R, G, B = U[..., 0], U[..., 1], U[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    skin = (R - B > 0.015) & (R > 0.80)           # pink skin (hair/fabric are lavender: B > R)

    M = {}
    g = lambda n: load(mask_dir, n)  # noqa: E731
    M["moonpin"] = clean(g("moonpin"), close=5)
    M["hairbow"] = clean(g("hairbow") | g("hairflowers"), close=7)
    M["ribbontail"] = clean(g("ribbontail"), close=15, min_area=400)
    M["earring_L"] = clean(g("earring_L"), close=5)
    M["earring_R"] = clean(g("earring_R"), close=5)
    M["ahoge"] = clean(g("ahoge"), close=5)

    bangs = clean(g("bangs_all"), close=5, min_area=500)
    zR, zL = poly_mask("bangs_R_zone"), poly_mask("bangs_L_zone")
    M["bangs_R"] = bangs & zR
    M["bangs_L"] = bangs & zL
    M["bangs_C"] = bangs & ~zR & ~zL

    for s in ("R", "L"):
        frame = g("sideframe_" + s) & poly_mask(f"side_{s}_frame")
        lock = g(f"sidelock_{s}_up") | (g("sidelock_R_low2") if s == "R" else g("sidelock_L_low"))
        M["side_" + s] = clean(frame | lock, close=7, min_area=800)

    # eyebrows: pixels clearly darker than the local hair in the brow band
    loc = cv2.blur(lum, (41, 41))
    for s in ("R", "L"):
        band = poly_mask("brow_" + s)
        M["brow_" + s] = clean(band & (lum < loc - 0.035), close=3, min_area=30)

    # eyes: iris = hand-fitted ellipse inside the SAM eye opening; lashes,
    # highlights and sclera by colour (see prompt step 3)
    yy = np.arange(H)[:, None]
    xx = np.arange(W)[None, :]
    sat = U.max(2) - U.min(2)
    IRIS = {"R": (1314, 862, 57, 47), "L": (1646, 857, 57, 45)}
    for s in ("R", "L"):
        eye = clean(g("eye_" + s), close=7, fill=True)
        cx, cy, rx, ry = IRIS[s]
        ell = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        dark = lum < 0.50
        lash_up = eye & dark & ~ell & (yy < cy + ry * 0.6)
        lash_up |= eye & ell & (lum < 0.30) & (yy < cy - ry * 0.55)
        lash_up = clean(lash_up, close=3, min_area=15)
        iris = eye & ell & ~lash_up
        hil = iris & (lum > 0.92) & (sat < 0.13) & (yy < cy + ry * 0.55)
        hil = clean(hil, min_area=6)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(hil.astype(np.uint8))
        big = np.zeros(n_, bool)
        big[1:] = st_[1:, cv2.CC_STAT_AREA] > 1500
        hil &= ~big[lab_]
        wz = poly_mask("white_" + s) | poly_mask("white_" + s + "2")
        lash_up |= wz & (lum < 0.42)
        white = ((eye & (yy > cy - ry * 0.7)) | wz) & ~ell & ~lash_up & (lum >= 0.50)
        low_band = poly_mask("lashlow_" + s) & ~eye
        lash_low = low_band & (lum < cv2.blur(lum, (31, 31)) - 0.04) & (yy > cy)
        crease = poly_mask("crease_" + s) & ~eye & (lum < cv2.blur(lum, (31, 31)) - 0.03)
        M["lashup_" + s] = lash_up
        M["hilite_" + s] = hil
        M["iris_" + s] = iris
        M["white_" + s] = white
        M["lashlow_" + s] = clean(lash_low, min_area=20)
        M["crease_" + s] = clean(crease, min_area=40)
    M["mouth"] = clean(g("mouth"), close=3)
    M["mouth"] = cv2.dilate(M["mouth"].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    M["mouthinner"] = np.zeros((H, W), bool)       # painted later, hidden
    M["face"] = clean(g("face"), close=9) | (poly_mask("face_zone") & skin)

    M["neckbow"] = clean(g("neckstreamers") | g("neckbow"), close=7)
    M["choker"] = clean(g("choker"), close=7)

    for s in ("R", "L"):
        M["cuff_" + s] = clean(g("cuff_" + s), close=7)
        M["band_" + s] = clean((clean(g("sleeveband_" + s), close=21, fill=True) & (np.arange(H)[:, None] < 2060))
                               | clean(g("bandruffle_" + s), close=15, fill=True), close=9) & poly_mask(f"band_{s}_zone")
        sl = clean(g("sleeve_" + s), close=25, min_area=3000)
        M["sleeve_" + s] = clean(sl, fill=True) & poly_mask(f"sleeve_{s}_zone") | (
            poly_mask(f"sleeve_{s}_zone") & clean(sl, close=61, fill=True))
        M["hand_" + s] = clean(g("hand_" + s), close=7)
        M["sleeve_" + s] |= poly_mask(f"sleeve_{s}_low") & ~M["hand_" + s]
        M["arm_" + s] = np.zeros((H, W), bool)     # fully hidden; underpaint only

    M["waistbow"] = clean(g("waistbow"), close=7)
    M["frill_up"] = clean(g("bustfrill"), close=7)
    M["top"] = clean(g("top") | g("corset"), close=9)
    M["neck"] = clean(g("neck"), close=7) | (poly_mask("neck_zone") & skin)
    M["body"] = clean(g("skin_body"), close=9) | (poly_mask("body_zone") & skin)

    legs_sam = clean(g("leg_R") | g("leg_L"), close=9)
    not_leg = ~skin & ~legs_sam & ~clean(g("garter"), close=7)
    sk = clean(g("skirt_front"), close=31, min_area=5000)
    M["skirt_front"] = ((clean(sk, fill=True) | sk) & poly_mask("skirt_zone")) | (poly_mask("skirt_hem") & not_leg)
    M["skirt_back"] = (poly_mask("skirt_back_R") | poly_mask("skirt_back_L") | poly_mask("skirt_back_mid")) & not_leg

    M["garter"] = clean(g("garter"), close=7)
    legz = poly_mask("leg_zone")
    legs = (clean(g("leg_R") | g("leg_L"), close=9) | (legz & skin)) & legz
    xx = np.arange(W)[None, :]
    M["leg_R"] = legs & (xx < 1455)
    M["leg_L"] = legs & (xx >= 1455)

    # back hair zones (fallback for everything unclaimed)
    yy = np.arange(H)[:, None]
    M["back_up"] = yy < 1480
    M["back_mid_R"] = (yy >= 1480) & (yy < 2560) & (xx < CX)
    M["back_mid_L"] = (yy >= 1480) & (yy < 2560) & (xx >= CX)
    M["back_low_R"] = (yy >= 2560) & (xx < CX)
    M["back_low_L"] = (yy >= 2560) & (xx >= CX)

    label = np.zeros((H, W), np.uint8)
    for k, *_ in LAYERS:
        m = M[k] & fg & (label == 0)
        label[m] = IDX[k]

    # hair pixels on the face that no front-hair mask caught -> nearest of
    # bangs / side hair / face
    head = (yy < 1060) & (xx > 1100) & (xx < 1860) & (label == IDX["back_up"])
    head &= poly_mask("face_zone") | (yy < 700)
    near_set = [IDX[k] for k in ("bangs_C", "bangs_L", "bangs_R", "side_L", "side_R", "face")]
    label[head] = nearest_label(label, head, near_set)[head]

    # merge small fragments of large parts into the neighbour they touch most
    # (before the strand / fringe passes below, whose thin pieces must survive)
    small_ok = {IDX[k] for k in LAYERS_SMALL}
    label = merge_fragments(label, small_ok, min_area=900)

    # thin lavender hair strands lying over the face skin -> nearest front/side hair
    eye_guard = cv2.dilate((g("eye_R") | g("eye_L")).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    loc_face = cv2.blur(lum, (25, 25))
    strands = (label == IDX["face"]) & (yy < 1000) & ~eye_guard & (
        (B - R > 0.02) | ((lum < loc_face - 0.05) & (yy < 940) & (xx > 1180) & (xx < 1820)))
    strands = clean(strands, close=3)
    hair_set = [IDX[k] for k in ("bangs_C", "bangs_L", "bangs_R", "side_L", "side_R")]
    label[strands] = nearest_label(label, strands, hair_set)[strands]

    # anti-aliased line remnants around the eyes (lash / lid / crease fringes
    # that the colour rules left on the skin) -> nearest eye line or hair, so
    # the face layer gets clean skin underpaint there when the eyes close
    fm = (label == IDX["face"]).astype(np.float32)
    loc_skin = cv2.blur(lum * fm, (31, 31)) / np.maximum(cv2.blur(fm, (31, 31)), 1e-3)
    for s in ("R", "L"):
        zone = cv2.dilate((g("eye_" + s) | poly_mask("crease_" + s)).astype(np.uint8),
                          np.ones((61, 61), np.uint8)).astype(bool) & (yy < 1000)
        fringe = (label == IDX["face"]) & zone & (lum < 0.93) & (
            (lum < loc_skin - 0.04) | (R - B < 0.005))
        fringe = clean(fringe, close=3)
        line_set = [IDX[k + "_" + s] for k in ("lashup", "lashlow", "crease", "white", "brow")] + hair_set
        label[fringe] = nearest_label(label, fringe, line_set)[fringe]
    # remaining bluish (hair-coloured) pixels on the upper face -> nearest hair
    blu = (label == IDX["face"]) & (yy < 1000) & (R - B < 0.0) & (lum < 0.93)
    blu = clean(blu, close=3)
    label[blu] = nearest_label(label, blu, hair_set)[blu]

    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(label).save(os.path.join(out_dir, "labels.png"))
    json.dump([{"key": k, "ko": ko, "en": en, "group": gr, "index": IDX[k],
                "pixels": int((label == IDX[k]).sum())} for k, ko, en, gr in LAYERS],
              open(os.path.join(out_dir, "labels.json"), "w"), ensure_ascii=False, indent=1)
    for k, ko, en, gr in LAYERS:
        print(f"{IDX[k]:2d} {k:12s} {ko:12s} {(label == IDX[k]).sum():8d}")
    print("unassigned fg px:", int((fg & (label == 0)).sum()))


if __name__ == "__main__":
    main()
