"""Step 3: exclusive visible-region label map for every PSD layer.

Inputs : upscaled RGB, cutout (padded), SAM masks from sam_jobs.py
Output : labels.png (uint8 index into LAYERS, 0 = transparent) + labels.json

Every pixel with alpha > 0 gets exactly one layer: the top-most layer (in PSD
order) whose mask contains it. Pixels no mask claims fall back to zone rules
(skin colour -> nearby skin part, inside garment outlines -> that garment,
anything else -> back hair, split by zones).
Coordinates are in the 2880x7920 upscaled full-body frame (the bust frame of v3, 2880x3840,
is its top; the lower body below row 3700 was added from source/05_extended_lower_body_960x2640.png).
"""
import json
import os
import sys
import numpy as np
import cv2
from PIL import Image

# (key, korean name, english name, group) in PSD order, top -> bottom.
# Coarse version: the hair is first labelled as front / side / back masses and
# split into strand parts at the end (HAIR_PARTS below).
BASE_LAYERS = [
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
    ("skirt_front", "의상프릴_하", "Frill_Lower", "스커트"),       # with skirt_back: split into SKIRT_PARTS
    ("skirt_back", "스커트_뒷자락", "Skirt_Back", "스커트"),       # and SKIRT_BACK_PARTS at the end
    ("shoe_L", "신발_L", "Shoe_L", "다리"),
    ("shoe_R", "신발_R", "Shoe_R", "다리"),
    ("sock_L", "발목프릴_L", "AnkleFrill_L", "다리"),
    ("sock_R", "발목프릴_R", "AnkleFrill_R", "다리"),
    ("garter", "가터", "Acc_Garter", "다리"),
    ("leg_L", "허벅지_L", "Thigh_L", "다리"),
    ("leg_R", "허벅지_R", "Thigh_R", "다리"),
    ("calf_L", "종아리_L", "Calf_L", "다리"),
    ("calf_R", "종아리_R", "Calf_R", "다리"),
    # the gold chains with star charms beside the legs hang in front of the train
    ("chain_L", "금사슬_L", "Acc_Chain_L", "스커트_뒤"),
    ("chain_R", "금사슬_R", "Acc_Chain_R", "스커트_뒤"),
    ("skirt_train", "스커트_긴뒷자락", "Skirt_Train", "스커트_뒤"),     # split into TRAIN_PARTS at the end
    ("back_up", "뒷머리_상", "BackHair_Upper", "뒷머리"),
    ("back_mid_L", "뒷머리_중_L", "BackHair_Mid_L", "뒷머리"),
    ("back_mid_R", "뒷머리_중_R", "BackHair_Mid_R", "뒷머리"),
    ("back_low_L", "뒷머리_하_L", "BackHair_Low_L", "뒷머리"),
    ("back_low_R", "뒷머리_하_R", "BackHair_Low_R", "뒷머리"),
]
BIDX = {k: i + 1 for i, (k, *_) in enumerate(BASE_LAYERS)}

# fine hair parts: coarse hair key -> its group of strand parts (top -> bottom)
HAIR_GROUP = {"bangs_C": "front", "bangs_L": "front", "bangs_R": "front", "side_L": "side_L", "side_R": "side_R",
              "back_up": "back", "back_mid_L": "back", "back_mid_R": "back", "back_low_L": "back",
              "back_low_R": "back"}
HAIR_PARTS = {
    "front": [("bangs_C", "앞머리_중앙", "Bangs_C", "앞머리"),
              ("bangs_L1", "앞머리_L1", "Bangs_L1", "앞머리"),
              ("bangs_R1", "앞머리_R1", "Bangs_R1", "앞머리"),
              ("bangs_L2", "앞머리_L2", "Bangs_L2", "앞머리"),
              ("bangs_R2", "앞머리_R2", "Bangs_R2", "앞머리"),
              ("bangs_L3", "앞머리_L3", "Bangs_L3", "앞머리"),
              ("bangs_R3", "앞머리_R3", "Bangs_R3", "앞머리")],
    "side_L": [("side_L_up", "옆머리_L_상", "SideHair_L_Upper", "옆머리"),
               ("side_L_low", "옆머리_L_하", "SideHair_L_Lower", "옆머리")],
    "side_R": [("side_R_up", "옆머리_R_상", "SideHair_R_Upper", "옆머리"),
               ("side_R_low", "옆머리_R_하", "SideHair_R_Lower", "옆머리")],
    "back": [("back_top", "뒷머리_상", "BackHair_Top", "뒷머리"),
             ("back_L_in_up", "뒷머리_L_안쪽_상", "BackHair_L_Inner_Up", "뒷머리/뒷머리_L"),
             ("back_L_in_low", "뒷머리_L_안쪽_하", "BackHair_L_Inner_Low", "뒷머리/뒷머리_L"),
             ("back_L_out_up", "뒷머리_L_바깥_상", "BackHair_L_Outer_Up", "뒷머리/뒷머리_L"),
             ("back_L_out_low", "뒷머리_L_바깥_하", "BackHair_L_Outer_Low", "뒷머리/뒷머리_L"),
             ("back_R_in_up", "뒷머리_R_안쪽_상", "BackHair_R_Inner_Up", "뒷머리/뒷머리_R"),
             ("back_R_in_low", "뒷머리_R_안쪽_하", "BackHair_R_Inner_Low", "뒷머리/뒷머리_R"),
             ("back_R_out_up", "뒷머리_R_바깥_상", "BackHair_R_Outer_Up", "뒷머리/뒷머리_R"),
             ("back_R_out_low", "뒷머리_R_바깥_하", "BackHair_R_Outer_Low", "뒷머리/뒷머리_R")],
}


# the long train: on each side a sheer outer layer (white sheer, gold piped hem, gold stars and scrolls),
# falling in a cascade on the outer side, over a deep periwinkle lining next to (and behind) the legs
TRAIN_PARTS = [("skirt_train_out_L", "스커트_긴뒷자락_겉_L", "Skirt_Train_Outer_L", "스커트_뒤"),
               ("skirt_train_out_R", "스커트_긴뒷자락_겉_R", "Skirt_Train_Outer_R", "스커트_뒤"),
               ("skirt_train_in_L", "스커트_긴뒷자락_안감_L", "Skirt_Train_Lining_L", "스커트_뒤"),
               ("skirt_train_in_R", "스커트_긴뒷자락_안감_R", "Skirt_Train_Lining_R", "스커트_뒤")]


# the skirt below the waist bow, front to back: the white front panel with the gold star hem (centre), the
# sheer side flares with gold piped hems curling outward, the white ruffle tier under them (hem between the
# thighs) and, behind the legs, the sheer back layers that run on into the long train
SKIRT_PARTS = [("skirt_panel", "의상프릴_하_앞판", "Frill_Lower_Front", "스커트"),
               ("skirt_side_L", "의상프릴_하_옆_L", "Frill_Lower_Side_L", "스커트"),
               ("skirt_side_R", "의상프릴_하_옆_R", "Frill_Lower_Side_R", "스커트"),
               ("skirt_under_L", "의상프릴_하_속_L", "Frill_Lower_Under_L", "스커트"),
               ("skirt_under_R", "의상프릴_하_속_R", "Frill_Lower_Under_R", "스커트")]
# small accessories that swing on their own, split off the part they were drawn with (see acc_mask)
ACC_PARTS = {
    "shoe_L": [("anklebow_L", "발목리본_L", "Acc_AnkleBow_L", "다리"),
               ("anklebow_R", "발목리본_R", "Acc_AnkleBow_R", "다리"),
               ("toe_L", "신발_앞코장식_L", "Acc_ToeStar_L", "다리"),
               ("toe_R", "신발_앞코장식_R", "Acc_ToeStar_R", "다리")],
    "garter": [("garter_charm", "가터_별장식", "Acc_GarterCharm", "다리")],
}
SKIRT_BACK_PARTS = [("skirt_back_L", "스커트_뒷자락_L", "Skirt_Back_L", "스커트_뒤"),
                    ("skirt_back_R", "스커트_뒷자락_R", "Skirt_Back_R", "스커트_뒤")]


def _final_layers():
    out, done = [], set()
    for row in BASE_LAYERS:
        g = HAIR_GROUP.get(row[0])
        if row[0] == "skirt_train":
            out.extend(TRAIN_PARTS)
        elif row[0] == "skirt_front":
            out.extend(SKIRT_PARTS)
        elif row[0] == "skirt_back":
            continue                       # its parts go behind the legs, above the chains
        elif row[0] == "chain_L":
            out.extend(SKIRT_BACK_PARTS)
            out.append(row)
        elif row[0] in ACC_PARTS:
            out.extend(ACC_PARTS[row[0]])
            out.append(row)
        elif g is None:
            out.append(row)
        elif g not in done:
            out.extend(HAIR_PARTS[g])
            done.add(g)
    return out


LAYERS = _final_layers()            # what the PSD contains
IDX = {k: i + 1 for i, (k, *_) in enumerate(LAYERS)}
HAIR_KEYS = {k for parts in HAIR_PARTS.values() for k, *_ in parts} | {"ahoge"}

H, W = 7920, 2880
CX = 1450  # body centre line (x) in the upscaled frame
KNEE_Y = 5100   # thigh / calf cut (narrowest point of both legs between thigh and calf)
FOOT_Y = 6740   # the feet (ankle frill, bow, crossed ribbons, shoe) start here
LOWER_Y = 3760  # below this row there is no hair: leftovers go to the lower-body parts

# the two gold chains beside the legs: centre line knots (x, y; the chain itself is a twisted line 6-10 px
# wide), the star charms (centre x, y, half width, half height of their box; the last one is the big
# charm with a gem) and the beads (centre). Each chain starts where it comes out from under a fold of the
# train (R) or at its top star (L).
CHAINS = {
    "R": dict(path=[(712, 3935), (710, 4110), (705, 4260), (701, 4410), (696, 4560), (691, 4710), (687, 4860),
                    (686, 5010), (684, 5160), (684, 5310), (682, 5460), (683, 5530)],
              stars=[(697, 4455, 45, 65), (684, 5049, 45, 65), (683, 5635, 80, 125)],
              beads=[(711, 4068), (693, 4668), (688, 4890), (685, 5254), (684, 5456)]),
    "L": dict(path=[(2196, 3940), (2199, 4030), (2204, 4180), (2209, 4330), (2215, 4480), (2219, 4630), (2223, 4780),
                    (2226, 4930), (2227, 5080), (2229, 5230), (2229, 5380), (2229, 5530), (2229, 5650)],
              stars=[(2185, 3901, 45, 65), (2214, 4513, 45, 65), (2228, 5141, 45, 65), (2228, 5762, 80, 125)],
              beads=[(2201, 4104), (2210, 4238), (2211, 4351), (2223, 4737), (2228, 4972), (2229, 5357), (2229, 5571)]),
}
# seeds for splitting each side of the train into its outer sheer layer and the lining (the boundary itself
# comes from the line art, see train_split)
TRAIN_SEEDS = {
    "R": dict(outer=[(150, 4150), (375, 4275), (500, 3775), (250, 3800), (100, 4775), (325, 4850), (375, 5050),
                     (150, 5200), (250, 5400), (150, 5650), (250, 5850), (150, 6150), (225, 6400), (150, 6650),
                     (225, 6900), (250, 7100)],
              lining=[(825, 4150), (640, 4420), (900, 4525), (600, 4600), (875, 4900), (750, 5150), (950, 5275), (575, 5450),
                      (800, 5550), (500, 5825), (700, 5850), (450, 6050), (475, 6275)]),
    "L": dict(outer=[(2370, 4100), (2620, 4150), (2245, 3750), (2720, 4600), (2545, 4825), (2820, 4950), (2420, 5200),
                     (2620, 5400), (2770, 5150), (2720, 5775), (2820, 6025), (2670, 6275), (2720, 6525), (2745, 6775),
                     (2670, 7100)],
              lining=[(1920, 4025), (1995, 4400), (2170, 4650), (1920, 4775), (2070, 5025), (2320, 4900), (1995, 5275),
                      (2170, 5400), (2170, 5650), (2345, 5900), (2470, 6100), (2495, 6400), (2245, 5850)]),
}

# seeds of the skirt split (upscale coords): a few points deep inside each piece of fabric between the drawn
# lines, per part. Side flares: the fabric above and around the gold piped hems, the curl's inside and the
# flare's next fold after the curl; under: the white ruffles without gold under the panel and the flares
# (one centre ruffle is shared, its seeds on both sides of the leg gap); back: the lavender / white sheer
# layers that reach the train, and the strip seen between the thighs
SKIRT_SEEDS = {
    "skirt_panel": [(1517, 3022), (1307, 3113), (1650, 3099), (1513, 2838)],
    "skirt_side_R": [(1148, 2558), (1214, 2793), (936, 2800), (1031, 2946), (862, 2938), (755, 3130), (706, 3250),
                     (623, 3202), (626, 3293), (632, 3113)],
    "skirt_side_L": [(1832, 2560), (1816, 2652), (1693, 2647), (1784, 2791), (1999, 2793), (1928, 2949),
                     (2126, 3004), (2131, 3133), (2264, 3114), (2274, 3216), (2339, 3458)],
    "skirt_under_R": [(1132, 3306), (1031, 3195), (1218, 3289), (1282, 3385), (944, 3291), (845, 3314),
                      (877, 3422), (1420, 3487)],
    "skirt_under_L": [(1577, 3412), (1861, 3228), (1776, 3045), (1777, 2902), (1744, 3279), (1786, 3490),
                      (1937, 3427)],
    "skirt_back_R": [(518, 3442), (770, 3444), (615, 3512), (440, 3674), (847, 3561), (739, 3667), (888, 3667),
                     (651, 3674), (592, 3667), (1436, 3556)],
    "skirt_back_L": [(2068, 3208), (2108, 3505), (2036, 3294), (1986, 3202), (2347, 3648), (1945, 3603),
                     (2082, 3629), (2163, 3657), (1898, 3675)],
}

# accessories: the part they belong to, a polygon round each (the part's pixels outside it seed the part), seed
# points on the accessory and, for the gold ones, every warm gold pixel inside the polygon as seed too (the
# garter's bow knot is thin gold loops round the band, which stays garter inside them: seeds on it)
ACC = {
    "anklebow_R": dict(parts=("shoe_R",), poly=[(960, 6780), (1130, 6780), (1190, 6845), (1190, 6915), (1175, 6940),
                                            (1175, 7275), (1060, 7280), (960, 7150)],
                       seeds=[(1050, 6824), (1071, 6846), (1100, 6860), (1160, 6880), (993, 7031), (1014, 7060),
                              (1093, 7160), (1114, 7081), (1129, 6974), (1093, 6996)]),
    "anklebow_L": dict(parts=("shoe_L",), poly=[(1930, 6780), (1760, 6780), (1705, 6845), (1705, 6915), (1720, 6940),
                                            (1720, 7275), (1840, 7280), (1935, 7150)],
                       seeds=[(1811, 6846), (1840, 6824), (1760, 6860), (1740, 6875), (1883, 7017), (1886, 7100),
                              (1826, 7160), (1797, 7081), (1769, 6996)]),
    # the toe ornaments' outline and the light ringing round it reach onto the instep skin (the calf)
    "toe_R": dict(parts=("shoe_R",), poly=[(1170, 7370), (1395, 7370), (1395, 7498), (1170, 7498)], gold=True,
                  grow_into=("calf_R",), grow_dark=2, halo=2,
                  seeds=[(1280, 7440), (1281, 7400), (1284, 7470), (1201, 7444), (1215, 7461), (1355, 7440),
                         (1340, 7461)]),
    "toe_L": dict(parts=("shoe_L",), poly=[(1515, 7370), (1730, 7370), (1730, 7498), (1515, 7498)], gold=True,
                  grow_into=("calf_L",), grow_dark=2, halo=2,
                  seeds=[(1619, 7442), (1619, 7402), (1617, 7477), (1542, 7444), (1563, 7465), (1700, 7440),
                         (1679, 7465)]),
    # the knot, the chain and the star pendant (the star's side points and outline were taken by the thigh,
    # being skin-pale: taken from it too); gold seeds only on the band (above the frill's hem, whose pinkish
    # outline passes the gold test) and down the chain; the drawn outline round the star joins the charm
    "garter_charm": dict(parts=("garter", "leg_R"), gold=True, grow_dark=3, halo=1,
                         poly=[(1115, 3590), (1275, 3590), (1275, 3700), (1222, 3700), (1222, 3738), (1262, 3738),
                               (1262, 3832), (1150, 3832), (1150, 3738), (1186, 3738), (1186, 3700), (1115, 3700)],
                         gold_poly=[(1115, 3590), (1275, 3590), (1275, 3700), (1218, 3700), (1218, 3832),
                                    (1188, 3832), (1188, 3700), (1115, 3700)],
                         seeds=[(1191, 3605), (1200, 3690), (1203, 3740), (1205, 3785), (1185, 3775), (1225, 3775),
                                (1205, 3810), (1205, 3755), (1160, 3636), (1130, 3665), (1160, 3670), (1235, 3627),
                                (1260, 3650), (1245, 3659)],
                         base=[(1150, 3650), (1240, 3642), (1157, 3687), (1234, 3687), (1135, 3620), (1260, 3612),
                               # the left loop's shadow on the ruffle
                               (1124, 3680), (1130, 3684), (1142, 3683), (1152, 3678), (1162, 3672)]),
}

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
    # top of the front panel between the waist bow's ribbon tails, round the star pendant (SAM's skirt mask
    # stops short of it; the bow keeps its own pixels, being above)
    "panel_top": [(1440, 2515), (1565, 2515), (1565, 2720), (1440, 2720)],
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
    # bell sleeves: the outer side follows the sheer sleeve's drawn edge (hair outside it is hair)
    "sleeve_R_zone": [(700, 1960), (1060, 1980), (1130, 2400), (1150, 2800), (1140, 3110), (560, 3060),
                      (300, 3000), (130, 2850), (90, 2800), (108, 2722), (195, 2580), (295, 2470), (395, 2370),
                      (485, 2255), (605, 2060)],
    "sleeve_L_zone": [(2200, 1960), (1880, 1980), (1830, 2400), (1800, 2800), (1840, 3120), (2380, 3080),
                      (2560, 3010), (2700, 2935), (2765, 2830), (2782, 2790), (2722, 2655), (2510, 2478),
                      (2235, 2305), (2290, 2220), (2335, 2100)],
    "skirt_zone": [(1180, 2440), (1780, 2440), (2050, 2700), (2240, 3000), (2240, 3390), (700, 3390),
                   (700, 3000), (900, 2700)],
    "face_zone": [(1150, 640), (1850, 640), (1860, 1050), (1700, 1180), (1500, 1240), (1300, 1180),
                  (1140, 1050)],
    "neck_zone": [(1300, 1130), (1700, 1130), (1720, 1460), (1280, 1460)],
    "body_zone": [(840, 1420), (2080, 1420), (2080, 1900), (840, 1900)],
    # the legs down to the shoes (skin shows between the crossed ribbons over the instep)
    "leg_zone": [(870, 3300), (2000, 3300), (2000, 7440), (870, 7440)],
    # the long sheer train cascading behind and beside the legs (step 9 of extend_lower_body.py: rows
    # >= 1262 of the 960 px frame, the whole width, its outer tips down to row ~2420); the feet left out
    "train_zone": [(0, 3700), (2880, 3700), (2880, 7400), (1950, 7400), (1950, FOOT_Y), (960, FOOT_Y),
                   (960, 7400), (0, 7400)],
    # one foot each: the ankle frill, the bow beside it, the crossed ribbons and the platform shoe
    "foot_R": [(950, FOOT_Y), (1446, FOOT_Y), (1446, 7740), (950, 7740)],
    "foot_L": [(1446, FOOT_Y), (1960, FOOT_Y), (1960, 7740), (1446, 7740)],
}


def poly_mask(name, shape=(H, W)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(POLY[name], np.int32)], 1)
    return m.astype(bool)


def load(d, name):
    """SAM mask at frame size; masks made on the shorter bust frame are padded below."""
    p = os.path.join(d, name + ".png")
    out = np.zeros((H, W), bool)
    if os.path.exists(p):
        m = np.asarray(Image.open(p)) > 127
        out[:m.shape[0], :m.shape[1]] = m[:H, :W]
    return out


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


def ribbon_tail(g):
    """Hair-ribbon tail: the wide light strip, the dark spangled strip and the short strip from the knot."""
    return clean(g("ribbontail") | g("ribbontail_B") | g("ribbontail_C"), close=15, min_area=400)


def sheer_mask(mask_dir):
    """Sheer garments (background / hair show through): sleeves, ribbon tail, skirt layers."""
    g = lambda n: load(mask_dir, n)  # noqa: E731
    m = np.zeros((H, W), bool)
    for s in ("R", "L"):
        sl = clean(g("sleeve_" + s), close=25, min_area=3000)
        m |= clean(sl, fill=True) & poly_mask(f"sleeve_{s}_zone")
        m |= poly_mask(f"sleeve_{s}_low") & ~clean(g("hand_" + s), close=7)
        m |= clean(g("bandruffle_" + s), close=15, fill=True)
    m |= ribbon_tail(g)
    m |= clean(g("skirt_front"), close=31, min_area=5000) & poly_mask("skirt_zone")
    m |= poly_mask("skirt_back_R") | poly_mask("skirt_back_L") | poly_mask("skirt_back_mid")
    m |= poly_mask("train_zone")
    return m


# ------------------------------------------------------------ hair strand split
# Each hair mass is cut into strand parts by coarse zones; the cut lines are then
# moved onto the drawn strand outlines by a marker watershed on the line art
# (seeds = zone interiors farther than BAND px from any other zone).
BAND = 40
FRONT_PIVOT = (1475, 235)       # parting on the crown: bangs strands fan out from here
# sector cuts (degrees, image y down, 90 = straight down), left (char R) -> right (char L)
FRONT_CUTS = [("bangs_R3", 131.0), ("bangs_R2", 117.0), ("bangs_R1", 100.0), ("bangs_C", 80.0),
              ("bangs_L1", 64.0), ("bangs_L2", 45.0), ("bangs_L3", -90.0)]
GROUP_BAND = 30                 # px each side of a hair-group border that may move onto a line
FLAT_ELEV = 0.5                 # elevation below this = no drawn line (staircase smoothing)
SIDE_CUT_Y = 1800               # side locks: upper (cheek / chest) / lower (curls)
BACK_CUT_Y = 2150               # back wings: upper / lower
HEAD_POLY = [(1000, 150), (1900, 150), (1980, 450), (1990, 950), (1880, 1200), (1450, 1280), (1050, 1200),
             (930, 950), (940, 450)]
# middle line of each back-hair wing: outer waves on one side, inner hair (next to body/arm) on the other
MEDIAL_R = [(820, 1250), (760, 1450), (660, 1650), (560, 1850), (470, 2050), (370, 2300), (280, 2550), (220, 2900)]
MEDIAL_L = [(2000, 1250), (2060, 1400), (2200, 1600), (2350, 1800), (2480, 2000), (2580, 2200), (2650, 2450),
            (2700, 2700), (2720, 2900)]


def hair_elevation(U):
    """Line-art strength: drawn strand outlines are dark thin lines and colour edges."""
    lum = U @ np.array([0.299, 0.587, 0.114], np.float32)
    gs = cv2.GaussianBlur(U, (0, 0), 1.2)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(2))
    dark = np.maximum(cv2.blur(lum, (15, 15)) - lum, 0)
    return grad / np.percentile(grad, 99) + 2 * dark / max(np.percentile(dark, 99), 1e-6)


def hair_zones(group):
    """Coarse zone mask per strand part of a hair group (same order as HAIR_PARTS)."""
    yy, xx = np.mgrid[0:H, 0:W]
    if group == "front":
        ang = np.degrees(np.arctan2(yy - FRONT_PIVOT[1], xx - FRONT_PIVOT[0]))
        ang[ang < -90] += 360                          # up-left continues past 180
        z, prev = {}, 400.0
        for k, cut in FRONT_CUTS:
            z[k] = (ang < prev) & (ang >= cut)
            prev = cut
        return [z[k] for k, *_ in HAIR_PARTS["front"]]
    if group in ("side_L", "side_R"):
        return [yy < SIDE_CUT_Y, yy >= SIDE_CUT_Y]
    head = poly_mask_pts(HEAD_POLY)
    outer = {"R": poly_mask_pts([(0, 900), (820, 900)] + MEDIAL_R + [(220, 3840), (0, 3840)]),
             "L": poly_mask_pts([(W, 900), (2000, 900)] + MEDIAL_L + [(2720, 3840), (W, 3840)])}
    up = yy < BACK_CUT_Y
    zones = [head]
    for s in ("L", "R"):
        side = ~head & ((xx >= CX) if s == "L" else (xx < CX))
        zones += [side & ~outer[s] & up, side & ~outer[s] & ~up, side & outer[s] & up, side & outer[s] & ~up]
    return zones


def poly_mask_pts(pts):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    return m.astype(bool)


def split_group(gmask, zones, elev):
    """Marker watershed of one hair mass into its strand parts -> int map (part number 1..n, 0 outside)."""
    from skimage.segmentation import watershed
    ys, xs = np.nonzero(gmask)
    if len(ys) == 0:
        return np.zeros((H, W), np.int32)
    y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, H)
    x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, W)
    gm = gmask[y0:y1, x0:x1]
    markers = np.zeros(gm.shape, np.int32)
    zc = [z[y0:y1, x0:x1] for z in zones]
    for j, z in enumerate(zc):
        inner = cv2.distanceTransform(z.astype(np.uint8), cv2.DIST_L2, 5) > BAND
        markers[gm & inner] = j + 1
    out = watershed(elev[y0:y1, x0:x1], markers, mask=gm)
    # islands without a seed: the zone they lie in
    miss = gm & (out == 0)
    for j, z in enumerate(zc):
        out[miss & z] = j + 1
    full = np.zeros((H, W), np.int32)
    full[y0:y1, x0:x1] = out
    return full


def refine_boundaries(part, mask, elev, band=GROUP_BAND):
    """Move the borders between the labels of `part` (inside `mask`) onto the drawn lines nearby:
    marker watershed seeded with each label's pixels farther than `band` px from the others."""
    from skimage.segmentation import watershed
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return part
    y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, H)
    x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, W)
    sub, m = part[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    markers = np.zeros(sub.shape, np.int32)
    vals = [v for v in np.unique(sub[m]) if v != 0]
    for v in vals:
        other = (m & (sub != v) & (sub != 0)).astype(np.uint8)
        far = cv2.distanceTransform(1 - other, cv2.DIST_L2, 5) > band
        markers[m & (sub == v) & far] = v
    out = watershed(elev[y0:y1, x0:x1], markers, mask=m)
    out[m & (out == 0)] = sub[m & (out == 0)]
    full = part.copy()
    full[y0:y1, x0:x1][m] = out[m]
    return full


def smooth_flat(part, mask, elev, flat=FLAT_ELEV, sigma=10):
    """On flat (line-free) stretches the watershed border follows its flooding order and comes out
    as a staircase: there, take the majority label of the neighbourhood instead."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return part
    y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, H)
    x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, W)
    sub, m = part[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    vals = [v for v in np.unique(sub[m]) if v != 0]
    if len(vals) < 2:
        return part
    score = np.stack([cv2.GaussianBlur((m & (sub == v)).astype(np.float32), (0, 0), sigma) for v in vals])
    maj = np.asarray(vals)[score.argmax(0)]
    edge = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    zone = cv2.dilate((edge & m).astype(np.uint8), np.ones((2 * sigma + 1,) * 2, np.uint8)) > 0
    sel = m & zone & (elev[y0:y1, x0:x1] < flat)
    out = part.copy()
    out[y0:y1, x0:x1][sel] = maj[sel]
    return out


def tidy_parts(part, gmask, min_area=400):
    """Small detached bits of a strand part join the strand part they touch most."""
    out = part.copy()
    for v in np.unique(part[gmask]):
        if v == 0:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats((part == v).astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        biggest = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        for i in range(1, n):
            if i == biggest or st[i, cv2.CC_STAT_AREA] >= min_area:
                continue
            x, y, w, h, _ = st[i]
            sl = (slice(max(y - 2, 0), y + h + 2), slice(max(x - 2, 0), x + w + 2))
            comp = lab[sl] == i
            ring = cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~comp
            nb = out[sl][ring]
            nb = nb[(nb != 0) & (nb != v)]
            if len(nb):
                out[sl][comp] = np.bincount(nb).argmax()
    return out


LAYERS_SMALL = ("brow_L", "brow_R", "crease_L", "lashup_L", "lashlow_L", "hilite_L", "iris_L", "white_L",
                "crease_R", "lashup_R", "lashlow_R", "hilite_R", "iris_R", "white_R", "mouth",
                "earring_L", "earring_R", "moonpin")


def leg_split(legs, x0=1300, x1=1600, start=1445, y0=3840):
    """Per-row column between the two legs (rows >= y0): the middle of the non-leg run in x0..x1 nearest
    to the previous row's split (the legs stand apart, a gap of background or train lining between them),
    median-smoothed over 41 rows. Rows above y0 get `start`."""
    split = np.full(legs.shape[0], float(start))
    prev = float(start)
    for y in range(y0, legs.shape[0]):
        gap = np.concatenate(([False], ~legs[y, x0:x1], [False])).astype(np.int8)
        d = np.diff(gap)
        a, b = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]          # runs [a, b) of non-leg
        if len(a):
            c = (a + b - 1) / 2 + x0
            i = np.argmin(np.abs(c - prev))
            if abs(c[i] - prev) < 60:
                prev = c[i]
        split[y] = prev
    k = 20
    pad = np.pad(split, k, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
    out = np.median(win, axis=1)
    out[:y0] = start
    return out


def chain_mask(R, G, B, lum, spec):
    """One gold chain: the warm (gold) or dark (maroon outline) pixels connected to its centre line, inside
    a corridor of +-8 px around the line widened to the boxes of its stars and beads; holes filled (the
    big charm's lavender gem, highlights), grown 2 px into the anti-aliased rim (with less, a faint ring of
    the chain's outline stays on the train and shows when the chain swings). The train's lavender,
    its white fold lines and pale embroidery are not warm, so they stay out."""
    from scipy import ndimage as ndi
    py = np.array([p[1] for p in spec["path"]])
    px = np.array([p[0] for p in spec["path"]], np.float32)
    ys = np.arange(py[0], py[-1] + 1)
    cx = np.round(np.interp(ys, py, px)).astype(int)
    allowed = np.zeros(R.shape, bool)
    seed = np.zeros(R.shape, bool)
    for y, x in zip(ys, cx):
        allowed[y, x - 8:x + 9] = True
        seed[y, x - 2:x + 3] = True
    for x, y, rx, ry in spec["stars"]:
        allowed[y - ry:y + ry + 1, x - rx:x + rx + 1] = True
        seed[y - 3:y + 4, x - 3:x + 4] = True
    for x, y in spec["beads"]:
        allowed[y - 16:y + 17, x - 16:x + 17] = True
    m = ((R - B > 0.06) | ((lum < 0.42) & (R - B > -0.12))) & allowed
    _, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    keep = np.unique(cc[seed & m])
    ch = np.isin(cc, keep[keep > 0])
    ch = ndi.binary_fill_holes(ch)
    return (cv2.dilate(ch.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & allowed


def train_split(train, chains, U, side_R):
    """The train's pixels -> {part key: mask}. On each side a marker watershed on the line art (gradient
    of the lightly smoothed picture): seeds (TRAIN_SEEDS) on the outer sheer layer and on the lining, and
    the whole gold hem (the long gold curves of the outer layer's piped edge) as outer seed, so the
    boundary runs along the hem's outline on the lining side and, above the hem, along the outer layer's
    drawn edge. The chains in front are inpainted away first (their own outlines would wall off pockets
    of fabric beside the charms; the hem lines they cross are carried over by the inpainting) and their
    pixels are flooded like the fabric. Train pixels no seed reaches (the lining between the thighs) go
    to the nearest part, the side is split down the gap between the legs."""
    from skimage.segmentation import watershed
    chd = cv2.dilate(chains.astype(np.uint8), np.ones((7, 7), np.uint8))
    U8 = cv2.inpaint(np.clip(U * 255 + 0.5, 0, 255).astype(np.uint8), chd, 5, cv2.INPAINT_TELEA)
    U = U8.astype(np.float32) / 255.0
    R, G, B = U[..., 0], U[..., 1], U[..., 2]
    us = cv2.GaussianBlur(U, (0, 0), 1.2)
    gx = cv2.Sobel(us, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(us, cv2.CV_32F, 0, 1, ksize=3)
    elev = np.sqrt((gx ** 2 + gy ** 2).sum(2))
    region = train | chains
    gold = (R - B > 0.10) & (G - B > 0.04) & region & (chd == 0)
    n, cc, st, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(gold.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), connectivity=8)
    hem = np.isin(cc, [i for i in range(1, n) if st[i, cv2.CC_STAT_HEIGHT] >= 180]) & gold
    markers = np.zeros(train.shape, np.int32)
    for s in ("R", "L"):
        for lbl, key in ((1, "outer"), (2, "lining")):
            for x, y in TRAIN_SEEDS[s][key]:
                cv2.circle(markers, (x, y), 10, lbl, -1)
    markers[hem] = 1
    markers[~region] = 0
    ws = watershed(elev, markers, mask=region).astype(np.uint8)
    left = region & (ws == 0)
    if left.any():
        ws[left] = nearest_label(ws, left, [1, 2])[left]
    out = {}
    for s, side in (("R", side_R), ("L", ~side_R)):
        out["skirt_train_out_" + s] = train & (ws == 1) & side
        out["skirt_train_in_" + s] = train & (ws == 2) & side
    return out


def skirt_split(skirt, U):
    """The skirt's pixels (front frills + back layers, above the train) -> {part key: mask}: a marker
    watershed on the line art (gradient of the lightly smoothed picture) from SKIRT_SEEDS, so every boundary
    runs along a drawn outline or fold line - the hems' outlines (the gold piping stays with its flare, the
    star hem with the panel), the panel's sides, a fold of the centre ruffle for its left / right cut.
    Pixels no seed reaches (pieces cut off by hair, sleeves or the ribbon) go to the nearest part."""
    from skimage.segmentation import watershed
    us = cv2.GaussianBlur(U, (0, 0), 1.2)
    gx = cv2.Sobel(us, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(us, cv2.CV_32F, 0, 1, ksize=3)
    elev = np.sqrt((gx ** 2 + gy ** 2).sum(2))
    keys = [k for k, *_ in SKIRT_PARTS + SKIRT_BACK_PARTS]
    markers = np.zeros(skirt.shape, np.int32)
    for j, k in enumerate(keys):
        for x, y in SKIRT_SEEDS[k]:
            cv2.circle(markers, (x, y), 10, j + 1, -1)
    markers[~skirt] = 0
    ws = watershed(elev, markers, mask=skirt).astype(np.uint8)
    left = skirt & (ws == 0)
    if left.any():
        ws[left] = nearest_label(ws, left, list(range(1, len(keys) + 1)))[left]
    return {k: skirt & (ws == j + 1) for j, k in enumerate(keys)}


def acc_mask(part, U, sp, grow=None):
    """An accessory's pixels, out of the pixels of the part(s) it was drawn with: a marker watershed on the
    line art inside a box round its polygon - the part's pixels outside the polygon (and the `base` points)
    seed the part, the seed points (and the warm gold pixels for gold accessories) seed the accessory, so the
    cut runs along the accessory's drawn outline. `grow_dark`: then take the darker-than-around outline
    pixels next to it, up to n px, out of `grow` (default: the part) -- the outline's outer, anti-aliased
    edge would otherwise stay on the part underneath as a faint ghost of the accessory."""
    from skimage.segmentation import watershed
    pts = np.array(sp["poly"])
    x0, y0 = max(pts[:, 0].min() - 40, 0), max(pts[:, 1].min() - 40, 0)
    x1, y1 = min(pts[:, 0].max() + 41, W), min(pts[:, 1].max() + 41, H)
    sub = part[y0:y1, x0:x1]
    P = np.zeros(sub.shape, np.uint8)
    cv2.fillPoly(P, [(pts - [x0, y0]).astype(np.int32)], 1)
    P = P.astype(bool)
    u = U[y0:y1, x0:x1]
    us = cv2.GaussianBlur(u, (0, 0), 1.2)
    gx = cv2.Sobel(us, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(us, cv2.CV_32F, 0, 1, ksize=3)
    elev = np.sqrt((gx ** 2 + gy ** 2).sum(2))
    mk = np.zeros(sub.shape, np.int32)
    mk[sub & ~P] = 1
    for x, y in sp.get("base", []):
        cv2.circle(mk, (x - x0, y - y0), 4, 1, -1)
    if sp.get("gold"):
        gp = np.zeros(sub.shape, np.uint8)
        cv2.fillPoly(gp, [(np.array(sp.get("gold_poly", sp["poly"])) - [x0, y0]).astype(np.int32)], 1)
        mk[gp.astype(bool) & (u[..., 0] - u[..., 2] > 0.05) & (u[..., 1] - u[..., 2] > -0.01)] = 2
    for x, y in sp["seeds"]:
        cv2.circle(mk, (x - x0, y - y0), 4, 2, -1)
    mk[~sub] = 0
    ws = watershed(elev, mk, mask=sub)
    acc = sub & (ws == 2) & P
    if sp.get("grow_dark"):
        lum = u @ np.array([0.299, 0.587, 0.114], np.float32)
        gsub = sub if grow is None else grow[y0:y1, x0:x1]
        dark = gsub & P & (lum < cv2.blur(lum, (9, 9)) - 0.03)
        for _ in range(sp["grow_dark"]):
            acc |= cv2.dilate(acc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & dark
    if sp.get("halo"):
        # the upscaler's light ringing just outside the outline (or a faint dark edge): pixels that differ
        # from the part's own colour a little way off (its pixels 4+ px from the accessory, 15 px average),
        # up to n px -- left on the part, it shows as a dotted ghost of the accessory when that is moved
        lum = u @ np.array([0.299, 0.587, 0.114], np.float32)
        gsub = sub if grow is None else grow[y0:y1, x0:x1]
        far = gsub & (cv2.distanceTransform((~acc).astype(np.uint8), cv2.DIST_L2, 3) > 4)
        wsum = cv2.blur(far.astype(np.float32), (15, 15))
        ref = cv2.blur(lum * far, (15, 15)) / np.maximum(wsum, 1e-3)
        off = gsub & P & (wsum > 0.05) & (np.abs(lum - ref) > 0.012)
        for _ in range(sp["halo"]):
            acc |= cv2.dilate(acc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & off
    m = np.zeros(part.shape, bool)
    m[y0:y1, x0:x1] = acc
    return m


def frill_outline_to_sock(final):
    """The ankle frill's own dark outline (outside the SAM frill mask) went to the shoe, which takes all of the
    foot zone that is not frill or skin; once the frill can be hidden it would stay floating there. In the
    frill's rows, shoe pixels outside the leg's outline (the calf's row span just above and below the frill,
    joined straight across) and within 4 px of the frill go to the frill."""
    for s_ in "LR":
        sock = final == IDX["sock_" + s_]
        calf = final == IDX["calf_" + s_]
        shoe = final == IDX["shoe_" + s_]
        rows = np.nonzero(sock.sum(1) >= 30)[0]
        fy0, fy1 = rows.min(), rows.max()

        def span(ys):
            r = [np.nonzero(calf[y])[0] for y in ys]
            r = [v for v in r if len(v)]
            return np.median([v.min() for v in r]), np.median([v.max() for v in r])
        lt, ht = span(range(fy0 - 14, fy0 - 3))
        lb, hb = span(range(fy1 + 4, fy1 + 15))
        near = cv2.dilate(sock.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        xs = np.arange(W)
        for y in range(fy0 - 40, fy1 + 1):      # (the ruffle's top rises above its full-width rows)
            f = min(max((y - fy0) / max(fy1 - fy0, 1), 0), 1)
            lo, hi = lt + (lb - lt) * f, ht + (hb - ht) * f
            m = shoe[y] & near[y] & ((xs < lo - 2) | (xs > hi + 2))
            final[y, m] = IDX["sock_" + s_]
        # bits of that outline cut off from the shoe go along
        n, cc, st, _ = cv2.connectedComponentsWithStats((final == IDX["shoe_" + s_]).astype(np.uint8), connectivity=8)
        if n > 2:
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            sock_n = cv2.dilate((final == IDX["sock_" + s_]).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            for i in range(1, n):
                if i != big and st[i, cv2.CC_STAT_AREA] < 200 and (sock_n & (cc == i)).any():
                    final[cc == i] = IDX["sock_" + s_]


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
    if sys.argv[1] == "--sheer-only":          # parts_masks.py --sheer-only MASK_DIR OUT.png
        Image.fromarray((sheer_mask(sys.argv[2]) * 255).astype(np.uint8)).save(sys.argv[3])
        return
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
    M["hairbow"] = clean(g("hairbow") | g("hairflowers") | g("hairbow_low"), close=7)
    M["ribbontail"] = ribbon_tail(g)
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
    M["skirt_front"] = ((clean(sk, fill=True) | sk) & poly_mask("skirt_zone")) | (poly_mask("skirt_hem") & not_leg) \
        | poly_mask("panel_top")
    # the long layered sheer train behind the legs (from the source's last rows down) is its own layer,
    # under the legs; the skirt's back layers above it stay in skirt_back
    train = poly_mask("train_zone")
    M["skirt_back"] = (poly_mask("skirt_back_R") | poly_mask("skirt_back_L") | poly_mask("skirt_back_mid")) \
        & not_leg & ~train

    yy = np.arange(H)[:, None]
    xx = np.arange(W)[None, :]
    M["garter"] = clean(g("garter"), close=7)
    legz = poly_mask("leg_zone")
    sam_legs = clean(g("leg_R") | g("leg_L") | g("leg_low_R") | g("leg_low_L"), close=9)
    legs = (sam_legs | (legz & skin)) & legz
    # the train's gold hem lines and sparkles pass the skin test too (R - B large): below the bust frame
    # gold (G well above B, B low) is not leg
    gold = (G - B > 0.12) & (B < 0.80)
    gold[:LOWER_Y] = False
    legs &= ~gold
    # in the drawn lower body the train's white-pink trim lines next to the legs are skin-coloured too:
    # skin pieces there that do not join a SAM leg are not leg (they went to the thigh/calf layers as
    # islands on the train's hem and inner layer's trim). The bust frame keeps its labels.
    n, cc, st, _ = cv2.connectedComponentsWithStats(legs.astype(np.uint8), connectivity=8)
    loose = np.ones(n, bool)
    loose[np.unique(cc[sam_legs & legs])] = False
    loose[0] = False
    loose &= st[:, cv2.CC_STAT_TOP] >= LOWER_Y
    # the skin between the crossed ribbons over the instep is calf, though no SAM leg reaches it
    loose &= st[:, cv2.CC_STAT_TOP] < FOOT_Y
    # ... but small pink pieces on the feet are highlights of the shoe's star bow, not skin
    loose |= (st[:, cv2.CC_STAT_TOP] >= FOOT_Y) & (st[:, cv2.CC_STAT_AREA] < 2000)
    loose[0] = False
    legs &= ~loose[cc]
    # the legs' own dark outline: SAM and the skin test stop inside it where a leg faces the train or the
    # gap between the legs, which would leave the outline on the train layer -> grow the legs up to 8 px
    # through line-coloured pixels (dark maroon: R well above G; the train's lining is lavender, its
    # piping gold). Lower body above the feet only (the instep skin's edges are the ribbons' lines).
    line = (R - G > 0.12) & (lum < 0.62) & ~gold
    line[:LOWER_Y] = False
    line[FOOT_Y:] = False
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(8):
        legs = (cv2.dilate(legs.astype(np.uint8), k3) > 0) & (legs | line)
    # ... and the rest of the outline where a leg faces the empty gap between the legs (up to 3 px: the
    # pixels within 2 px of the transparent background): blended with the background it is no longer
    # line-coloured, and on the train layer it made a detached hairline along the inner calf
    rim = (cv2.dilate((A == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & fg
    rim[:LOWER_Y] = False
    rim[FOOT_Y:] = False
    for _ in range(3):
        legs = (cv2.dilate(legs.astype(np.uint8), k3) > 0) & (legs | rim)
    # the feet: the ankle frill from SAM; the bow beside it, the crossed ribbons and the platform shoe are
    # everything else on the foot that is not skin
    for s in ("R", "L"):
        sock = clean(g("sock_" + s), close=5)
        M["sock_" + s] = sock
        M["shoe_" + s] = poly_mask("foot_" + s) & ~sock & ~legs
    # under the skirt: split at x 1455; from the skirt's hem down the middle of the gap between the legs,
    # row by row (SAM's knee-to-ankle masks each take in parts of both legs, so they do not split them)
    side_R = np.where(yy < 3400, xx < 1455, xx < leg_split(legs, y0=3400)[:, None])
    M["leg_R"] = legs & side_R & (yy < KNEE_Y)
    M["leg_L"] = legs & ~side_R & (yy < KNEE_Y)
    M["calf_R"] = legs & side_R & (yy >= KNEE_Y)
    M["calf_L"] = legs & ~side_R & (yy >= KNEE_Y)
    M["skirt_train"] = train
    for s in ("R", "L"):
        M["chain_" + s] = chain_mask(R, G, B, lum, CHAINS[s]) & train

    # back hair zones (fallback for everything unclaimed)
    yy = np.arange(H)[:, None]
    M["back_up"] = yy < 1480
    M["back_mid_R"] = (yy >= 1480) & (yy < 2560) & (xx < CX)
    M["back_mid_L"] = (yy >= 1480) & (yy < 2560) & (xx >= CX)
    M["back_low_R"] = (yy >= 2560) & (yy < LOWER_Y) & (xx < CX)
    M["back_low_L"] = (yy >= 2560) & (yy < LOWER_Y) & (xx >= CX)

    label = np.zeros((H, W), np.uint8)
    for k, *_ in BASE_LAYERS:
        m = M[k] & fg & (label == 0)
        label[m] = BIDX[k]
    # lower body: whatever no mask claimed (anti-aliased rims, stray specks) -> nearest lower part
    lower_set = [BIDX[k] for k in ("skirt_back", "shoe_L", "shoe_R", "sock_L", "sock_R", "garter", "leg_L",
                                   "leg_R", "calf_L", "calf_R", "skirt_train", "chain_L", "chain_R")]
    left = fg & (label == 0) & (yy >= LOWER_Y)
    if left.any():
        label[left] = nearest_label(label, left, lower_set)[left]

    # hair pixels on the face that no front-hair mask caught -> nearest of
    # bangs / side hair / face
    head = (yy < 1060) & (xx > 1100) & (xx < 1860) & (label == BIDX["back_up"])
    head &= poly_mask("face_zone") | (yy < 700)
    near_set = [BIDX[k] for k in ("bangs_C", "bangs_L", "bangs_R", "side_L", "side_R", "face")]
    label[head] = nearest_label(label, head, near_set)[head]

    # merge small fragments of large parts into the neighbour they touch most
    # (before the strand / fringe passes below, whose thin pieces must survive)
    small_ok = {BIDX[k] for k in LAYERS_SMALL}
    label = merge_fragments(label, small_ok, min_area=900)

    # thin lavender hair strands lying over the face skin -> nearest front/side hair
    eye_guard = cv2.dilate((g("eye_R") | g("eye_L")).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    loc_face = cv2.blur(lum, (25, 25))
    strands = (label == BIDX["face"]) & (yy < 1000) & ~eye_guard & (
        (B - R > 0.02) | ((lum < loc_face - 0.05) & (yy < 940) & (xx > 1180) & (xx < 1820)))
    strands = clean(strands, close=3)
    hair_set = [BIDX[k] for k in ("bangs_C", "bangs_L", "bangs_R", "side_L", "side_R")]
    label[strands] = nearest_label(label, strands, hair_set)[strands]

    # anti-aliased line remnants around the eyes (lash / lid / crease fringes
    # that the colour rules left on the skin) -> nearest eye line or hair, so
    # the face layer gets clean skin underpaint there when the eyes close
    fm = (label == BIDX["face"]).astype(np.float32)
    loc_skin = cv2.blur(lum * fm, (31, 31)) / np.maximum(cv2.blur(fm, (31, 31)), 1e-3)
    for s in ("R", "L"):
        zone = cv2.dilate((g("eye_" + s) | poly_mask("crease_" + s)).astype(np.uint8),
                          np.ones((61, 61), np.uint8)).astype(bool) & (yy < 1000)
        fringe = (label == BIDX["face"]) & zone & (lum < 0.93) & (
            (lum < loc_skin - 0.04) | (R - B < 0.005))
        fringe = clean(fringe, close=3)
        line_set = [BIDX[k + "_" + s] for k in ("lashup", "lashlow", "crease", "white", "brow")] + hair_set
        label[fringe] = nearest_label(label, fringe, line_set)[fringe]
    # remaining bluish (hair-coloured) pixels anywhere on the face (skin is R > B) -> nearest
    # hair, the back hair included: dark hair behind the ear / jaw is not face
    blu = (label == BIDX["face"]) & (R - B < 0.0) & (lum < 0.93)
    blu = clean(blu, close=3)
    label[blu] = nearest_label(label, blu, hair_set + [BIDX["back_up"]])[blu]

    # ---- hair: coarse masses -> strand parts; plus the hair seen through sheer
    # garments (kept in the garment layer, recorded as "behind" for the hair layer)
    sheer_keys = ("sleeve_R", "sleeve_L")      # ribbon tail: own pattern too strong
    sheer_vis = np.isin(label, [BIDX[k] for k in sheer_keys])
    from cutout import bg_field
    Bf = bg_field(U, A == 0)
    Us = cv2.bilateralFilter(U, 9, 0.04, 3)
    dbg = np.linalg.norm(Us - Bf, axis=2)
    mu = cv2.blur(Us, (21, 21))
    tex = np.sqrt(np.maximum(cv2.blur(Us ** 2, (21, 21)) - mu ** 2, 0).sum(2))
    bg_like = (dbg < 0.06) & (tex < 0.012)          # flat, (veiled) background coloured
    # (above the embroidered sleeve hems, whose own pattern would read as hair)
    behind_hair = sheer_vis & (R - B < -0.03) & ~bg_like & ~((lum > 0.94) & (sat < 0.05)) & (yy > 900) & (yy < 2760)
    behind_hair = clean(behind_hair, open_=3, min_area=200)

    elev = hair_elevation(U)
    final = np.zeros((H, W), np.uint8)
    for k, *_ in BASE_LAYERS:
        if k == "skirt_train":
            chains = (label == BIDX["chain_R"]) | (label == BIDX["chain_L"])
            for kk, m in train_split(label == BIDX[k], chains, U, side_R).items():
                final[m] = IDX[kk]
        elif k == "skirt_front":
            skirt = (label == BIDX["skirt_front"]) | (label == BIDX["skirt_back"])
            for kk, m in skirt_split(skirt, U).items():
                final[m] = IDX[kk]
        elif k == "skirt_back":
            continue
        elif k not in HAIR_GROUP:
            final[label == BIDX[k]] = IDX[k]
    for k, sp in ACC.items():          # small accessories off the parts they were drawn with
        final[acc_mask(np.isin(label, [BIDX[p] for p in sp["parts"]]), U, sp,
                       np.isin(label, [BIDX[p] for p in sp["parts"] + sp.get("grow_into", ())]))] = IDX[k]
    # what the split cut off the parts the accessories were drawn with: specks along an accessory's outline
    # (< 30 px) go to it; bigger pieces (< 2000 px) to the other part they touch most -- the frill's outline
    # above the ankle bow was in the shoe, a bit of thigh beside the charm's stem in the garter; a hole
    # inside a loop (the part seen through it, touching nothing else) stays
    acc_ids = {IDX[k] for k in ACC}
    for h in sorted({p for sp in ACC.values() for p in sp["parts"] + sp.get("grow_into", ())}):
        n, cc, st, _ = cv2.connectedComponentsWithStats((final == IDX[h]).astype(np.uint8), connectivity=8)
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
        for i in range(1, n):
            x, y, w, hh, a = st[i]
            if i == big or a >= 2000:
                continue
            y0_, x0_ = max(y - 1, 0), max(x - 1, 0)
            sub = final[y0_:y + hh + 1, x0_:x + w + 1]
            piece = cc[y0_:y + hh + 1, x0_:x + w + 1] == i
            ring = cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~piece
            v, c = np.unique(sub[ring], return_counts=True)
            touch = dict(zip(v.tolist(), c.tolist()))
            accs = [t for t in touch if t in acc_ids]
            others = {t: c_ for t, c_ in touch.items() if t not in acc_ids and t != 0}
            if not accs:
                continue
            if a < 30:
                sub[piece] = max(accs, key=touch.get)
            elif others:
                sub[piece] = max(others, key=others.get)
    frill_outline_to_sock(final)
    behind = np.zeros((H, W), np.uint8)
    # the borders between hair groups (front / side_L / side_R / back) come from polygons and
    # SAM masks: move them onto the drawn strand lines nearby as well
    gnum = {g: i + 1 for i, g in enumerate(HAIR_PARTS)}
    gmap = np.zeros((H, W), np.int32)
    for k, g in HAIR_GROUP.items():
        gmap[label == BIDX[k]] = gnum[g]
    hair_any = gmap > 0
    gmap = refine_boundaries(gmap, hair_any, elev)
    gmap = smooth_flat(gmap, hair_any, elev)
    gmap = tidy_parts(gmap, hair_any)
    for grp, parts in HAIR_PARTS.items():
        gvis = gmap == gnum[grp]
        gall = gvis | (behind_hair if grp == "back" else np.zeros_like(gvis))
        part = split_group(gall, hair_zones(grp), elev)
        part = smooth_flat(part, gall, elev)
        part = tidy_parts(part, gall)
        for j, (k, *_) in enumerate(parts):
            final[gvis & (part == j + 1)] = IDX[k]
            if grp == "back":
                behind[behind_hair & (part == j + 1)] = IDX[k]
    label = final

    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(behind).save(os.path.join(out_dir, "behind.png"))
    Image.fromarray(label).save(os.path.join(out_dir, "labels.png"))
    json.dump([{"key": k, "ko": ko, "en": en, "group": gr, "index": IDX[k],
                "pixels": int((label == IDX[k]).sum())} for k, ko, en, gr in LAYERS],
              open(os.path.join(out_dir, "labels.json"), "w"), ensure_ascii=False, indent=1)
    for k, ko, en, gr in LAYERS:
        print(f"{IDX[k]:2d} {k:12s} {ko:12s} {(label == IDX[k]).sum():8d}")
    print("unassigned fg px:", int((fg & (label == 0)).sum()))


if __name__ == "__main__":
    main()
