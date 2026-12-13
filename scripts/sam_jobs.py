"""SAM prompts for every part that has clear edges (accessories, skin, clothing,
front hair locks). Coordinates are in the 3x upscaled image (2880x3840).

Each crop is encoded once; each job gives positive points, negative points and/or
a box. Output: masks/<name>.png (8-bit, 255 = inside) at full upscaled size.

Jobs on crops below row 3400 belong to the full-body frame (2880x7920, LOWER); the rest were made
on the bust frame (2880x3840) and are run on it.

usage: python3 sam_jobs.py UPSCALED.png OUT_DIR [--bust | --lower] [only_name ...]
"""
import os
import sys
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from sam_onnx import SAM  # noqa: E402

# crop -> list of jobs.  job = (name, dict(pos=[...], neg=[...], bbox=(x0,y0,x1,y1)))
JOBS = {
    (650, 0, 2250, 1070): [
        ("moonpin", dict(bbox=(1705, 440, 1925, 845), pos=[(1790, 520), (1835, 760)], neg=[(1850, 900)])),
        ("hairbow", dict(bbox=(690, 380, 1160, 830), pos=[(780, 470), (760, 740), (980, 520), (920, 640), (850, 570)],
                         neg=[(1100, 380), (1120, 800)])),
        ("ahoge", dict(pos=[(1180, 120), (1300, 30), (1490, 60)], neg=[(1400, 300), (1300, 150)])),
        ("bangs_all", dict(pos=[(1450, 400), (1350, 600), (1600, 600), (1500, 750), (1250, 700), (1700, 700)],
                           neg=[(1450, 980), (1300, 850), (1650, 850), (1900, 900)])),
    ],
    (1100, 600, 1900, 1135): [
        ("iris_R", dict(pos=[(1305, 860)], bbox=(1210, 815, 1395, 915))),
        ("iris_L", dict(pos=[(1640, 855)], bbox=(1580, 810, 1710, 905))),
        ("eye_R", dict(bbox=(1150, 780, 1410, 925), pos=[(1305, 860), (1250, 870)])),
        ("eye_L", dict(bbox=(1550, 780, 1810, 915), pos=[(1640, 855), (1700, 860)])),
        ("face", dict(pos=[(1480, 1000), (1350, 960), (1620, 960), (1500, 1150), (1480, 900)],
                      neg=[(1300, 860), (1640, 855), (1150, 1100), (1850, 1100), (1450, 700)])),
        ("mouth", dict(bbox=(1415, 1050, 1565, 1090))),
    ],
    (1000, 1000, 2000, 1670): [
        ("choker", dict(bbox=(1290, 1230, 1700, 1420), pos=[(1360, 1280), (1620, 1290), (1500, 1340)],
                        neg=[(1500, 1450)])),
        ("neckbow", dict(bbox=(1260, 1360, 1740, 1670), pos=[(1500, 1450), (1350, 1460), (1640, 1460), (1500, 1600)])),
        ("earring_R", dict(bbox=(1170, 1040, 1250, 1300))),
        ("earring_L", dict(bbox=(1680, 1020, 1800, 1290))),
        ("neck", dict(pos=[(1500, 1250), (1430, 1220), (1560, 1220)], neg=[(1500, 1330), (1300, 1250)])),
    ],
    (700, 1350, 2300, 2420): [
        ("skin_body", dict(pos=[(950, 1600), (2000, 1600), (1500, 1750), (1300, 1700), (1700, 1700), (1500, 1520)],
                           neg=[(1500, 1900), (1150, 1500), (1800, 1500), (1500, 1600)])),
        ("bustfrill", dict(bbox=(1060, 1770, 1960, 1960), pos=[(1250, 1810), (1750, 1810), (1500, 1880)])),
        ("top", dict(pos=[(1300, 2000), (1700, 2000), (1500, 2120), (1350, 2300), (1650, 2300)],
                     neg=[(1500, 1650), (1200, 1820)])),
        ("sleeveband_R", dict(bbox=(700, 1760, 1060, 2080), pos=[(820, 1900), (950, 1830)])),
        ("sleeveband_L", dict(bbox=(1930, 1760, 2250, 2080), pos=[(2070, 1900), (2000, 1830)])),
        ("sidelock_R_up", dict(pos=[(1180, 1400), (1120, 1600), (1060, 1800), (1100, 2050), (1080, 2300)],
                               neg=[(950, 1600), (1300, 1700), (850, 1900), (1300, 2100)])),
        ("sidelock_L_up", dict(pos=[(1780, 1400), (1790, 1600), (1850, 1800), (1870, 2050), (1880, 2300)],
                               neg=[(2000, 1600), (1650, 1700), (2100, 1900), (1700, 2100)])),
    ],
    (500, 2200, 2400, 3470): [
        ("waistbow", dict(bbox=(1240, 2370, 1760, 3020), pos=[(1500, 2500), (1350, 2550), (1650, 2550),
                                                                (1380, 2800), (1620, 2800), (1500, 2650)])),
        ("skirt_front", dict(pos=[(1500, 3050), (1200, 3100), (1800, 3100), (1500, 3250), (1100, 2900), (1900, 2900)],
                             neg=[(1500, 2550), (1500, 3400)])),
        ("sidelock_R_low", dict(pos=[(1050, 2400), (980, 2600), (1000, 2780)],
                                neg=[(800, 2600), (1250, 2600)])),
        ("sidelock_L_low", dict(pos=[(1900, 2400), (1950, 2600), (1950, 2780)],
                                neg=[(2150, 2600), (1750, 2600)])),
    ],
    (0, 1900, 1300, 3400): [
        ("sleeve_R", dict(pos=[(400, 2600), (600, 2400), (300, 2800), (700, 2800), (850, 2200)],
                          neg=[(1000, 2600), (100, 2300), (400, 3150)])),
        ("cuff_R", dict(bbox=(260, 3000, 580, 3330), pos=[(350, 3150)])),
    ],
    (1580, 1900, 2880, 3400): [
        ("sleeve_L", dict(pos=[(2450, 2600), (2250, 2400), (2550, 2800), (2150, 2800), (2050, 2200)],
                          neg=[(1900, 2600), (2780, 2300), (2450, 3150)])),
        ("cuff_L", dict(bbox=(2300, 3000, 2620, 3330), pos=[(2470, 3150)])),
    ],
    (0, 3000, 2880, 3840): [
        ("hand_R", dict(bbox=(40, 3180, 470, 3720), pos=[(250, 3350), (150, 3550)])),
        ("hand_L", dict(bbox=(2420, 3180, 2860, 3720), pos=[(2600, 3350), (2720, 3550)])),
        ("leg_R", dict(pos=[(1100, 3450), (1150, 3800), (1300, 3500)], neg=[(1150, 3650), (1500, 3500)])),
        ("leg_L", dict(pos=[(1700, 3500), (1800, 3750), (1600, 3800)], neg=[(1450, 3500), (2100, 3600)])),
        ("garter", dict(bbox=(900, 3560, 1460, 3830), pos=[(1050, 3650), (1350, 3650), (1170, 3720)])),
    ],
    # ---- lower body (full-body frame, rows below the bust frame's 3840): the legs down to the ankle frills
    (850, 3600, 2050, 6800): [
        ("leg_low_R", dict(pos=[(1230, 4050), (1269, 4500), (1284, 4950), (1251, 5400), (1233, 5850), (1248, 6300),
                                (1266, 6690)],
                           neg=[(1020, 4800), (1443, 4800), (1080, 6000), (1443, 6000), (1269, 6870)])),
        ("leg_low_L", dict(pos=[(1617, 4050), (1608, 4500), (1617, 4950), (1653, 5400), (1665, 5850), (1650, 6300),
                                (1629, 6690)],
                           neg=[(1800, 4800), (1443, 4800), (1830, 6000), (1443, 6000), (1629, 6870)])),
    ],
    # feet: the white frilled ankle cuff with its band and star (the bow beside it and the ribbons below
    # belong to the shoe, see parts_masks.py)
    (900, 6600, 2050, 7800): [
        ("sock_R", dict(bbox=(1140, 6765, 1412, 6945), pos=[(1200, 6804), (1275, 6870), (1365, 6900), (1170, 6900)],
                        neg=[(1275, 6735), (1275, 6990), (1080, 6870)])),
        ("sock_L", dict(bbox=(1500, 6765, 1766, 6945), pos=[(1560, 6804), (1635, 6870), (1725, 6900), (1755, 6810)],
                        neg=[(1635, 6735), (1635, 6990), (1830, 6870)])),
    ],
}


LOWER_Y0 = 3400


def main():
    upscaled, out_dir = sys.argv[1], sys.argv[2]
    which = {"--bust": False, "--lower": True}
    part = next((which[a] for a in sys.argv[3:] if a in which), None)
    only = {a for a in sys.argv[3:] if a not in which}
    os.makedirs(out_dir, exist_ok=True)
    U = np.asarray(Image.open(upscaled).convert("RGB"))
    H, W = U.shape[:2]
    sam = SAM()
    for box, jobs in JOBS.items():
        if only and not any(n in only for n, _ in jobs):
            continue
        if part is not None and (box[1] >= LOWER_Y0) != part:
            continue
        sam.set_image(U, box)
        x0, y0, x1, y1 = box
        for name, kw in jobs:
            if only and name not in only:
                continue
            logit = sam.predict(**kw)
            full = np.zeros((H, W), np.uint8)
            full[y0:y1, x0:x1] = (logit > 0).astype(np.uint8) * 255
            Image.fromarray(full).save(os.path.join(out_dir, f"{name}.png"))
            print(name, int((full > 0).sum()))


if __name__ == "__main__":
    main()
