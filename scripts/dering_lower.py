"""Take the upscaler's light ringing off the background of the drawn lower body.

The upscaler sharpens a dark line (the train's hem trim, the leg and shoe outlines) with a light
overshoot on both sides: next to the line the flat background comes out 1-6 px lighter and bluer than
it is (e.g. 209,211,244 for 199,201,240). The cut-out's background flood stops at the line's edge, so
those pixels became its soft edge and showed as a pale, ragged fringe outside the outline on a dark
background.
The lower body of source/05 has an exactly flat background (steps 8-9 set it to the background
colour), so it says where the ringing is: where the source pixel is the background colour, or the
outer pixel of a line against it (next to the background, darker in every channel), with no lighter
drawn pixel (cloth, skin) next to it, nothing can upscale lighter than the background; an upscaled pixel there
that came out lighter (and close to it) is set to the background colour. Darker pixels are the line's
own anti-aliasing and stay. Rows above Y0 (the reviewed bust frame) are not touched.

usage: python3 dering_lower.py SRC.png UPSCALE.png OUT.png Y0 [SCALE]
"""
import sys
import numpy as np
import cv2
from PIL import Image

T = np.array((199, 201, 240), np.int16)       # background colour of source/05's lower body


def dering(up, src, y0, scale=3, cap=30):
    s = src.astype(np.int16)
    ds = s - T
    # background, or the outer pixel of a line against it (next to a background pixel and darker than
    # the background in every channel): nothing in it can upscale lighter than the background
    bg = (ds == 0).all(2)
    near_bg = cv2.dilate(bg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    dark = bg | (near_bg & (ds <= 0).all(2))
    light = ds.mean(2) > 6                          # drawn content lighter than the background (cloth, skin)
    near_light = cv2.dilate(light.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ok = np.repeat(np.repeat(dark & ~near_light, scale, 0), scale, 1)[:up.shape[0], :up.shape[1]]
    d = up.astype(np.int16) - T
    ring = ok & (d.mean(2) > 0) & (np.abs(d).max(2) < cap)
    ring[:y0] = False
    out = up.copy()
    out[ring] = T.astype(np.uint8)
    return out, ring


def main():
    src_p, up_p, out_p, y0 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    scale = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    src = np.asarray(Image.open(src_p).convert("RGB"))
    up = np.asarray(Image.open(up_p).convert("RGB"))
    out, ring = dering(up, src, y0, scale)
    Image.fromarray(out).save(out_p)
    print("de-ringed px", int(ring.sum()), "->", out_p)


if __name__ == "__main__":
    main()
