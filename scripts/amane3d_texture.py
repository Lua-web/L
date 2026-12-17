#!/usr/bin/env python3
"""Merge the projected albedo with the vertex-colour bake into one base-colour map.

`ba texture project` colours only texels some view sees directly (its RGBA
albedo has alpha there, plus a gutter).  Everything else (under the arms,
inside the hair, the top of the head, the soles) comes from the AI mesh's
vertex colours baked to the same UVs.  The two agree in tone, so a straight
alpha blend is enough.

With --pos (a position bake of the same UVs: R = x + 0.5, G = (y + 0.3) / 0.6,
B = z / 1.6, Blender metres) two head fixes are applied:
  * dark, grey texels on the head above the face (z > 1.38, outside the face
    box) are backdrop left in the AI views: they take the vertex colour;
  * the top of the head (z > 1.52, the ahoge), which no view sees head-on, is
    lifted towards the hair colour where it is darker than it.

usage: amane3d_texture.py ALBEDO.png VCOL_BAKE.png OUT.png [--pos POS.png] [--jpeg OUT.jpg]
"""
import sys

import cv2
import numpy as np
from PIL import Image

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def arg(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def head_fixes(rgb, a, vcol, pos_p):
    P = np.asarray(Image.open(pos_p).convert("RGB")).astype(np.float32) / 255
    if P.shape[:2] != rgb.shape[:2]:
        P = cv2.resize(P, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    used = P.sum(-1) > 0.01
    x, y, z = P[..., 0] - 0.5, P[..., 1] * 0.6 - 0.3, P[..., 2] * 1.6
    lum = rgb @ LUMA
    chroma = rgb.max(-1) - rgb.min(-1)
    face = (y < -0.05) & (z > 1.27) & (z < 1.47) & (np.abs(x) < 0.10)
    head = used & (z > 1.38) & ~face
    grey = head & (a[..., 0] > 0) & (lum < 0.5) & (chroma < 0.16)
    grey = cv2.dilate(grey.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & head
    a = a.copy()
    a[grey] = 0
    # hair colour: bright projected texels of the upper head
    ref = used & (z > 1.40) & (z < 1.52) & (a[..., 0] > 0.9) & (lum > 0.72)
    hair = np.median(rgb[ref], axis=0)
    top = used & (z > 1.52)
    t = np.clip((hair @ LUMA - lum) / 0.25, 0, 1) * top
    t = cv2.GaussianBlur(t.astype(np.float32), (0, 0), 2)[..., None]
    rgb = rgb * (1 - t) + hair * t
    vcol = vcol * (1 - t) + hair * t
    return rgb, a, vcol, {"grey_texels": int(grey.sum()), "top_lifted": int((t[..., 0] > 0.05).sum()),
                          "hair": (hair * 255).round().astype(int).tolist()}


def main():
    alb_p, vcol_p, out_p = sys.argv[1:4]
    jpg, pos_p = arg("--jpeg"), arg("--pos")
    alb = np.asarray(Image.open(alb_p).convert("RGBA")).astype(np.float32) / 255
    vcol = np.asarray(Image.open(vcol_p).convert("RGB")).astype(np.float32) / 255
    if vcol.shape[:2] != alb.shape[:2]:
        vcol = cv2.resize(vcol, alb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    rgb, a = alb[..., :3], alb[..., 3:]
    info = {}
    if pos_p:
        rgb, a, vcol, info = head_fixes(rgb, a, vcol, pos_p)
    # soften the boundary between seen and unseen texels by a couple of pixels
    a = cv2.GaussianBlur(a[..., 0], (0, 0), 1.5)[..., None] * (a > 0)
    out = rgb * a + vcol * (1 - a)
    img = Image.fromarray((out.clip(0, 1) * 255).round().astype(np.uint8))
    img.save(out_p, optimize=True)
    if jpg:
        img.save(jpg, quality=93, subsampling=0)
    print(out_p, img.size, f"projected {float((alb[..., 3] > 0).mean()):.3f} of the map", info)


if __name__ == "__main__":
    main()
