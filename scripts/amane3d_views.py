#!/usr/bin/env python3
"""Projection images and calibrated cameras for texturing the 3D model.

Inputs
  VIEWS   CharacterGen views (view0..3.png, 512x768: right, back, left, front
          as seen from the character's -X, +Y, +X and -Y sides)
  MESHDIR CharacterGen mesh dir with cond_view0..3.png (isnetis alpha)
  CUTOUT  the original full-body cutout (RGBA)
  BOUNDS  mesh_bounds.json written by Blender: {"min":[x,y,z],"max":[x,y,z]}
          in Blender coordinates (Z up, the character faces -Y)
  OUT     output directory

Steps
  1. Upscale every view 4x with Real-CUGAN and attach its isnetis alpha;
     unmix the flat backdrop colour from the soft edge and pull the
     projection matte in by 6 px.
  2. Front view: align the original illustration's head onto the AI front
     view (ECC affine fit on the head) and blend it in with a feathered
     ellipse, so the face texture comes from the original art.
  3. Orthographic cameras: the alpha box of each view is matched to the
     mesh's projected box (one scale from the height), written as
     cameras.json for `ba texture project` in glTF (Y up) mesh space.

usage: amane3d_views.py VIEWS MESHDIR CUTOUT BOUNDS CUGAN_ONNX OUT
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from upscale_cugan import upscale_blend  # noqa: E402

SCALE = 4
# view index -> (name, direction the camera looks from in Blender coordinates)
VIEWS = {0: ("right", "-x"), 1: ("back", "+y"), 2: ("left", "+x"), 3: ("front", "-y")}
DIST = 5.0


def alpha_bbox(a, thr=0.5):
    ys, xs = np.nonzero(a > thr)
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def upscaled_view(views, meshdir, k, model):
    rgb = np.asarray(Image.open(os.path.join(views, f"view{k}.png")).convert("RGB")).astype(np.float32) / 255
    up = upscale_blend(rgb, model, SCALE)
    a = np.asarray(Image.open(os.path.join(meshdir, f"cond_view{k}.png")))[..., 3].astype(np.float32) / 255
    a = cv2.resize(a, (up.shape[1], up.shape[0]), interpolation=cv2.INTER_LINEAR)
    return up, a


def decontaminate(rgb, a, erode_px=6):
    """Remove the AI view's flat background colour from the edge pixels.

    CharacterGen paints each view on a flat backdrop (grey, brown or mustard)
    and the matte is soft, so edge pixels carry that colour onto the model
    (dark fringes on the ahoge and the bow tips).  Unmix the backdrop
    (F = (I - (1 - a) B) / a), then pull the projection matte in by a few
    pixels so the last mixed ring is left to the vertex-colour fallback.
    Returns the cleaned colour and the projection alpha (the calibration keeps
    the original matte).
    """
    bg = np.median(rgb[a < 0.03], axis=0)
    af = np.clip(a, 0.15, 1.0)[..., None]
    f = ((rgb - (1 - af) * bg) / af).clip(0, 1)
    rgb = np.where(a[..., None] < 0.999, f, rgb)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    hard = (a > 0.5).astype(np.uint8)
    core = cv2.erode(hard, k).astype(np.float32)
    proj_a = cv2.GaussianBlur(core, (0, 0), erode_px / 3) * core
    return rgb, proj_a, bg


def _gray_on_white(rgb, alpha):
    g = (rgb * alpha[..., None] + (1 - alpha[..., None])).clip(0, 1)
    g = cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), 3)


def align_head(front, front_a, cutout):
    """Affine map from cutout pixels to front-view pixels, fitted on the head.

    Start: scale by character height, top and centre aligned.  Then ECC
    (cv2.findTransformECC, MOTION_AFFINE) on blurred grey images over the head
    box.  Feature matching finds too few matches between the AI render and the
    original art; ECC converges to the same place from either start."""
    H, W = front.shape[:2]
    x0, x1, y0, y1 = alpha_bbox(front_a)
    hh = y1 - y0
    cx0, cx1, cy0, cy1 = alpha_bbox(cutout[..., 3].astype(np.float32) / 255)
    s = hh / (cy1 - cy0)
    M0 = np.float32([[s, 0, (x0 + x1) / 2 - s * (cx0 + cx1) / 2], [0, s, y0 - s * cy0]])
    warped = cv2.warpAffine(cutout, M0, (W, H), flags=cv2.INTER_AREA, borderValue=(0, 0, 0, 0)).astype(np.float32) / 255
    T = _gray_on_white(front, front_a)
    I = _gray_on_white(warped[..., :3], warped[..., 3])
    mask = np.zeros((H, W), np.uint8)
    mask[y0:y0 + int(0.2 * hh), int(x0 + 0.25 * (x1 - x0)):int(x1 - 0.25 * (x1 - x0))] = 255
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    cc, warp = cv2.findTransformECC(T, I, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, crit, mask, 5)
    Mf = np.vstack([cv2.invertAffineTransform(warp), [0, 0, 1]]) @ np.vstack([M0, [0, 0, 1]])
    return Mf[:2], float(cc)


def front_composite(front, front_a, cutout, M):
    H, W = front.shape[:2]
    warped = cv2.warpAffine(cutout, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)).astype(np.float32) / 255
    # head ellipse in front-view pixels from the warped cutout's head box
    x0, x1, y0, y1 = alpha_bbox(front_a)
    hh = y1 - y0
    cy, ry = y0 + 0.095 * hh, 0.10 * hh
    cx, rx = (x0 + x1) / 2, 0.075 * hh
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    w = np.clip((1.0 - d) / 0.25, 0, 1)
    w = w * warped[..., 3]
    out = front * (1 - w[..., None]) + warped[..., :3] * w[..., None]
    return out, w


def mesh_box(bounds, axis_dir):
    mn, mx = np.array(bounds["min"]), np.array(bounds["max"])
    # horizontal image axis in Blender coordinates, as (component, sign)
    horiz = {"-y": (0, 1), "+y": (0, -1), "-x": (1, -1), "+x": (1, 1)}[axis_dir]
    return mn, mx, horiz


def camera(bounds, axis_dir, img_a):
    """Orthographic camera (glTF Y-up mesh space) mapping this image onto the mesh."""
    mn, mx, (c, sign) = mesh_box(bounds, axis_dir)
    bx0, bx1, by0, by1 = alpha_bbox(img_a)
    H, W = img_a.shape
    k = (mx[2] - mn[2]) / (by1 - by0)  # metres per pixel, from the height
    kh = (mx[c] - mn[c]) / (bx1 - bx0)
    hmid = (mn[c] + mx[c]) / 2 + sign * (W / 2 - (bx0 + bx1) / 2) * k
    zmid = (mn[2] + mx[2]) / 2 - (H / 2 - (by0 + by1) / 2) * k
    tgt = [0.0, 0.0, zmid]
    tgt[c] = hmid
    look = {"-y": (0, 1, 0), "+y": (0, -1, 0), "-x": (1, 0, 0), "+x": (-1, 0, 0)}[axis_dir]
    eye = [tgt[i] - DIST * look[i] for i in range(3)]
    to_gltf = lambda p: [p[0], p[2], -p[1]]  # noqa: E731
    return {"eye": to_gltf(eye), "target": to_gltf(tgt), "up": [0, 1, 0], "ortho_width": W * k}, k, kh


def main():
    views, meshdir, cutout_p, bounds_p, model, out = sys.argv[1:7]
    os.makedirs(out, exist_ok=True)
    bounds = json.load(open(bounds_p))
    cutout = np.asarray(Image.open(cutout_p).convert("RGBA"))
    cams, report = [], {}
    for k, (name, axis_dir) in VIEWS.items():
        img, a = upscaled_view(views, meshdir, k, model)
        img, proj_a, bg = decontaminate(img, a)
        report[f"{name}_backdrop"] = (bg * 255).round().astype(int).tolist()
        if name == "front":
            M, cc = align_head(img, a, cutout)
            img, w = front_composite(img, a, cutout, M)
            Image.fromarray((w * 255).astype(np.uint8)).save(os.path.join(out, "front_head_weight.png"))
            report["head_alignment"] = {"ecc": cc, "affine": M.round(5).tolist()}
            # the original art's head has a clean matte: keep it where it is used
            proj_a = np.maximum(proj_a, w)
        rgba = np.dstack([img, proj_a]).clip(0, 1)
        fn = f"{name}.png"
        Image.fromarray((rgba * 255).round().astype(np.uint8)).save(os.path.join(out, fn))
        cam, kv, kh = camera(bounds, axis_dir, a)
        cam["image"] = fn
        cams.append(cam)
        report[name] = {"m_per_px_height": kv, "m_per_px_width": kh}
    json.dump(cams, open(os.path.join(out, "cameras.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(out, "views_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
