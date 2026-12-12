"""Step 2: background removal for a flat-colour background.

ISNet anime-seg gives the coarse matte; the background is grown from a per-pixel
background colour field up to the line art; inside an edge band the alpha is
re-solved by colour unmixing against the nearest strong neighbour (the outline)
and the background tint is removed from edge pixels (decontamination).

usage: python3 cutout.py UPSCALED.png ISNET.onnx OUT_CUTOUT.png [--sheer SHEER.png] [--pad-top 240 --pad-side 120]
"""
import argparse
import os
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image


def isnet_mask(rgb: np.ndarray, model: str) -> np.ndarray:
    H, W, _ = rgb.shape
    s = 1024 / max(H, W)
    h, w = int(round(H * s)), int(round(W * s))
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    inp = np.zeros((1024, 1024, 3), np.float32)
    ph, pw = (1024 - h) // 2, (1024 - w) // 2
    inp[ph:ph + h, pw:pw + w] = small
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    m = sess.run(None, {"img": inp.transpose(2, 0, 1)[None]})[0][0, 0][ph:ph + h, pw:pw + w]
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def bg_field(I: np.ndarray, known: np.ndarray, step: int = 8) -> np.ndarray:
    """Smooth per-pixel background colour from known background pixels (push-pull at 1/step)."""
    H, W, _ = I.shape
    small = cv2.resize(I, (W // step, H // step), interpolation=cv2.INTER_AREA)
    w = (cv2.resize(known.astype(np.float32), (W // step, H // step), interpolation=cv2.INTER_AREA) > 0.99)
    c, wt = small * w[..., None], w.astype(np.float32)
    pyr = [(c, wt)]
    while max(c.shape[:2]) > 1:
        h, wd = c.shape[:2]
        c = cv2.resize(c, ((wd + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA) * 4
        wt = cv2.resize(wt, ((wd + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA) * 4
        pyr.append((c, wt))
    c, wt = pyr[-1]
    est = np.where((wt > 1e-6)[..., None], c / np.maximum(wt, 1e-6)[..., None], small[w].mean(0))
    for c, wt in reversed(pyr[:-1]):
        up = cv2.resize(est, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        k = np.clip(wt, 0, 1)[..., None]
        est = c / np.maximum(wt, 1e-6)[..., None] * k + up * (1 - k)
    est = cv2.GaussianBlur(est.astype(np.float32), (0, 0), 4)
    return cv2.resize(est, (W, H), interpolation=cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upscaled")
    ap.add_argument("isnet")
    ap.add_argument("out")
    ap.add_argument("--pad-top", type=int, default=240)
    ap.add_argument("--pad-side", type=int, default=120)
    ap.add_argument("--save-debug", default=None)
    ap.add_argument("--sheer", default=None, help="mask PNG of sheer garments (background shows through)")
    a = ap.parse_args()

    I = np.asarray(Image.open(a.upscaled).convert("RGB"), np.float32) / 255.0
    m = isnet_mask(I, a.isnet)
    sheer = None
    if a.sheer and os.path.exists(a.sheer):
        sheer = np.asarray(Image.open(a.sheer)) > 127
    bgmask, B, dist = hard_background(I, m, sheer)
    alpha, C = soft_edge(I, bgmask, B, dist)

    H, W = alpha.shape
    out = np.zeros((H + a.pad_top, W + 2 * a.pad_side, 4), np.float32)
    out[a.pad_top:, a.pad_side:a.pad_side + W, :3] = C
    out[a.pad_top:, a.pad_side:a.pad_side + W, 3] = alpha
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(a.out)
    print("saved", a.out, out.shape[1], "x", out.shape[0])
    if a.save_debug:
        np.savez_compressed(a.save_debug, isnet=m.astype(np.float16), alpha=alpha.astype(np.float16),
                            B=B[::8, ::8].astype(np.float16))


def hard_background(I, m, sheer=None):
    """Pixels that are pure background -> (bgmask, per-pixel background colour B, distance to B)."""
    # background colour: the flat background still has a faint glow / gradient,
    # so model it per pixel (smooth field from clearly-background pixels)
    d0 = (m < 0.02)
    B = np.median(I[d0], axis=0)
    Bf = bg_field(I, d0)
    Is = cv2.bilateralFilter(I, 9, 0.04, 3)          # JPEG blocks / upscale noise
    dist = np.linalg.norm(Is - Bf, axis=2)
    print("background", (B * 255).round(1), "bg px", int(d0.sum()),
          "field range", (Bf.reshape(-1, 3).min(0) * 255).round(1), (Bf.reshape(-1, 3).max(0) * 255).round(1))

    # --- hard background map -------------------------------------------------
    # 1) seeds: flat regions within a tight distance of the local bg colour that
    #    touch the image border, or enclosed gaps ISNet also calls background
    bgc = (dist < 0.035).astype(np.uint8)
    r = 2
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(bgc, ker)     # erosion closes 1-4 px gaps in the line art
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    H, W = dist.shape
    keep = np.zeros(n, bool)
    msum = np.bincount(lab.ravel(), weights=m.ravel(), minlength=n)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            keep[i] = True                       # outside background
        elif area > 150 and msum[i] / area < 0.5:
            keep[i] = True                       # enclosed gap ISNet also calls background
    seed = keep[lab] & (lab > 0)
    # 2) grow the seeds through background-ish pixels (glow next to the hair,
    #    soft upscale fringes) but never across drawn lines
    Ib = cv2.GaussianBlur(I, (0, 0), 1.0)
    gx = cv2.Sobel(Ib, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(Ib, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.dilate((np.sqrt((gx ** 2 + gy ** 2).sum(2)) / 4 > 0.03).astype(np.uint8), np.ones((3, 3))) > 0
    dom = ((dist < 0.07) & ~edge).astype(np.uint8)
    n2, lab2 = cv2.connectedComponents(dom, connectivity=4)
    hit = np.zeros(n2, bool)
    hit[np.unique(lab2[seed & (dom > 0)])] = True
    hit[0] = False
    grown = hit[lab2] | seed
    # 3) gaps between hair strands that ISNet calls foreground: flat, local-bg
    #    coloured pockets enclosed by line art. Kept inside sheer garments
    #    (sleeves, ribbon tail, skirt), where the background shows through the fabric.
    if sheer is None:
        sheer = np.zeros((H, W), bool)
    sd = cv2.blur(Is, (9, 9))
    tex = np.sqrt(np.maximum(cv2.blur(Is ** 2, (9, 9)) - sd ** 2, 0).sum(2))
    n3, lab3, st3, _ = cv2.connectedComponentsWithStats(dom & (~grown).astype(np.uint8), connectivity=4)
    dsum = np.bincount(lab3.ravel(), weights=dist.ravel(), minlength=n3)
    tsum = np.bincount(lab3.ravel(), weights=tex.ravel(), minlength=n3)
    ssum = np.bincount(lab3.ravel(), weights=sheer.ravel().astype(np.float64), minlength=n3)
    gap = np.zeros(n3, bool)
    for i in range(1, n3):
        area = st3[i, cv2.CC_STAT_AREA]
        if area > 300 and dsum[i] / area < 0.03 and tsum[i] / area < 0.02 and ssum[i] / area < 0.5:
            gap[i] = True
    grown |= gap[lab3] & (lab3 > 0)
    print("bg grown px", int((grown & ~seed).sum()), "strand gaps", int(gap.sum()))
    bgmask = grown.astype(np.uint8)
    for _ in range(r + 1):          # cover the eroded rim, only through bg-coloured pixels
        bgmask = (cv2.dilate(bgmask, np.ones((3, 3), np.uint8)) & bgc) | bgmask
    return bgmask.astype(bool), Bf, dist


def soft_edge(I, bgmask, B, dist, R=4, rad=3, cos_min=0.7, boost=0.9, speck=600, blur_sigma=1.2):
    """Alpha and decontaminated colour in a band of R px next to the background.

    Each edge pixel is unmixed against the strongest pixel within `rad` px that lies in the same
    colour direction from the background (the dark outline for outlined edges, the hair/skin
    colour for unlined ones): alpha = projection of (I - B) on (F - B). Unmixing against a far
    interior colour instead turns dark outlines transparent, because they lie on the other side
    of the background colour.
    """
    H, W, _ = I.shape
    dbg = cv2.distanceTransform((~bgmask).astype(np.uint8), cv2.DIST_L2, 3)
    band = (~bgmask) & (dbg <= R)
    ys, xs = np.nonzero(band)
    Dp = I[ys, xs] - B[ys, xs]
    mp = np.linalg.norm(Dp, axis=1)
    best, bm = Dp.copy(), mp.copy()
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            if (dx == 0 and dy == 0) or dx * dx + dy * dy > rad * rad + 1:
                continue
            qy, qx = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
            Dq = I[qy, qx] - B[ys, xs]
            mq = np.linalg.norm(Dq, axis=1)
            cos = (Dq * Dp).sum(1) / np.maximum(mq * mp, 1e-6)
            ok = (cos > cos_min) & (mq > bm) & ~bgmask[qy, qx]
            best[ok], bm[ok] = Dq[ok], mq[ok]
    a_proj = (Dp * best).sum(1) / np.maximum(bm ** 2, 1e-6) / boost
    a_dist = (dist[ys, xs] - 0.015) / 0.05          # low contrast: unmixing is unreliable
    conf = ((bm - 0.04) / 0.08).clip(0, 1)
    alpha = np.ones((H, W), np.float32)
    alpha[bgmask] = 0
    alpha[ys, xs] = (conf * a_proj + (1 - conf) * a_dist).clip(0, 1)
    # pixels behind an (almost) opaque pixel, seen from the background, are opaque
    soft = (alpha < 0.9) & band
    reach = bgmask.copy()
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for _ in range(R + 2):
        reach |= (cv2.dilate(reach.astype(np.uint8), cross) > 0) & soft
    alpha[band & ~reach] = 1
    # faint wisps close to the background colour: the hard background mask cuts their soft
    # gradient into a staircase -> blur alpha there (outlined edges stay crisp)
    lowc = np.zeros((H, W), bool)
    lowc[ys, xs] = conf < 0.5
    lowc = cv2.dilate(lowc.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lowc &= cv2.dilate((~bgmask).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    alpha[lowc] = cv2.GaussianBlur(alpha, (0, 0), blur_sigma)[lowc]
    alpha[alpha < 0.02] = 0
    alpha[alpha > 0.985] = 1

    # drop tiny detached specks (JPEG/upscale debris); keep small pieces of real line art
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
    dmax = np.zeros(n2)
    np.maximum.at(dmax, lab2.ravel(), np.where(alpha > 0, dist, 0).ravel())
    area = st2[:, cv2.CC_STAT_AREA]
    small = (area < speck) & ~((area >= 40) & (dmax > 0.2))
    small[0] = False
    alpha[small[lab2]] = 0

    # decontaminate: remove background tint from partially transparent pixels; the faintest
    # ones take the colour of the unmixing partner instead
    Fn = I.copy()
    Fn[ys, xs] = B[ys, xs] + best
    rim = lowc & bgmask
    if rim.any():
        Fp = cv2.dilate(np.where(band[..., None], Fn, 0).astype(np.float32), np.ones((5, 5), np.uint8))
        Fn[rim] = Fp[rim]
    with np.errstate(divide="ignore", invalid="ignore"):
        C = B + (I - B) / np.maximum(alpha, 1e-3)[..., None]
    C = C.clip(0, 1)
    w = ((alpha - 0.05) / 0.35).clip(0, 1)[..., None]
    C = w * C + (1 - w) * Fn.clip(0, 1)
    C[alpha >= 0.999] = I[alpha >= 0.999]
    return alpha, C


if __name__ == "__main__":
    main()
