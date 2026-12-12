"""Step 2: background removal for a flat-colour background.

ISNet anime-seg gives the coarse matte; inside an edge band the alpha is re-solved
from the known background colour (colour unmixing) and the background tint is
removed from edge pixels (decontamination).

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


def propagate(color: np.ndarray, weight: np.ndarray, sigmas=(2, 4, 8, 16, 32, 64, 128)) -> np.ndarray:
    """Fill colour into unknown pixels from weighted known pixels, finest scale first."""
    out = np.zeros_like(color)
    filled = np.zeros(weight.shape, bool)
    cw = color * weight[..., None]
    for s in sigmas:
        k = int(s * 3) * 2 + 1
        num = cv2.GaussianBlur(cw, (k, k), s)
        den = cv2.GaussianBlur(weight, (k, k), s)
        ok = (den > 1e-3) & ~filled
        out[ok] = num[ok] / den[ok][:, None]
        filled |= ok
    out[~filled] = color[~filled]
    return out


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
    sheer = np.zeros((H, W), bool)
    if a.sheer and os.path.exists(a.sheer):
        sheer = np.asarray(Image.open(a.sheer)) > 127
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
    bgmask = bgmask.astype(bool)
    B = Bf

    # --- soft edge: colour unmixing in a thin band next to the background ----
    near_bg = cv2.dilate(bgmask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    band = near_bg & ~bgmask
    interior = ~near_bg & ~bgmask
    F = propagate(I, interior.astype(np.float32))
    FB = F - B
    nFB2 = (FB ** 2).sum(2)
    a_col = (((I - B) * FB).sum(2) / np.maximum(nFB2, 1e-6)).clip(0, 1)
    conf = ((np.sqrt(nFB2) - 0.04) / 0.08).clip(0, 1)
    a_band = conf * a_col + (1 - conf) * (dist / 0.05).clip(0, 1)
    alpha = np.ones_like(dist)
    alpha[bgmask] = 0
    alpha[band] = a_band[band]
    alpha = cv2.bilateralFilter(alpha.astype(np.float32), 5, 0.1, 2).clip(0, 1)
    alpha[bgmask & (cv2.erode(bgmask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = 0
    alpha[alpha < 0.02] = 0
    alpha[alpha > 0.985] = 1

    # drop tiny detached specks (JPEG/upscale debris), keep the main silhouette
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
    small = np.zeros(n2, bool)
    small[1:] = st2[1:, cv2.CC_STAT_AREA] < 600
    alpha[small[lab2]] = 0

    # decontaminate: remove background tint from partially transparent pixels
    with np.errstate(divide="ignore", invalid="ignore"):
        C = B + (I - B) / np.maximum(alpha, 1e-3)[..., None]
    C = C.clip(0, 1)
    w = ((alpha - 0.05) / 0.35).clip(0, 1)[..., None]
    C = w * C + (1 - w) * F
    C[alpha >= 0.999] = I[alpha >= 0.999]

    H, W = alpha.shape
    out = np.zeros((H + a.pad_top, W + 2 * a.pad_side, 4), np.float32)
    out[a.pad_top:, a.pad_side:a.pad_side + W, :3] = C
    out[a.pad_top:, a.pad_side:a.pad_side + W, 3] = alpha
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(a.out)
    print("saved", a.out, out.shape[1], "x", out.shape[0])
    if a.save_debug:
        np.savez_compressed(a.save_debug, isnet=m.astype(np.float16), alpha=alpha.astype(np.float16),
                            B=B[::8, ::8].astype(np.float16))


if __name__ == "__main__":
    main()
