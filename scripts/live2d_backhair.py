"""
Repaint the hidden back-hair underpaint of the Live2D rig PSD with hair texture.

The parts PSD fills the back hair behind the face, neck and body with a flat colour so that no hole
shows when parts move.  A Live2D head turn moves the face and front hair across the back hair, and
the flat fill then shows beside the head as a plain purple patch.  This script:

  1. finds, for each back-hair layer, the pixels no layer above lets through in the neutral pose
     (the underpaint) and leaves every visible pixel as it is;
  2. trims the back hair's underpaint above the neck to the head: an ellipse fitted to the hair
     outline where no accessory forms it, so the head ribbon's bow and the ahoge, whose outlines the
     fill copied, do not stay behind as hair-coloured shapes when the head turns (the neck, body and
     everything below the bow stay: back hair is expected there);
  3. moves the head bow's outer outline, which the parts split left in the back-hair layers just
     outside the bow's own pixels, into the bow layers (otherwise a ghost outline stays behind when
     the bow turns away with the head);
  4. paints hair over the underpaint of the whole back-hair stack: the fill is lifted toward the
     visible hair's lightness (it was darker, so a turn showed a dark patch) and gets strands that
     follow the hair flow (radiating from the crown, falling and slightly waving below the head) in
     four passes - broad shade bands, mid strands, fine dark separations, light highlights - plus a
     darker outline where the fill meets the background.  A Stable Diffusion inpainting pass was
     tried first and drew a person's back (bare shoulders) into the neck-shaped fill, so the strands
     are drawn procedurally (seeded, so the result is repeatable);
  5. writes one PNG per changed layer plus index.json, which live2d_rig_psd.py --underpaint uses.

usage: python3 live2d_backhair.py RIG.psd OUT_DIR
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

TARGETS = ["뒷머리_상", "뒷머리_안쪽_상_l", "뒷머리_안쪽_상_r", "뒷머리_안쪽_하_l", "뒷머리_안쪽_하_r"]
TOP = "뒷머리_상"
ACCESSORIES = ("머리장식_리본매듭", "머리장식_리본꼬리", "머리장식_달핀", "바보털")
BODY = ("얼굴", "목", "몸", "상의", "상의_프릴", "목장식_초커", "목장식_리본보석")
HEAD_BOTTOM = 1150      # below this row (canvas px) the top back hair hangs behind the neck and shoulders
TARGET_L = 196          # LAB lightness the fill is lifted toward (visible hair median 203, old fill 181)
SEED = 20261217
LINE_REACH = 10         # px: back-hair line pixels this close to an accessory belong to its outline


def canvas_alpha(layer, shape):
    a = np.zeros(shape, np.float32)
    if layer.top >= shape[0]: return a
    im = layer.topil()
    if im is not None:
        al = np.asarray(im.convert("RGBA"))[..., 3].astype(np.float32) / 255
        a[layer.top:layer.top + al.shape[0], layer.left:layer.left + al.shape[1]] = al[:shape[0]-layer.top]
    return a


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def fill_holes(m):
    h, w = m.shape
    flood = np.pad(m.astype(np.uint8), 1) * 255
    cv2.floodFill(flood, None, (0, 0), 128)
    return (flood[1:-1, 1:-1] != 128)


def lab_shift(rgb, dl):
    """rgb (N,3) float -> lightness moved by dl (LAB units, 0..255 scale)."""
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] + dl, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(-1, 3).astype(np.float32)


def strand_texture(base, region, outer, crown, head_cy, head_h, seed):
    """Hair over `region` of `base` (HxWx3 float): lifted fill plus strands along the hair flow.

    crown: (x, y) the strands radiate from; below head_cy they turn downward and wave.
    outer: HxW bool, the fill's edge against the background (gets a darker outline)."""
    rng = np.random.default_rng(seed)
    h, w = region.shape
    out = base.copy()
    idx = np.nonzero(region)
    lab = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lift = np.median(lab[idx][:, 0])
    lab[..., 0] = np.clip(lab[..., 0] + (TARGET_L - lift) * 0.8, 0, 255)
    lifted = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    out[region] = lifted[region]

    def flow(x, y):
        vx, vy = x - crown[0], y - crown[1]
        n = np.hypot(vx, vy) + 1e-6
        g = np.clip((y - head_cy) / (0.45 * head_h), 0, 3)
        dx, dy = vx / n, vy / n + g
        ang = 0.22 * np.sin(y / 85.0 + x / 160.0) * np.clip((y - head_cy) / (0.3 * head_h), 0, 1)
        c, s_ = np.cos(ang), np.sin(ang)
        dx, dy = dx * c - dy * s_, dx * s_ + dy * c
        n = np.hypot(dx, dy) + 1e-6
        return dx / n, dy / n

    grow = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    area = len(idx[0])
    # (count per 10k px, length range, thickness range, lightness delta, opacity)
    kinds = [(1.6, (250, 700), (10, 22), -14, 0.22),    # broad shade bands
             (4.0, (180, 600), (3, 7), +7, 0.28),       # mid strands
             (3.0, (150, 500), (1, 2), -38, 0.30),      # fine dark separations
             (1.4, (120, 380), (2, 4), +26, 0.30)]      # highlights
    for count, (lmin, lmax), (tmin, tmax), dl, op in kinds:
        mask = np.zeros((h, w), np.float32)
        for _ in range(int(area / 10000 * count)):
            k = rng.integers(area)
            x, y = float(idx[1][k]), float(idx[0][k])
            length = rng.uniform(lmin, lmax)
            pts = []
            for sign in (-1, 1):
                px, py, seg = x, y, []
                for _ in range(int(length / 2 / 6)):
                    dx, dy = flow(px, py)
                    px, py = px + sign * 6 * dx, py + sign * 6 * dy
                    if not (0 <= px < w and 0 <= py < h) or not grow[int(py), int(px)]:
                        break
                    seg.append((px, py))
                pts = seg[::-1] + [(x, y)] + pts if sign == -1 else pts + seg
            if len(pts) < 4:
                continue
            arr = np.round(np.array(pts) * 4).astype(np.int32)  # 2 fractional bits
            v = float(rng.uniform(0.5, 1.0))
            cv2.polylines(mask, [arr], False, v, int(rng.integers(tmin, tmax + 1)), cv2.LINE_AA, shift=2)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.8) * op
        col = lab_shift(lifted[region], dl)
        m = mask[region][:, None]
        out[region] = out[region] * (1 - m) + col * m
    # darker hair outline where the fill meets the background
    edge = cv2.GaussianBlur(outer.astype(np.float32), (0, 0), 1.0)[region][:, None] * 0.55
    out[region] = out[region] * (1 - edge) + lab_shift(lifted[region], -55) * edge
    return out


def canvas_rgba(layer, shape):
    out = np.zeros(shape + (4,), np.float32)
    im = layer.topil()
    if im is not None:
        im = np.asarray(im.convert("RGBA")).astype(np.float32)
        out[layer.top:layer.top + im.shape[0], layer.left:layer.left + im.shape[1]] = im
    return out


def main():
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    psd = PSDImage.open(src)
    layers = list(psd)
    H, W = psd.height, psd.width
    scale = W / 3120.0
    back = [l for l in layers if l.name.startswith("뒷머리")]
    # Only these rows can ever intersect the hair. Keep peak memory bounded for the 4x art.
    H = max(l.bottom for l in layers if l in back or l.name in ACCESSORIES) + 24
    assert layers[:len(back)] == back and back[-1].name == TOP, "back-hair layers must be the bottom ones, top last"

    # coverage of everything above each back-hair layer (top first)
    cov = np.zeros((H, W), np.float32)
    alpha, hidden, acc_alpha = {}, {}, {}
    body = np.zeros((H, W), bool)
    for layer in reversed(layers):
        a = canvas_alpha(layer, (H, W))
        if layer.name == TOP:
            cov_top = cov.copy()                        # what covers the whole back-hair stack
        if layer.name in BODY:
            body |= a > 0.5
        if layer.name in ACCESSORIES:
            acc_alpha[layer.name] = a > 0.05            # the bow loops are sheer: low alpha inside
        if layer in back:
            alpha[layer.name] = a
            hidden[layer.name] = (a > 0) & (cov > 0.98)
        cov = 1 - (1 - cov) * (1 - a)
    del cov
    acc = np.zeros((H, W), bool)
    for m in acc_alpha.values():
        acc |= m

    # head dome: ellipse through the top back hair's outline where the hair itself forms it
    contours, _ = cv2.findContours((alpha[TOP] > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=len)[:, 0, :]
    near_acc = cv2.dilate(acc.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    pts = np.array([(x, y) for x, y in outline if y < HEAD_BOTTOM * scale and not near_acc[y, x]], np.float32)
    (cx, cy), (ew, eh), ang = cv2.fitEllipse(pts)
    dome = np.zeros((H, W), np.uint8)
    cv2.ellipse(dome, ((cx, cy), (ew * 1.03, eh * 1.03), ang), 1, -1)
    dome = dome > 0
    print("head ellipse", round(cx), round(cy), round(ew), round(eh), round(ang), "from", len(pts), "outline px")
    body_zone = cv2.dilate(body.astype(np.uint8), disk(15)) > 0

    # Accessory outlines: the parts split gave the outer outline of the head bow and its tails to the back hair
    # (it lies just outside the bow's own pixels). Left there it stays behind as a ghost outline when the bow
    # turns away with the head, so outside the head and body those line pixels move into the nearest
    # accessory layer, composited under its edge (the neutral picture stays the same).
    ys, xs = np.nonzero(acc)
    by0, by1 = max(ys.min() - 16, 0), min(ys.max() + 17, H)
    bx0, bx1 = max(xs.min() - 16, 0), min(xs.max() + 17, W)
    box = (slice(by0, by1), slice(bx0, bx1))
    names = list(acc_alpha)
    dists = np.stack([cv2.distanceTransform((~acc_alpha[n][box]).astype(np.uint8), cv2.DIST_L2, 5) for n in names])
    nearest, mind = dists.argmin(0), dists.min(0)
    union = np.zeros(mind.shape, np.float32)
    for l in back:
        union = np.maximum(union, alpha[l.name][box])
    lines = (union > 0.02) & (cov_top[box] < 0.98) & (mind <= LINE_REACH * scale) & ~dome[box] & ~body_zone[box]
    prem = np.zeros(mind.shape + (3,), np.float32)
    stack_a = np.zeros(mind.shape, np.float32)
    for l in back:
        rgba = canvas_rgba(l, (H, W))[box]
        a = alpha[l.name][box][..., None]
        prem = prem * (1 - a) + rgba[..., :3] * a
        stack_a = stack_a * (1 - a[..., 0]) + a[..., 0]
    changed = {}
    for k, n in enumerate(names):
        sel = lines & (nearest == k)
        if not sel.any():
            continue
        layer = next(l for l in layers if l.name == n)
        rgba = canvas_rgba(layer, (H, W))
        sub = rgba[box]
        ao = sub[sel, 3:] / 255
        an = ao + stack_a[sel][:, None] * (1 - ao)
        sub[sel, :3] = (sub[sel, :3] * ao + prem[sel] * (1 - ao)) / np.maximum(an, 1e-6)
        sub[sel, 3:] = an * 255
        rgba[box] = sub
        changed[n] = rgba
        print("bow outline ->", n, int(sel.sum()), "px")
    # In the back hair the moved lines leave holes. Where hair lies around a hole (the tails run down over the
    # long hair) the pixel stays and is repainted as hair; outside the hair (the bow's loops against the
    # background) it goes.
    regrow = np.zeros((H, W), bool)
    for l in back:
        sub = alpha[l.name][box]
        if not (sub[lines] > 0).any():
            continue
        rest = (sub > 0.5) & ~lines
        inside = lines & (cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_CLOSE, disk(6)) > 0) & (sub > 0)
        sub[lines & ~inside] = 0
        hb = hidden[l.name][box]
        hb |= inside
        regrow[box] |= inside
        changed.setdefault(l.name, None)
        print("  ", l.name, "line px dropped", int((lines & ~inside & (union > 0.02)).sum()), "repainted", int(inside.sum()))
    del dists, prem

    # trim the back hair's underpaint outside the head above the neck (bow and ahoge shapes)
    keep = dome | body_zone
    keep[HEAD_BOTTOM:] = True
    keep = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 2.0)
    for l in back:
        name = l.name
        a = alpha[name]
        alpha[name] = np.where(hidden[name], np.minimum(a, keep), a)
        cut = int(((a > 0.5) & (alpha[name] <= 0.5)).sum())
        if cut and name not in TARGETS:
            changed.setdefault(name, None)
        print(name, "underpaint px", int(hidden[name].sum()), "trimmed away", cut)

    stack = np.zeros((H, W, 3), np.float32) + 255
    for l in back:
        rgba = canvas_rgba(l, (H, W))
        a = alpha[l.name][..., None]
        stack = stack * (1 - a) + rgba[..., :3] * a
    painted_layers = [l.name for l in back if l.name in TARGETS or l.name in changed]
    rep = np.zeros((H, W), bool)
    for name in painted_layers:
        rep |= hidden[name] & (alpha[name] > 0.02)
    ys, xs = np.nonzero(rep)
    y0, y1 = max(ys.min() - 64, 0), min(ys.max() + 64, H)
    x0, x1 = max(xs.min() - 64, 0), min(xs.max() + 64, W)
    print("repaint box", x0, y0, x1, y1, "px", int(rep.sum()), flush=True)
    Image.fromarray(np.clip(stack[y0:y1, x0:x1], 0, 255).astype(np.uint8)).save(os.path.join(out, "stack_before.png"))
    # the fill's own outline against the background: union alpha of the targets after the trim
    union = np.zeros((y1 - y0, x1 - x0), np.float32)
    for name in TARGETS:
        union = np.maximum(union, alpha[name][y0:y1, x0:x1])
    solid = union > 0.5
    outer = solid & ~(cv2.erode(solid.astype(np.uint8), disk(3)) > 0)
    crown = (cx - x0, cy - 0.42 * eh - y0)
    # the line pixels kept in the hair take the colour around them first (else the strands sit on a dark line)
    base = stack[y0:y1, x0:x1]
    hole = cv2.dilate(regrow[y0:y1, x0:x1].astype(np.uint8), disk(1))
    base = cv2.inpaint(np.clip(base, 0, 255).astype(np.uint8), hole, 5, cv2.INPAINT_TELEA).astype(np.float32)
    painted = strand_texture(base, rep[y0:y1, x0:x1], outer, crown, cy - y0, eh, SEED)
    soft = cv2.GaussianBlur(rep[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.5)[..., None]
    painted = stack[y0:y1, x0:x1] * (1 - soft) + painted * soft
    Image.fromarray(np.clip(painted, 0, 255).astype(np.uint8)).save(os.path.join(out, "stack_after.png"))
    del stack

    index = {}
    for k, layer in enumerate(layers):
        name = layer.name
        if name not in TARGETS and name not in changed:
            continue
        rgba = changed.get(name)
        if rgba is None:
            rgba = canvas_rgba(layer, (H, W))
        if name in alpha:
            if name in painted_layers:
                h = hidden[name] & (alpha[name] > 0)
                sub = rgba[y0:y1, x0:x1]
                sub[..., :3] = np.where(h[y0:y1, x0:x1, None], painted, sub[..., :3])
            rgba[..., 3] = alpha[name] * 255
        ys, xs = np.nonzero(rgba[..., 3] > 0)
        t, b, l, r = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        fn = f"{k:02d}.png"
        Image.fromarray(np.clip(rgba[t:b, l:r], 0, 255).astype(np.uint8), "RGBA").save(os.path.join(out, fn))
        index[name] = {"file": fn, "left": int(l), "top": int(t)}
    json.dump(index, open(os.path.join(out, "index.json"), "w"), ensure_ascii=False, indent=1)
    print("wrote", out, list(index))


if __name__ == "__main__":
    main()
