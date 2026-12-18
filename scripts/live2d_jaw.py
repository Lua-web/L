"""
Make the chin, the neck and the earrings of the Live2D rig PSD hold together when the head moves.

The parts split drew every pixel where it shows in the neutral pose, and a few edges went to the wrong layer
for a moving head (the face and the earrings move with the head, the neck with the body, the back hair a
little with the head):

  1. Face tab: the face layer runs on below the chin line, over the neck between the neck's sides (the
     shadow just under the jaw).  It moves with the head, so tilting the head up lifts a box of skin with
     straight sides off the neck.  The face now ends at its chin line (the whole line, then a 2 px fade);
     what lay under it goes into the neck layer, composited over the neck (the neutral picture is the same).
  2. Neck top: the hidden top of the neck (behind the face) was a box wider than the neck with a thin gap
     along the chin, so a lifted head showed square shoulders and a blue line of back hair.  Behind the face
     the neck becomes a column that carries on the neck's sides and the colour just under the chin straight up
     (the shadow under the chin), without the gap.  Visible neck pixels stay.  Once step 3 has made the chin
     line's edge opaque, the neck under it is out of sight too and becomes part of the column (else the neck
     would keep the dark line it takes from the hair there and show it when the head lifts).
  3. Jaw, neck and side-hair outlines: the outline of the jaw (from the ear down to the chin), of the neck's
     sides and of the upper side-hair strands beside the cheeks lies in the back-hair layers, 1-7 px outside
     the face, neck and side hair.  Left there it stays on the hair as a ghost jaw when the head moves.  Those
     back-hair pixels (within 2 px, or within reach where they are darker or redder than the hair around)
     move into the face, neck and side-hair layers under their edges, and the back hair under them is filled
     from the hair around.
  4. Earrings: each upper side-hair layer holds a flat lavender piece in the shape of the earring (hidden
     underpaint), and the back hair the earring's outline.  When an earring swings or the head turns they stay
     behind as a light star or moon.  The pieces go, the outline moves into the earring layer under its edge,
     and the back hair under it is filled from the hair around.

Moving a pixel into the layer above it, under that layer's edge, keeps the neutral picture: the edge becomes
opaque with the colour that showed through it.

usage: python3 live2d_jaw.py RIG.psd BACKHAIR_DIR OUT_DIR
  RIG.psd       the rig PSD with the back-hair repaint (live2d_backhair.py) applied
  BACKHAIR_DIR  live2d_backhair.py's output; its layers are carried into OUT_DIR, those changed here replaced
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage
from scipy.ndimage import median_filter

BOX = (1100, 900, 2150, 1800)       # x0, y0, x1, y1: every change is inside (face bottom, neck, earrings)
FACE, NECK = "얼굴", "목"
EARRINGS = ("귀걸이_r", "귀걸이_l")
SIDE_HAIR = ("옆머리_상_r", "옆머리_상_l")
JAW_ROWS = (1360, 1500)             # rows the chin line is looked for in
NECK_PROBE = (1450, 1476)           # rows where the neck's sides show between the chin and the choker
OUTLINE_REACH = 7                   # px outside the face / neck that can hold their outline
SIDE_REACH = 5                      # the same for the side hair
EARRING_REACH = 5


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def crop(layer):
    x0, y0, x1, y1 = BOX
    out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    im = layer.topil()
    if im is None:
        return out
    im = np.asarray(im.convert("RGBA")).astype(np.float32) / 255
    l, t = layer.left, layer.top
    sx0, sy0 = max(x0, l), max(y0, t)
    sx1, sy1 = min(x1, l + im.shape[1]), min(y1, t + im.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0 - t:sy1 - t, sx0 - l:sx1 - l]
    return out


def outside_box_alpha(layer):
    """Alpha of the layer outside BOX (must stay as it is: only BOX is written back)."""
    im = layer.topil()
    if im is None:
        return 0.0
    a = np.asarray(im.convert("RGBA"))[..., 3].copy()
    x0, y0, x1, y1 = BOX
    l, t = layer.left, layer.top
    a[max(y0 - t, 0):max(y1 - t, 0), max(x0 - l, 0):max(x1 - l, 0)] = 0
    return float(a.sum())


def over(top, bottom):
    """Straight-alpha 'top over bottom'."""
    at, ab = top[..., 3:], bottom[..., 3:]
    a = at + ab * (1 - at)
    c = (top[..., :3] * at + bottom[..., :3] * ab * (1 - at)) / np.maximum(a, 1e-6)
    return np.concatenate([c, a], -1)


def coverage(layers):
    cov = np.zeros(layers[0].shape[:2], np.float32)
    for a in layers:
        cov = 1 - (1 - cov) * (1 - a[..., 3])
    return cov


def composite(layers):
    out = np.zeros(layers[0].shape, np.float32)
    for a in layers:
        out = over(a, out)
    return out


def move_under(upper, lower, band):
    """upper := upper over lower on band (lower's colour that showed through the upper edge joins the upper)."""
    upper[band] = over(upper[band], lower[band])


def main():
    src, backhair_dir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    psd = PSDImage.open(src)
    global BOX, JAW_ROWS, NECK_PROBE, OUTLINE_REACH, SIDE_REACH, EARRING_REACH
    scale = psd.width / 3120.0
    def scaled(v):
        return tuple(round(k * scale) for k in v)
    BOX, JAW_ROWS, NECK_PROBE = map(scaled, (BOX, JAW_ROWS, NECK_PROBE))
    OUTLINE_REACH, SIDE_REACH, EARRING_REACH = scaled((7, 5, 5))
    layers = list(psd)
    names = [l.name for l in layers]
    assert len(set(names)) == len(names), "layer names must be unique"
    idx = {n: k for k, n in enumerate(names)}
    back = [k for k, n in enumerate(names) if n.startswith("뒷머리")]
    assert back == list(range(len(back))), "back-hair layers must be the bottom ones"
    px = [crop(l) for l in layers]
    x0, y0, x1, y1 = BOX
    ys = np.arange(y0, y1)[:, None] + np.zeros((1, x1 - x0))
    xs = np.arange(x0, x1)[None, :] + np.zeros((y1 - y0, 1))
    before = composite(px)
    changed = set()

    # 1. the face ends at its chin line; the tab under it goes into the neck
    f, n = idx[FACE], idx[NECK]
    F, N = px[f], px[n]
    probe = slice(NECK_PROBE[0] - y0, NECK_PROBE[1] - y0)
    sides = [np.nonzero(row > 0.5)[0] for row in N[probe, :, 3]]
    xl = int(np.median([s.min() for s in sides]))
    xr = int(np.median([s.max() for s in sides]))
    print("neck sides", xl + x0, xr + x0)
    lum = F[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    r0, r1 = JAW_ROWS[0] - y0, JAW_ROWS[1] - y0
    jaw = np.full(F.shape[1], -1.0)
    for x in range(xl - 2, xr + 3):
        col = F[r0:r1, x]
        ok = col[:, 3] > 0.9
        if ok.any():
            jaw[x] = r0 + np.argmin(np.where(ok, lum[r0:r1, x], 9))
    cols = np.arange(xl - 2, xr + 3)
    good = jaw[cols] >= 0
    smooth = jaw.copy()
    smooth[cols[good]] = median_filter(jaw[cols[good]], size=7, mode="nearest")
    off = np.abs(jaw[cols[good]] - smooth[cols[good]])
    print("chin line", int(good.sum()), "columns, rows", int(smooth[cols[good]].min() + y0), "..",
          int(smooth[cols[good]].max() + y0), "| off the smooth line >2 px:", int((off > 2).sum()))
    keep = np.ones(F.shape[:2], np.float32)
    for x in cols[good]:
        keep[:, x] = np.clip((smooth[x] + 4.0 - np.arange(F.shape[0])) / 2.0, 0, 1)   # the whole line stays
    between = coverage([px[k] for k in range(n + 1, f)])
    keep = np.where(between > 0.02, 1.0, keep)                   # something lies between neck and face there
    aF = F[..., 3]
    aF2 = aF * keep
    aG = np.where(aF2 < 0.999, aF * (1 - keep) / np.maximum(1 - aF2, 1e-6), 0)
    G = np.concatenate([F[..., :3], aG[..., None]], -1)
    moved = (aG > 0.004)
    print("face tab -> neck", int(moved.sum()), "px")
    F[..., 3] = aF2
    px[n] = N = over(G, N)
    changed |= {f, n}

    # 2. the neck behind the face: a column carrying on its sides and the colour under the chin, no gap
    above = coverage([px[k] for k in range(n + 1, len(px))])
    behind = above > 0.98                                         # nothing of the neck shows here
    hidden = behind & (N[..., 3] > 0)
    src_row = np.full(N.shape[1], -1)
    for x in range(xl, xr + 1):
        if jaw[x] < 0:
            continue
        r = int(round(smooth[x])) + 5
        while r < N.shape[0] - 1 and (hidden[r, x] or N[r, x, 3] < 0.5):
            r += 1
        src_row[x] = r + 2
    top_rows = ys < (np.max(smooth[cols[good]]) + y0 + 6)
    colour = {x: N[src_row[x], x].copy() for x in range(xl, xr + 1) if src_row[x] >= 0}

    def fill_column(N, behind, done):
        """Neck pixels nothing shows of, from the neck's top in each column down to its source row."""
        mask = np.zeros(N.shape[:2], bool)
        for x, c in colour.items():
            top = np.nonzero(N[:src_row[x], x, 3] > 0)[0]
            if len(top):
                rows = top[0] + np.nonzero(behind[top[0]:src_row[x], x] & ~done[top[0]:src_row[x], x])[0]
                N[rows, x] = c                                   # the gap along the chin as well
                mask[rows, x] = True
        return mask

    new_n = N.copy()
    col_mask = fill_column(new_n, behind, np.zeros(N.shape[:2], bool))
    drop = hidden & top_rows & ~col_mask
    new_n[drop, 3] = 0
    print("neck column", int(col_mask.sum()), "px repainted,", int(drop.sum()), "px outside the column dropped")
    px[n] = N = new_n

    # 3./4. outlines in the back hair move into the face, the neck and the earrings
    B = composite([px[k] for k in back])
    Ba = B[..., 3]
    refill = np.zeros(Ba.shape, bool)

    # outline-coloured back-hair pixels: darker or redder than the hair around them
    lab = cv2.cvtColor(np.clip(B[..., :3] * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lum_loc = cv2.medianBlur(lab[..., 0].astype(np.uint8), 21).astype(np.float32)
    red_loc = cv2.medianBlur(lab[..., 1].astype(np.uint8), 21).astype(np.float32)
    residue = (lab[..., 0] < lum_loc - 12) | (lab[..., 1] > red_loc + 5)

    def band_of(k, reach, lower_ok):
        """Pixels the layer's edge lets the hair through, and outline-coloured hair just outside it."""
        a = px[k][..., 3]
        dist = cv2.distanceTransform((a <= 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        near = (dist <= 2) | ((dist <= reach) & residue)
        return (a < 0.98) & near & lower_ok & (ys >= 1100 * scale)

    side = {idx[s] for s in SIDE_HAIR}
    for k, reach in ((f, OUTLINE_REACH), (n, OUTLINE_REACH)) + tuple((s, SIDE_REACH) for s in sorted(side)):
        between = coverage([px[j] for j in range(len(back), k)])
        band = band_of(k, reach, (between < 0.02) & (Ba > 0.02))
        move_under(px[k], B, band)
        refill |= band
        changed.add(k)
        print(names[k], "outline from the back hair", int(band.sum()), "px")
    # the chin line's own edge is opaque now, so the neck under it is out of sight: the column there too, or
    # the neck keeps the dark jaw line it just took from the hair and shows it when the head lifts
    behind = coverage([px[k] for k in range(n + 1, len(px))]) > 0.98
    more = fill_column(px[n], behind, col_mask)
    print("neck column under the chin line", int(more.sum()), "px")

    for e_name in EARRINGS:
        e = idx[e_name]
        E = px[e]
        foot = cv2.dilate((E[..., 3] > 0.05).astype(np.uint8), disk(2)) > 0
        # the flat earring-shaped pieces in the side hair: everything of it under the earring that is not
        # within a few px of its strands outside the earring
        for s in side:
            S = px[s]
            strands = (S[..., 3] > 0.5) & ~(cv2.dilate(foot.astype(np.uint8), disk(4)) > 0)
            near = cv2.dilate(strands.astype(np.uint8), disk(3)) > 0
            piece = foot & (S[..., 3] > 0) & ~near
            if not piece.any():
                continue
            others = coverage([px[j] for j in range(s + 1, len(px)) if j != e])
            showing = piece & (E[..., 3] < 0.98) & (others < 0.02)
            move_under(E, S, showing)
            S[piece, 3] = 0
            changed.add(s)
            print(e_name, "piece in", names[s], int(piece.sum()), "px removed,", int(showing.sum()), "edge px kept in the earring")
        below = [j for j in range(len(back), e) if j not in side]
        between = coverage([px[j] for j in below])
        lower = composite([px[k] for k in back] + [px[s] for s in sorted(side)])
        band = band_of(e, EARRING_REACH, (between < 0.02) & (lower[..., 3] > 0.02))
        move_under(E, lower, band)
        refill |= band & (Ba > 0.02)
        changed.add(e)
        print(e_name, "outline from the hair", int(band.sum()), "px")

    # the back hair under the moved outlines: filled from the hair around (outline-coloured pixels next to
    # the band are left out of the source so the fill does not smear them)
    ring = cv2.dilate(refill.astype(np.uint8), disk(4)) > 0
    hole = (refill | (residue & ring)) & (Ba > 0.02)
    filled = cv2.inpaint(np.clip(B[..., :3] * 255, 0, 255).astype(np.uint8), hole.astype(np.uint8), 6,
                         cv2.INPAINT_TELEA).astype(np.float32) / 255
    for k in back:
        m = refill & (Ba > 0.02) & (px[k][..., 3] > 0)
        if m.any():
            px[k][m, :3] = filled[m]
            changed.add(k)
    print("back hair filled", int((refill & (Ba > 0.02)).sum()), "px")

    after = composite(px)
    d = np.abs(after - before)[..., :4] * 255
    vis = np.abs(after[..., :3] * after[..., 3:] - before[..., :3] * before[..., 3:]) * 255
    np.save(os.path.join(out, "neutral_diff.npy"), vis.max(-1))
    print("neutral picture: max diff %.1f, px > 2: %d, px > 8: %d" % (vis.max(), int((vis.max(-1) > 2).sum()),
          int((vis.max(-1) > 8).sum())), "| alpha max diff %.1f" % d[..., 3].max())

    # write: the carried back-hair layers, then the changed ones (whole layer, BOX replaced)
    index = {}
    if backhair_dir:
        old = json.load(open(os.path.join(backhair_dir, "index.json")))
        for name, entry in old.items():
            shutil.copy(os.path.join(backhair_dir, entry["file"]), os.path.join(out, entry["file"]))
            index[name] = entry
    for k in sorted(changed):
        layer = layers[k]
        H, W = psd.height, psd.width
        full = np.zeros((H, W, 4), np.uint8)
        im = layer.topil()
        if im is not None:
            im = np.asarray(im.convert("RGBA"))
            full[layer.top:layer.top + im.shape[0], layer.left:layer.left + im.shape[1]] = im
        full[y0:y1, x0:x1] = np.clip(np.round(px[k] * 255), 0, 255).astype(np.uint8)
        yy, xx = np.nonzero(full[..., 3] > 0)
        t, b, l, r = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
        fn = f"j{k:02d}.png"
        Image.fromarray(full[t:b, l:r], "RGBA").save(os.path.join(out, fn))
        prev = index.get(names[k], {})
        stand_in = ("BackHair_" if names[k].startswith("뒷머리") else "Rig_") + fn[:-4]
        index[names[k]] = {"file": fn, "left": int(l), "top": int(t), "ascii": prev.get("ascii") or stand_in}
        print("wrote", names[k], fn)
    json.dump(index, open(os.path.join(out, "index.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
