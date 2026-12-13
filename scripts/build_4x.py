"""Step 7: the 4x files (figure 3840x10560, canvas 4160x10880) made from the finished 3x frame.

Everything before this step (masks, label map, underpaint, hand fixes) works on the 3x frame; the 4x
files are made from its results, so none of that has to be redone or redrawn:

  upscale   U4 = the 3x upscale resampled by 4/3, plus -- inside the figure -- the detail band that a
              native 4x upscale of the source (Real-CUGAN v3-cons 4x) has above what the 3x frame can
              hold (D = I4 - up(down(I4))): lines and lashes get as crisp as a native 4x, while colours and
              shapes stay the reviewed 3x ones
  cut-out   alpha resampled by 4/3; colour resampled premultiplied, plus the same detail band where the
              figure is opaque and the 3x cut-out kept the upscale's colour (not on decontaminated edges
              or hand-painted spots)
  labels    each 4x pixel takes the part whose (bilinearly resampled) mask is strongest there
  layers    each layer of the 3x PSD resampled by 4/3, same tree / names / order; then
              - its own label pixels get the 4x cut-out pixels (colour and alpha),
              - its 1 px spill over lower parts gets the 4x cut-out colour, only where the cut-out is opaque,
              - its underpaint (under upper parts) stays only where the cut-out is opaque,
              - nothing outside the figure,
            so the 4x composite reproduces the 4x cut-out exactly.
Resampling: Lanczos (8x8 taps, centre aligned) clamped to the range of the 2x2 source pixels around each
output pixel (no ringing halos). Canvas coordinates scale exactly by 4/3 (pads 240/120 -> 320/160).

usage: python3 build_4x.py UP3.png CUT3.png LABELS_DIR PSD3 I4.png OUT_DIR TAG
       (I4 = Real-CUGAN v3-cons 4x of the source: upscale_cugan.py models/cugan-v3-cons-4x.onnx 4 ...)
"""
import json
import os
import shutil
import sys
import numpy as np
import cv2
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer, Group
from psd_tools.constants import Tag, Compression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parts_masks import LAYERS, IDX  # noqa: E402

PT3, PS3 = 240, 120
PT4, PS4 = 320, 160
REF_KO = "원본_업스케일 (참고)"


def src_idx(n4, n3):
    """3x index of the source pixel at or left of each 4x pixel centre (centre-aligned mapping)."""
    return np.clip(np.floor((np.arange(n4) + 0.5) * 0.75 - 0.5).astype(np.int64), 0, n3 - 1)


def up43(a, clamp=True):
    """Resample an HxW(xC) float32 array (H, W multiples of 3) by 4/3."""
    h, w = a.shape[:2]
    H, W = h * 4 // 3, w * 4 // 3
    out = cv2.resize(a, (W, H), interpolation=cv2.INTER_LANCZOS4)
    if not clamp:
        return out
    sx = src_idx(W, w)
    sx1 = np.minimum(sx + 1, w - 1)
    sy = src_idx(H, h)
    sy1 = np.minimum(sy + 1, h - 1)
    step = 1200                                 # rows per chunk (keeps the temporaries small)
    for r0 in range(0, H, step):
        r1 = min(r0 + step, H)
        ra, rb = a[sy[r0:r1]], a[sy1[r0:r1]]
        q = (ra[:, sx], ra[:, sx1], rb[:, sx], rb[:, sx1])
        np.clip(out[r0:r1], np.minimum(np.minimum(q[0], q[1]), np.minimum(q[2], q[3])),
                np.maximum(np.maximum(q[0], q[1]), np.maximum(q[2], q[3])), out=out[r0:r1])
    return out


def down34(a):
    h, w = a.shape[:2]
    return cv2.resize(a, (w * 3 // 4, h * 3 // 4), interpolation=cv2.INTER_AREA)


def aligned_box(x0, y0, x1, y1, w, h, m=6):
    """Box grown by m px and snapped outwards to multiples of 3 (so it maps exactly to 4x)."""
    x0 = max((x0 - m) // 3 * 3, 0)
    y0 = max((y0 - m) // 3 * 3, 0)
    x1 = min(-(-(x1 + m) // 3) * 3, w)
    y1 = min(-(-(y1 + m) // 3) * 3, h)
    return x0, y0, x1, y1


def u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    up3_p, cut3_p, lab_dir, psd3_p, i4_p, out_dir, tag = sys.argv[1:8]
    os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------ cut-out alpha, labels
    cut3 = np.asarray(Image.open(cut3_p), np.float32) / 255.0
    CH3, CW3 = cut3.shape[:2]
    CH4, CW4 = CH3 * 4 // 3, CW3 * 4 // 3
    A3 = cut3[..., 3].copy()
    A4 = up43(A3)
    A4 = u8(A4).astype(np.float32) / 255.0
    # the Lanczos side lobes leave single faint pixels (3-16/255) two px off a sharp silhouette corner,
    # cut off from the figure: dropped (the 3x cut-out has no detached pieces)
    n_, l_, st_, _ = cv2.connectedComponentsWithStats((A4 >= 3 / 255).astype(np.uint8), connectivity=8)
    small = st_[:, cv2.CC_STAT_AREA] <= 2
    small[0] = False
    specks = small[l_] & (A4 <= 16 / 255)
    A4[specks] = 0
    print("alpha specks dropped", int(specks.sum()), flush=True)
    del l_, specks
    full4 = A4 >= 1.0                                    # opaque in the 4x cut-out
    print("alpha", A4.shape, flush=True)

    lab3 = np.zeros((CH3, CW3), np.uint8)
    lab_up = np.asarray(Image.open(os.path.join(lab_dir, "labels.png")))
    lab3[PT3:PT3 + lab_up.shape[0], PS3:PS3 + lab_up.shape[1]] = lab_up
    del lab_up
    lab4 = np.zeros((CH4, CW4), np.uint8)
    best = np.zeros((CH4, CW4), np.float32)
    for k in np.unique(lab3):
        if k == 0:
            continue
        ys, xs = np.nonzero(lab3 == k)
        x0, y0, x1, y1 = aligned_box(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, CW3, CH3)
        ind = (lab3[y0:y1, x0:x1] == k).astype(np.float32)
        r = cv2.resize(ind, ((x1 - x0) * 4 // 3, (y1 - y0) * 4 // 3), interpolation=cv2.INTER_LINEAR)
        X0, Y0 = x0 * 4 // 3, y0 * 4 // 3
        bsl = best[Y0:Y0 + r.shape[0], X0:X0 + r.shape[1]]
        lsl = lab4[Y0:Y0 + r.shape[0], X0:X0 + r.shape[1]]
        win = r > bsl
        bsl[win] = r[win]
        lsl[win] = k
    del best
    lab4[A4 <= 0] = 0
    print("labels: unassigned px", int(((A4 > 0) & (lab4 == 0)).sum()), flush=True)

    # ------------------------------------------------------------ detail band of a native 4x
    I4 = np.asarray(Image.open(i4_p).convert("RGB"), np.float32) / 255.0
    D = I4 - up43(down34(I4), clamp=False)
    del I4
    D4 = np.zeros((CH4, CW4, 3), np.float32)
    D4[PT4:PT4 + D.shape[0], PS4:PS4 + D.shape[1]] = D
    del D
    U3 = np.zeros((CH3, CW3, 3), np.float32)
    U3[PT3:CH3, PS3:CW3 - PS3] = np.asarray(Image.open(up3_p).convert("RGB"), np.float32) / 255.0
    # where it goes: opaque figure, 2 px in from its edge (soft), for the cut-out only where the 3x cut-out
    # kept the upscale's colour
    inner = cv2.erode(full4.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    g_u = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), 1.0)
    same3 = (np.abs(cut3[..., :3] - U3).max(2) <= 2.5 / 255) & (A3 >= 1.0)
    same3 = cv2.erode(same3.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    g_c = g_u * np.clip(up43(same3), 0, 1)
    del same3, inner

    # ------------------------------------------------------------ 4x upscale (figure frame)
    U4 = up43(U3)
    del U3
    U4 += D4 * g_u[..., None]
    U4f = u8(U4[PT4:, PS4:CW4 - PS4])
    del U4
    Hf, Wf = U4f.shape[:2]
    up4_p = os.path.join(out_dir, f"Amane_Lua_upscale_4x_{Wf}x{Hf}.png")
    Image.fromarray(U4f).save(up4_p)
    print("saved", up4_p, flush=True)

    # ------------------------------------------------------------ 4x cut-out
    pm = cut3[..., :3] * A3[..., None]
    del cut3
    pm4 = up43(np.concatenate([pm, A3[..., None]], 2))
    del pm
    C4 = pm4[..., :3] / np.maximum(pm4[..., 3:4], 1e-6)
    C4[pm4[..., 3] <= 0] = 0
    del pm4
    C4 += D4 * g_c[..., None]
    del D4, g_c, g_u
    cut4 = np.concatenate([u8(C4), u8(A4)[..., None]], 2)
    del C4
    cut4[..., 3][lab4 == 0] = 0
    cut4[..., :3][cut4[..., 3] == 0] = 0
    cut4_p = os.path.join(out_dir, f"Amane_Lua_cutout_{CW4}x{CH4}.png")
    Image.fromarray(cut4, "RGBA").save(cut4_p)
    print("saved", cut4_p, flush=True)
    A4 = cut4[..., 3].astype(np.float32) / 255.0
    full4 = cut4[..., 3] == 255

    # label map in the figure frame, as for 3x
    Image.fromarray(lab4[PT4:, PS4:CW4 - PS4]).save(os.path.join(out_dir, "parts_label_map.png"))
    shutil.copy(os.path.join(lab_dir, "labels.json"), os.path.join(out_dir, "parts_label_map.json"))

    # ------------------------------------------------------------ layers
    ko2key = {ko: k for k, ko, *_ in LAYERS}
    psd3 = PSDImage.open(psd3_p)
    psd = PSDImage.new(mode="RGBA", size=(CW4, CH4), depth=8)

    def name(layer, ko, en):
        layer._record.name = en
        layer._record.tagged_blocks.set_data(Tag.UNICODE_LAYER_NAME, ko)

    comp = np.zeros((CH4, CW4, 4), np.float32)
    report = {}

    def add_pixel(l3, parent):
        ko, en = l3.name, l3._record.name
        if ko == REF_KO:
            ref = Image.fromarray(U4f).convert("RGBA")
            lyr = PixelLayer.frompil(ref, parent, en, PT4, PS4)
            name(lyr, ko, en)
            lyr.visible = l3.visible
            return
        k = ko2key[ko]
        i = IDX[k]
        bx0, by0, bx1, by1 = l3.bbox
        rgba3 = np.asarray(l3.topil().convert("RGBA"), np.float32) / 255.0
        x0, y0, x1, y1 = aligned_box(bx0, by0, bx1, by1, CW3, CH3)
        a3 = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
        a3[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] = rgba3
        a3[..., :3] *= a3[..., 3:4]
        r = up43(a3)
        del a3
        ra = r[..., 3]
        rc = r[..., :3] / np.maximum(ra, 1e-6)[..., None]
        X0, Y0 = x0 * 4 // 3, y0 * 4 // 3
        sl = (slice(Y0, Y0 + r.shape[0]), slice(X0, X0 + r.shape[1]))
        lab, full, cut = lab4[sl], full4[sl], cut4[sl]
        out = np.zeros(r.shape, np.float32)
        out[..., :3] = rc
        if not l3.visible:                     # hidden parts (mouth interior): resampled as they are
            out[..., 3] = ra
        else:
            core = lab == i
            lower = lab > i
            upper = (lab > 0) & (lab < i)
            out[..., 3] = np.where(upper | lower, ra * full, 0)
            out[..., :3][lower] = cut[..., :3][lower] / 255.0
            out[..., :3][core] = cut[..., :3][core] / 255.0
            out[..., 3][core] = cut[..., 3][core] / 255.0
        q = u8(out)
        q[..., :3][q[..., 3] == 0] = 0
        nz = np.nonzero(q[..., 3])
        if len(nz[0]) == 0:
            print("empty", ko, flush=True)
            return
        qy0, qy1, qx0, qx1 = nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1
        q = q[qy0:qy1, qx0:qx1]
        lyr = PixelLayer.frompil(Image.fromarray(q, "RGBA"), parent, en, Y0 + qy0, X0 + qx0)
        name(lyr, ko, en)
        lyr.visible = l3.visible
        report[k] = dict(visible=int((lab4[sl] == i).sum()), box=[int(q.shape[1]), int(q.shape[0])])
        if l3.visible and all(p.visible for p in parents3(l3)):
            qf = q.astype(np.float32) / 255.0
            dst = comp[Y0 + qy0:Y0 + qy1, X0 + qx0:X0 + qx1]
            a = qf[..., 3:4]
            oa = a + dst[..., 3:4] * (1 - a)
            dst[..., :3] = (qf[..., :3] * a + dst[..., :3] * dst[..., 3:4] * (1 - a)) / np.maximum(oa, 1e-6)
            dst[..., 3:4] = oa
        print(f"{ko:14s} {q.shape[1]}x{q.shape[0]}", flush=True)

    def parents3(l):
        p = l.parent
        while p is not None and hasattr(p, "kind") and p.kind == "group":
            yield p
            p = p.parent

    def walk(node3, parent):
        for l3 in node3:                       # bottom -> top, as psd-tools appends on top
            if l3.kind == "group":
                g = Group.new(parent, l3._record.name)
                name(g, l3.name, l3._record.name)
                g.visible = l3.visible
                walk(l3, g)
            else:
                add_pixel(l3, parent)

    walk(psd3, psd)
    del psd3

    # ------------------------------------------------------------ composite QA
    ref = cut4.astype(np.float32) / 255.0
    m = ref[..., 3] > 0.5
    qa = dict(rgb_max_err_255=float(np.abs(comp[..., :3] - ref[..., :3]).max(2)[m].max() * 255),
              alpha_max_err_255=float(np.abs(comp[..., 3] - ref[..., 3]).max() * 255),
              unassigned_px=int(((A4 > 0) & (lab4 == 0)).sum()))
    del comp, ref
    print("QA", qa, flush=True)

    psd.background_color = None
    psd._merged_alpha = True
    psd._record.image_data.compression = Compression.RLE
    psd_path = os.path.join(out_dir, f"Amane_Lua_Live2D_parts_{tag}.psd")
    psd.save(psd_path)
    print("saved", psd_path, os.path.getsize(psd_path) / 1e6, "MB", flush=True)
    json.dump(dict(qa=qa, canvas=[CW4, CH4], figure=[Wf, Hf], layers=report),
              open(os.path.join(out_dir, "qa_report.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
