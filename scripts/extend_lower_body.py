"""Lower body for the bust-only source (step 0 of the full-body prompt).

source/01_original_960x1280.jpg ends at the upper thighs. This draws the rest of the figure below it
at the source's own scale (960 px wide, 2280 rows; 2640 after step 9), following the reference sheets
(garter on the character's right thigh, white frilled ankle socks, pale pumps with a lavender ribbon crossed over the
instep and tied at the ankle and a gold star, long see-through layered train behind the legs). The
legs stand apart, so every lower-body part (thigh / calf / ankle frill / shoe / train) has its own
clean outline.

Stable Diffusion 1.5 anime inpainting model (Sanster/anything-4.0-inpainting, diffusers format),
CPU, DPM++ (Karras) 24 steps, CFG 7:
  1 guide   flat-colour drawing below row 1280: legs from the thigh edges at the bottom row,
            sheer train continued from the source's last rows, socks, ribbons, shoes
  2 draft   inpaint rows >= 1280 at half scale, strength 0.62, seed 12
  3 refine  same at full scale on the upscaled draft, strength 0.40, seed 5
  4 feet    shoes recoloured lavender + toe cap / star / sock / laces drawn in, feet inpainted at
            2x, strength 0.60, seed 22; the flat sock band covered with skin; ankles at 2x,
            strength 0.50, seed 32
  5 seam    rows 1255-1275 cross-fade source -> refine pass, 1276-1284 interpolated (the model left
            a dark line on its mask border), the garter charm's spurious tail painted out
  6 sides   the short outer sheer layers (cut by the source frame) continue into curled hems:
            inpaint at 1.5x, strength 1.0, seed 41, left and right
  7 finish  smooth correction of the generated background to the source's background colour;
            the light rim the model left around the shoes set to background
  8 tidy    the see-through gap on the right side of the train tinted like the left outer panel;
            the border of the feet crop, the glow and the pale rim round the ankles flattened to background
  9 reference the lower body taken from the full-body reference picture
            (source/06_ref_full_body_981x2576.png): placed by the transform that lines its bust up with
            source/01, fitted to the bust's silhouette and to the step-8 thighs at the junction; the
            frame grows to 2640 rows for its longer legs (lower_from_ref.py, which can also run step 9
            alone on a saved 8_tidy.png). Steps 1-8 still give the rows that join the bust to it: the
            curls of the frill, the garter charm and the top of the thighs.

usage: python3 extend_lower_body.py MODEL_DIR SOURCE.jpg OUT.png [WORK_DIR] [REF.png]
"""
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageFilter
from scipy.interpolate import PchipInterpolator

H, W, MY = 2280, 960, 1280            # output size, first generated row
BG_GUIDE = (199, 201, 239)
N_BODY = ("lowres, bad anatomy, extra legs, extra feet, missing legs, fused legs, deformed, blurry, text, watermark, "
          "signature, shadow, floor, ground, nsfw, panties, 3d, realistic, dark")
P_BODY = ("masterpiece, best quality, 1girl, solo, standing, lower body, legs, bare legs, thighs, knees, thigh strap, "
          "white frilled ankle socks, purple ribbon, ribbon-trimmed high heels, purple high heels, see-through skirt, "
          "layered skirt, lavender skirt, gold trim, simple background, light purple background, pastel colors, "
          "soft shading, anime")
P_FEET = ("masterpiece, best quality, 1girl, feet, close-up, standing, white frilled ankle socks, frills, purple ribbon, "
          "ribbon bow at ankle, cross-laced ribbon, lavender high heels, light purple pumps, gold star ornament, "
          "simple background, light purple background, pastel colors, anime")
N_FEET = ("lowres, bad anatomy, extra feet, deformed, blurry, text, watermark, shadow, floor, reflection, black shoes, "
          "dark, 3d, realistic")
P_ANKLE = ("masterpiece, best quality, feet, close-up, bare legs, ankles, white frilled ankle socks, lace frills, "
           "purple ribbon laces, lavender high heels, simple background, light purple background, pastel colors, anime")
N_ANKLE = "lowres, blurry, deformed, text, watermark, 3d, realistic, dark, stockings, thighhighs"
P_SIDE = ("masterpiece, best quality, see-through skirt, layered transparent lavender skirt, sheer fabric, ruffled hem, "
          "wavy hem, gold trim, flowing, simple background, light purple background, pastel colors, anime")
N_SIDE = "lowres, blurry, deformed, text, watermark, 3d, realistic, dark, shadow, floor, bad anatomy, extra legs"


def u8(a):
    """Every intermediate was stored as an 8-bit PNG between the steps; keep that quantisation."""
    return np.clip(a, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 1 guide
def guide(src):
    img = np.zeros((H, W, 3), np.float32)
    img[:] = BG_GUIDE
    img[:MY] = src
    yy, xx = np.mgrid[0:H, 0:W]

    def over(mask, col, a=1.0):
        m = (np.asarray(mask, np.float32) * a)[..., None]
        img[:] = img * (1 - m) + np.asarray(col, np.float32) * m

    # legs: per-row outer / inner edges through control rows (the thigh edges at row 1279)
    ys = [1279, 1400, 1500, 1540, 1600, 1680, 1800, 1900, 1960]
    lo = [335, 350, 360, 361, 368, 364, 378, 389, 391]
    li = [473, 466, 458, 456, 450, 452, 442, 433, 431]
    ro, ri = [953 - v for v in lo], [960 - v for v in li]

    def legmask(o, i):
        fo, fi = PchipInterpolator(ys, o), PchipInterpolator(ys, i)
        m = np.zeros((H, W), np.float32)
        for yv in range(MY, ys[-1] + 1):
            a, b = sorted((float(fo(yv)), float(fi(yv))))
            m[yv] = np.clip(np.minimum(xx[0] - a + 0.5, b - xx[0] + 0.5), 0, 1)
        return m
    legR, legL = legmask(lo, li), legmask(ro, ri)

    # sheer train: columns continue the source's last rows (vertical folds), wavy hem with gold trim
    hx = np.array([0, 60, 140, 230, 330, 420, 476, 530, 620, 720, 820, 900, 960])
    hy = np.array([1560, 1740, 1840, 1760, 1880, 1800, 1860, 1800, 1880, 1760, 1840, 1740, 1560])
    hem = np.interp(np.arange(W), hx, hy) + 10 * np.sin(np.arange(W) / 17.0)
    xl = np.interp(np.arange(MY, H), [MY, 1560], [108, 30])
    xr = np.interp(np.arange(MY, H), [MY, 1560], [852, 930])
    tex = src[1220:1280]
    srcx = np.arange(W).astype(int)
    srcx[300:476] = np.clip(np.arange(300, 476) - 176, 100, 330)
    srcx[476:640] = np.clip(np.arange(476, 640) + 170, 640, 840)
    for yv in range(MY, H):
        row = np.zeros((W, 3), np.float32)
        row[:] = tex[50:60].mean(0)[srcx]
        e1 = 1560 + 30 * np.sin(np.arange(W) / 41.0 + 1.0)            # an inner layer edge
        band = np.clip(1 - np.abs(yv - e1) / 10.0, 0, 1)
        row = row * (1 - 0.45 * band[:, None]) + np.array((236, 232, 255), np.float32) * (0.45 * band[:, None])
        inside = (np.arange(W) >= xl[yv - MY]) & (np.arange(W) <= xr[yv - MY]) & (yv <= hem)
        depth = np.clip((hem - yv) / 120.0, 0, 1)
        col = row * (0.55 + 0.45 * depth[:, None]) + np.array((205, 198, 250), np.float32) * (0.45 - 0.45 * depth[:, None])
        a = inside.astype(np.float32) * np.clip(0.55 + 0.45 * depth, 0, 1)
        img[yv] = img[yv] * (1 - a[:, None]) + col * a[:, None]
        img[yv][inside & (yv > hem - 3)] = (228, 200, 150)

    skin_hi, skin, shade, line = (np.array(c, np.float32) for c in
                                  [(255, 236, 244), (250, 226, 236), (236, 200, 216), (170, 120, 150)])
    for m in (legR, legL):
        d = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        w = np.clip(d / 22.0, 0, 1)
        col = shade[None, None] * (1 - w[..., None]) + skin[None, None] * w[..., None]
        col = col * (1 - (w ** 3)[..., None] * 0.4) + skin_hi * ((w ** 3)[..., None] * 0.4)
        img[:] = img * (1 - m[..., None]) + col * m[..., None]
        over((m > 0.5) & (d < 1.6), line, 0.75)
    for cx in (409, 544):                                          # knee hint
        over((((xx - cx) / 20.0) ** 2 + ((yy - 1535) / 24.0) ** 2) < 1, (238, 206, 220), 0.3)

    def poly(pts):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
        return m > 0

    def foot(cx, dirn):
        tx, ty = cx + dirn * 30, 2190
        shoe = poly([(cx - 25, 1975), (cx + 25, 1975), (cx + 27 + dirn * 8, 2070), (tx + 24, ty - 22), (tx, ty),
                     (tx - 24, ty - 22), (cx - 27 + dirn * 8, 2070)])
        over(shoe, (150, 138, 208))
        over(shoe & (yy > ty - 60), (120, 108, 186), 0.5)
        over(shoe & (yy < 2085) & (np.abs(xx - cx - dirn * 4) < 15), (248, 228, 238), 0.95)
        heel = poly([(cx - dirn * 18, 2050), (cx - dirn * 30, 2050), (cx - dirn * 27, 2200), (cx - dirn * 21, 2200)])
        over(heel, (128, 116, 192))
        over((np.abs(xx - tx) + np.abs(yy - (ty - 42))) < 10, (238, 208, 130))
        fr = (((xx - cx) / 38.0) ** 2 + ((yy - 1960) / 17.0) ** 2) < 1
        over(fr, (252, 250, 255))
        over(fr & (yy > 1966), (222, 216, 246), 0.6)
        bx = cx + dirn * 30
        for sgn in (-1, 1):
            over((((xx - (bx + sgn * 14)) / 15.0) ** 2 + ((yy - 1958) / 10.0) ** 2) < 1, (176, 164, 238))
        over(((xx - bx) ** 2 + (yy - 1958) ** 2) < 36, (140, 128, 222))
        for k in range(2):
            y0 = 1988 + 28 * k
            cv2.line(img, (cx - 20, y0), (cx + 20, y0 + 22), (172, 160, 236), 4, cv2.LINE_AA)
            cv2.line(img, (cx + 20, y0), (cx - 20, y0 + 22), (172, 160, 236), 4, cv2.LINE_AA)
    foot(411, -1)
    foot(543, +1)
    img[:MY] = src
    return u8(img)


# ------------------------------------------------------------------ diffusion
class Inpainter:
    def __init__(self, model_dir):
        import torch
        from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
        torch.set_num_threads(4)
        self.torch = torch
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(model_dir, torch_dtype=torch.float32,
                                                                   safety_checker=None, requires_safety_checker=False)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config,
                                                                      use_karras_sigmas=True)

    def __call__(self, image, mask, w, h, prompt, neg, strength, seed):
        return self.pipe(prompt=prompt, negative_prompt=neg, image=image, mask_image=mask, height=h, width=w,
                         strength=strength, num_inference_steps=24, guidance_scale=7.0,
                         generator=self.torch.Generator().manual_seed(seed)).images[0]


def body_pass(sd, full_u8, scale, strength, seed):
    """Inpaint rows >= MY on the crop rows 872..2280 at `scale`; returns the model output (crop size / scale)."""
    Y0 = 872
    g = Image.fromarray(full_u8).crop((0, Y0, W, H))
    w, h = int(W * scale) // 8 * 8, int((H - Y0) * scale) // 8 * 8
    m = np.zeros((H - Y0, W), np.uint8)
    m[MY - Y0:] = 255
    return sd(g.resize((w, h), Image.LANCZOS), Image.fromarray(m).resize((w, h), Image.NEAREST), w, h,
              P_BODY, N_BODY, strength, seed)


def feet_guide(full_u8):
    im = full_u8.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    lum = (R * 0.3 + G * 0.59 + B * 0.11) / 255
    dist = np.linalg.norm(im - np.array(BG_GUIDE, np.float32), axis=2) / 255
    box = (xx >= 300) & (xx < 660) & (yy >= 1990)
    shoe = box & (dist > 0.12) & ~((R - B > 0) & (R > 200))
    shoe = cv2.morphologyEx(shoe.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    t = np.clip((lum - 0.2) / 0.6, 0, 1)[..., None]
    rec = np.array((112, 100, 186), np.float32) * (1 - t) + np.array((222, 218, 252), np.float32) * t
    im[shoe] = rec[shoe] * 0.85 + im[shoe] * 0.15

    def over(m, col, a=1.0):
        m = (np.asarray(m, np.float32) * a)[..., None]
        im[:] = im * (1 - m) + np.asarray(col, np.float32) * m
    for cx, dirn in ((412, -1), (543, 1)):
        over(shoe & (yy > 2120) & (np.abs(xx - cx - dirn * 2) < 60), (120, 108, 192), 0.55)      # toe cap
        over((np.abs(xx - cx) * 1.0 + np.abs(yy - 2138) * 1.3) < 9, (240, 212, 136))            # star
        band = (np.abs(xx - cx) < 34) & (yy > 1996) & (yy < 2026 + 4 * np.sin((xx - cx) / 3.5))  # sock
        over(band, (252, 250, 255))
        over(band & (yy > 2014), (224, 218, 246), 0.5)
        for k in range(2):                                                                     # laces
            ya = 2034 + 24 * k
            cv2.line(im, (cx - 18, ya), (cx + 18, ya + 20), (176, 164, 238), 4, cv2.LINE_AA)
            cv2.line(im, (cx + 18, ya), (cx - 18, ya + 20), (176, 164, 238), 4, cv2.LINE_AA)
    return u8(im)


def cover_sock_band(ft):
    """The feet pass kept the guide's flat white sock band above its own frill: extend the leg over it."""
    a = np.asarray(ft.convert("RGB")).astype(np.float32)
    lum, sat = a.mean(2) / 255, (a.max(2) - a.min(2)) / 255
    for xa, xb in ((150, 300), (415, 560)):
        sub = (lum[200:300, xa:xb] > 0.93) & (sat[200:300, xa:xb] < 0.08)
        rows = np.nonzero(sub.mean(1) > 0.6)[0] + 200
        cols = np.nonzero(sub.any(0))[0] + xa
        r0, r1, c0, c1 = rows.min() - 2, rows.max() + 1, cols.min() - 2, cols.max() + 3
        a[r0:r1 + 1, c0:c1] = a[r0 - 1, c0:c1].copy()
    return Image.fromarray(a.astype(np.uint8))


def side_pass(sd, full_u8, box, mbox, seed):
    x0, y0, x1, y1 = box
    full = Image.fromarray(full_u8)
    w, h = int((x1 - x0) * 1.5) // 8 * 8, int((y1 - y0) * 1.5) // 8 * 8
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    a, b, c, d = mbox
    m[b - y0:d - y0, a - x0:c - x0] = 255
    r = sd(full.crop(box).resize((w, h), Image.LANCZOS), Image.fromarray(m).resize((w, h), Image.NEAREST), w, h,
           P_SIDE, N_SIDE, 1.0, seed).resize((x1 - x0, y1 - y0), Image.LANCZOS)
    fm = Image.fromarray(m).filter(ImageFilter.GaussianBlur(3))
    out = full.copy()
    out.paste(r, (x0, y0), fm.point(lambda v: min(255, v * 2)))
    return np.asarray(out)


# ------------------------------------------------------------------ 8 tidy
GAP_SEED, GAP_BOX = (750, 1500), (690, 1280, 800, 1800)      # right side of the train
GAP_TINT = (np.array((-4.4, -9.1, 6.7)), np.array((1.7, -2.3, 10.1)))   # left outer panel: inner, edge side
FEET_BOX = (290, 1970, 672, 2280)                            # the 2x feet crop of step 4, with its border


def tidy(img):
    """img: the step-7 frame as saved (uint8). Two things found when the frame was cut out and checked
    on a dark backdrop and at x8 contrast:
    - right side of the train: the model left the outer sheer panel fully see-through between the main
      panel and its folded edge (a ~20 px gap of exact background colour, rows 1320-1753, closed by the
      ruffle above and the hem below), so with the background cut away the edge hung as a loose strip.
      The gap gets the faint tint the matching outer panel on the left side has (lighter towards the
      edge), and its one-pixel rim half of it.
    - feet: the 2x feet crop pasted in step 4 still shows its border and a light glow round the ankles,
      2-8 levels off the background, and a pale 1-2 px rim outside the ankle outlines. Background-like
      pixels in the box that are more than 2 px from the drawing and connected to the box's outer sides,
      and lighter-than-background pixels next to them above the frills, are set to the background colour.
    """
    out = img.astype(np.float32)
    T = np.array((199, 201, 240), np.float32)
    x0, y0, x1, y1 = GAP_BOX
    box = out[y0:y1, x0:x1]
    bgl = np.abs(box - T).max(2) <= 4
    n, lab = cv2.connectedComponents(bgl.astype(np.uint8), connectivity=4)
    gap = lab == lab[GAP_SEED[1] - y0, GAP_SEED[0] - x0]
    assert 5000 < gap.sum() < 15000 and not (gap[0].any() or gap[-1].any() or gap[:, 0].any() or gap[:, -1].any())
    rim = cv2.dilate(gap.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~gap
    rows = np.where(gap.any(1))[0]
    xl = np.array([np.where(gap[r])[0].min() for r in rows], np.float32)
    xr = np.array([np.where(gap[r])[0].max() for r in rows], np.float32)
    yy, xx = np.mgrid[0:box.shape[0], 0:box.shape[1]]
    ri = np.clip(np.searchsorted(rows, yy), 0, len(rows) - 1)
    t = np.clip((xx - xl[ri]) / np.maximum(xr[ri] - xl[ri], 1), 0, 1)[..., None]
    tint = GAP_TINT[0] * (1 - t) + GAP_TINT[1] * t
    w = (gap * 1.0 + rim * 0.5)[..., None]
    out[y0:y1, x0:x1] = box + tint * w

    x0, y0, x1, y1 = FEET_BOX
    box = out[y0:y1, x0:x1]
    drawn = np.abs(box - T).sum(2) > 40
    near = cv2.dilate(drawn.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    n, lab = cv2.connectedComponents((~near).astype(np.uint8), connectivity=4)
    outside = np.unique(np.concatenate([lab[-1], lab[:, 0], lab[:, -1]]))
    out_m = np.isin(lab, outside[outside > 0])                # not the see-through instep inside the shoes
    box[out_m] = T
    # a pale rim (1-2 px, lighter than the background) outside the ankle outlines: grow from the flattened
    # background through lighter-than-background pixels only (an outline's own anti-aliasing is darker)
    light = ((box - T).mean(2) > 2.5) & ~drawn & ((np.arange(box.shape[0]) + y0) < 2010)[:, None]
    reach = out_m.copy()
    for _ in range(3):
        reach |= cv2.dilate(reach.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & light
    box[reach & light] = T
    out[y0:y1, x0:x1] = box
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def main():
    model_dir, src_path, out_path = sys.argv[1:4]
    work = sys.argv[4] if len(sys.argv) > 4 else None
    save = (lambda n, a: Image.fromarray(a).save(os.path.join(work, n))) if work else (lambda n, a: None)
    if work:
        os.makedirs(work, exist_ok=True)
    src_u8 = np.asarray(Image.open(src_path).convert("RGB"))
    src = src_u8.astype(np.float32)
    sd = Inpainter(model_dir)

    g = guide(src)                                                       # 1
    save("1_guide.png", g)
    draft = body_pass(sd, g, 0.5, 0.62, 12)                              # 2
    base = np.zeros((H, W, 3), np.uint8)
    base[872:] = np.asarray(draft.resize((W, H - 872), Image.LANCZOS))
    base[:MY] = src_u8
    save("2_draft.png", base)
    ref = np.asarray(body_pass(sd, base, 1.0, 0.40, 5))                   # 3
    full = np.zeros((H, W, 3), np.uint8)
    full[872:] = ref
    full[:MY] = src_u8
    save("3_refine.png", full)

    fg = feet_guide(full)                                                # 4
    ft = sd(Image.fromarray(fg).crop((300, 1880, 660, 2280)).resize((720, 800), Image.LANCZOS),
            Image.fromarray(np.pad(np.full((295, 360), 255, np.uint8), ((105, 0), (0, 0)))).resize((720, 800),
                                                                                               Image.NEAREST),
            720, 800, P_FEET, N_FEET, 0.6, 22)
    ft = cover_sock_band(ft)
    m = np.zeros((800, 720), np.uint8)
    m[205:335, 100:620] = 255
    ft = sd(ft, Image.fromarray(m), 720, 800, P_ANKLE, N_ANKLE, 0.5, 32)
    f = full.astype(np.float32)
    small = np.asarray(ft.convert("RGB").resize((360, 400), Image.LANCZOS)).astype(np.float32)
    w = np.clip((np.arange(400) + 1880 - 1978) / 10.0, 0, 1)[:, None, None]
    f[1880:2280, 300:660] = f[1880:2280, 300:660] * (1 - w) + small * w
    f = u8(f).astype(np.float32)
    save("4_feet.png", u8(f))

    refl = ref.astype(np.float32)                                         # 5
    for y in range(1255, 1276):
        wy = (y - 1254) / 21.0
        f[y] = src[y] * (1 - wy) + refl[y - 872] * wy
    for y in range(1276, 1285):
        t = (y - 1275) / 10.0
        f[y] = refl[1275 - 872] * (1 - t) + refl[1285 - 872] * t
    xa, xb = 393, 417
    for y in range(1276, 1315):
        t = (np.arange(xa + 1, xb) - xa) / (xb - xa)
        f[y, xa + 1:xb] = f[y, xa][None] * (1 - t[:, None]) + f[y, xb][None] * t[:, None]
    d = u8(f)
    save("5_seam.png", d)

    left = side_pass(sd, d, (0, 1080, 400, 1560), (80, 1268, 330, 1440), 41)            # 6
    right = side_pass(sd, d, (560, 1080, 960, 1560), (630, 1268, 880, 1440), 41)
    e = d.copy()
    e[1080:1560, 0:400] = left[1080:1560, 0:400]
    e[1080:1560, 560:960] = right[1080:1560, 560:960]
    save("6_sides.png", e)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # 7
    from build_psd import propagate
    f = e.astype(np.float32)
    T = np.array((199.6, 201.6, 240.3), np.float32)
    Y0 = 1262
    R = f[Y0:]
    near_bg = np.linalg.norm(R - np.array((203.6, 199.5, 240.3)), axis=2) < 7
    flat = cv2.blur(np.abs(cv2.Laplacian(R.mean(2), cv2.CV_32F)), (5, 5)) < 1.5
    bgl = cv2.erode((near_bg & flat).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    field = cv2.GaussianBlur(propagate(R - T, bgl.astype(np.float32)), (0, 0), 3)
    ramp = np.clip(np.arange(R.shape[0]) / 18.0, 0, 1)[:, None, None]
    f[Y0:] = R - field * ramp
    f = u8(f).astype(np.float32)
    Y1 = 1985
    R = f[Y1:]
    lum = R.mean(2)
    shoe = lum < 175
    near = cv2.dilate(shoe.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(bool)
    halo = near & ~shoe & (lum > T.mean() + 2.5) & (lum < T.mean() + 32) & (R[..., 2] - R[..., 0] > 22)
    R[halo] = T
    f[Y1:] = R
    f = np.clip(f + 0.5, 0, 255).astype(np.uint8)
    save("7_finish.png", f)
    f = tidy(f)                                                          # 8
    save("8_tidy.png", f)
    from lower_from_ref import compose                                   # 9
    ref = sys.argv[5] if len(sys.argv) > 5 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                             "source", "06_ref_full_body_981x2576.png")
    Image.fromarray(compose(f, np.asarray(Image.open(ref).convert("RGBA")), save)).save(out_path)
    print("saved", out_path)


if __name__ == "__main__":
    main()
