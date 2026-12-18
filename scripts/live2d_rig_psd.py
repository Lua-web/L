"""Rig-ready copy of the parts PSD for PSD2Live's automatic Live2D rigging.

  python3 scripts/live2d_rig_psd.py PARTS_PSD OUT_PSD [UNDERPAINT_DIR]

PSD2Live recognises a part by its layer name (Korean aliases included: 뒷머리, 앞머리, 옆머리, 흰자, 눈동자,
윗속눈썹, 입, 윗니, 혀, 목, 상의, 팔, 손, 소매, 스커트, 허벅지, 종아리, 신발, 머리장식, 귀걸이, 목장식 ...), either the
whole name or an alias followed by "_" / "-" / " ", and the character's side only from a marker at the end of the
name ("_l" / "_r"). The parts PSD keeps the same pixels; here only the names change so that every layer lands on
the right part and side:
  - the side moves to the end ("뒷머리_L_바깥_상" -> "뒷머리_바깥_상_l"; L/R are already the character's own sides),
  - parts whose own word is not an alias get one in front ("아호게" -> "바보털", "초커" -> "목장식_초커",
    "발목리본_L" -> "신발_발목리본_l", "의상프릴_하_앞판" -> "스커트_앞판", ...; "리본" alone would read as headwear),
  - the hidden mouth interior ("입안", one flat-coloured drawing of the open mouth) is split into the open-mouth
    cavity ("벌린 입": the whole shape in the cavity colour), the upper teeth ("윗니") and the tongue ("혀"), with
    soft (anti-aliased) edges, all visible: PSD2Live takes the drawn cavity as the fully open mouth and closes it
    itself, clipping the teeth and tongue to it. The closed mouth line "입" becomes "다문 입" (PSD2Live's
    closed-mouth drawing: shown at rest, handing over to the cavity as the mouth opens),
  - the groups are flattened: PSD2Live builds its own Cubism parts from the tags and would otherwise also make a
    part per PSD group, with an ID taken from the Korean group name, which Cubism IDs do not allow,
  - the hidden reference layer (the whole upscale) is left out,
  - with UNDERPAINT_DIR (written by live2d_backhair.py from a first rig PSD), the back-hair layers listed in its
    index.json take the repainted pixels (hair texture in place of the flat hidden fill).
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Tag

RENAME = {
    "아호게": "바보털",
    "앞머리_중앙": "앞머리_중앙",
    "목리본_보석": "목장식_리본보석",
    "초커": "목장식_초커",
    "커프스_L": "소매_커프스_l", "커프스_R": "소매_커프스_r",
    "소매밴드_L": "소매_밴드_l", "소매밴드_R": "소매_밴드_r",
    "허리리본": "상의_허리리본",
    "의상프릴_상": "상의_프릴",
    "의상프릴_하_앞판": "스커트_앞판",
    "의상프릴_하_옆_L": "스커트_옆_l", "의상프릴_하_옆_R": "스커트_옆_r",
    "의상프릴_하_속_L": "스커트_속_l", "의상프릴_하_속_R": "스커트_속_r",
    "발목리본_L": "신발_발목리본_l", "발목리본_R": "신발_발목리본_r",
    "발목프릴_L": "신발_발목프릴_l", "발목프릴_R": "신발_발목프릴_r",
    "가터_별장식": "다리_가터_별장식", "입": "다문 입",
    "가터": "다리_가터",
    "금사슬_L": "스커트_금사슬_l", "금사슬_R": "스커트_금사슬_r",
}
REFERENCE = "원본_업스케일 (참고)"
MOUTH_INSIDE = "입안"
TEETH = np.array([250, 245, 250])
TONGUE = np.array([232, 140, 153])


def rig_name(name):
    """The PSD2Live name: the table above, else the side marker moved to the end."""
    if name in RENAME:
        return RENAME[name]
    parts = name.split("_")
    side = [p for p in parts if p in ("L", "R")]
    if len(side) == 1:
        rest = [p for p in parts if p not in ("L", "R")]
        # "앞머리_L1" style: the side letter fused with a number
        return "_".join(rest) + "_" + side[0].lower()
    fused = [p for p in parts if len(p) == 2 and p[0] in "LR" and p[1].isdigit()]
    if len(fused) == 1:
        rest = [p if p != fused[0] else p[1] for p in parts]
        return "_".join(rest) + "_" + fused[0][0].lower()
    return name


def set_name(layer, name, ascii_name=None):
    """A Korean layer name: the Unicode name block holds it, the legacy (Mac Roman) name an ASCII stand-in."""
    layer._record.name = ascii_name or (layer._record.name if layer._record.name.isascii() else "layer")
    layer._record.tagged_blocks.set_data(Tag.UNICODE_LAYER_NAME, name)


def soft(mask):
    """A 0/1 mask with an anti-aliased edge (the drawing was flat and aliased)."""
    big = cv2.resize(mask.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    big = cv2.GaussianBlur(big, (0, 0), 2.2)
    big = (np.clip((big - 0.5) * 3 + 0.5, 0, 1))
    return cv2.resize(big, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA)


def split_mouth(layer):
    """(name, RGBA image) for the cavity, upper teeth and tongue of the flat open-mouth drawing."""
    im = np.asarray(layer.topil().convert("RGBA")).astype(np.float32)
    rgb, a = im[..., :3], im[..., 3] > 0
    teeth = a & (np.abs(rgb - TEETH).max(2) < 30)
    tongue = a & (np.abs(rgb - TONGUE).max(2) < 30)
    cav = rgb[a & ~teeth & ~tongue].mean(0)
    out = []
    for name, m, col in (("벌린 입", a, cav), ("윗니", teeth, TEETH), ("혀", tongue, TONGUE)):
        alpha = soft(m)
        img = np.zeros(im.shape, np.uint8)
        img[..., :3] = col
        img[..., 3] = np.round(alpha * 255)
        out.append((name, Image.fromarray(img, "RGBA")))
    return out


def main():
    src, dst = sys.argv[1:3]
    under = sys.argv[3] if len(sys.argv) > 3 else None
    index = json.load(open(os.path.join(under, "index.json"))) if under else {}
    psd = PSDImage.open(src)
    ref = [l for l in psd if l.name == REFERENCE]
    for l in ref:
        psd.remove(l)
    renamed = 0
    for layer in list(psd.descendants()):
        if layer.is_group():
            continue
        if layer.name == MOUTH_INSIDE:
            parent = layer.parent
            idx = list(parent).index(layer)
            top, left = layer.top, layer.left
            pieces = split_mouth(layer)
            parent.remove(layer)
            # painter's order inside the group: listed bottom first in psd-tools, so insert cavity lowest
            for k, (name, img) in enumerate(pieces):
                new = PixelLayer.frompil(img, psd, "mouth", top, left)
                set_name(new, name, ("Mouth_Open", "Mouth_TeethUpper", "Mouth_Tongue")[k])
                parent.insert(idx + k, new)
            continue
        new = rig_name(layer.name)
        if new in index:
            entry = index[new]
            img = Image.open(os.path.join(under, entry["file"])).convert("RGBA")
            parent = layer.parent
            idx = list(parent).index(layer)
            repl = PixelLayer.frompil(img, psd, "hair", entry["top"], entry["left"])
            set_name(repl, new, entry.get("ascii") or "BackHair_" + entry["file"].split(".")[0])
            parent.remove(layer)
            parent.insert(idx, repl)
            renamed += 1
            print("underpaint", new, img.size)
            continue
        if new != layer.name:
            set_name(layer, new)
            renamed += 1
    # Flat layer list: PSD2Live makes a Cubism part from each PSD group and names it from the group's
    # (here Korean) name, which Cubism IDs do not allow; it builds its own parts from the layer tags.
    leaves = [l for l in psd.descendants() if not l.is_group()]
    for group in [l for l in psd if l.is_group()]:
        psd.remove(group)
    for layer in leaves:
        psd.append(layer)
    # Build intermediates are read layer-by-layer, without compositing a 45MP preview.
    if os.environ.get("RIG_LAYERS_ONLY") == "1":
        psd._update_record()
        with open(dst, "wb") as fp:
            psd._record.write(fp)
    else:
        psd.save(dst)
    names = [l.name for l in PSDImage.open(dst).descendants() if not l.is_group()]
    print("saved", dst, "layers", len(names), "renamed", renamed)
    print(" | ".join(names))


if __name__ == "__main__":
    main()
