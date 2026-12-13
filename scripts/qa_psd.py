"""Step 6: re-open the saved PSD and run the checklist from the prompt.

usage: python3 qa_psd.py PSD CUTOUT OUT_DIR

Works for the 3x canvas (3120 wide) and the 4x one (4160): crop boxes are given for 3x and scaled.
"""
import json
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage

sys.path.insert(0, os.path.dirname(__file__))
from parts_masks import LAYERS, HAIR_KEYS  # noqa: E402


def comp_layers(psd, hide=(), box=None):
    """Composite of the visible layers (minus `hide`), on the whole canvas or only inside box (x0,y0,x1,y1)."""
    bx0, by0, bx1, by1 = box if box else (0, 0, psd.width, psd.height)
    out = np.zeros((by1 - by0, bx1 - bx0, 4), np.float32)
    leaves = [l for l in psd.descendants() if l.kind == "pixel"]   # bottom -> top
    for l in leaves:
        if not l.visible or l.name in hide or not all(p.visible for p in parents(l)):
            continue
        x0, y0, x1, y1 = l.bbox
        cx0, cy0, cx1, cy1 = max(x0, bx0), max(y0, by0), min(x1, bx1), min(y1, by1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        rgba = np.asarray(l.topil().convert("RGBA"), np.float32)[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] / 255.0
        dst = out[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0]
        a = rgba[..., 3:4]
        oa = a + dst[..., 3:4] * (1 - a)
        dst[..., :3] = (rgba[..., :3] * a + dst[..., :3] * dst[..., 3:4] * (1 - a)) / np.maximum(oa, 1e-6)
        dst[..., 3:4] = oa
    return out


def parents(l):
    p = l.parent
    while p is not None and hasattr(p, "kind") and p.kind == "group":
        yield p
        p = p.parent


def main():
    psd_path, cut_path, out_dir = sys.argv[1:4]
    psd = PSDImage.open(psd_path)
    s = psd.width / 3120.0                 # 1 for the 3x canvas, 4/3 for the 4x one

    def sc(*v):
        return tuple(int(round(t * s)) for t in v)
    cut = np.asarray(Image.open(cut_path), np.float32) / 255.0
    res = {"file": os.path.basename(psd_path), "size_MB": round(os.path.getsize(psd_path) / 1e6, 1),
           "canvas": [psd.width, psd.height], "mode": str(psd.color_mode), "depth": psd.depth}

    # 7. names / order / groups
    leaves = [l for l in psd.descendants() if l.kind == "pixel"][::-1]   # top -> bottom
    names = [l.name for l in leaves]
    expected = [ko for k, ko, en, g in LAYERS if k not in ("arm_none",)] + ["원본_업스케일 (참고)"]
    res["layer_count"] = len(leaves)
    res["groups"] = [g.name for g in psd.descendants() if g.kind == "group"][::-1]
    res["order_matches_prompt"] = names == expected
    res["hidden_layers"] = [l.name for l in leaves if not l.visible]

    # 1. composite of the saved file vs cutout
    comp = comp_layers(psd)
    A = cut[..., 3]
    m = A > 0.5
    e_rgb = np.abs(comp[..., :3] - cut[..., :3]).max(2)
    e_a = np.abs(comp[..., 3] - A)
    res["composite_rgb_max_err_255"] = round(float(e_rgb[m].max() * 255), 3)
    res["composite_alpha_max_err_255"] = round(float(e_a.max() * 255), 3)
    res["pass_composite"] = res["composite_rgb_max_err_255"] <= 2 and res["composite_alpha_max_err_255"] <= 2
    # merged image stored in the file (shown by viewers that do not composite layers)
    merged = np.asarray(psd.topil().convert("RGBA"), np.float32) / 255.0
    res["merged_image_rgb_max_err_255"] = round(float(np.abs(merged[..., :3] - cut[..., :3]).max(2)[m].max() * 255), 3)
    res["merged_image_alpha_max_err_255"] = round(float(np.abs(merged[..., 3] - A).max() * 255), 3)
    res["pass_merged_image"] = res["merged_image_rgb_max_err_255"] <= 2 and res["merged_image_alpha_max_err_255"] <= 2
    # 11. edge residue: pieces cut off from the figure (stray specks / lines in the background)
    n, lab, st, _ = cv2.connectedComponentsWithStats((comp[..., 3] > 0.01).astype(np.uint8), connectivity=8)
    areas = np.sort(st[1:, cv2.CC_STAT_AREA])[::-1]
    res["detached_pieces"] = int(len(areas) - 1)
    res["detached_px"] = int(areas[1:].sum())

    # 6. halo: edge pixels whose colour is still the background lavender
    B = np.array([199, 202, 238]) / 255.0
    edge = (A > 0.05) & (A < 0.95)
    near_bg = np.linalg.norm(cut[..., :3] - B, axis=2) < 0.03
    res["edge_pixels"] = int(edge.sum())
    res["edge_still_bg_coloured_pct"] = round(float((edge & near_bg).sum() / max(edge.sum(), 1) * 100), 2)

    # 4/5. underpaint checks (renders)
    font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 30)
    eye = {"쌍꺼풀_L", "윗속눈썹_L", "아랫속눈썹_L", "하이라이트_L", "눈동자_L", "흰자_L",
           "쌍꺼풀_R", "윗속눈썹_R", "아랫속눈썹_R", "하이라이트_R", "눈동자_R", "흰자_R", "눈썹_L", "눈썹_R"}
    lids = {"쌍꺼풀_L", "윗속눈썹_L", "아랫속눈썹_L", "쌍꺼풀_R", "윗속눈썹_R", "아랫속눈썹_R"}
    front = {ko for k, ko, *_ in LAYERS if k == "ahoge" or k.startswith(("bangs_", "side_"))} | {
        "머리장식_달핀", "머리장식_리본매듭", "머리장식_리본꼬리", "귀걸이_L", "귀걸이_R"}
    x0, y0, x1, y1 = hb = sc(1250, 760, 1990, 1480)   # head crop in canvas coords
    views = [("PSD 합성", comp[y0:y1, x0:x1]), ("앞머리·옆머리 숨김", comp_layers(psd, front, hb)),
             ("눈 파츠 전부 숨김 → 피부 밑칠", comp_layers(psd, eye | front, hb)),
             ("속눈썹만 숨김 → 흰자/눈동자 완성형", comp_layers(psd, lids | front, hb))]
    tiles = []
    for t, c in views:
        bg = np.full(c.shape[:2] + (3,), 0.85, np.float32)
        rgb = c[..., :3] * c[..., 3:4] + bg * (1 - c[..., 3:4])
        tile = Image.fromarray((rgb * 255).astype(np.uint8))
        canvas = Image.new("RGB", (tile.width, tile.height + 50), "white")
        canvas.paste(tile, (0, 50))
        ImageDraw.Draw(canvas).text((8, 8), t, fill=(0, 0, 0), font=font)
        tiles.append(canvas)
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10 * (len(tiles) - 1), tiles[0].height), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 10
    tag = os.path.splitext(os.path.basename(psd_path))[0].split("_parts_")[-1]
    sheet.save(os.path.join(out_dir, f"preview_face_check_{tag}.png"))

    # hair check: garments hidden (hair seen through the sheer sleeves is in the hair
    # layers), and the hair layers alone
    hair = {ko for k, ko, *_ in LAYERS if k in HAIR_KEYS}
    cloth = {ko for k, ko, *_ in LAYERS if k.startswith(("sleeve_", "band_", "cuff_", "ribbontail", "hairbow",
                                                          "moonpin", "skirt_", "frill_", "top", "waistbow",
                                                          "neckbow", "choker", "earring_", "chain_"))}
    allk = {ko for k, ko, *_ in LAYERS} | {"원본_업스케일 (참고)"}
    _, r0, _, r1 = sc(0, 240, 0, 240 + 3300)
    rb = (0, r0, psd.width, r1)
    hv = [("PSD 합성", comp[r0:r1]), ("의상·장식 숨김 (소매 뒤 머리 포함)", comp_layers(psd, cloth, rb)),
          ("머리카락 레이어만", comp_layers(psd, allk - hair, rb))]
    tiles = []
    for t, c in hv:
        bg = np.full(c.shape[:2] + (3,), 0.85, np.float32)
        rgb = c[..., :3] * c[..., 3:4] + bg * (1 - c[..., 3:4])
        tile = Image.fromarray((rgb * 255).astype(np.uint8)).resize((round(c.shape[1] / (4 * s)), round(c.shape[0] / (4 * s))),
                                                                   Image.LANCZOS)
        canvas = Image.new("RGB", (tile.width, tile.height + 50), "white")
        canvas.paste(tile, (0, 50))
        ImageDraw.Draw(canvas).text((8, 8), t, fill=(0, 0, 0), font=font)
        tiles.append(canvas)
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10 * (len(tiles) - 1), tiles[0].height), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 10
    sheet.save(os.path.join(out_dir, f"preview_hair_check_{tag}.png"))

    # edge check: faint veils and specks hide on a light checkerboard -> composite over a dark
    # background; whole figure + 3x zooms of edges with faint wisps (canvas coordinates)
    dark = np.array([0.15, 0.12, 0.2], np.float32)
    rgb = comp[..., :3] * comp[..., 3:4] + dark * (1 - comp[..., 3:4])
    full = Image.fromarray((rgb[sc(240)[0]:] * 255).astype(np.uint8))
    full = full.resize((round(full.width / (4 * s)), round(full.height / (4 * s))), Image.LANCZOS)
    bust = [("오른쪽 머리 끝 잔털", (2180, 1530, 2400, 1680)), ("가닥 사이 틈", (2340, 1780, 2500, 2120)),
            ("머리 다발 끝", (2560, 1940, 2770, 2230)),
            ("왼쪽 컬 안쪽", (220, 2740, 420, 2940)), ("소매 끝·손목 아래", (450, 3460, 680, 3660)),
            ("소매 테두리", (2680, 3230, 2840, 3350))]
    lower = [("가터 별 장식", (1245, 3945, 1440, 4155)), ("뒷자락 오른쪽 위 시작", (2460, 3960, 2730, 4230)),
             ("사슬 끝 별 장식", (705, 5760, 915, 6015)), ("뒷자락 안감이 종아리에 닿는 곳", (1830, 5280, 2130, 5640)),
             ("뒷자락 왼쪽 바깥 끝", (180, 7140, 510, 7530)), ("뒷자락 오른쪽 바깥 끝", (2670, 7170, 3000, 7560)),
             ("발목 프릴·리본", (1065, 6975, 1560, 7230)), ("구두 앞코·플랫폼", (1200, 7515, 1560, 7965))]

    def column(boxes):
        tiles = []
        for t, b in boxes:
            x0, y0, x1, y1 = sc(*b)
            if y1 > rgb.shape[0]:
                continue
            z = Image.fromarray((rgb[y0:y1, x0:x1] * 255).astype(np.uint8))
            if s == 1:
                z = z.resize((z.width * 3 // 2, z.height * 3 // 2), Image.NEAREST)
            else:                          # same tile size as for 3x
                z = z.resize((round(z.width * 1.5 / s), round(z.height * 1.5 / s)), Image.LANCZOS)
            canvas = Image.new("RGB", (z.width, z.height + 50), "white")
            canvas.paste(z, (0, 50))
            ImageDraw.Draw(canvas).text((8, 8), t, fill=(0, 0, 0), font=font)
            tiles.append(canvas)
        if not tiles:
            return None
        col = Image.new("RGB", (max(t.width for t in tiles), sum(t.height + 10 for t in tiles)), "white")
        y = 0
        for t in tiles:
            col.paste(t, (0, y))
            y += t.height + 10
        return col

    cols = [c for c in (column(bust), column(lower)) if c is not None]
    sheet = Image.new("RGB", (full.width + sum(c.width + 10 for c in cols),
                              max([full.height] + [c.height for c in cols])), "white")
    sheet.paste(full, (0, 0))
    x = full.width + 10
    for c in cols:
        sheet.paste(c, (x, 0))
        x += c.width + 10
    sheet.save(os.path.join(out_dir, f"preview_edge_check_{tag}.png"))
    json.dump(res, open(os.path.join(out_dir, "qa_psd_readback.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
