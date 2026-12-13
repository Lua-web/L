"""Keep the reviewed bust frame on top of a taller full-body result.

The full-body frame (2880x6840 upscale) starts with the same rows as the bust frame (2880x3840)
the earlier rounds were reviewed and hand-finished on. Re-running a whole-image step on the taller
frame shifts a few edge pixels far from the new rows (ISNet sees the whole image; the background
field and the border-connected background seeds are global), so the bust part is taken over as it
was and only the new rows come from the full-body run.

usage: python3 splice_top.py OLD.png NEW.png OUT.png Y0 Y1
  rows < Y0 from OLD, rows >= Y1 from NEW, linear cross-fade in between
  (RGBA images are blended premultiplied)
"""
import sys
import numpy as np
from PIL import Image


def splice(old, new, y0, y1):
    """old, new: float32 HxWxC (0..255); old may be shorter than new but must reach y1."""
    out = new.copy()
    out[:y0] = old[:y0]
    w = np.clip((np.arange(y0, y1) - y0 + 0.5) / (y1 - y0), 0, 1)[:, None, None]
    if new.shape[2] == 4:
        a = old[y0:y1, :, 3:] * (1 - w) + new[y0:y1, :, 3:] * w
        c = old[y0:y1, :, :3] * old[y0:y1, :, 3:] * (1 - w) + new[y0:y1, :, :3] * new[y0:y1, :, 3:] * w
        out[y0:y1, :, :3] = np.where(a > 0, c / np.maximum(a, 1e-6), 0)
        out[y0:y1, :, 3:] = a
    else:
        out[y0:y1] = old[y0:y1] * (1 - w) + new[y0:y1] * w
    return out


if __name__ == "__main__":
    old_p, new_p, out_p, y0, y1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    o, n = Image.open(old_p), Image.open(new_p)
    mode = "RGBA" if n.mode == "RGBA" else "RGB"
    old = np.asarray(o.convert(mode), np.float32)
    new = np.asarray(n.convert(mode), np.float32)
    out = splice(old, new, y0, y1)
    Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), mode).save(out_p)
    print("saved", out_p, out.shape[1], "x", out.shape[0])
