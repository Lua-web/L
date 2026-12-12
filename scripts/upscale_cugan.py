"""Real-CUGAN (ONNX) tiled upscaler.

usage: python3 upscale_cugan.py MODEL.onnx SCALE INPUT OUTPUT [--alpha 1.0] [--tile 256]
"""
import argparse
import numpy as np
import onnxruntime as ort
from PIL import Image


def upscale(img: np.ndarray, model_path: str, scale: int, tile: int = 256, pad: int = 16,
            alpha: float = 1.0) -> np.ndarray:
    """img: HxWx3 float32 in [0,1]. Returns (H*scale)x(W*scale)x3 float32."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    H, W, _ = img.shape
    # reflect-pad the whole image so every tile has context
    src = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    out = np.zeros((H * scale, W * scale, 3), np.float32)
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            th, tw = min(tile, H - y), min(tile, W - x)
            patch = src[y:y + th + 2 * pad, x:x + tw + 2 * pad]
            inp = patch.transpose(2, 0, 1)[None].astype(np.float32)
            res = sess.run(None, {"image": inp, "alpha": np.array(alpha, np.float32)})[0][0]
            res = res.transpose(1, 2, 0) / 255.0  # model takes 0..1, returns 0..255
            p = pad * scale
            out[y * scale:(y + th) * scale, x * scale:(x + tw) * scale] = res[p:p + th * scale, p:p + tw * scale]
    return np.clip(out, 0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("scale", type=int)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--tile", type=int, default=256)
    a = ap.parse_args()
    im = np.asarray(Image.open(a.input).convert("RGB"), np.float32) / 255.0
    up = upscale(im, a.model, a.scale, a.tile, alpha=a.alpha)
    Image.fromarray((up * 255 + 0.5).astype(np.uint8)).save(a.output)
    print("saved", a.output, up.shape)
