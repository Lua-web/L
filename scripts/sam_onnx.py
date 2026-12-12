"""Minimal Segment-Anything (ONNX, ViT-H quant) helper working on image crops.

Encoder input: HxWx3 float32 0..255 with longest side 1024 (normalisation and
padding are inside the exported encoder). Decoder point coordinates are in that
resized frame. Masks come back as logits at the resized size.
"""
import os
import numpy as np
import cv2
import onnxruntime as ort

MODELS = os.environ.get("SAM_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))


class SAM:
    def __init__(self, models_dir: str = MODELS):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(os.path.join(models_dir, "sam_vit_h_4b8939.encoder.quant.onnx"), so,
                                        providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(os.path.join(models_dir, "sam_vit_h_4b8939.decoder.quant.onnx"), so,
                                        providers=["CPUExecutionProvider"])
        self.emb = None

    CANVAS = (684, 1024)  # (h, w) the export was made for (AnyLabeling convention)

    def set_image(self, rgb_u8: np.ndarray, box):
        """rgb_u8: full image; box=(x0,y0,x1,y1) crop in full-image pixels."""
        x0, y0, x1, y1 = box
        crop = rgb_u8[y0:y1, x0:x1]
        h, w = crop.shape[:2]
        ch, cw = self.CANVAS
        self.s = min(cw / w, ch / h)
        self.rh, self.rw = int(round(h * self.s)), int(round(w * self.s))
        small = cv2.resize(crop, (self.rw, self.rh), interpolation=cv2.INTER_AREA).astype(np.float32)
        canvas = np.zeros((ch, cw, 3), np.float32)
        canvas[:self.rh, :self.rw] = small
        self.emb = self.enc.run(None, {"input_image": canvas})[0]
        self.box = box
        self.crop_hw = (h, w)

    def predict(self, pos=(), neg=(), bbox=None) -> np.ndarray:
        """Points/box in full-image pixels. Returns float logits at crop resolution."""
        x0, y0 = self.box[:2]
        pts, labs = [], []
        for p in pos:
            pts.append(((p[0] - x0) * self.s, (p[1] - y0) * self.s)); labs.append(1)
        for p in neg:
            pts.append(((p[0] - x0) * self.s, (p[1] - y0) * self.s)); labs.append(0)
        if bbox is not None:
            bx0, by0, bx1, by1 = bbox
            pts.append(((bx0 - x0) * self.s, (by0 - y0) * self.s)); labs.append(2)
            pts.append(((bx1 - x0) * self.s, (by1 - y0) * self.s)); labs.append(3)
        else:
            pts.append((0.0, 0.0)); labs.append(-1)
        coords = np.array(pts, np.float32)[None]
        labels = np.array(labs, np.float32)[None]
        masks, iou, low = self.dec.run(None, {
            "image_embeddings": self.emb,
            "point_coords": coords,
            "point_labels": labels,
            "mask_input": np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array(self.CANVAS, np.float32),
        })
        k = int(np.argmax(iou[0])) if masks.shape[1] > 1 else 0
        logit = masks[0, k][:self.rh, :self.rw]
        h, w = self.crop_hw
        return cv2.resize(logit, (w, h), interpolation=cv2.INTER_LINEAR)
