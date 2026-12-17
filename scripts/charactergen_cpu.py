#!/usr/bin/env python3
"""Run CharacterGen (SIGGRAPH 2024, Apache-2.0) on a CPU-only machine.

CharacterGen turns one image of an anime character into four A-pose views
(2D stage) and then into a textured mesh (3D stage).  The official code needs
CUDA (xformers, nvdiffrast, torch.cuda.amp).  This driver keeps the official
models and sampling steps and changes only what CPU needs:

* weights in bfloat16 with CPU autocast (AMX on recent Xeons),
* attention through torch.nn.functional.scaled_dot_product_attention, so the
  4-view x 6144-token attention never builds the full score matrix,
* checkpoints opened with mmap and weights_only, one model at a time,
* the 3D exporter writes vertex colours (the UV path needs nvdiffrast).

Usage
  charactergen_cpu.py views --cg CG_REPO --weights CG_WEIGHTS --sd SD21_DIR \
      --input CUTOUT.png --out DIR [--steps 40] [--seed 2333]
  charactergen_cpu.py mesh  --cg CG_REPO --weights CG_WEIGHTS --views DIR --out DIR \
      --segmenter isnetis.onnx [--resolution 256]

CG_REPO is a clone of github.com/zjp-shadow/CharacterGen, CG_WEIGHTS the
huggingface repo zjpshadow/CharacterGen, SD21_DIR the Stable Diffusion 2.1
folders tokenizer, text_encoder, vae, unet (config), scheduler (the fp16
safetensors are enough).
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BG_GRAY = 0.5


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def link_fp16(sd):
    """The SD 2.1 mirror ships *.fp16.safetensors; the loaders want plain names."""
    for sub, name in (("unet", "diffusion_pytorch_model"), ("vae", "diffusion_pytorch_model"),
                      ("text_encoder", "model")):
        src = os.path.join(sd, sub, name + ".fp16.safetensors")
        dst = os.path.join(sd, sub, name + ".safetensors")
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(os.path.basename(src), dst)


def sdpa_mv_call(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, num_views=1, multiview_attention=True, **_):
    """MVAttnProcessor.__call__ with scaled_dot_product_attention."""
    from einops import rearrange
    residual = hidden_states
    if attn.spatial_norm is not None:
        hidden_states = attn.spatial_norm(hidden_states, temb)
    input_ndim = hidden_states.ndim
    if input_ndim == 4:
        batch_size, channel, height, width = hidden_states.shape
        hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
    batch_size, sequence_length, _ = (hidden_states.shape if encoder_hidden_states is None
                                      else encoder_hidden_states.shape)
    attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
    if attn.group_norm is not None:
        hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
    query = attn.to_q(hidden_states)
    if encoder_hidden_states is None:
        encoder_hidden_states = hidden_states
    elif attn.norm_cross:
        encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
    key = attn.to_k(encoder_hidden_states)
    value = attn.to_v(encoder_hidden_states)
    if multiview_attention and num_views <= 6:
        key = rearrange(key, "(b t) d c-> b (t d) c", t=num_views).unsqueeze(1).repeat(1, num_views, 1, 1).flatten(0, 1)
        value = rearrange(value, "(b t) d c-> b (t d) c", t=num_views).unsqueeze(1).repeat(1, num_views, 1, 1).flatten(0, 1)
    query = attn.head_to_batch_dim(query).contiguous()
    key = attn.head_to_batch_dim(key).contiguous()
    value = attn.head_to_batch_dim(value).contiguous()
    dtype = query.dtype
    key, value = key.to(dtype), value.to(dtype)
    if attention_mask is not None:
        attention_mask = attention_mask.to(dtype)
    hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                                   scale=attn.scale)
    hidden_states = attn.batch_to_head_dim(hidden_states)
    hidden_states = attn.to_out[0](hidden_states)
    hidden_states = attn.to_out[1](hidden_states)
    if input_ndim == 4:
        hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
    if attn.residual_connection:
        hidden_states = hidden_states + residual
    return hidden_states / attn.rescale_output_factor


def prepare_input(path, out_png):
    """CharacterGen's process_image: crop to alpha, centre in a 2:3 frame, 512x768, grey bg."""
    im = Image.open(path).convert("RGBA")
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a)
    im = im.crop((xs.min(), ys.min(), xs.max(), ys.max()))
    side = max(im.width, im.height)
    frame = Image.new("RGBA", (int(side / 3 * 2), side))
    frame.paste(im, ((frame.width - im.width) // 2, (frame.height - im.height) // 2))
    frame = frame.resize((512, 768), Image.BICUBIC)
    rgba = np.asarray(frame).astype(np.float32) / 255.0
    rgb = rgba[..., :3] * rgba[..., 3:] + BG_GRAY * (1 - rgba[..., 3:])
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out_png)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def load_state(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def run_views(args):
    stage = os.path.join(args.cg, "2D_Stage")
    sys.path.insert(0, stage)
    sys.modules.setdefault("ipdb", types.ModuleType("ipdb"))  # debug-only import upstream
    from omegaconf import OmegaConf
    from transformers import CLIPTokenizer, CLIPTextModel, CLIPVisionModelWithProjection, CLIPImageProcessor
    from diffusers import AutoencoderKL, DDIMScheduler
    from tuneavideo.models import transformer_mv2d
    transformer_mv2d.MVAttnProcessor.__call__ = sdpa_mv_call
    from tuneavideo.models.unet_mv2d_condition import UNetMV2DConditionModel
    from tuneavideo.models.unet_mv2d_ref import UNetMV2DRefModel
    from tuneavideo.pipelines.pipeline_tuneavideo import TuneAVideoPipeline

    torch.set_num_threads(args.threads or os.cpu_count())
    cfg = OmegaConf.load(os.path.join(stage, "configs", "infer.yaml"))
    kw = OmegaConf.to_container(cfg.unet_from_pretrained_kwargs)
    dt = torch.bfloat16
    sd = os.path.abspath(args.sd)
    link_fp16(sd)
    ckpt = os.path.join(args.weights, "2D_Stage", "models", "checkpoint")
    os.makedirs(args.out, exist_ok=True)

    log("text encoder / image encoder / vae")
    tokenizer = CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(sd, subfolder="text_encoder", torch_dtype=dt)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        os.path.join(args.weights, "2D_Stage", "models", "image_encoder"), torch_dtype=dt)
    vae = AutoencoderKL.from_pretrained(sd, subfolder="vae", torch_dtype=dt)
    unets = []
    for cls, name in ((UNetMV2DConditionModel, "pytorch_model.bin"), (UNetMV2DRefModel, "pytorch_model_2.bin")):
        log(f"{cls.__name__} <- {name}")
        net = cls.from_pretrained_2d(sd, subfolder="unet", local_crossattn=True, **kw)
        state = load_state(os.path.join(ckpt, name))
        net.load_state_dict(state)
        del state
        unets.append(net.to(dt).eval().requires_grad_(False))
    unet, ref_unet = unets
    for m in (text_encoder, image_encoder, vae):
        m.eval().requires_grad_(False)

    scheduler = DDIMScheduler.from_pretrained(sd, subfolder="scheduler")
    pipe = TuneAVideoPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                              ref_unet=ref_unet, feature_extractor=CLIPImageProcessor(),
                              image_encoder=image_encoder, scheduler=scheduler)
    pipe.enable_vae_slicing()

    metas = json.load(open(os.path.join(stage, "material", "pose.json")))
    cams = [torch.tensor(np.array(m[0]).reshape(4, 4).transpose(1, 0)[:3, :4]).reshape(-1) for m in metas]
    camera_matrixs = torch.stack(cams).unsqueeze(0)
    prompt = "high quality, best quality"
    prompt_ids = tokenizer(prompt, max_length=tokenizer.model_max_length, padding="max_length",
                           truncation=True, return_tensors="pt").input_ids[0]
    img = prepare_input(args.input, os.path.join(args.out, "input.png")).unsqueeze(0)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    steps = {"n": 0, "t0": time.time()}

    def cb(i, t, latents):
        steps["n"] = i + 1
        el = time.time() - steps["t0"]
        log(f"step {i + 1}/{args.steps} {el / (i + 1):.1f}s/step")

    log("sampling")
    with torch.inference_mode(), torch.autocast("cpu", dtype=dt):
        out = pipe(prompt=prompt, image=img.to(dt), generator=gen, num_inference_steps=args.steps,
                   camera_matrixs=camera_matrixs.to(dt), prompt_ids=prompt_ids, height=768, width=512,
                   unet_condition_type=cfg.unet_condition_type, pose_guider=None, pose_image=None,
                   use_noise=cfg.use_noise, use_shifted_noise=False, callback=cb,
                   **OmegaConf.to_container(cfg.validation)).videos
    frames = out[0].permute(1, 2, 3, 0).float().numpy()  # f h w c
    names = [os.path.splitext(m[1])[0] for m in metas]
    for k, fr in enumerate(frames):
        Image.fromarray((fr * 255).round().clip(0, 255).astype(np.uint8)).save(
            os.path.join(args.out, f"view{k}.png"))
    json.dump({"poses": names, "steps": args.steps, "seed": args.seed,
               "seconds": round(time.time() - steps["t0"])}, open(os.path.join(args.out, "views.json"), "w"), indent=1)
    log("done")


# ---------------------------------------------------------------- 3D stage --

# The 2D stage writes views in pose.json order (right, back, left, front, as
# the official web UI wires them); the LRM wants meta.json order: back, front,
# right, left.
LRM_ORDER = (1, 3, 0, 2)


class _Stub:
    """Stands in for any non-tensor object pickled into the LRM checkpoint."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Stub()

    def __setstate__(self, state):
        pass

    def __setitem__(self, k, v):
        pass


def _restricted_pickle():
    """A pickle module that rebuilds tensors and plain containers only.

    lrm.ckpt also pickles its training config (omegaconf, lrm classes); those
    become _Stub, so loading it runs no code from the file."""
    import pickle
    safe = {("collections", "OrderedDict"), ("collections", "defaultdict"),
            ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
            ("builtins", "bool"), ("builtins", "int"), ("builtins", "float"), ("builtins", "str"),
            ("__builtin__", "dict"), ("__builtin__", "list"), ("__builtin__", "bool"),
            ("__builtin__", "long"), ("__builtin__", "unicode"), ("__builtin__", "set")}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module in ("torch", "torch._utils") and (name.startswith("_rebuild") or name.endswith("Storage")):
                return super().find_class(module, name)
            if (module, name) in safe:
                return super().find_class(module, name)
            return _Stub

    mod = types.ModuleType("restricted_pickle")
    mod.Unpickler = Unpickler
    mod.load = lambda f, **kw: Unpickler(f, **kw).load()
    mod.__dict__["dump"] = pickle.dump
    return mod


def _cpu_lrm(stage):
    """Import CharacterGen's lrm package without CUDA-only modules."""
    import dataclasses
    import importlib.machinery
    sys.path.insert(0, stage)
    import diffusers.utils.import_utils  # noqa: F401  (decides xformers availability first)
    xf = types.ModuleType("xformers")
    xf.ops = types.ModuleType("xformers.ops")
    nv = types.ModuleType("nvdiffrast")
    nv.torch = types.ModuleType("nvdiffrast.torch")
    nv.torch.RasterizeGLContext = nv.torch.RasterizeCudaContext = _Stub  # only used to render images
    for name, mod in (("xformers", xf), ("xformers.ops", xf.ops), ("nvdiffrast", nv),
                      ("nvdiffrast.torch", nv.torch)):
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules.setdefault(name, mod)
    # Python 3.11+ rejects a dataclass instance as a field default unless it is hashable.
    dc = dataclasses.dataclass

    def dataclass(cls=None, **kw):
        def wrap(c):
            if c.__name__.endswith("LossConfig"):
                kw.setdefault("unsafe_hash", True)
            return dc(c, **kw)
        return wrap if cls is None else wrap(cls)

    dataclasses.dataclass = dataclass
    try:
        import lrm
        import lrm.systems.base  # noqa: F401
        import lrm.systems.multiview_lrm  # noqa: F401
        from lrm.utils import misc
        from lrm.utils.config import load_config
    finally:
        dataclasses.dataclass = dc
    # Mesh() keeps every tet edge as a training extra: 12M tets -> 72M edges
    # through torch.unique, more memory than the machine has.  Export never reads it.
    from lrm.models.isosurface import MarchingTetrahedraHelper
    MarchingTetrahedraHelper.all_edges = property(lambda self: None)
    cpu = lambda: torch.device("cpu")  # noqa: E731
    misc.get_device = cpu
    for name, mod in list(sys.modules.items()):
        if name.startswith("lrm") and getattr(mod, "get_device", None) is not None:
            mod.get_device = cpu
    pickle_mod = _restricted_pickle()
    orig_load = torch.load

    def load(path, *a, **kw):
        if str(path).endswith("lrm.ckpt"):
            return orig_load(path, map_location="cpu", pickle_module=pickle_mod, weights_only=False)
        return orig_load(path, *a, **kw)

    torch.load = load
    return lrm, load_config


def _segment(session, rgb):
    """rm_anime_bg.get_mask (Apache-2.0): isnetis at 1024, letterboxed."""
    import cv2
    img = rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    hi, wi = (1024, int(1024 * w / h)) if h > w else (int(1024 * h / w), 1024)
    ph, pw = 1024 - hi, 1024 - wi
    buf = np.zeros((1024, 1024, 3), np.float32)
    buf[ph // 2:ph // 2 + hi, pw // 2:pw // 2 + wi] = cv2.resize(img, (wi, hi))
    mask = session.run(None, {"img": buf.transpose(2, 0, 1)[None]})[0][0, 0]
    mask = mask[ph // 2:ph // 2 + hi, pw // 2:pw // 2 + wi]
    return cv2.resize(mask, (w, h))


def run_mesh(args):
    import cv2
    import onnxruntime as rt
    stage = os.path.join(args.cg, "3D_Stage")
    torch.set_num_threads(args.threads or os.cpu_count())
    lrm, load_config = _cpu_lrm(stage)
    os.makedirs(args.out, exist_ok=True)

    # web UI: remove the background of each view (alpha 0.2..0.9), keep the
    # character premultiplied on black, pad to a square, 504x504 RGB.
    seg = rt.InferenceSession(args.segmenter, providers=["CPUExecutionProvider"])
    cfg = load_config(os.path.join(stage, "configs", "infer.yaml"), makedirs=False)
    rgb_cond = []
    for k in LRM_ORDER:
        rgb = np.asarray(Image.open(os.path.join(args.views, f"view{k}.png")).convert("RGB"))
        mask = _segment(seg, rgb)
        mask[mask < 0.2] = 0.0
        mask[mask > 0.9] = 1.0
        rgba = np.concatenate([(mask[..., None] * rgb).astype(np.uint8),
                               (mask * 255).astype(np.uint8)[..., None]], axis=2)
        Image.fromarray(rgba).save(os.path.join(args.out, f"cond_view{k}.png"))
        side = max(rgba.shape[:2])
        sq = np.zeros((side, side, 3), np.uint8)
        y0, x0 = (side - rgba.shape[0]) // 2, (side - rgba.shape[1]) // 2
        sq[y0:y0 + rgba.shape[0], x0:x0 + rgba.shape[1]] = rgba[..., :3]
        rgb_cond.append(cv2.resize(sq, (cfg.data.cond_width, cfg.data.cond_height)).astype(np.float32) / 255.0)
    rgb_cond = torch.from_numpy(np.stack(rgb_cond))[None]
    meta = json.load(open(os.path.join(stage, "material", "meta.json")))
    c2w = torch.from_numpy(np.stack([np.array(l["transform_matrix"]) for l in meta["locations"]])).float()[None]

    sc = cfg.system
    sc.weights = os.path.join(args.weights, "3D_Stage", "models", "lrm.ckpt")
    sc.image_tokenizer.pretrained_model_name_or_path = os.path.join(args.weights, "3D_Stage", "models", "base")
    sc.image_tokenizer.enable_memory_efficient_attention = False
    sc.image_tokenizer.enable_gradient_checkpointing = False
    sc.backbone.enable_memory_efficient_attention = False
    sc.backbone.gradient_checkpointing = False
    sc.renderer.tet_dir = os.path.join(stage, "load", "tets")
    sc.renderer.isosurface_resolution = args.resolution
    sc.exporter.output_path = args.out
    sc.exporter.visual = "vertex"
    sc.exporter.save_uv = False
    log("loading LRM")
    system = lrm.find(cfg.system_cls)(sc).eval()
    log("reconstructing")
    with torch.no_grad():
        scene_codes = system({"rgb_cond": rgb_cond, "c2w_cond": c2w})
        outputs = system.exporter(["00"], scene_codes)
    system.set_save_dir(args.out)
    for out in outputs:
        getattr(system, f"save_{out.save_type}")(out.save_name, **out.params)
    log("done")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("views")
    v.add_argument("--cg", required=True)
    v.add_argument("--weights", required=True)
    v.add_argument("--sd", required=True)
    v.add_argument("--input", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--steps", type=int, default=40)
    v.add_argument("--seed", type=int, default=2333)
    v.add_argument("--threads", type=int, default=0)
    m = sub.add_parser("mesh")
    m.add_argument("--cg", required=True)
    m.add_argument("--weights", required=True)
    m.add_argument("--views", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--segmenter", required=True, help="skytnt/anime-seg isnetis.onnx")
    m.add_argument("--resolution", type=int, default=256, help="DMTet grid: 32, 64, 128 or 256")
    m.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "views":
        run_views(args)
    else:
        run_mesh(args)


if __name__ == "__main__":
    main()
