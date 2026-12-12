#!/usr/bin/env bash
# Runs the whole prompt (prompt/Amane_Lua_PSD_parts_prompt.md) end to end.
# Needs: python3, numpy, opencv-python-headless, pillow, onnxruntime, scipy, scikit-image, psd-tools
# and the models from scripts/download_models.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=source/01_original_960x1280.jpg
TAG=${TAG:-v3}
OUT=${OUT:-output/$TAG}
WORK=${WORK:-work}            # intermediate SAM masks / label map (gitignored)
mkdir -p "$OUT" "$WORK/masks" "$WORK/parts"
UP=$OUT/Amane_Lua_upscale_3x_2880x3840.png
CUT=$OUT/Amane_Lua_cutout_3120x4080.png

python3 scripts/upscale_cugan.py models/cugan-pro-cons-3x.onnx 3 "$SRC" "$UP"          # step 1
python3 scripts/sam_jobs.py "$UP" "$WORK/masks"                                          # step 3a (SAM)
python3 scripts/parts_masks.py --sheer-only "$WORK/masks" "$WORK/sheer.png"              # sheer garments
python3 scripts/cutout.py "$UP" models/isnetis.onnx "$CUT" --sheer "$WORK/sheer.png"     # step 2
python3 scripts/parts_masks.py "$UP" "$CUT" "$WORK/masks" "$WORK/parts"                 # step 3b (labels)
cp "$WORK/parts/labels.png" "$OUT/parts_label_map.png"
cp "$WORK/parts/labels.json" "$OUT/parts_label_map.json"
cp "$WORK/parts/behind.png" "$OUT/parts_hair_behind_sheer.png"
python3 scripts/build_psd.py "$UP" "$CUT" "$WORK/parts" "$OUT" "$TAG"                    # steps 3-5
python3 scripts/qa_psd.py "$OUT/Amane_Lua_Live2D_parts_$TAG.psd" "$CUT" "$OUT"          # step 6
