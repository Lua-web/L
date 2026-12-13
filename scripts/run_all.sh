#!/usr/bin/env bash
# Runs the whole prompt (prompt/Amane_Lua_PSD_parts_prompt.md) end to end for the full-body frame (v4).
# Needs: python3, numpy, opencv-python-headless, pillow, onnxruntime, scipy, scikit-image, psd-tools
# and the models from scripts/download_models.sh.
#
# The bust frame (v3: source/01, 2880x3840 upscale, 3120x4080 cut-out) was reviewed and hand-finished
# over several rounds; its upscale and cut-out in output/v3 are reused as they are for every row above
# the new lower body (upscaled row 3700, cross-fade to 3760). To rebuild v3 itself, check out the
# commit that made it (git log -- output/v3) and run this script there.
# source/05 (the lower body drawn onto source/01) is made by scripts/extend_lower_body.py (step 0).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=source/05_extended_lower_body_960x2640.png
BUST=output/v3
TAG=${TAG:-v4}
OUT=${OUT:-output/$TAG}
WORK=${WORK:-work}            # intermediate SAM masks / label map (gitignored)
mkdir -p "$OUT" "$WORK/masks" "$WORK/parts"
UPB=$BUST/Amane_Lua_upscale_3x_2880x3840.png
CUTB=$BUST/Amane_Lua_cutout_3120x4080.png
UP=$OUT/Amane_Lua_upscale_3x_2880x7920.png
CUT=$OUT/Amane_Lua_cutout_3120x8160.png

# step 1: upscale (two tile grids blended, no tile seams), bust rows kept
python3 scripts/upscale_cugan.py models/cugan-pro-cons-3x.onnx 3 "$SRC" "$WORK/upscale_full.png" --blend-shift
python3 scripts/splice_top.py "$UPB" "$WORK/upscale_full.png" "$UP" 3700 3760
python3 scripts/dering_lower.py "$SRC" "$UP" "$UP" 3760          # light ringing off the lower background
# step 3a: SAM (bust jobs on the bust frame they were made on, lower-body jobs on the full frame)
python3 scripts/sam_jobs.py "$UPB" "$WORK/masks" --bust
python3 scripts/sam_jobs.py "$UP" "$WORK/masks" --lower
python3 scripts/parts_masks.py --sheer-only "$WORK/masks" "$WORK/sheer.png"              # sheer garments
# step 2: cut-out, bust rows kept (canvas rows = upscaled rows + 240)
python3 scripts/cutout.py "$UP" models/isnetis.onnx "$WORK/cutout_full.png" --sheer "$WORK/sheer.png"
python3 scripts/splice_top.py "$CUTB" "$WORK/cutout_full.png" "$CUT" 3940 4000
python3 scripts/touchup.py "$UP" "$CUT" "$CUT"                                         # hand finish of the bust rows
python3 scripts/parts_masks.py "$UP" "$CUT" "$WORK/masks" "$WORK/parts"                 # step 3b (labels)
cp "$WORK/parts/labels.png" "$OUT/parts_label_map.png"
cp "$WORK/parts/labels.json" "$OUT/parts_label_map.json"
cp "$WORK/parts/behind.png" "$OUT/parts_hair_behind_sheer.png"
python3 scripts/build_psd.py "$UP" "$CUT" "$WORK/parts" "$OUT" "$TAG"                    # steps 3-5
python3 scripts/qa_psd.py "$OUT/Amane_Lua_Live2D_parts_$TAG.psd" "$CUT" "$OUT"          # step 6

# step 7: the 4x files (figure 3840x10560, canvas 4160x10880) from the finished 3x frame:
# resampled by 4/3 + the detail band of a native 4x upscale; same layers, composite = 4x cut-out
OUT4=${OUT4:-output/${TAG}_4x}
python3 scripts/upscale_cugan.py models/cugan-v3-cons-4x.onnx 4 "$SRC" "$WORK/upscale4_full.png" --blend-shift
python3 scripts/build_4x.py "$UP" "$CUT" "$WORK/parts" "$OUT/Amane_Lua_Live2D_parts_$TAG.psd" \
    "$WORK/upscale4_full.png" "$OUT4" "${TAG}_4x"
python3 scripts/qa_psd.py "$OUT4/Amane_Lua_Live2D_parts_${TAG}_4x.psd" "$OUT4/Amane_Lua_cutout_4160x10880.png" "$OUT4"
