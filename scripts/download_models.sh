#!/usr/bin/env bash
# Downloads the ONNX models used by the pipeline into ./models (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
HF=https://huggingface.co
get() { [ -s "models/$2" ] || curl -fL --retry 3 -o "models/$2" "$HF/$1"; }
get skytnt/anime-seg/resolve/main/isnetis.onnx isnetis.onnx
get Hoshino-Yumetsuki/Real-CUGAN-ONNX/resolve/main/weights_pro/pro-conservative-up3x.onnx cugan-pro-cons-3x.onnx
get Hoshino-Yumetsuki/Real-CUGAN-ONNX/resolve/main/weights_v3/up4x-latest-conservative.onnx cugan-v3-cons-4x.onnx   # step 7 (4x detail)
if [ ! -s models/sam_vit_h_4b8939.encoder.quant.onnx ]; then
  get vietanhdev/segment-anything-onnx-models/resolve/main/sam_vit_h_4b8939_quant.zip sam_vit_h_quant.zip
  (cd models && python3 -c "import zipfile; zipfile.ZipFile('sam_vit_h_quant.zip').extractall('.')" && rm sam_vit_h_quant.zip)
fi
ls -la models
