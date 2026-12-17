#!/bin/bash
# Parts PSD -> PSD2Live rig PSD -> Live2D model (.moc3 runtime set, .cmo3 editor project, VTube Studio files).
#
#   P2L=/path/to/psd2live-launcher bash scripts/run_live2d.sh
#
# P2L runs PSD2Live 3.15.0 (https://github.com/tsunehimatoi/psd2live, built from source with JDK 25:
# ./gradlew writeRunArgs, then `java -Djava.awt.headless=true @build/run/jvm.args "$@"` from its folder).
# Steps (see prompt/Amane_Lua_Live2D_3D_prompt.md):
#   1. live2d_rig_psd.py   rename layers to PSD2Live's tags, split the open mouth, flatten groups
#   2. live2d_backhair.py  hair texture in place of the flat hidden back-hair fill, bow outline to the bow
#   3. live2d_rig_psd.py   the rig PSD again with step 2's layers
#   4. PSD2Live            auto-rig: deformers, parameters, physics, motions, expressions -> moc3/cmo3
#   5. PSD2Live export     VTube Studio target: adds .vtube.json and the icon (same moc3)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${P2L:?set P2L to a PSD2Live launcher}"
PARTS=${PARTS:-output/v4/Amane_Lua_Live2D_parts_v4.psd}
WORK=$(realpath -m "${WORK:-work/live2d}")
OUT=$(realpath -m "${OUT:-output/live2d}")
NAME=Amane_Lua_rig
mkdir -p "$WORK" "$OUT"
python3 scripts/live2d_rig_psd.py "$PARTS" "$WORK/${NAME}_base.psd" > "$WORK/rig_base.log"
rm -rf "$WORK/backhair"
python3 scripts/live2d_backhair.py "$WORK/${NAME}_base.psd" "$WORK/backhair"
python3 scripts/live2d_rig_psd.py "$PARTS" "$OUT/$NAME.psd" "$WORK/backhair" > "$WORK/rig.log"
rm -rf "$OUT/$NAME" "$WORK/vts"
"$P2L" --input "$OUT/$NAME.psd" --output "$OUT/$NAME" --lang en | tee "$WORK/psd2live.log"
"$P2L" export "$OUT/$NAME.psd" --target vtube-studio --output "$WORK/vts" | tee "$WORK/psd2live_vts.log"
cmp "$WORK/vts/$NAME.moc3" "$OUT/$NAME/$NAME.moc3"
cp "$WORK/vts/$NAME.vtube.json" "$WORK/vts/$NAME.icon.png" "$WORK/vts/$NAME.vtube-studio.report.json" "$OUT/$NAME/"
echo "done: $OUT/$NAME"
