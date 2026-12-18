#!/bin/bash
# Parts PSD -> PSD2Live rig PSD -> Live2D model (.moc3 runtime set, .cmo3 editor project, VTube Studio files).
#
#   P2L_HOME=/path/to/psd2live bash scripts/run_live2d.sh
#
# P2L_HOME is a PSD2Live 3.15.0 checkout (https://github.com/tsunehimatoi/psd2live) built from source with JDK 25
# (`./gradlew writeRunArgs`, which writes build/run/java and build/run/jvm.args). The rig runs through
# scripts/psd2live/Psd2LiveTuned.java: PSD2Live's own command-line pipeline with the rig tuning values below
# changed (the CLI has no option for them; without them and FIX below the files are byte for byte the CLI's).
# Steps (see prompt/Amane_Lua_Live2D_prompt.md):
#   1. live2d_rig_psd.py   rename layers to PSD2Live's tags, split the open mouth, flatten groups
#   2. live2d_backhair.py  hair texture in place of the flat hidden back-hair fill, bow outline to the bow
#   3. live2d_rig_psd.py   the rig PSD again with step 2's layers
#   4. live2d_jaw.py       chin, neck top, jaw/neck/side-hair outlines and earring pieces for a moving head
#   5. live2d_rig_psd.py   the final rig PSD with step 4's layers
#   6. PSD2Live            auto-rig: deformers, parameters, physics, motions, expressions -> moc3/cmo3, plus the
#                          VTube Studio export of the same model (.vtube.json, icon); between the build and the
#                          export the driver makes the neck's Angle Z keyforms again and deepens the jaw drop
set -euo pipefail
cd "$(dirname "$0")/.."
: "${P2L_HOME:?set P2L_HOME to a built PSD2Live checkout}"
ROOT=$PWD
PARTS=${PARTS:-output/v4/Amane_Lua_Live2D_parts_v4.psd}
WORK=$(realpath -m "${WORK:-work/live2d}")
OUT=$(realpath -m "${OUT:-output/live2d}")
NAME=Amane_Lua_rig
# Body Y down no longer bends the knees inward across each other (kneesIn), sinks the hips less (sink, rise),
# Body X slides the hips less (hipShift), and long hair below the chin follows a head tilt more instead of
# kinking (hairRollHold); PSD2Live's defaults in brackets.
TUNE=(--tune sink=1 --tune rise=0.6 --tune kneesIn=0 --tune kneesInRest=0 --tune hipShift=1 --tune hairRollHold=50)
#     sink 3.5, rise 1.2, kneesIn 35, kneesInRest 10, hipShift 2.5, hairRollHold 80
# The neck turns with the head (Angle Z) above the jaw and bends into the still choker, instead of turning the other
# way over the whole layer, shoulders included (--neck-follow); the chin drops about half the mouth's opening at
# Mouth Open Y 1 instead of 15% (--jaw-scale 3.3: about 20 px instead of 6).
FIX=(--neck-follow --jaw-scale 3.3)
mkdir -p "$WORK" "$OUT"
python3 scripts/live2d_rig_psd.py "$PARTS" "$WORK/${NAME}_base.psd" > "$WORK/rig_base.log"
rm -rf "$WORK/backhair" "$WORK/jaw"
python3 scripts/live2d_backhair.py "$WORK/${NAME}_base.psd" "$WORK/backhair"
python3 scripts/live2d_rig_psd.py "$PARTS" "$WORK/${NAME}_hair.psd" "$WORK/backhair" > "$WORK/rig_hair.log"
python3 scripts/live2d_jaw.py "$WORK/${NAME}_hair.psd" "$WORK/backhair" "$WORK/jaw" | tee "$WORK/jaw.log"
python3 scripts/live2d_rig_psd.py "$PARTS" "$OUT/$NAME.psd" "$WORK/jaw" > "$WORK/rig.log"
rm -rf "$OUT/$NAME" "$WORK/vts"
head -n -1 "$P2L_HOME/build/run/jvm.args" > "$WORK/psd2live.args"     # its class path, without the main class
(cd "$P2L_HOME" && "$(cat build/run/java)" -Djava.awt.headless=true @"$WORK/psd2live.args" \
    "$ROOT/scripts/psd2live/Psd2LiveTuned.java" --input "$OUT/$NAME.psd" --output "$OUT/$NAME" --vts "$WORK/vts" \
    "${TUNE[@]}" "${FIX[@]}") 2>&1 | tee "$WORK/psd2live.log"
cmp "$WORK/vts/$NAME.moc3" "$OUT/$NAME/$NAME.moc3"
cp "$WORK/vts/$NAME.vtube.json" "$WORK/vts/$NAME.icon.png" "$WORK/vts/$NAME.vtube-studio.report.json" "$OUT/$NAME/"
echo "done: $OUT/$NAME"
