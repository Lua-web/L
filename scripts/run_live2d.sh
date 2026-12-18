#!/usr/bin/env bash
# Rebuild in an empty directory. Leave the published project and source artwork untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
parts=${PARTS:-output/v4_4x/Amane_Lua_Live2D_parts_v4_4x.psd}
w=${RIG_WORK:-work/rebuild}
if [[ $(head -c 4 "$parts") != '8BPS' ]]; then
    echo "Materialize the v4_4x PSD with git lfs pull or set PARTS to the full file." >&2
    exit 1
fi
if [[ -e "$w" ]]; then
    echo "Choose a new RIG_WORK directory to preserve prior work: $w" >&2
    exit 1
fi
export OPENBLAS_NUM_THREADS=2 RIG_LAYERS_ONLY=1
mkdir -p "$w"
if [[ ${1:-} != planes ]]; then
    : "${P2L_LIB:?set the PSD2Live 3.15.0 lib/app path}" "${P2L_SRC:?set the 3.15.0 source root}"
    cpjar="$P2L_LIB/psd2live-classpath.jar"
    test -f "$cpjar"
    bash scripts/psd2live/atlas4k.sh "$w/build"
    javac -cp "$cpjar" -d "$w/build" scripts/psd2live/Psd2LiveTuned.java
fi
rig() { python3 scripts/live2d_rig_psd.py "$parts" "$@"; }
rig "$w/root.psd"
python3 scripts/live2d_backhair.py "$w/root.psd" "$w/bh"
rig "$w/hair.psd" "$w/bh"
python3 scripts/live2d_jaw.py "$w/hair.psd" "$w/bh" "$w/jaw"
rig "$w/Amane_Lua.psd" "$w/jaw"
python3 scripts/rig_planes.py "$w/Amane_Lua.psd" "$w/planes"
node scripts/prepare_runtime.cjs "$w/planes" "$w/jaw" "$w/padded"
rig "$w/Amane_Lua.psd" "$w/padded"
python3 scripts/psd_delivery.py "$w/Amane_Lua.psd" "$w/Amane_Lua_v4_4x_89.psd"
if [[ ${1:-} == planes ]]; then exit 0; fi
java "-Xmx${JAVA_HEAP:-6150m}" -Djava.awt.headless=true -cp "$w/build:$cpjar" Psd2LiveTuned \
    --input "$w/Amane_Lua.psd" --output "$w/live" --vts "$w/vts" \
    --neck-follow --jaw-scale 2.9 --head-strength .62 --body-strength .74 \
    --tune sink=0.62 --tune rise=0.42 --tune kneesIn=0 --tune kneesInRest=0 \
    --tune hipShift=0.6 --tune hairRollHold=24 --tune frontHairSway=7 --tune backHairSway=6 \
    --tune faceArch=2.6 --tune faceLift=1.35 --tune eyeFarShrink=6.2 --tune mouthShift=3.6 \
    --tune eyeTiltStretch=4 --tune armSwingDegrees=2.4 2>&1 | tee "$w/psd2live.log"
cmp "$w/live/Amane_Lua.moc3" "$w/vts/Amane_Lua.moc3"
cmp "$w/live/Amane_Lua.model3.json" "$w/vts/Amane_Lua.model3.json"
diff -qr "$w/live/Amane_Lua.4096" "$w/vts/Amane_Lua.4096"
mkdir -p "$w/Amane_Lua" "$w/Editor"
cp -R "$w"/vts/* "$w/Amane_Lua/"
mv "$w/Amane_Lua/Amane_Lua.vtube-studio.report.json" "$w/"
python3 scripts/vts_profile.py "$w/vts/Amane_Lua.vtube.json" "$w/Amane_Lua/Amane_Lua.vtube.json"
cp "$w/live/Amane_Lua."{cmo3,can3} "$w/Editor/"
echo "Runtime: $w/Amane_Lua    Editor: $w/Editor"
