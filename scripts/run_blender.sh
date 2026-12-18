#!/usr/bin/env bash
# Use the original skin/geometry from before its replacement and the v4_4x rig planes.
set -euo pipefail
cd "$(dirname "$0")/.."
export RIG_WORK="${RIG_WORK:-work/rebuild}"
export LUA_3D_WORK="${LUA_3D_WORK:-$RIG_WORK/mesh}"
export LUA_3D_OUT="${LUA_3D_OUT:-$RIG_WORK/3d}"
if [[ ! -s "$RIG_WORK/padded/pad_54.png" ]]; then
    echo 'First run bash scripts/run_live2d.sh planes, or set RIG_WORK to an existing build.' >&2
    exit 1
fi
if [[ -e "$LUA_3D_WORK" || -e "$LUA_3D_OUT" ]]; then
    echo 'Choose fresh directories with LUA_3D_WORK and LUA_3D_OUT.' >&2
    exit 1
fi
mkdir -p "$LUA_3D_WORK"
original=f99bc6991b6851318c4dfeb7754650ecd3aea836
if [[ -n "${BASE_GLB:-}" ]]; then
    cp "$BASE_GLB" "$LUA_3D_WORK/base.glb"
else
    curl -fLsS "https://media.githubusercontent.com/media/Lua-web/L/$original/output/3d/Amane_Lua_rigged.glb" -o "$LUA_3D_WORK/base.glb"
fi
cp output/3d/textures/base.png "$LUA_3D_WORK/base.png"
echo "4438a8bdfbe9ef63e92ee280647db926c9846dbe77a81437bf1d573a9c4240d3  $LUA_3D_WORK/base.glb" | sha256sum --check
echo "d85b64c83e34574746856abe045c5c5dc20e24524f6fb42b6879fb05e6aff337  $LUA_3D_WORK/base.png" | sha256sum --check
node scripts/blender/atlas.cjs
blender -b --python-exit-code 1 -P scripts/blender/amane.py
blender -b "$LUA_3D_OUT/Amane_Lua.blend" --python-exit-code 1 -P scripts/blender/check.py -- pack "$LUA_3D_OUT/Amane_Lua_Packed.blend"
