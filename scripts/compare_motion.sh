#!/usr/bin/env bash
# The two sets of 180 source frames are actual Core and Cycles renders.
set -euo pipefail
lua=${1:?directory of Live2D frames}
blend=${2:?directory of Blender frames}
out=${3:?fresh output directory}
mkdir -p "$out"
font=${DEJAVU_DIR:-/usr/share/fonts/truetype/dejavu}
test -f "$lua/lua_0179.png" && test -f "$blend/0179.png" || exit 1
ffmpeg -v error -framerate 30 -i "$lua/lua_%04d.png" -framerate 30 -i "$blend/%04d.png" \
-filter_complex "[0:v][1:v]hstack=inputs=2,pad=1200:784:0:64:0x1a213b,drawbox=x=24:y=22:w=4:h=20:color=0xc3afff:t=fill,drawbox=x=624:y=22:w=4:h=20:color=0x95dbf9:t=fill,drawtext=fontfile=$font/DejaVuSans-Bold.ttf:text='LIVE2D':fontsize=20:fontcolor=white:x=42:y=(64-th)/2,drawtext=fontfile=$font/DejaVuSans.ttf:text='Cubism Core':fontsize=18:fontcolor=0xbfc2eb:x=146:y=(64-th)/2,drawtext=fontfile=$font/DejaVuSans-Bold.ttf:text='BLENDER':fontsize=20:fontcolor=white:x=642:y=(64-th)/2,drawtext=fontfile=$font/DejaVuSans.ttf:text='Cycles':fontsize=18:fontcolor=0xbfc2eb:x=763:y=(64-th)/2,drawtext=fontfile=$font/DejaVuSans.ttf:text='AMANE LUA   /   v4_4x':fontsize=16:fontcolor=0xdedff5:x=w-tw-26:y=(64-th)/2,format=yuv420p" \
-frames:v 180 -c:v libx264 -threads 6 -preset medium -crf 16 -movflags +faststart -an "$out/Amane_Lua_Motion.mp4"
ffmpeg -v error -ss 1.40 -i "$out/Amane_Lua_Motion.mp4" -frames:v 1 -q:v 2 "$out/Amane_Lua.jpg"
