# VRM check (three.js + @pixiv/three-vrm)

Loads a VRM in headless Chromium with the reference runtime (three.js 0.187, @pixiv/three-vrm 3.6.1) and renders
six poses through the humanoid's normalized bones: T-pose, arms down, 3/4 with a head turn, back, a wave with a
head tilt, and a raised knee. `info.json` lists the meta, the humanoid bones three-vrm found, the materials
(MToon + outline) and the bounds.

```bash
mkdir -p /tmp/vrmcheck && cd /tmp/vrmcheck
npm install three@0.187.0 @pixiv/three-vrm@3.6.1
ln -s /path/to/scripts/vrm_check/viewer.html . && ln -s /path/to/output/3d/Amane_Lua.vrm .
python3 -m http.server 8766 --bind 127.0.0.1 &
node /path/to/scripts/vrm_check/shoot.js /Amane_Lua.vrm out 8766   # playwright with Chromium
```

The file itself was also checked with the Khronos glTF Validator (`npm install gltf-validator`): 0 errors,
0 warnings (the VRM extensions are reported as unknown to the validator).
