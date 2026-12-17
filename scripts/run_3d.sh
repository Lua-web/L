#!/bin/bash
# Cutout -> CharacterGen (AI image-to-3D, CPU) -> Blender via Baku (clean-up, projected texture, toon look,
# humanoid rig, T-pose, preview animation) -> .blend, preview video, rigged GLB, VRM 1.0.
#
#   CG_PY=<python with CharacterGen deps> CG=<CharacterGen clone> bash scripts/run_3d.sh
#
# Needs: Baku (`ba`, Blender 5.3) on PATH, models/hf/CharacterGen, models/hf/sd21 (fp16 parts),
# models/isnetis.onnx and models/cugan-v3-cons-4x.onnx (scripts/download_models.sh).
# Steps (see prompt/Amane_Lua_Live2D_3D_prompt.md, part B):
#   1. charactergen_cpu.py views  four A-pose views (right, back, left, front), ~13 min on CPU
#   2. charactergen_cpu.py mesh   LRM mesh with vertex colours (skipped, with 1, when the mesh exists)
#   3. amane_build.js             scale, fill the face cavity, remesh, decimate, mirror, UVs
#   4. amane3d_views.py           projection images (4x upscale, backdrop unmixed, original face) + cameras
#   5. Baku texture.project       4096 projection; vertex-colour and position bakes
#   6. amane3d_texture.py         base-colour map (projection over vertex colours, head fixes)
#   7. amane_rig.js / amane_anim.js / amane_toon.js
#                                 toon material + outline, armature, weights, T-pose rest, animation -> .blend
#   8. Baku render.sequence       preview video (NO_VIDEO=1 skips it)
#   9. glTF export + amane3d_vrm.py  rigged GLB and VRM 1.0 (check with scripts/vrm_check/)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
W=$(realpath -m "${WORK:-work/3d}")
OUT=$(realpath -m "${OUT:-output/3d}")
CUTOUT=$(realpath "${CUTOUT:-output/v4/Amane_Lua_cutout_3120x8160.png}")
S=${BAKU_SESSION:-amane3d}
mkdir -p "$W"/views "$W"/mesh "$W"/tex "$W"/vrm "$OUT"/textures
bas() { ba --session "$S" script --timeout_ms 3600000 --root "$W" --module_paths "$ROOT/scripts/blender" -; }

if [ ! -f "$W/mesh/model-00.obj" ]; then
  : "${CG_PY:?set CG_PY}" "${CG:?set CG}"
  "$CG_PY" scripts/charactergen_cpu.py views --cg "$CG" --weights models/hf/CharacterGen --sd models/hf/sd21 \
    --input "$CUTOUT" --out "$W/views" --steps 40 --seed 2333
  "$CG_PY" scripts/charactergen_cpu.py mesh --cg "$CG" --weights models/hf/CharacterGen --views "$W/views" \
    --out "$W/mesh" --segmenter models/isnetis.onnx
fi

echo "== 3 mesh clean-up"
bas <<EOF
import {importBase, cleanFace, mirrorX, decimateAndUnwrap} from 'amane_build.js';
await ba.session.reset({width: 720, height: 1280, fps: 24});
const base = importBase('$W/mesh/model-00.obj');
const a = await cleanFace(base);
mirrorX();
const b = decimateAndUnwrap(base);
await ba.export.glb({path: '$W/tex/amane_base_uv.glb', objects: ['Amane_Base']});
fs.write('tex/mesh_bounds.json', JSON.stringify({min: b.min, max: b.max}));
return {a, b};
EOF

echo "== 4 projection images"
python3 scripts/amane3d_views.py "$W/views" "$W/mesh" "$CUTOUT" "$W/tex/mesh_bounds.json" \
  models/cugan-v3-cons-4x.onnx "$W/tex/proj"

echo "== 5 projection and bakes"
bas <<EOF
import {liftHeadTop, bakeVertexColours, bakePositions} from 'amane_build.js';
const r = await ba.texture.project({mesh: 'tex/amane_base_uv.glb', views: 'tex/proj/cameras.json', out: 'tex/proj4k', size: 4096, gutter: 16});
const base = D.objects.get('Amane_Base');
const lift = liftHeadTop(base);
await bakeVertexColours(base, '$W/tex/vcol_bake_4k.png');
await bakePositions(base, '$W/tex/pos_bake_4k.png');
return {coverage: r.coverage_pct, seam: r.seam_mae, lift};
EOF

echo "== 6 base-colour map"
python3 scripts/amane3d_texture.py "$W/tex/proj4k/albedo.png" "$W/tex/vcol_bake_4k.png" \
  "$OUT/textures/Amane_Lua_basecolor_4k.png" --pos "$W/tex/pos_bake_4k.png" --jpeg "$W/tex/Amane_Lua_basecolor_4k.jpg"

echo "== 7 look, rig, T-pose, animation"
bas <<EOF
import {toonMaterial, outlineMaterial, addOutline} from 'amane_toon.js';
import {buildArmature, attachArmature, setRolls, skinWeights, poseTPose, applyPoseAsRest} from 'amane_rig.js';
import {animate, cameraRig} from 'amane_anim.js';
const base = D.objects.get('Amane_Base');
const toon = toonMaterial('Amane_Toon', '$OUT/textures/Amane_Lua_basecolor_4k.png');
base.data.materials.clear(); base.data.materials.append(toon); base.data.materials.append(outlineMaterial('Amane_Outline'));
addOutline(base, 0.0025);
const arm = buildArmature();
attachArmature(base, arm);
setRolls(arm);
const w = skinWeights(base, arm, 4);
const tpose = poseTPose(arm);
applyPoseAsRest(arm, base);
const src = D.objects.get('Amane_ColorSrc'); if (src) { const m = src.data; D.objects.remove(src); D.meshes.remove(m); }
animate(arm);
arm.animation_data.action.name = 'Amane_Preview';
cameraRig();
const sc = C.scene;
sc.render.resolution_x = 720; sc.render.resolution_y = 1280; sc.render.resolution_percentage = 100;
sc.cycles.samples = 8; sc.cycles.use_denoising = false;
sc.world.node_tree.nodes.get('Background').inputs.get('Color').default_value = [0.93, 0.92, 0.96, 1];
base.name = 'Amane_Lua';
const img = [...toon.node_tree.nodes].find(n => n.bl_idname === 'ShaderNodeTexImage').image;
img.name = 'Amane_Lua_basecolor_4k'; img.pack();
sc.frame_set(1);
await ba.session.save({path: '$OUT/Amane_Lua.blend'});
return {weights: w, tpose};
EOF

if [ "${NO_VIDEO:-0}" != 1 ]; then
  echo "== 8 preview video"
  ba --session "$S" render.sequence --out_dir "$W/frames" --frame_start 1 --frame_end 276 --chunk_size 12 \
    --samples 8 --device CPU --encode_mp4 "$OUT/Amane_Lua_3d_preview.mp4" --fps 24 > "$W/render.json"
fi

echo "== 9 rigged GLB and VRM"
bas <<EOF
C.scene.frame_set(150);
await ba.render.frame({path: '$W/vrm/thumb_src.png', attach: 'none'});
const arm = D.objects.get('Amane_Armature'), ob = D.objects.get('Amane_Lua');
arm.animation_data_clear(); arm.data.pose_position = 'REST';
for (const b of arm.pose.bones) { b.rotation_mode = 'QUATERNION'; b.rotation_quaternion = [1, 0, 0, 0]; }
const mat = D.materials.new('Amane_Body'); mat.use_nodes = true;
const nt = mat.node_tree, bsdf = [...nt.nodes].find(n => n.bl_idname === 'ShaderNodeBsdfPrincipled');
const tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = D.images.load('$W/tex/Amane_Lua_basecolor_4k.jpg');
nt.links.new(tex.outputs.get('Color'), bsdf.inputs.get('Base Color'));
bsdf.inputs.get('Roughness').default_value = 1.0; bsdf.inputs.get('Metallic').default_value = 0.0;
mat.use_backface_culling = false;
ob.data.materials.clear(); ob.data.materials.append(mat);
ob.modifiers.remove(ob.modifiers.get('Outline'));
for (const a of [...ob.data.color_attributes]) ob.data.color_attributes.remove(a);
for (const g of [...ob.vertex_groups]) if (['FaceZone', 'PitZone'].includes(g.name)) ob.vertex_groups.remove(g);
ob.name = 'Body'; ob.data.name = 'Body';
bpy.ops.object.select_all({action: 'DESELECT'});
arm.select_set(true); ob.select_set(true); C.view_layer.objects.active = arm;
bpy.ops.export_scene.gltf({filepath: '$OUT/Amane_Lua_rigged.glb', export_format: 'GLB', use_selection: true,
  export_apply: false, export_animations: false, export_skins: true, export_morph: false, export_yup: true,
  export_cameras: false, export_lights: false, export_image_format: 'AUTO', export_texcoords: true,
  export_normals: true, export_rest_position_armature: true, export_influence_nb: 4});
return 'ok';
EOF
python3 -c "
from PIL import Image
Image.open('$W/vrm/thumb_src.png').convert('RGB').crop((150, 60, 630, 540)).resize((512, 512), Image.LANCZOS).save('$W/vrm/thumbnail.jpg', quality=92)"
python3 scripts/amane3d_vrm.py "$OUT/Amane_Lua_rigged.glb" "$OUT/Amane_Lua.vrm" --thumbnail "$W/vrm/thumbnail.jpg"
