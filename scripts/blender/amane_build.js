// Mesh clean-up and texture bakes for the Amane Lua 3D model (Baku
// Psychoscript module).  Input: the CharacterGen mesh (OBJ, Z up, vertex
// colours).  Every step is plain Blender (operators, modifiers); the only
// direct vertex edits are the cheek-pit flattening and the colour lift, both
// on small, measured regions.
import bpy from 'bpy';
const D = bpy.data, C = bpy.context;
const HEIGHT = 1.58;  // metres

function activate(ob) {
  bpy.ops.object.select_all({action: 'DESELECT'});
  ob.select_set(true); C.view_layer.objects.active = ob;
}
function apply(ob, mod) { activate(ob); bpy.ops.object.modifier_apply({modifier: mod.name}); }

// Import, scale to 1.58 m with the soles at z = 0.
export function importBase(objPath) {
  bpy.ops.wm.obj_import({filepath: objPath, forward_axis: 'Y', up_axis: 'Z'});
  const ob = C.selected_objects[0];
  ob.name = 'Amane_Base';
  const s = HEIGHT / ob.dimensions[2];
  ob.scale = [s, s, s];
  activate(ob);
  bpy.ops.object.transform_apply({location: false, rotation: true, scale: true});
  let zmin = 1e9;
  for (const v of ob.data.vertices) zmin = Math.min(zmin, v.co[2]);
  ob.location = [0, 0, -zmin];
  bpy.ops.object.transform_apply({location: true, rotation: false, scale: false});
  const w = D.worlds.new('W'); C.scene.world = w; w.use_nodes = true;
  w.node_tree.nodes.get('Background').inputs.get('Color').default_value = [0.93, 0.92, 0.96, 1];
  const sun = D.lights.new('Key', 'SUN'); sun.energy = 2.5;
  const so = D.objects.new('Key', sun); C.scene.collection.objects.link(so);
  so.rotation_euler = [0.9, 0.2, -0.5];
  C.scene.render.engine = 'CYCLES';
  C.scene.view_settings.view_transform = 'Standard';
  return ob;
}

// The AI mesh has a mouth cavity (about 7 cm wide, 12 cm deep) and a pit in
// the left cheek; the face texture comes from the flat illustration, so the
// face is filled and smoothed into one surface.  The untouched mesh is kept
// as Amane_ColorSrc for the vertex colours.
export async function cleanFace(base) {
  const src = base.copy(); src.data = base.data.copy(); src.name = 'Amane_ColorSrc';
  C.scene.collection.objects.link(src);
  src.hide_render = true; src.hide_viewport = true;
  bpy.ops.mesh.primitive_uv_sphere_add({segments: 48, ring_count: 24, radius: 1, location: [-0.006, -0.066, 1.337]});
  const fill = C.active_object; fill.name = 'FaceFill'; fill.scale = [0.058, 0.05, 0.03];
  bpy.ops.object.transform_apply({location: false, rotation: false, scale: true});
  bpy.ops.object.select_all({action: 'DESELECT'});
  fill.select_set(true); base.select_set(true); C.view_layer.objects.active = base;
  bpy.ops.object.join({});
  const rm = base.modifiers.new('Remesh', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = 0.003; rm.adaptivity = 0.0;
  apply(base, rm);
  await ba.mesh.sculpt_strokes({object: base.name, space: 'world', strokes: [
    {op: 'smooth', at: [0, -0.115, 1.37], radius: 0.075, strength: 0.6, preserve_volume: true},
    {op: 'smooth', at: [0, -0.105, 1.33], radius: 0.05, strength: 0.6, preserve_volume: true},
    {op: 'smooth', at: [0, -0.115, 1.37], radius: 0.06, strength: 0.5, preserve_volume: true}]});
  const dec = base.modifiers.new('Decimate', 'DECIMATE');
  dec.ratio = 90000 / base.data.polygons.length; dec.use_collapse_triangulate = true;
  apply(base, dec);
  if (base.data.color_attributes.length === 0) base.data.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT');
  const dt = base.modifiers.new('ColorBack', 'DATA_TRANSFER');
  dt.object = src; dt.use_vert_data = true; dt.data_types_verts = ['COLOR_VERTEX'];
  dt.vert_mapping = 'POLYINTERP_NEAREST';
  dt.layers_vcol_vert_select_src = 'ALL'; dt.layers_vcol_vert_select_dst = 'NAME';
  apply(base, dt);
  activate(base); bpy.ops.object.shade_smooth({});
  // face zone: feathered ellipse in front of the face, smoothed hard
  const fz = base.vertex_groups.new('FaceZone');
  for (const v of base.data.vertices) {
    const [x, y, z] = v.co;
    if (y > -0.06) continue;
    const d = Math.hypot(x / 0.075, (z - 1.355) / 0.085);
    if (d < 1) fz.add([v.index], d < 0.6 ? 1 : 0.5 * (1 + Math.cos(Math.PI * (d - 0.6) / 0.4)), 'REPLACE');
  }
  const sm = base.modifiers.new('FaceSmooth', 'SMOOTH'); sm.factor = 0.9; sm.iterations = 40; sm.vertex_group = 'FaceZone';
  apply(base, sm);
  // cheek pit at (0.045, 1.35): bring it out to the surrounding face depth, then smooth
  const me = base.data;
  for (const v of me.vertices) {
    const [x, y, z] = v.co;
    if (x < 0.022 || x > 0.07 || z < 1.325 || z > 1.375 || y < -0.104 || y > 0.0) continue;
    v.co = [x, -0.106, z];
  }
  me.update();
  const pz = base.vertex_groups.new('PitZone');
  for (const v of me.vertices) {
    const [x, y, z] = v.co;
    if (y > -0.06) continue;
    const d = Math.hypot((x - 0.045) / 0.04, (z - 1.35) / 0.04);
    if (d < 1) pz.add([v.index], d < 0.5 ? 1 : 0.5 * (1 + Math.cos(Math.PI * (d - 0.5) / 0.5)), 'REPLACE');
  }
  const ps = base.modifiers.new('PitSmooth', 'SMOOTH'); ps.factor = 0.9; ps.iterations = 30; ps.vertex_group = 'PitZone';
  apply(base, ps);
  return {faces: base.data.polygons.length, verts: base.data.vertices.length};
}

// CharacterGen's camera matrices have det -1, so its mesh is the mirror image
// of the character (the hair bow lands on the wrong side): mirror X back.
export function mirrorX(names = ['Amane_Base', 'Amane_ColorSrc']) {
  for (const name of names) {
    const ob = D.objects.get(name);
    const hidden = ob.hide_viewport; ob.hide_viewport = false;
    activate(ob);
    ob.scale = [-1, 1, 1];
    bpy.ops.object.transform_apply({location: false, rotation: false, scale: true});
    bpy.ops.object.mode_set({mode: 'EDIT'});
    bpy.ops.mesh.select_all({action: 'SELECT'});
    bpy.ops.mesh.normals_make_consistent({inside: false});
    bpy.ops.object.mode_set({mode: 'OBJECT'});
    ob.hide_viewport = hidden;
  }
}

// 70k faces for VRM, then UVs: the head (above the neck) is scaled 2.5x
// about its centre while unwrapping, so the face gets a large island.
export function decimateAndUnwrap(base, faces = 70000) {
  const dec = base.modifiers.new('Decimate', 'DECIMATE'); dec.ratio = faces / base.data.polygons.length;
  apply(base, dec);
  const me = base.data, HC = [0, -0.03, 1.40], S = 2.5, ZCUT = 1.255;
  const orig = new Map();
  for (const v of me.vertices) if (v.co[2] > ZCUT) {
    orig.set(v.index, [...v.co]);
    v.co = [0, 1, 2].map(i => HC[i] + (v.co[i] - HC[i]) * S);
  }
  me.update();
  activate(base);
  bpy.ops.object.mode_set({mode: 'EDIT'});
  bpy.ops.mesh.select_all({action: 'SELECT'});
  bpy.ops.uv.smart_project({angle_limit: 1.4, island_margin: 0.0015, area_weight: 0.0, scale_to_bounds: false});
  bpy.ops.uv.pack_islands({margin: 0.0015, rotate: true});
  bpy.ops.object.mode_set({mode: 'OBJECT'});
  for (const [i, co] of orig) me.vertices[i].co = co;
  me.update();
  let mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (const v of me.vertices) for (let i = 0; i < 3; i++) { mn[i] = Math.min(mn[i], v.co[i]); mx[i] = Math.max(mx[i], v.co[i]); }
  return {faces: me.polygons.length, verts: me.vertices.length, min: mn, max: mx};
}

// The ahoge on top of the head has dark grey vertex colours (no view sees it
// head-on): lift them to the hair colour and blend the border.
export function liftHeadTop(base) {
  const me = base.data, ca = me.color_attributes.get('Color'), n = me.vertices.length;
  const cols = new Float32Array(n * 4); ca.data.foreach_get('color', cols);
  const L = i => 0.299 * cols[i * 4] + 0.587 * cols[i * 4 + 1] + 0.114 * cols[i * 4 + 2];
  const ref = [];
  for (const v of me.vertices) if (v.co[2] > 1.40 && L(v.index) > 0.40) ref.push(v.index);
  const med = [0, 1, 2].map(c => { const a = ref.map(i => cols[i * 4 + c]).sort((x, y) => x - y); return a[a.length >> 1]; });
  const dark = new Set();
  for (const v of me.vertices) if (v.co[2] > 1.38 && L(v.index) < 0.38) dark.add(v.index);
  for (const i of dark) { const s = Math.min(1, 0.8 + 0.5 * L(i)); for (let c = 0; c < 3; c++) cols[i * 4 + c] = med[c] * s; }
  const nbrs = Array.from({length: n}, () => []);
  for (const e of me.edges) { const [a, b] = e.vertices; nbrs[a].push(b); nbrs[b].push(a); }
  const zone = new Set(dark); for (const i of dark) for (const k of nbrs[i]) zone.add(k);
  for (let it = 0; it < 6; it++) {
    const upd = [];
    for (const i of zone) {
      const nb = nbrs[i]; if (!nb.length) continue;
      const m = [0, 0, 0]; for (const k of nb) for (let c = 0; c < 3; c++) m[c] += cols[k * 4 + c];
      upd.push([i, m.map((x, c) => 0.5 * cols[i * 4 + c] + 0.5 * x / nb.length)]);
    }
    for (const [i, m] of upd) for (let c = 0; c < 3; c++) cols[i * 4 + c] = m[c];
  }
  ca.data.foreach_set('color', cols); me.update();
  return {dark: dark.size, hair: med};
}

// Emission bake of a shader colour into the UV map (outline hull off).
async function bakeEmit(base, name, size, build, path, nonColor = false, margin = 16) {
  const mat = D.materials.new(name); mat.use_nodes = true;
  const nt = mat.node_tree; nt.nodes.clear();
  const out = nt.nodes.new('ShaderNodeOutputMaterial'), em = nt.nodes.new('ShaderNodeEmission');
  nt.links.new(build(nt), em.inputs.get('Color'));
  nt.links.new(em.outputs.get('Emission'), out.inputs.get('Surface'));
  const img = D.images.new(name, size, size, {alpha: false});
  if (nonColor) img.colorspace_settings.name = 'Non-Color';
  const tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = img; nt.nodes.active = tn;
  const outl = base.modifiers.get('Outline'); if (outl) { outl.show_render = false; outl.show_viewport = false; }
  const keep = [...base.data.materials].map(m => m);
  if (keep.length === 0) base.data.materials.append(mat);
  for (let i = 0; i < base.data.materials.length; i++) base.data.materials[i] = mat;
  activate(base);
  C.scene.render.engine = 'CYCLES'; C.scene.cycles.samples = 1;
  bpy.ops.object.bake({type: 'EMIT', margin});
  if (keep.length === 0) base.data.materials.clear();
  else keep.forEach((m, i) => { base.data.materials[i] = m; });
  if (outl) { outl.show_render = true; outl.show_viewport = true; }
  const r = await ba.image.save({image: name, path});
  D.materials.remove(mat); D.images.remove(img);
  return r;
}

export function bakeVertexColours(base, path, size = 4096) {
  return bakeEmit(base, 'Bake_VCol', size, nt => {
    const vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = 'Color'; return vc.outputs.get('Color');
  }, path, false, 24);
}

// Position map for amane3d_texture.py --pos: R = x + 0.5, G = (y + 0.3) / 0.6, B = z / 1.6.
export function bakePositions(base, path, size = 4096) {
  return bakeEmit(base, 'Bake_Pos', size, nt => {
    const geo = nt.nodes.new('ShaderNodeNewGeometry');
    const sep = nt.nodes.new('ShaderNodeSeparateXYZ'), com = nt.nodes.new('ShaderNodeCombineXYZ');
    nt.links.new(geo.outputs.get('Position'), sep.inputs[0]);
    const mk = (inp, mul, add) => {
      const m = nt.nodes.new('ShaderNodeMath'); m.operation = 'MULTIPLY_ADD';
      m.inputs[1].default_value = mul; m.inputs[2].default_value = add; nt.links.new(inp, m.inputs[0]); return m.outputs[0];
    };
    nt.links.new(mk(sep.outputs.get('X'), 1.0, 0.5), com.inputs.get('X'));
    nt.links.new(mk(sep.outputs.get('Y'), 1 / 0.6, 0.5), com.inputs.get('Y'));
    nt.links.new(mk(sep.outputs.get('Z'), 1 / 1.6, 0.0), com.inputs.get('Z'));
    return com.outputs[0];
  }, path, true);
}
