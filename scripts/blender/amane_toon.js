// Toon look for the Amane Lua 3D model (Baku Psychoscript module).
import bpy from 'bpy';
const D = bpy.data;
// Toon look that renders in Cycles: cel step from N.L on the smooth normal,
// output as emission so the texture colours stay exact.  Outline = inverted hull.
export function toonMaterial(name, imagePath, opts = {}) {
  const L = opts.light ?? [-0.35, -0.75, 0.55];
  const shadow = opts.shadow ?? [0.78, 0.74, 0.92, 1];
  let mat = D.materials.get(name); if (!mat) mat = D.materials.new(name);
  mat.use_nodes = true;
  const nt = mat.node_tree; nt.nodes.clear();
  const n = (t, x, y) => { const k = nt.nodes.new(t); k.location = [x, y]; return k; };
  const out = n('ShaderNodeOutputMaterial', 900, 0);
  const tex = n('ShaderNodeTexImage', -600, 200);
  let img = D.images.get(imagePath.split('/').pop());
  if (!img) img = D.images.load(imagePath);
  tex.image = img; tex.interpolation = 'Linear';
  const geo = n('ShaderNodeNewGeometry', -800, -200);
  const dot = n('ShaderNodeVectorMath', -500, -200); dot.operation = 'DOT_PRODUCT';
  nt.links.new(geo.outputs.get('Normal'), dot.inputs[0]);
  const len = Math.hypot(...L); dot.inputs[1].default_value = L.map(v => v / len);
  const ramp = n('ShaderNodeValToRGB', -300, -200);
  ramp.color_ramp.interpolation = 'CONSTANT';
  ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[0].color = shadow;
  ramp.color_ramp.elements[1].position = 0.12; ramp.color_ramp.elements[1].color = [1, 1, 1, 1];
  const toV = n('ShaderNodeMath', -420, -200); toV.operation = 'MULTIPLY_ADD';
  toV.inputs[1].default_value = 0.5; toV.inputs[2].default_value = 0.5;
  nt.links.new(dot.outputs.get('Value'), toV.inputs[0]);
  nt.links.new(toV.outputs.get('Value'), ramp.inputs.get('Fac'));
  // rim light from the view direction
  const lw = n('ShaderNodeLayerWeight', -300, -450); lw.inputs.get('Blend').default_value = 0.12;
  const rimRamp = n('ShaderNodeValToRGB', -100, -450); rimRamp.color_ramp.interpolation = 'CONSTANT';
  rimRamp.color_ramp.elements[0].position = 0.0; rimRamp.color_ramp.elements[0].color = [0, 0, 0, 1];
  rimRamp.color_ramp.elements[1].position = 0.92; rimRamp.color_ramp.elements[1].color = [0.18, 0.16, 0.22, 1];
  nt.links.new(lw.outputs.get('Fresnel'), rimRamp.inputs.get('Fac'));
  const mul = n('ShaderNodeMix', 100, 100); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY';
  mul.inputs.get('Factor').default_value = 1.0;
  nt.links.new(tex.outputs.get('Color'), mul.inputs.get('A'));
  nt.links.new(ramp.outputs.get('Color'), mul.inputs.get('B'));
  const add = n('ShaderNodeMix', 300, 100); add.data_type = 'RGBA'; add.blend_type = 'ADD';
  add.inputs.get('Factor').default_value = 1.0;
  nt.links.new(mul.outputs.get('Result'), add.inputs.get('A'));
  nt.links.new(rimRamp.outputs.get('Color'), add.inputs.get('B'));
  const em = n('ShaderNodeEmission', 600, 100);
  nt.links.new(add.outputs.get('Result'), em.inputs.get('Color'));
  nt.links.new(em.outputs.get('Emission'), out.inputs.get('Surface'));
  return mat;
}
export function outlineMaterial(name, color = [0.16, 0.12, 0.24, 1]) {
  let mat = D.materials.get(name); if (!mat) mat = D.materials.new(name);
  mat.use_nodes = true; const nt = mat.node_tree; nt.nodes.clear();
  const out = nt.nodes.new('ShaderNodeOutputMaterial');
  const geo = nt.nodes.new('ShaderNodeNewGeometry');
  const em = nt.nodes.new('ShaderNodeEmission'); em.inputs.get('Color').default_value = color;
  const tr = nt.nodes.new('ShaderNodeBsdfTransparent');
  const mix = nt.nodes.new('ShaderNodeMixShader');
  nt.links.new(geo.outputs.get('Backfacing'), mix.inputs.get('Fac'));
  nt.links.new(em.outputs.get('Emission'), mix.inputs[1]);
  nt.links.new(tr.outputs.get('BSDF'), mix.inputs[2]);
  nt.links.new(mix.outputs.get('Shader'), out.inputs.get('Surface'));
  return mat;
}
export function addOutline(ob, thickness = 0.0025) {
  let m = ob.modifiers.get('Outline');
  if (!m) m = ob.modifiers.new('Outline', 'SOLIDIFY');
  m.thickness = thickness; m.offset = 1.0; m.use_flip_normals = true; m.use_rim = false;
  m.material_offset = 1; m.use_even_offset = false;
  return m;
}
