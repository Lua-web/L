// Humanoid armature for the Amane Lua 3D model (Baku Psychoscript module).
// Bone names are the VRM 1.0 humanoid names.  Joint positions were measured
// from horizontal/vertical sections of the AI mesh (A-pose, 1.58 m, facing -Y,
// character's left = +X).
import bpy from 'bpy';
const D = bpy.data, C = bpy.context;

const SPINE = [
  ['hips', [0, -0.03, 0.80], [0, -0.03, 0.90], null],
  ['spine', [0, -0.03, 0.90], [0, -0.035, 1.00], 'hips'],
  ['chest', [0, -0.035, 1.00], [0, -0.04, 1.10], 'spine'],
  ['upperChest', [0, -0.04, 1.10], [0, -0.04, 1.21], 'chest'],
  ['neck', [0, -0.04, 1.21], [0, -0.045, 1.29], 'upperChest'],
  ['head', [0, -0.045, 1.29], [0, -0.045, 1.50], 'neck'],
];
// [name, head, tail, parent] for the character's left side; the right side mirrors x.
const LEFT = [
  ['Shoulder', [0.02, -0.04, 1.19], [0.10, -0.05, 1.19], 'upperChest'],
  ['UpperArm', [0.10, -0.05, 1.19], [0.26, -0.06, 1.068], 'Shoulder'],
  ['LowerArm', [0.26, -0.06, 1.068], [0.408, -0.07, 0.955], 'UpperArm'],
  ['Hand', [0.408, -0.07, 0.955], [0.496, -0.075, 0.89], 'LowerArm'],
  ['UpperLeg', [0.075, -0.045, 0.78], [0.046, -0.05, 0.44], 'hips'],
  ['LowerLeg', [0.046, -0.05, 0.44], [0.05, -0.035, 0.10], 'UpperLeg'],
  ['Foot', [0.05, -0.035, 0.10], [0.046, -0.11, 0.03], 'LowerLeg'],
  ['Toes', [0.046, -0.11, 0.03], [0.046, -0.15, 0.02], 'Foot'],
];

export function boneList() {
  const out = SPINE.map(b => b.slice());
  for (const [side, sx] of [['left', 1], ['right', -1]]) {
    for (const [n, h, t, p] of LEFT) {
      const par = p === 'upperChest' || p === 'hips' ? p : side + p;
      out.push([side + n, [h[0] * sx, h[1], h[2]], [t[0] * sx, t[1], t[2]], par]);
    }
  }
  return out;
}

export function buildArmature(name = 'Amane_Armature') {
  const arm = D.armatures.new(name);
  const ob = D.objects.new(name, arm);
  C.scene.collection.objects.link(ob);
  bpy.ops.object.select_all({action: 'DESELECT'});
  ob.select_set(true); C.view_layer.objects.active = ob;
  bpy.ops.object.mode_set({mode: 'EDIT'});
  const bones = boneList();
  for (const [n, h, t] of bones) {
    const eb = arm.edit_bones.new(n); eb.head = h; eb.tail = t; eb.roll = 0;
  }
  for (const [n, h, , p] of bones) {
    if (!p) continue;
    const eb = arm.edit_bones.get(n), pb = arm.edit_bones.get(p);
    eb.parent = pb;
    const d = Math.hypot(pb.tail[0] - h[0], pb.tail[1] - h[1], pb.tail[2] - h[2]);
    eb.use_connect = d < 1e-6;
  }
  bpy.ops.object.mode_set({mode: 'OBJECT'});
  return ob;
}

// Skin weights by distance to each bone segment.  Bone heat finds no solution
// on this mesh (thin double-walled shells from the voxel remesh), so weights are
// geometric: w = (1 - d/R)^2 / (d + 0.01)^4 for bones whose capsule of radius R
// reaches the vertex, so the nearest bone dominates.  Gates keep the long hair
// (behind the back, y > 0.05) and the train off the arms and legs, keep the
// torso off the head, and make the bell sleeves (up to 12 cm from the arm
// bones) follow the arms.  The spine chain reaches everything else.  Then the
// weights are smoothed over the edge graph, normalised and limited to 4.
const RADIUS = {
  hips: 0.45, spine: 0.40, chest: 0.40, upperChest: 0.40, neck: 0.16, head: 0.30,
  Shoulder: 0.09, UpperArm: 0.12, LowerArm: 0.12, Hand: 0.09,
  UpperLeg: 0.095, LowerLeg: 0.07, Foot: 0.075, Toes: 0.05,
};
function segDist(p, a, b) {
  const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
  const L = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
  let t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / L;
  t = Math.max(0, Math.min(1, t));
  const q = [a[0] + ab[0] * t - p[0], a[1] + ab[1] * t - p[1], a[2] + ab[2] * t - p[2]];
  return Math.hypot(q[0], q[1], q[2]);
}
function eligible(name, p) {
  const side = name.startsWith('left') ? 1 : name.startsWith('right') ? -1 : 0;
  const part = side ? name.replace(/^(left|right)/, '') : name;
  const [x, y, z] = p, xs = x * side;
  if (part === 'head') return z > 1.255;
  if (part === 'neck') return z > 1.17 && z < 1.36;
  if (['hips', 'spine', 'chest'].includes(part)) return z < 1.25;
  if (part === 'upperChest') return z < 1.33;
  if (part === 'Shoulder') return xs > 0.04 && z > 1.08 && y < 0.05;
  if (['UpperArm', 'LowerArm'].includes(part)) return xs > 0.13 && z > 0.80 && y < 0.05;
  if (part === 'Hand') return xs > 0.30 && z > 0.80 && y < 0.05;
  if (['UpperLeg', 'LowerLeg', 'Foot', 'Toes'].includes(part)) return xs > -0.01 && z < 0.82;
  return true;
}
export function skinWeights(meshOb, armOb, smoothIters = 4) {
  const bones = boneList();
  const names = bones.map(b => b[0]);
  const me = meshOb.data, nv = me.vertices.length, nb = bones.length;
  const W = new Float32Array(nv * nb);
  const radius = n => RADIUS[n] ?? RADIUS[n.replace(/^(left|right)/, '')];
  let orphan = 0;
  for (const v of me.vertices) {
    const p = [...v.co], row = v.index * nb;
    let any = false;
    bones.forEach(([n, h, t], j) => {
      if (!eligible(n, p)) return;
      const d = segDist(p, h, t), R = radius(n);
      if (d >= R) return;
      const f = 1 - d / R;
      const q = (d + 0.01) * (d + 0.01); W[row + j] = f * f / (q * q); any = true;
    });
    if (!any) {  // nothing in reach: nearest torso bone
      orphan++;
      let best = 0, bd = 1e9;
      for (let j = 0; j < 6; j++) { const d = segDist(p, bones[j][1], bones[j][2]); if (d < bd) { bd = d; best = j; } }
      W[row + best] = 1;
    }
    let s = 0; for (let j = 0; j < nb; j++) s += W[row + j];
    for (let j = 0; j < nb; j++) W[row + j] /= s;
  }
  // Laplacian smoothing over the edge graph, half a step per iteration
  const nbrs = Array.from({length: nv}, () => []);
  for (const e of me.edges) { const [a, b] = e.vertices; nbrs[a].push(b); nbrs[b].push(a); }
  for (let it = 0; it < smoothIters; it++) {
    const N = new Float32Array(W.length);
    for (let i = 0; i < nv; i++) {
      const nb_ = nbrs[i], row = i * nb;
      if (!nb_.length) { for (let j = 0; j < nb; j++) N[row + j] = W[row + j]; continue; }
      for (let j = 0; j < nb; j++) {
        let m = 0; for (const k of nb_) m += W[k * nb + j];
        N[row + j] = 0.5 * W[row + j] + 0.5 * m / nb_.length;
      }
    }
    W.set(N);
  }
  for (const g of [...meshOb.vertex_groups]) if (names.includes(g.name)) meshOb.vertex_groups.remove(g);
  const groups = names.map(n => meshOb.vertex_groups.new(n));
  for (let i = 0; i < nv; i++) {
    const row = i * nb;
    const top = [...Array(nb).keys()].sort((a, b) => W[row + b] - W[row + a]).slice(0, 4).filter(j => W[row + j] > 1e-4);
    const s = top.reduce((a, j) => a + W[row + j], 0);
    for (const j of top) groups[j].add([i], W[row + j] / s, 'REPLACE');
  }
  return {orphan};
}

// Bone rolls: every bone's local Z points forward (-Y, the way the character
// faces), so Z rotations raise/lower the arms and X rotations swing the legs.
// Feet and toes point forward, so their Z points up instead.
export function setRolls(armOb) {
  bpy.ops.object.select_all({action: 'DESELECT'});
  armOb.select_set(true); C.view_layer.objects.active = armOb;
  bpy.ops.object.mode_set({mode: 'EDIT'});
  for (const eb of armOb.data.edit_bones) {
    eb.align_roll(/Foot|Toes/.test(eb.name) ? [0, 0, 1] : [0, -1, 0]);
  }
  bpy.ops.object.mode_set({mode: 'OBJECT'});
}

// 3x3 helpers on row-major nested arrays
const mul3 = (A, B) => A.map((r, i) => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
function rotBetween(a, b) {
  const na = Math.hypot(...a), nb = Math.hypot(...b);
  a = a.map(v => v / na); b = b.map(v => v / nb);
  let k = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const s = Math.hypot(...k), c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (s < 1e-9) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  k = k.map(v => v / s);
  const K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]];
  const K2 = mul3(K, K);
  return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + s * K[i][j] + (1 - c) * K2[i][j]));
}

function quatFromMat(m) {
  const t = m[0][0] + m[1][1] + m[2][2];
  let w, x, y, z;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (m[2][1] - m[1][2]) / s; y = (m[0][2] - m[2][0]) / s; z = (m[1][0] - m[0][1]) / s; }
  else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) { const s = Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2; w = (m[2][1] - m[1][2]) / s; x = s / 4; y = (m[0][1] + m[1][0]) / s; z = (m[0][2] + m[2][0]) / s; }
  else if (m[1][1] > m[2][2]) { const s = Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]) * 2; w = (m[0][2] - m[2][0]) / s; x = (m[0][1] + m[1][0]) / s; y = s / 4; z = (m[1][2] + m[2][1]) / s; }
  else { const s = Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]) * 2; w = (m[1][0] - m[0][1]) / s; x = (m[0][2] + m[2][0]) / s; y = (m[1][2] + m[2][1]) / s; z = s / 4; }
  return [w, x, y, z];
}
const T3 = A => [0, 1, 2].map(i => [0, 1, 2].map(j => A[j][i]));

// Turn one pose bone (whose basis is still the identity) so that it points
// along `dir` in armature space.  With the posed rotation P0, a world turn Q
// is the local basis P0^T Q P0.
export function aimBone(armOb, name, dir) {
  C.view_layer.update();
  const pb = armOb.pose.bones.get(name);
  const P0 = [0, 1, 2].map(i => [0, 1, 2].map(j => pb.matrix[i][j]));
  const yAxis = [P0[0][1], P0[1][1], P0[2][1]];
  const Q = rotBetween(yAxis, dir);
  pb.rotation_mode = 'QUATERNION';
  pb.rotation_quaternion = quatFromMat(mul3(T3(P0), mul3(Q, P0)));
  const c = (yAxis[0] * dir[0] + yAxis[1] * dir[1] + yAxis[2] * dir[2]) / Math.hypot(...yAxis) / Math.hypot(...dir);
  return Math.acos(Math.max(-1, Math.min(1, c))) * 180 / Math.PI;
}

// Pose one bone by a list of armature-space operations applied to its
// unposed orientation (basis = identity, parents already posed):
//   {aim: [x, y, z]}        turn so the bone points along this direction
//   {rot: [[x, y, z], deg]} turn about this axis (through the bone's head)
export function poseBone(armOb, name, ops) {
  const pb = armOb.pose.bones.get(name);
  pb.rotation_mode = 'QUATERNION'; pb.rotation_quaternion = [1, 0, 0, 0];
  C.view_layer.update();
  const P0 = [0, 1, 2].map(i => [0, 1, 2].map(j => pb.matrix[i][j]));
  let Q = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (const op of ops) {
    const R = mul3(Q, P0);
    if (op.aim) Q = mul3(rotBetween([R[0][1], R[1][1], R[2][1]], op.aim), Q);
    else if (op.rot) Q = mul3(axisAngle(op.rot[0], op.rot[1]), Q);
  }
  pb.rotation_quaternion = quatFromMat(mul3(T3(P0), mul3(Q, P0)));
}
function axisAngle(axis, deg) {
  const n = Math.hypot(...axis), k = axis.map(v => v / n), a = deg * Math.PI / 180;
  const s = Math.sin(a), c = Math.cos(a);
  const K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], K2 = mul3(K, K);
  return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + s * K[i][j] + (1 - c) * K2[i][j]));
}

// VRM's rest pose is a T-pose: arms straight out along X, bone by bone.
export function poseTPose(armOb) {
  const out = {};
  for (const [side, sx] of [['left', 1], ['right', -1]]) {
    for (const n of ['UpperArm', 'LowerArm', 'Hand']) out[side + n] = aimBone(armOb, side + n, [sx, 0, 0]);
  }
  C.view_layer.update();
  return out;  // degrees each bone was turned
}

// Make the current pose the rest pose: bake the deformation into the mesh,
// apply the pose to the armature, and put a fresh Armature modifier first.
export function applyPoseAsRest(armOb, meshOb) {
  bpy.ops.object.select_all({action: 'DESELECT'});
  meshOb.select_set(true); C.view_layer.objects.active = meshOb;
  const old = [...meshOb.modifiers].find(m => m.type === 'ARMATURE');
  bpy.ops.object.modifier_apply({modifier: old.name});
  bpy.ops.object.select_all({action: 'DESELECT'});
  armOb.select_set(true); C.view_layer.objects.active = armOb;
  bpy.ops.object.mode_set({mode: 'POSE'});
  bpy.ops.pose.armature_apply({selected: false});
  bpy.ops.object.mode_set({mode: 'OBJECT'});
  const m = meshOb.modifiers.new('Armature', 'ARMATURE');
  m.object = armOb; m.use_vertex_groups = true; m.use_bone_envelopes = false;
  bpy.ops.object.select_all({action: 'DESELECT'});
  meshOb.select_set(true); C.view_layer.objects.active = meshOb;
  while (meshOb.modifiers[0].name !== m.name) bpy.ops.object.modifier_move_up({modifier: m.name});
  return [...meshOb.modifiers].map(k => k.name);
}

// Parent the mesh to the armature with an Armature modifier first in the stack.
export function attachArmature(meshOb, armOb) {
  meshOb.parent = armOb;
  let m = [...meshOb.modifiers].find(k => k.type === 'ARMATURE');
  if (!m) m = meshOb.modifiers.new('Armature', 'ARMATURE');
  m.object = armOb; m.use_vertex_groups = true; m.use_bone_envelopes = false;
  bpy.ops.object.select_all({action: 'DESELECT'});
  meshOb.select_set(true); C.view_layer.objects.active = meshOb;
  while (meshOb.modifiers[0].name !== m.name) bpy.ops.object.modifier_move_up({modifier: m.name});
  return m;
}
