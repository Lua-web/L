// Preview animation for the Amane Lua 3D model (Baku Psychoscript module):
// a turntable with an idle loop, then a front shot with a wave and a head
// tilt.  Poses are written as armature-space aims/turns (see poseBone), so
// they do not depend on bone rolls.
import bpy from 'bpy';
import {poseBone} from 'amane_rig.js';
const D = bpy.data, C = bpy.context;

const ORDER = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head',
  'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand',
  'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand',
  'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes',
  'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes'];

const mirror = ops => ops.map(o => o.aim ? {aim: [-o.aim[0], o.aim[1], o.aim[2]]}
  : {rot: [[o.rot[0][0], -o.rot[0][1], -o.rot[0][2]], o.rot[1]]});
// arms 45 degrees down with a soft elbow
const ARM_L = {leftUpperArm: [{aim: [0.70, 0.02, -0.71]}], leftLowerArm: [{aim: [0.55, -0.22, -0.80]}],
  leftHand: [{aim: [0.50, -0.25, -0.83]}]};
const ARM_R = Object.fromEntries(Object.entries(ARM_L).map(([k, v]) => [k.replace('left', 'right'), mirror(v)]));

function idle(phase) {  // phase in [-1, 1]: breathing and a slow sway
  return {
    ...ARM_L, ...ARM_R,
    spine: [{rot: [[0, 1, 0], 1.5 * phase]}],
    chest: [{rot: [[1, 0, 0], -1.2 * Math.abs(phase)]}],
    head: [{rot: [[0, 1, 0], -2.5 * phase]}, {rot: [[0, 0, 1], 4 * phase]}],
  };
}
function wave(t) {  // t: 0 = forearm out, 1 = forearm in; the upper arm stays
  // about 25 degrees above level: higher, the sleeve stretches into the hair
  return {
    ...idle(0.3), ...ARM_L,
    rightUpperArm: [{aim: [-0.86, -0.20, 0.47]}],
    rightLowerArm: [{aim: [-0.45 + 0.50 * t, -0.22, 0.87]}],
    rightHand: [{aim: [-0.47 + 0.52 * t, -0.26, 0.85]}],
    head: [{rot: [[0, 1, 0], -7]}, {rot: [[0, 0, 1], -8]}],
    neck: [{rot: [[0, 1, 0], -3]}],
  };
}

export function keyPose(armOb, frame, bones) {
  for (const n of ORDER) {
    const pb = armOb.pose.bones.get(n);
    if (bones[n]) poseBone(armOb, n, bones[n]);
    else { pb.rotation_mode = 'QUATERNION'; pb.rotation_quaternion = [1, 0, 0, 0]; }
  }
  for (const n of ORDER) armOb.pose.bones.get(n).keyframe_insert('rotation_quaternion', -1, frame);
}

export const SHOT = {turnEnd: 144, end: 276};

export function animate(armOb) {
  const sc = C.scene;
  sc.frame_start = 1; sc.frame_end = SHOT.end; sc.render.fps = 24;
  const keys = [];
  [1, 36, 72, 108, 144].forEach((f, i) => keys.push([f, idle(i % 2 ? 1 : -1)]));
  keys.push([156, idle(0.3)], [172, wave(0)]);
  [184, 196, 208, 220, 232].forEach((f, i) => keys.push([f, wave(i % 2 ? 0 : 1)]));
  keys.push([246, wave(0.5)], [264, idle(-0.4)], [276, idle(-0.4)]);
  for (const [f, b] of keys) keyPose(armOb, f, b);
  return keys.map(k => k[0]);
}

// Camera: an orbit around the model for the turntable, then a cut to a
// closer front three-quarter shot.  Linear keys; the cut is two keys a
// frame apart.
function fcurvesOf(ob) {
  const ad = ob.animation_data, act = ad && ad.action;
  if (!act) return [];
  if (act.fcurves) return [...act.fcurves];
  const bag = act.layers[0].strips[0].channelbag(ad.action_slot);
  return bag ? [...bag.fcurves] : [];
}
function linearKeys(ob) {
  for (const fc of fcurvesOf(ob)) for (const kp of fc.keyframe_points) kp.interpolation = 'LINEAR';
}

export function cameraRig() {
  const sc = C.scene;
  const old = D.objects.get('PreviewCam'); if (old) D.objects.remove(old);
  for (const n of ['CamOrbit', 'CamTarget']) { const o = D.objects.get(n); if (o) D.objects.remove(o); }
  const orbit = D.objects.new('CamOrbit', null); sc.collection.objects.link(orbit);
  const target = D.objects.new('CamTarget', null); sc.collection.objects.link(target);
  const camData = D.cameras.new('PreviewCam'); camData.lens = 50; camData.sensor_fit = 'AUTO';
  const cam = D.objects.new('PreviewCam', camData); sc.collection.objects.link(cam);
  cam.parent = orbit;
  const tt = cam.constraints.new('TRACK_TO'); tt.target = target;
  tt.track_axis = 'TRACK_NEGATIVE_Z'; tt.up_axis = 'UP_Y';
  sc.camera = cam;
  const key = (ob, path, f, v) => { ob[path] = v; ob.keyframe_insert(path, -1, f); };
  key(orbit, 'rotation_euler', 1, [0, 0, 0]);
  key(orbit, 'rotation_euler', SHOT.turnEnd, [0, 0, 2 * Math.PI * (SHOT.turnEnd - 1) / SHOT.turnEnd]);
  key(orbit, 'rotation_euler', SHOT.turnEnd + 1, [0, 0, 0]);
  key(orbit, 'rotation_euler', SHOT.end, [0, 0, 0]);
  key(cam, 'location', 1, [0, -3.4, 1.0]); key(cam, 'location', SHOT.turnEnd, [0, -3.4, 1.0]);
  key(cam, 'location', SHOT.turnEnd + 1, [-0.55, -2.2, 1.25]); key(cam, 'location', SHOT.end, [-0.45, -2.0, 1.25]);
  key(target, 'location', 1, [0, 0, 0.80]); key(target, 'location', SHOT.turnEnd, [0, 0, 0.80]);
  key(target, 'location', SHOT.turnEnd + 1, [0, 0, 1.02]); key(target, 'location', SHOT.end, [0, 0, 1.05]);
  for (const ob of [orbit, cam, target]) linearKeys(ob);
  return cam;
}
