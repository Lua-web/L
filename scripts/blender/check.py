"""Reload a saved project and test dependencies and animation without its build directory."""
import bpy, math, sys
from pathlib import Path

D, C = bpy.data, bpy.context
scene = C.scene
rig = next(o for o in scene.objects if o.type == 'ARMATURE')
images = [i for i in D.images if i.source == 'FILE' and i.filepath]
for image in images:
    print('Texture', image.filepath, 'packed', bool(image.packed_file))
    if not image.packed_file:
        assert image.filepath.startswith('//textures/'), image.filepath
        assert Path(bpy.path.abspath(image.filepath)).is_file()
    assert min(image.size) > 0
assert len(images) == 9
print('Rig', len(rig.data.bones), 'bones', rig.animation_data.action.name)
assert scene.frame_end == 180 and scene.render.fps == 30
assert len([o for o in scene.objects if o.type == 'CAMERA']) == 3
for bone in ['Jaw','head','neck','leftHand','rightHand','Hair.L','Train.R']:
    assert bone in rig.pose.bones
poses = {}
for f in [1,25,46,104,114,145,181]:
    scene.frame_set(f)
    ev = C.evaluated_depsgraph_get()
    for obj in scene.objects:
        if obj.type != 'MESH': continue
        data = obj.evaluated_get(ev).data
        assert all(math.isfinite(v.co.length_squared) for v in data.vertices)
    jaw = rig.pose.bones['Jaw'].rotation_euler.x
    assert abs(jaw - rig['JawOpen'] * .112) < 1e-5
    poses[f] = {b.name:b.matrix.copy() for b in rig.pose.bones}
    print('Pose', f, 'Jaw',round(jaw,5),'Blink',round(rig['Blink_L'],3),round(rig['Blink_R'],3))
    if f == 25: assert min(rig['Blink_L'], rig['Blink_R']) > .98
    if f == 46: assert jaw > .09
    for data in [rig] + list(D.shape_keys):
        if data.animation_data:
            assert all(fc.driver.is_valid for fc in data.animation_data.drivers)
def change(bone, f):
    return max(abs(v) for row in poses[1][bone] - poses[f][bone] for v in row)
for bone in ('head','neck','leftHand','rightHand','Hair.L','Train.R'):
    assert max(change(bone,f) for f in poses) > .001, bone
print('Loop matrix difference', max(change(b,181) for b in poses[1]))
# Test continuous motion, including the frames between gaze anchors.
assert max(change(b,181) for b in poses[1]) < 1e-5
from mathutils import Vector
head_quats=[]
gaze=[]
for frame in range(1,182):
    scene.frame_set(frame)
    q=rig.pose.bones['head'].matrix.to_quaternion()
    if head_quats and head_quats[-1].dot(q)<0:q.negate()
    head_quats.append(q)
    gaze.append((rig['GazeX'],rig['GazeY']))
    for side in ('L','R'):
        iris=D.materials['Iris / '+side]
        assert all(fc.driver.is_valid for fc in iris.node_tree.animation_data.drivers)
        delta=next(n for n in iris.node_tree.nodes if n.type=='VECT_MATH')
        shift=delta.inputs[1].default_value
        assert abs(shift[0]+.054*rig['GazeX'])<1e-5
        assert abs(shift[1]+.047*rig['GazeY'])<1e-5
        lash=D.objects['Lash.'+side].data.shape_keys.key_blocks['Blink_'+side].value
        if rig['Blink_'+side]>.98:assert lash>.94
    assert 0<=rig['JawOpen']<=1 and abs(rig['GazeX'])<=1 and abs(rig['GazeY'])<=1
assert gaze[0]==gaze[-1] and max(x for x,y in gaze)>.5 and min(x for x,y in gaze)<-.5
steps=[math.degrees(a.rotation_difference(b).angle) for a,b in zip(head_quats,head_quats[1:])]
assert max(steps)<3.0, max(steps)
print('Peak interframe head rotation (degrees)',max(steps))
# Test the jaw in head space, independent of head pose or camera angle.
def chin_local(f):
    scene.frame_set(f)
    b=rig.pose.bones['Jaw']
    head=rig.pose.bones['head']
    return head.bone.matrix_local@head.matrix.inverted()@b.matrix@b.bone.matrix_local.inverted()@Vector((.0046,-.125,1.347))
drop=chin_local(1).z-chin_local(46).z
assert .003 < drop < .008, drop
print('Mandible descent in metres at F46',drop)
scene.frame_set(1)
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
if 'pack' in args:
    dest = Path(args[args.index('pack')+1]).resolve()
    assert not dest.exists()
    dest.parent.mkdir(exist_ok=True,parents=True)
    bpy.ops.file.pack_all()
    assert all(i.packed_file for i in images)
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True, copy=True)
if 'preview' in args:
    folder = Path(args[args.index('preview')+1]).resolve()
    folder.mkdir(exist_ok=True,parents=True)
    scene.camera = D.objects['03 • Portrait']
    scene.cycles.samples = 4
    scene.render.resolution_x,scene.render.resolution_y = 600,720
    for t in range(180):
        scene.frame_set(t+1)
        scene.render.filepath = str(folder / ('%04d.png' % t))
        bpy.ops.render.render(write_still=True)
print('Blender checks passed')
