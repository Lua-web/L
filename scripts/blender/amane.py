"""Build the editable Blender character from the registered 4x planes and the original 3D topology."""
import os,sys,math,json
from pathlib import Path
import bpy
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree
from math import sin, cos, pi, exp, radians, sqrt
D=bpy.data
C=bpy.context
work=Path(os.environ.get('LUA_3D_WORK','work/3d')).resolve()
out=Path(os.environ.get('LUA_3D_OUT','work/3d-model')).resolve()
out.mkdir(exist_ok=True,parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(work/'base.glb'))
scene=C.scene
rig=next(o for o in scene.objects if o.type=='ARMATURE')
body=next(o for o in scene.objects if o.type=='MESH' and len(o.data.vertices)>20000)
for o in list(scene.objects):
    if o not in (body,rig): D.objects.remove(o,do_unlink=True)
rig.name='Amane Lua • Performance'
rig.data.name='Amane • Humanoid'
body.name='Lua • Body and hair'
body.data.name='Lua • Sculpt'
base=body.data
for p in base.polygons: p.use_smooth=True
def sm(x):
    u=max(0.,min(1.,x))
    return u*u*(3-2*u)
def bell(x):return exp(-x*x)
def sat(x):return max(0,min(1,x))
def reg(x,z):
    u=(x-.0046)/.000147
    return 2148+u,1750-(z-1.3734-u*.000008)/.000148
def unreg(u,v):
    return .0046+(u-2148)*.000147,1.3734+(u-2148)*.000008+(1750-v)*.000148
# Two UV sets keep the original T-pose back and side colour, with a higher resolution 4x face.
base.uv_layers.active.name='Costume'
uv=base.uv_layers.new(name='Portrait')
base.uv_layers['Costume'].active_render=True
dress=base.uv_layers.new(name='Dress')
def cloth_y(z):
    anchors=[(1.33,1980),(1.293,2250),(1.205,2780),(1.142,3190),(1.075,3610),(.912,4400),(.8,5040)]
    for (a,b),(c,d) in zip(anchors,anchors[1:]):
        if c<=z<=a:return b+(z-a)/(c-a)*(d-b)
    return 1980 if z>1.33 else 5040
for loop in base.loops:
    x,y,z=base.vertices[loop.vertex_index].co
    a,b=reg(x,z)
    uv.data[loop.index].uv=((a-1350)/1600,1-(b-650)/1550) if base.polygons[loop.index//3].center.y<-.066 else (-2,-2)
    a=2142+(x-.001)/.000175
    dress.data[loop.index].uv=((a-1260)/1740,1-(cloth_y(z)-1980)/3060) if base.polygons[loop.index//3].center.y<-.083 else (-2,-2)
base.uv_layers.active=base.uv_layers['Costume']
# Single continuous surface through the jaw, throat and shoulders. Add a small nose bridge,
# a projecting lower face and a recess just below the mandible in the profile.
for vertex in base.vertices:
    x,y,z=vertex.co
    if z<1.28 or y>-.072: continue
    u=x-.0046
    fall=sm((-y-.072)/.032)
    profile=(.011*bell(u/.009)*bell((z-1.398)/.012)+.004*bell(u/.016)*bell((z-1.412)/.025)
             +.008*bell(u/.035)*bell((z-1.371)/.026)
             +.015*bell(u/.028)*bell((z-1.349)/.016)-.006*bell(u/.037)*bell((z-1.324)/.012))
    vertex.co.y-=fall*profile
# Define a small armature control panel. Only simple property driver expressions are used.
def prop(name,label,minimum=0.):
    rig[name]=0.
    rig.id_properties_ui(name).update(min=minimum,max=1.,description=label)
prop('GazeX','Horizontal gaze, positive to screen right',-1.)
prop('GazeY','Vertical gaze, positive upward',-1.)
prop('JawOpen','Mandible and lip opening')
prop('Blink_L','Character left eyelid')
prop('Blink_R','Character right eyelid')
prop('Smile','Mouth corners')
def drive(owner,key,control,expr='a',index=None):
    fc=owner.driver_add(key) if index is None else owner.driver_add(key,index)
    dr=fc.driver;dr.type='SCRIPTED'
    var=dr.variables.new();var.name='a';var.type='SINGLE_PROP'
    var.targets[0].id=rig;var.targets[0].data_path='["'+control+'"]'
    dr.expression=expr
    return fc
C.view_layer.objects.active=rig
rig.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
bones=rig.data.edit_bones
bones['neck'].tail=(0,-.047,1.33)
bones['head'].head=bones['neck'].tail
bones['head'].tail=(0,-.047,1.508)
def newbone(name,head,tail,parent):
    b=bones.new(name);b.head=head;b.tail=tail;b.parent=bones[parent];b.use_deform=True
newbone('Jaw',(.0046,-.072,1.392),(.0046,-.118,1.348),'head')
for sign,side in [(1,'L'),(-1,'R')]:
    newbone('Hair.'+side,(sign*.081,.011,1.34),(sign*.125,.027,1.08),'head')
    newbone('HairTip.'+side,(sign*.125,.027,1.08),(sign*.17,.068,.84),'Hair.'+side)
    newbone('Train.'+side,(sign*.078,.04,.89),(sign*.185,.061,.549),'hips')
    newbone('TrainTip.'+side,(sign*.185,.061,.549),(sign*.222,.082,.169),'Train.'+side)
bpy.ops.object.mode_set(mode='OBJECT')
rig.data.display_type='OCTAHEDRAL'
rig.show_in_front=False
for b in rig.data.bones:
    if not body.vertex_groups.get(b.name): body.vertex_groups.new(name=b.name)
groups={g.name:g for g in body.vertex_groups}
# Vary the head influence smoothly, with facial surfaces rigid up to the jaw joint.
# Blend only the rear curtain into the trailing chains. Do not propagate wrist motion up the sleeve.
for v in base.vertices:
    x,y,z=v.co
    side='L' if x>0 else 'R'
    prefix='left' if x>0 else 'right'
    r=abs(x)
    old={body.vertex_groups[g.group].name:g.weight for g in v.groups}
    if not old:old={'hips':1.0}
    def blend(w,new):
        if w<=0:return
        for k in old: old[k]*=1-w
        for k,val in new.items():old[k]=old.get(k,0)+w*val
    if z>1.135 and r<.245:
        head=sm((z-1.265)/.068)
        neck=sm((z-1.202)/.078)
        w=sm((z-1.135)/.076)*sm((.245-r)/.096)
        blend(w,{'head':head,'neck':neck*(1-head),'upperChest':(1-neck)*(1-head)})
        # Position z is measured in metres. Ease the lower face into a jaw bone.
        jaw=sm((-y-.086)/.025)*sm((.057-abs(x-.0046))/.028)*sm((1.382-z)/.034)*sm((z-1.318)/.022)
        blend(jaw,{'Jaw':1.})
    if 0.8<z<1.36:
        hw=sm((y+.018)/.059)*sm((z-.8)/.15)*sm((1.36-z)/.11)*sm((.32-r)/.115)*sm((r-.012)/.09)
        tail=sm((1.13-z)/.18)
        blend(hw*.72,{'Hair.'+side:1-tail,'HairTip.'+side:tail})
    if z<.865:
        tw=sm((.86-z)/.20)*sm((r-.104)/.08)
        t=sm((.595-z)/.25)
        blend(tw,{'Train.'+side:1-t,'TrainTip.'+side:t})
    if z>1.04 and r>.408:
        blend(sm((r-.408)/.065),{prefix+'Hand':sm((r-.467)/.044),prefix+'LowerArm':1-sm((r-.467)/.044)})
    for g in list(v.groups): body.vertex_groups[g.group].remove([v.index])
    weights=sorted([(k,val) for k,val in old.items() if val>1e-5],key=lambda a:-a[1])[:4]
    norm=sum(val for _,val in weights)
    for key,val in weights: groups[key].add([v.index],val/norm,'REPLACE')
mod=next(m for m in body.modifiers if m.type=='ARMATURE')
mod.use_deform_preserve_volume=True
pb=rig.pose.bones
pb['Jaw'].rotation_mode='XYZ'
drive(pb['Jaw'],'rotation_euler','JawOpen','a*0.112',0)
def create_mat(name):
    m=D.materials.new(name);m.use_nodes=True
    tree=m.node_tree;tree.nodes.clear()
    def node(ident,x,y):
        n=tree.nodes.new('ShaderNode'+ident);n.location=(x,y);return n
    def wire(a,b):tree.links.new(a,b)
    return m,node,wire
def finish(node,wire,color):
    e=node('Emission',390,80);wire(color,e.inputs[0]);o=node('OutputMaterial',625,80);wire(e.outputs[0],o.inputs[0])
def tex(node,wire,name,uvmap,x,y):
    t=node('TexImage',x,y);t.image=D.images.load(str(work/name),check_existing=True)
    t.interpolation='Linear';t.extension='CLIP'
    if uvmap:
        v=node('UVMap',x-210,y);v.uv_map=uvmap;wire(v.outputs[0],t.inputs[0])
    return t
mat,node,wire=create_mat('Lua • V4.4 albedo')
sub=tex(node,wire,'base.png','Costume',-580,260)
add=tex(node,wire,'Face.png','Portrait',-580,-45)
# A narrow patch of green in the scanned albedo showed at the flower and
# crown during a turn. Constrain only chroma outside the costume palette.
def clean_spill(color):
    split=node('SeparateColor',-535,670);wire(color,split.inputs[0])
    def mathnode(op,a,b,x,y):
        m=node('Math',x,y);m.operation=op
        wire(a,m.inputs[0])
        if isinstance(b,float):m.inputs[1].default_value=b
        else:wire(b,m.inputs[1])
        return m.outputs[0]
    rb=mathnode('MAXIMUM',split.outputs[0],split.outputs[2],-285,850)
    excess=mathnode('SUBTRACT',split.outputs[1],rb,-94,827)
    amount=mathnode('MULTIPLY',excess,18.,100,825)
    wash=node('MixRGB',328,792);wire(amount,wash.inputs[0])
    wire(color,wash.inputs[1]);wash.inputs[2].default_value=(.48,.426,.73,1)
    return wash.outputs[0]
mix=node('MixRGB',-205,100);wire(add.outputs[1],mix.inputs[0]);wire(clean_spill(sub.outputs[0]),mix.inputs[1]);wire(add.outputs[0],mix.inputs[2])
trim=tex(node,wire,'Dress.png','Dress',-580,-375)
over=node('MixRGB',65,93);wire(trim.outputs[1],over.inputs[0]);wire(mix.outputs[0],over.inputs[1]);wire(trim.outputs[0],over.inputs[2])
finish(node,wire,over.outputs[0])
base.materials.clear();base.materials.append(mat)
def solid(name,rgba):
    m,make,connect=create_mat(name)
    x=make('RGB',90,90);x.outputs[0].default_value=(*rgba,1)
    finish(make,connect,x.outputs[0])
    return m
lash=solid('Violet • lashes',(.051,.024,.085))
lip=solid('Rosewood • lip line',(.143,.028,.073))
inside=solid('Rose • mouth',(.325,.058,.11))
tongue=solid('Peach • tongue',(.81,.247,.34))
tooth=solid('Moon • teeth',(.98,.932,.979))
# Conform separate meshes to the new 3D surface at both endpoints of each shape key.
surface=BVHTree.FromPolygons([v.co for v in base.vertices],[p.vertices[:] for p in base.polygons])
def facept(x,z,bias=.001):
    h=surface.ray_cast((x,-.5,z),(0,1,0))[0]
    if not h: raise RuntimeError('Facial point missed')
    return (x,h.y-bias,z)
def grid(name,cols,rows,fn,material,control,driver='a'):
    coords=[(i/cols,j/rows) for j in range(rows+1) for i in range(cols+1)]
    quads=[]
    for j in range(rows):
        for i in range(cols):
            n=j*(cols+1)+i
            quads.append((n,n+1,n+2+cols,n+1+cols))
    me=D.meshes.new(name)
    me.from_pydata([fn(u,v,0.) for u,v in coords],[],quads)
    o=D.objects.new(name,me);scene.collection.objects.link(o)
    me.materials.append(material)
    uv=me.uv_layers.new()
    for l in me.loops:uv.data[l.index].uv=coords[l.vertex_index]
    for p in me.polygons:p.use_smooth=True
    o.shape_key_add(name='Basis')
    k=o.shape_key_add(name=control)
    for i,(u,v) in enumerate(coords):k.data[i].co=fn(u,v,1.)
    drive(k,'value',control,driver)
    g=o.vertex_groups.new(name='head');g.add(list(range(len(coords))),1.,'REPLACE')
    m=o.modifiers.new('Head • rigid','ARMATURE');m.object=rig
    o.parent=rig
    return o,coords
for side,l,t,w,h in json.load(open(work/'eyes.json')):
    m,make,conn=create_mat('Iris / '+side)
    tx=tex(make,conn,'Eye_'+side+'.png',None,-530,80)
    # An iris moves behind the opening. The UV of the mask follows the lids.
    aperture=tex(make,conn,'Aperture_'+side+'.png',None,-870,-260)
    aperture.image.colorspace_settings.name='Non-Color'
    iris=tex(make,conn,'Iris_'+side+'.png',None,-540,-390)
    coord=make('TexCoord',-1250,-570)
    offset=make('VectorMath',-990,-555);offset.operation='ADD'
    conn(coord.outputs['UV'],offset.inputs[0])
    conn(offset.outputs[0],iris.inputs[0])
    drive(offset.inputs[1],'default_value','GazeX','-a*0.054',0)
    drive(offset.inputs[1],'default_value','GazeY','-a*0.047',1)
    coverage=make('Math',-280,-380);coverage.operation='MULTIPLY'
    conn(aperture.outputs[0],coverage.inputs[0]);conn(iris.outputs[1],coverage.inputs[1])
    composite=make('MixRGB',-65,-220)
    conn(coverage.outputs[0],composite.inputs[0]);conn(tx.outputs[0],composite.inputs[1])
    conn(iris.outputs[0],composite.inputs[2])
    em=make('Emission',160,0);conn(composite.outputs[0],em.inputs[0])
    tr=make('BsdfTransparent',150,180)
    mx=make('MixShader',420,80);conn(tr.outputs[0],mx.inputs[1]);conn(em.outputs[0],mx.inputs[2])
    gain=make('Math',-145,340);gain.operation='MULTIPLY';conn(tx.outputs[1],gain.inputs[0])
    drive(gain.inputs[1],'default_value','Blink_'+side,'min(1.0, (1-a)*4)')
    conn(gain.outputs[0],mx.inputs[0]);conn(mx.outputs[0],make('OutputMaterial',640,75).inputs[0])
    def line(u):return (1502 if side=='R' else 1488)+22*(1-(2*u-1)**2)
    def eye(u,v,k):
        y=(1150+t+h*(1-v))*(1-k*.97)+line(u)*k*.97
        x,z=unreg(1650+l+w*u,y)
        return facept(x,z,.0012+.0009*sin(u*pi)*sin(v*pi)*(1-k))
    grid('Eye.'+side,44,20,eye,m,'Blink_'+side)
    def lid(u,v,k):
        q=.092+u*.82
        x,z=unreg(1650+l+w*q,line(q))
        d=.00190*(.145+sin(pi*u)**.58)*k
        return facept(x,z+(v-.5)*d,.00230)
    grid('Lash.'+side,40,2,lid,lash,'Blink_'+side,'max(0.0,(a-.54)/.46)')
# Separate cavity, teeth strip, tongue and lip arcs. The shared opening also drives the jaw bone.
for part,mat,level in [('Mouth cavity',inside,1),('Upper teeth',tooth,2),('Tongue',tongue,3),('Lip line',lip,4),('Lower lip',lip,5)]:
    def mouth(u,v,k):
        p=u*2-1
        if level==2:p*=.77
        if level==3:p*=.76
        x=.0046+.0129*p
        edge=(1-p*p)**.83
        top=1.373-.0022*edge+.00065*p+.0017*k*edge
        low=top-k*.0098*edge
        if level==1:z=low+(top-low)*v
        if level==2:z=top-k*(.0006+v*.00124)*edge
        if level==3:z=low+k*.004*(1-(p/.76)**2)*v
        if level==4:z=top+(.00068+abs(p)**4*.00045)*(v-.5)
        if level==5:z=low+.00041*k*(v-.5)
        a=facept(x,z,.00115+level*.00018)
        return x,a[1]+k*(.0009-.00055*v),z-.0016*k*edge
    o,coords=grid(part,36,5,mouth,mat,'JawOpen')
    sk=o.shape_key_add(name='Smile')
    for i,(u,v) in enumerate(coords):sk.data[i].co.z+=.0021*(2*u-1)**2
    drive(sk,'value','Smile')
def local_rot(name,yaw=0.,nod=0.,lean=0.):
    b=pb[name];b.rotation_mode='QUATERNION'
    rest=b.bone.matrix_local.to_quaternion()
    world=Quaternion((0,0,1),radians(yaw)) @ Quaternion((1,0,0),radians(nod)) @ Quaternion((0,1,0),radians(lean))
    q=rest.inverted()@world@rest
    if q.w<0:q.negate()
    b.rotation_quaternion=q;b.keyframe_insert('rotation_quaternion',group=name)
scene.render.fps=30
scene.frame_start=1
scene.frame_end=180
# Acceleration and deceleration at gaze anchors, with the chest and hair arriving later.
beats=[(0,0,0,0),(22,14,2,3),(41,23,-4,5),(57,19,-2,4),(80,0,4,-1),(98,-15,0,-4),(113,-22,-5,-3),(130,-18,2,-1),(156,2,3,1),(180,0,0,0)]
# Periodic monotone Hermite interpolation. Keep a nonzero velocity through
# intermediate anchors without overshooting a turn or changing the loop seam.
def sample(keys,t):
    t=t%180
    def slope(i,k):
        j=i%(len(keys)-1)
        prev=keys[j-1] if j else keys[-2]
        cur=keys[j]
        nxt=keys[j+1]
        a=(cur[k]-prev[k])/((cur[0]-prev[0])%180)
        b=(nxt[k]-cur[k])/(nxt[0]-cur[0])
        return 2*a*b/(a+b) if a*b>0 else 0
    for i,(a,b) in enumerate(zip(keys,keys[1:])):
        if a[0]<=t<=b[0]:
            h=b[0]-a[0]
            u=(t-a[0])/h
            return tuple(a[k]*(1-sm(u))+b[k]*sm(u)+h*u*(1-u)*(
                (1-u)*slope(i,k)-u*slope(i+1,k)) for k in range(1,len(a)))
def look(t):
    return sample(beats,t)
glances=[(0,0,0),(5,0,0),(10,.63,.08),(18,.55,.06),(35,-.16,.04),
         (50,-.32,.11),(64,-.28,.08),(77,-.6,-.23),(91,-.42,-.1),
         (106,.19,.03),(114,.32,.12),(129,.24,.06),(141,.47,-.23),
         (151,.09,-.05),(165,0,0),(180,0,0)]
def pulse(t,center,span):
    return sm(1-abs(t-center)/span)
for t in range(0,181,2):
    scene.frame_set(t+1)
    yaw,pitch,roll=look(t)
    prev=look(t-6)
    actual=look(t-3)
    local_rot('head',yaw*.72,pitch*.8,roll*.76)
    local_rot('neck',actual[0]*.22,actual[1]*.18,actual[2]*.22)
    local_rot('upperChest',prev[0]*.06,.82*sin(t*pi/45),prev[2]*.08)
    local_rot('spine',prev[0]*.03,.25*sin(t*pi/45),.42*sin(t*pi/90))
    for d,prefix,side in [(1,'left','L'),(-1,'right','R')]:
        wave=pulse(t,103,39) if d==1 else pulse(t,44,32)*.35
        local_rot(prefix+'UpperArm',-d*(3+wave*4),0,d*(50-11*wave+1.2*sin(t*pi/90)))
        local_rot(prefix+'LowerArm',-d*(7+10*wave),0,d*(4-15*wave))
        local_rot(prefix+'Hand',-d*4,3*wave,d*(3+9*wave*sin(t*pi/11)))
        local_rot('Hair.'+side,-yaw*.38+(prev[0]-yaw)*.31,-pitch*.32,-roll*.42+d*.95*sin(t*pi/45))
        local_rot('HairTip.'+side,-prev[0]*.12,-prev[1]*.15,-prev[2]*.24+.8*sin((t-9)*pi/45))
        local_rot('Train.'+side,prev[0]*.053,1.25*sin(t*pi/90),d*.83*sin(t*pi/45))
        local_rot('TrainTip.'+side,prev[0]*.036,.76*sin((t-10)*pi/90),d*.63*sin((t-11)*pi/45))
for t in range(181):
    scene.frame_set(t+1)
    for side,dt in [('L',.22),('R',0)]:
        rig['Blink_'+side]=max(pulse(t+dt,k,4.15) for k in [24,87,144])
    rig['JawOpen']=max(a*pulse(t,k,span) for k,span,a in [(12,8,.47),(23,6,.72),(33,7,.32),(45,10,.92),(61,7,.52),(82,7,.43),(94,8,.8),(108,10,.58),(123,7,.38),(134,8,.75),(153,9,.61)])
    rig['Smile']=.52*pulse(t,49,42)+.71*pulse(t,123,43)
    rig['GazeX'],rig['GazeY']=sample(glances,t)
    for propname in ['GazeX','GazeY','Blink_L','Blink_R','Smile','JawOpen']:rig.keyframe_insert(data_path='["'+propname+'"]',group='Expression')
rig.animation_data.action.name='Lua | Greeting • 6 s'
for f,name in [(1,'Neutral'),(25,'Blink'),(42,'Turn L'),(46,'Speaking'),(88,'Blink 2'),(114,'Turn R'),(145,'Blink 3')]:
    scene.timeline_markers.new(name,frame=f)
scene.render.engine='CYCLES';scene.cycles.samples=4;scene.cycles.use_denoising=False
scene.view_settings.view_transform='Standard'
scene.render.image_settings.file_format='PNG'
scene.render.film_transparent=False
scene.world=D.worlds.new('Pearl');scene.world.use_nodes=True
scene.world.node_tree.nodes.get('Background').inputs[0].default_value=(.826,.837,.965,1)
scene.render.resolution_percentage=100
def camera(name,height,scale):
    cam=D.cameras.new(name);cam.type='ORTHO';cam.ortho_scale=scale
    o=D.objects.new(name,cam);scene.collection.objects.link(o)
    o.location=(0,-4,height);o.rotation_euler=(pi/2,0,0)
    return o
wide=camera('01 • Full body',.786,1.77)
close=camera('02 • Head',1.37,.555)
broadcast=camera('03 • Portrait',1.265,.82)
scene.camera=wide
scene.render.resolution_x=1200;scene.render.resolution_y=1800
scene.frame_set(1)
for area in C.screen.areas:
    if area.type=='VIEW_3D':
        area.spaces.active.region_3d.view_perspective='CAMERA'
        area.spaces.active.overlay.show_overlays=False
        area.spaces.active.shading.type='MATERIAL'
for obj in scene.objects:obj.select_set(False)
rig.select_set(True);C.view_layer.objects.active=rig
notes=D.texts.new('시작하기.txt')
notes.write('아마네 루아  |  v4_4x\n\nSpace로 6초짜리 인사 동작을 재생합니다. 1프레임은 정면입니다.\n카메라는 전신, 얼굴, 상반신 3개입니다. 재질 미리보기 또는 렌더 모드에서 확인합니다.\n직접 포즈를 잡을 때는 리그의 Greeting 액션을 분리한 뒤 포즈 모드에서 head, neck, 손목 뼈를 돌립니다.\n리그 오브젝트 사용자 정의 속성의 JawOpen, Blink_L, Blink_R, Smile을 0~1 사이로 조절합니다. GazeX와 GazeY는 각각 좌우·상하 시선이며 범위는 -1~1입니다.\nT 포즈가 원래 바인드 자세입니다. 1프레임에는 팔을 내리는 키가 설정되어 있습니다.\n')
bpy.context.preferences.filepaths.save_version=0
# Save project textures as normal relative files. No packed copy of the imported GLB.
import shutil
texture_dir=out/'textures'
texture_dir.mkdir(exist_ok=True)
for image in list(D.images):
    if image.users==0:
        D.images.remove(image)
        continue
    name=Path(image.filepath).name
    if name.endswith('.png') and (work/name).is_file():
        shutil.copyfile(work/name,texture_dir/name)
        image.filepath=str(texture_dir/name)
for block in (D.materials,D.meshes,D.images):
    for item in list(block):
        if not item.users:block.remove(item)

bpy.ops.wm.save_as_mainfile(filepath=str(out/'Amane_Lua.blend'),compress=True,relative_remap=False)
for image in D.images:
    if image.filepath and not image.packed_file:
        image.filepath=bpy.path.relpath(image.filepath)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'Amane_Lua.blend'),compress=True)
if 'preview' in sys.argv:
    for cam,f,w,h in [(wide,1,600,900),(close,1,680,680),(close,25,680,680),(close,46,680,680),(close,114,680,680),(wide,104,600,900)]:
        scene.camera=cam;scene.frame_set(f)
        scene.render.resolution_x=w;scene.render.resolution_y=h;scene.cycles.samples=3
        scene.render.filepath=str(work/(('all' if cam==wide else 'face')+str(f)+'.png'))
        bpy.ops.render.render(write_still=True)
