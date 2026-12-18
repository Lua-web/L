"""Build a six-second face-turn test and check every motion and expression."""
import json, math, sys
from pathlib import Path

def pulse(t, c, width):
    x = max(0, 1 - abs(t-c) / width)
    return x*x*(3-2*x)

def pose(t):
    x = 26*math.sin(t*math.pi/90)
    y = 9*math.sin(t*math.pi/45)
    z = 14*math.sin(t*math.pi/90)*math.sin((t+64)*math.pi/90)
    blink = max(pulse(t,k,5) for k in (24,88,144))
    mouth = max(a*pulse(t,k,s) for k,s,a in [(12,8,.47),(23,6,.72),(33,7,.32),(45,10,.92),(61,7,.52),(82,7,.43),(94,8,.8),(108,10,.58),(123,7,.38),(134,8,.75),(153,9,.61)])
    gx=.58*math.sin((t+5)*math.pi/90)*math.sin(t*math.pi/180)
    gy=.31*math.sin(t*math.pi/45)
    return dict(ParamEyeBallLX=gx, ParamEyeBallRX=gx, ParamEyeBallLY=gy, ParamEyeBallRY=gy,
                ParamAngleX=x,ParamAngleY=y,ParamAngleZ=z,
                ParamBodyAngleX=x/6,ParamBodyAngleY=y/5,ParamBodyAngleZ=z*.15,
                ParamEyeLOpen=1-blink,ParamEyeROpen=1-blink,ParamMouthOpenY=mouth,
                ParamMouthForm=.25*pulse(t,49,42)+.54*pulse(t,123,43),
                ParamBreath=.5-.5*math.cos(t*math.pi/45))

view = [710, 115, 2820, 3384]
shots = [dict(name='lua',view=view,poseAt=[pose(t) for t in range(180)],frames=180,every=1,settle=30),
         dict(name='full',view=[-2500,0,9160,10992],pose=pose(0),settle=45)]
for name in ['Idle','Nod','Shake','Talk','Blink']:
    shots.append(dict(name=name,view=view,live=True,motion=name,settle=6 if name=='Blink' else 15))
for name in ['Smile','Sad','Angry','Surprised','Shy','Sleepy','Gloomy']:
    shots.append(dict(name=name,view=view,live=True,expression=name,settle=19))
plan = dict(w=600, h=720, model='/packaged/Amane_Lua.model3.json', shots=shots, report=True)
Path(sys.argv[1]).write_text(json.dumps(plan))
