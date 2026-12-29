#!/usr/bin/env python3
import json,subprocess,sys,time,cv2,numpy as np
from circle_grid import find_grid
def curl(args,data=None):
    cmd=['curl','-sS','--max-time','5']+args
    if data is not None: cmd += ['-H','Content-Type: application/json','--data',json.dumps(data,separators=(',',':'))]
    return subprocess.check_output(cmd)
last=''
for _ in range(12):
  try:
    f=json.loads(curl(['-X','POST','http://127.0.0.1:8765/freeze'],{}))
    subprocess.check_call(['curl','-sS','--max-time','5','http://127.0.0.1:8765/frozen.jpg?'+str(f['id']),'-o','/tmp/handeye-frozen.jpg'])
    im=cv2.imread('/tmp/handeye-frozen.jpg')
    g=find_grid(im)
    if g is None: raise RuntimeError('7x7 circle grid not detected')
    grid=g.reshape(7,7,2)
    r=json.loads(curl(['-X','POST','http://127.0.0.1:8765/capture'],
                      {'id':f['id'],'anchors':[grid[0,0].tolist(),grid[0,1].tolist()]}))
    if 'count' not in r: raise RuntimeError('capture response '+str(r))
    print(json.dumps({'ok':True,'raw':r,'count':r['count'],'reprojection_rms_px':r['reprojection_rms_px'],
      'yaw_deg':f['yaw_rad']*57.2957795,'pitch_deg':f['pitch_rad']*57.2957795,
      'grid_min':g.min(axis=0).tolist(),'grid_max':g.max(axis=0).tolist()}),flush=True)
    sys.exit(0)
  except Exception as e:
    last=str(e); time.sleep(.25)
print(json.dumps({'ok':False,'error':last}),flush=True); sys.exit(1)
