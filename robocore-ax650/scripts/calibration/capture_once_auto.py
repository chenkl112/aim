#!/usr/bin/env python3
import json,sys,time
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import cv2,numpy as np
from circle_grid import find_grid
BASE='http://127.0.0.1:8765'
def api(path,body=None):
    req=Request(BASE+path,data=None if body is None else json.dumps(body).encode(),
                headers={'Content-Type':'application/json'})
    try:
        with urlopen(req,timeout=4) as r:
            raw=r.read()
    except HTTPError as e:
        raise RuntimeError(path+' HTTP '+str(e.code)+': '+e.read().decode(errors='replace'))
    return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR) if path.startswith('/frozen') else json.loads(raw)
last=None
for attempt in range(15):
    try:
        frozen=api('/freeze')
        frame=api('/frozen.jpg?'+str(frozen['id']))
        if frame is None: raise RuntimeError('no frozen frame')
        centers=find_grid(frame)
        if centers is None: raise RuntimeError('7x7 circle grid not detected')
        grid=centers.reshape(7,7,2)
        result=api('/capture',{'id':frozen['id'],
                               'anchors':[grid[0,0].tolist(),grid[0,-1].tolist()]})
        print(json.dumps({'ok':True,'count':result['count'],
                          'reprojection_rms_px':result['reprojection_rms_px'],
                          'yaw_deg':frozen['yaw_rad']*180/3.141592653589793,
                          'pitch_deg':frozen['pitch_rad']*180/3.141592653589793,
                          'grid_min':grid.reshape(-1,2).min(axis=0).tolist(),
                          'grid_max':grid.reshape(-1,2).max(axis=0).tolist()}),flush=True)
        sys.exit(0)
    except Exception as e:
        last=str(e)
        time.sleep(.25)
print(json.dumps({'ok':False,'error':last}),flush=True)
sys.exit(1)
