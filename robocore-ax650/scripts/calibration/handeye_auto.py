#!/usr/bin/env python3
"""Small, image-guarded yaw/pitch motions and automatic circle-board captures."""
import argparse
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import cv2
import numpy as np
from circle_grid import find_grid

BASE='http://127.0.0.1:8765'


def api(path, body=None):
    request = Request(BASE+path,data=None if body is None else json.dumps(body).encode(),
                      headers={'Content-Type':'application/json'})
    try:
        with urlopen(request,timeout=3) as response:
            data=response.read()
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR) if path.endswith('.jpg') else json.loads(data)


def angles(status):
    return np.array([status['feedback']['yaw_rad'],status['feedback']['pitch_rad']],float)


class Scan:
    def __init__(self,folder,resume=False):
        self.folder=Path(folder)
        self.previous=None
        history=self.folder/'auto_scan.json'
        self.events=json.loads(history.read_text()) if resume and history.exists() else []
        self.cached_J=next((np.asarray(e['pixels_per_rad']) for e in reversed(self.events)
                           if e.get('event')=='image_jacobian'),None)
        self.origin=None
        self.commanded=None
        self.probing=True

    def log(self,**event):
        event['time_monotonic']=time.monotonic()
        self.events.append(event)
        temporary=self.folder/'auto_scan.json.tmp'
        temporary.write_text(json.dumps(self.events,indent=2))
        temporary.replace(self.folder/'auto_scan.json')
        print(json.dumps(event),flush=True)

    def image(self,frozen=False,timeout=3):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            status=api('/status')
            if not status['feedback']['online'] or status['feedback']['age_ms']>50:
                raise RuntimeError('Lost fresh IMU feedback')
            if status['camera_error']:
                raise RuntimeError(status['camera_error'])
            if not frozen and status['camera_age_ms']>300:
                time.sleep(.04)
                continue
            frame=api('/frozen.jpg' if frozen else '/preview.jpg')
            if frame is None:
                raise RuntimeError('Missing camera image')
            reduced=cv2.resize(frame,(frame.shape[1]//2,frame.shape[0]//2),interpolation=cv2.INTER_AREA)
            centers=find_grid(reduced)
            if centers is not None:centers=centers*2.0
            if centers is None:
                self.hold()
                centers=find_grid(frame)
                if centers is None:
                    time.sleep(.08)
                    continue
            grid=centers.reshape(7,7,2)
            if self.previous is not None:
                choices=[np.rot90(g,k) for g in (grid,grid[:,::-1]) for k in range(4)]
                # Preserve physical circle identities across small motions of a fixed board.
                centered=self.previous-self.previous.mean(axis=(0,1))
                grid=min(choices,key=lambda g:np.mean(((g-g.mean(axis=(0,1)))-centered)**2))
            self.previous=grid.copy()
            xy=grid.reshape(-1,2)
            spacing=float(np.median(np.linalg.norm(np.diff(grid,axis=1),axis=2)))
            margin=max(18.,spacing*.3) if self.probing else max(65.,spacing*1.4)
            height,width=frame.shape[:2]
            if (np.any(xy.min(axis=0)<margin) or
                    np.any(xy.max(axis=0)>np.array([width,height])-margin)):
                raise RuntimeError('Board approaches image edge; scan stopped')
            return status,grid,frame.shape
        raise RuntimeError('No sufficiently fresh camera frame')

    def hold(self):
        for _ in range(3):
            try:api('/hold',{})
            except Exception:pass
            time.sleep(.03)

    def move(self,target):
        target=np.asarray(target,float).copy()
        current=angles(api('/status'))
        target[0]=current[0]+math.remainder(target[0]-current[0],2*math.pi)
        while True:
            status,grid,_=self.image()
            current=angles(status)
            error=target-current
            if np.max(np.abs(error))<=math.radians(.20):
                self.commanded=current.copy()
                return current,grid
            delta=np.clip(error,-math.radians(.40),math.radians(.40))
            segment=current+delta
            arrived=False
            deadline=time.monotonic()+12
            while time.monotonic()<deadline:
                status,grid,_=self.image()
                actual=angles(status)
                remaining=segment-actual
                remaining[0]=math.remainder(remaining[0],2*math.pi)
                if np.max(np.abs(remaining))<=math.radians(.20):
                    arrived=True
                    current=actual
                    break
                try:
                    api('/command',{'yaw_rad':float(segment[0]),'pitch_rad':float(segment[1])})
                    self.commanded=segment.copy()
                except Exception:
                    self.hold()
                    time.sleep(.1)
                    continue
                time.sleep(.2)
            if not arrived:
                self.hold()
                raise RuntimeError('Gimbal did not settle within a guarded 0.3 degree step')

    def settle(self):
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            self.image()
            self.hold()
            try:return api('/freeze',{})
            except RuntimeError as failure:
                if not any(text in str(failure) for text in ('moving','feedback','Waiting for camera image')):raise
            time.sleep(.15)
        raise RuntimeError('Gimbal did not settle enough for a paired capture')

    def capture(self):
        frozen=self.settle()
        status,grid,_=self.image(frozen=True)
        result=api('/capture',{'id':frozen['id'],'anchors':[grid[0,0].tolist(),grid[0,-1].tolist()]})
        self.log(event='captured',count=result['count'],angles_rad=angles(status).tolist(),
                 reprojection_rms_px=result['reprojection_rms_px'])
        return result['count']

    def run(self):
        status,grid,shape=self.image()
        if status['captures']:
            samples=json.loads((self.folder/'samples.json').read_text())
            previous=np.asarray(samples[-1]['centers_xy'],float)
            self.previous=(np.array([shape[1],shape[0]])-1-previous).reshape(7,7,2)
        self.origin=angles(status)
        self.commanded=self.origin.copy()
        api('/arm',{})
        self.hold()
        self.log(event='started',origin_rad=self.origin.tolist())
        try:
            if self.cached_J is not None:
                J=self.cached_J
            else:
                self.settle()
                columns=[]
                for axis in range(2):
                    _,base_grid,_=self.image(frozen=True)
                    center0=base_grid.mean(axis=(0,1))
                    target=self.origin.copy();target[axis]+=math.radians(.3)
                    for amplitude in (.3,.5):
                        target[axis]=self.origin[axis]+math.radians(amplitude)
                        self.move(target)
                        self.settle()
                        moved_status,moved_grid,_=self.image(frozen=True)
                        actual=angles(moved_status)
                        actual_step=actual[axis]-self.origin[axis]
                        if abs(actual_step)>=math.radians(.08):break
                    if abs(actual_step)<math.radians(.08):
                        raise RuntimeError('Probe motion too small to determine image response')
                    columns.append((moved_grid.mean(axis=(0,1))-center0)/actual_step)
                    self.move(self.origin)
                    self.settle()
                J=np.column_stack(columns)
                if not np.isfinite(J).all() or np.linalg.cond(J)>15 or np.linalg.svd(J,compute_uv=False)[-1]<300:
                    raise RuntimeError('Cannot identify independent yaw and pitch image responses')
            self.log(event='image_jacobian',pixels_per_rad=J.tolist())
            for _ in range(7):
                status,grid,shape=self.image()
                center=grid.mean(axis=(0,1))
                desired=np.array([shape[1]/2,shape[0]/2])
                if np.linalg.norm(desired-center)<20:break
                correction=np.linalg.solve(J,desired-center)
                correction=np.clip(correction,-math.radians(2),math.radians(2))
                self.move(angles(status)+correction)
            status,grid,shape=self.image()
            if np.linalg.norm(grid.mean(axis=(0,1))-np.array([shape[1]/2,shape[0]/2]))>45:
                raise RuntimeError('Could not center board with small guarded motions')
            center_angles=angles(status)
            self.probing=False
            self.origin=center_angles.copy()
            self.commanded=center_angles.copy()
            api('/arm',{})
            self.log(event='centered',angles_rad=center_angles.tolist())
            self.capture()
            levels=np.radians([-7.5,-3.75,0,3.75,7.5])
            count=1
            for row,pitch_offset in enumerate(levels):
                for yaw_offset in (levels if row%2==0 else levels[::-1]):
                    if yaw_offset==0 and pitch_offset==0:continue
                    target=center_angles+np.array([yaw_offset,pitch_offset])
                    if (not -.3+math.radians(.6)<target[1]<.43888-math.radians(.6) or
                            np.max(np.abs(target-self.origin))>math.radians(14)):
                        self.log(event='skipped_joint_limit',target_rad=target.tolist());continue
                    predicted=grid.reshape(-1,2)+(J @ (target-center_angles))
                    if np.any(predicted.min(axis=0)<100) or np.any(predicted.max(axis=0)>np.array([shape[1],shape[0]])-100):
                        self.log(event='skipped_visibility',target_rad=target.tolist());continue
                    self.move(target)
                    count=self.capture()
            self.move(center_angles)
            self.log(event='complete',captures=count)
        finally:
            # Current firmware ignores mode=0, so explicitly hold measured angles with mode=1.
            self.hold()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(2)
    Scan(args.dataset,args.resume).run()
