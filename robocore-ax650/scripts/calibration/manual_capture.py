#!/usr/bin/env python3
"""Interactive manual 7x7 circle-board capture."""
import json, subprocess, sys, time
import cv2, numpy as np
from circle_grid import find_grid
BASE='http://127.0.0.1:8765'
def curl(path, body=None, output=None):
    cmd=['curl','-sS','--max-time','6']
    if body is not None:
        cmd += ['-X','POST','-H','Content-Type: application/json','--data',
                json.dumps(body,separators=(',',':'))]
    if output:
        cmd += ['-o',output]
    cmd += [BASE+path]
    raw=subprocess.check_output(cmd)
    if output:
        return None
    value=json.loads(raw)
    if 'error' in value:
        raise RuntimeError(value['error'])
    return value
def capture_one():
    frozen=curl('/freeze',{})
    image_path='/tmp/handeye-manual-frozen.jpg'
    curl('/frozen.jpg?'+str(frozen['id']),output=image_path)
    image=cv2.imread(image_path)
    centers=find_grid(image)
    if centers is None:
        raise RuntimeError('7x7 circle grid not detected; adjust view and lighting')
    grid=centers.reshape(7,7,2)
    result=curl('/capture',{'id':frozen['id'],
                            'anchors':[grid[0,0].tolist(),grid[0,1].tolist()]})
    return frozen, result, grid
def main():
    total=int(sys.argv[1]) if len(sys.argv)>1 else 15
    print(f'Manual hand-eye capture: {total} poses. Move and stop, then press Enter; q quits.',flush=True)
    index=1
    while index<=total:
        try:
            answer=input(f'[{index}/{total}] Move to the target pose and press Enter: ').strip().lower()
        except (EOFError,KeyboardInterrupt):
            print('\nStopped; saved samples are kept.'); return
        if answer=='q':
            print('Stopped; saved samples are kept.'); return
        try:
            frozen,result,grid=capture_one()
            print(json.dumps({
                'saved':result['count'],
                'yaw_deg':round(frozen['yaw_rad']*57.2957795,3),
                'pitch_deg':round(frozen['pitch_rad']*57.2957795,3),
                'rms_px':round(result['reprojection_rms_px'],4),
                'x_range':[round(float(grid[:,:,0].min()),1),round(float(grid[:,:,0].max()),1)],
                'y_range':[round(float(grid[:,:,1].min()),1),round(float(grid[:,:,1].max()),1)]
            }),flush=True)
            index+=1
        except Exception as error:
            print(f'Not saved: {error}',flush=True)
            time.sleep(.3)
    print(f'Completed {total} poses. Exit and notify the host to solve calibration.',flush=True)
if __name__=='__main__':
    main()
