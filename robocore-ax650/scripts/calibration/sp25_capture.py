#!/usr/bin/env python3
"""Stationary RM27/MVS capture for sp_vision_25's IPPE + Tsai solver."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import threading
import time

import cv2
import numpy as np

from circle_grid import find_grid
from handeye_capture import Capture

UPSTREAM = 'https://github.com/chenkl112/sp_vision_25'
REVISION = '604e11943b7dc3a8b466cce6d72079e5d271b2b7'
PAGE = '''<!doctype html><meta charset="utf-8"><title>SP25 手眼标定</title>
<style>body{margin:0;background:#000;color:white;font:18px sans-serif;
height:100vh;display:flex;flex-direction:column;overflow:hidden}
#stage{order:1;flex:1;min-height:0;display:flex;align-items:center;justify-content:center}
#view{display:block;width:100%;height:100%;min-width:0;min-height:0;object-fit:contain}
#bar{order:0;flex:none;box-sizing:border-box;background:#101820;padding:10px 16px}
button{font:inherit;padding:8px 16px}#result{color:#ffe08a}</style>
<div id="stage"><img id="view"></div><div id="bar">
SP25 手眼标定 · 7×7 / 20 mm · 曝光 __EXPOSURE_MS__ ms · 倒装预览
<button id="save">停稳后拍摄（回车 / S）</button>
<div id="status">连接中</div><div id="result">固定标定板和底盘，用遥控器移动云台。</div></div>
<script>
let busy=false;const el=id=>document.getElementById(id);
async function capture(){if(busy)return;busy=true;el('save').disabled=true;
try{const r=await fetch('/capture',{method:'POST'});const v=await r.json();
if(!r.ok)throw Error(v.error);el('result').textContent=`已保存 ${v.count} / __TOTAL__，重投影 ${v.reprojection_rms_px.toFixed(3)} px。移动到下一姿态。`;
}catch(e){el('result').textContent=e.message;}finally{busy=false;el('save').disabled=false;}}
el('save').onclick=capture;
document.onkeydown=e=>{if(e.repeat)return;if(e.key==='Enter'||e.key.toLowerCase()==='s'){e.preventDefault();capture();}};
let previewBusy=false;
setInterval(async()=>{if(previewBusy)return;previewBusy=true;
try{const r=await fetch('/preview.jpg');if(r.ok){const old=el('view').src;el('view').src=URL.createObjectURL(await r.blob());if(old.startsWith('blob:'))URL.revokeObjectURL(old);}
const s=await(await fetch('/status')).json();el('status').textContent=`已保存 ${s.captures} / __TOTAL__ | IMU ${s.feedback.online?'在线':'离线'} | 曝光 ${s.camera_settings.exposure_us??'--'} μs | ${s.board_visible?'49 个圆点可见':'等待完整圆点板'} | ${s.camera_error||''}`;
}catch(e){el('status').textContent=e.message;}finally{previewBusy=false;}},500);
</script>'''


def orient_grid(centers, previous):
    """Track lattice identities by image orientation, independently of IMU fitting."""
    grid = np.asarray(centers, np.float32).reshape(7, 7, 2)
    choices = [np.rot90(g, k) for g in (grid, grid[:, ::-1]) for k in range(4)]
    def unit(g):
        centered = g - g.mean(axis=(0, 1))
        return centered / np.sqrt(np.mean(centered**2))
    if previous is None:
        # Raw images are inverted. Start at the upper-left in the upright preview.
        best = max(choices, key=lambda g: float(g[0, 0].sum() - g[0, 1, 0] + g[0, 0, 0]))
    else:
        scores = [float(np.mean((unit(g) - unit(previous))**2)) for g in choices]
        order = np.argsort(scores)
        if scores[order[0]] > .25 or scores[order[1]] - scores[order[0]] < .2:
            raise ValueError('点序方向不明确，请回到上一位置附近，保持标定板方向固定')
        best = choices[order[0]]
    return np.ascontiguousarray(best)


class SP25Capture(Capture):
    def __init__(self, args):
        super().__init__(args)
        self.action_lock = threading.Lock()
        self.previous_grid = None
        self.board_visible = False
        self.requested_exposure = args.exposure_us
        session = json.loads((self.output / 'session.json').read_text())
        session.update(upstream=UPSTREAM, upstream_commit=REVISION,
                       solver='SOLVEPNP_IPPE + CALIB_HAND_EYE_TSAI',
                       exposure_us=args.exposure_us, serial_commands='none',
                       image_coordinates='raw unrotated 1440x1080',
                       preview_rotation_deg=180,
                       board='fixed 7x7 symmetric circles, 20 mm pitch',
                       ordering='continuous image-grid orientation; board must remain fixed')
        (self.output / 'session.json').write_text(json.dumps(session, indent=2))
        self.export_dir = self.output / 'sp25'
        self.export_dir.mkdir()

    def capture_one(self):
        with self.action_lock:
            if abs(self.camera_settings.get('exposure_us', 0) - self.requested_exposure) > 1:
                raise ValueError(f'等待相机确认 {self.requested_exposure:g} μs 曝光')
            frozen = self.freeze()
            frame = self.frozen
            centers = find_grid(frame['image'])
            if centers is None:
                raise ValueError('未检测到完整 49 个圆点，请让标定板完整进入画面')
            grid = orient_grid(centers, self.previous_grid)
            xy = grid.reshape(-1, 2)
            if np.any(xy.min(axis=0) < 15) or np.any(xy.max(axis=0) > np.asarray(self.size)-16):
                raise ValueError('圆点太靠近边缘，请向画面中部调整')
            # Existing ordered_grid expects O and its adjacent +X circle.
            anchors = np.asarray([grid[0, 0], grid[0, 1]], float)
            anchors = np.asarray(self.size)-1-anchors
            result = self.capture({'id':frozen['id'], 'anchors':anchors.tolist()})
            self.previous_grid = grid.copy()
            sample = self.saved[-1]
            sample['camera_settings'] = self.camera_settings.copy()
            (self.output / 'samples.json.tmp').write_text(json.dumps(self.saved, indent=2))
            (self.output / 'samples.json.tmp').replace(self.output / 'samples.json')
            number = result['count']
            if not cv2.imwrite(str(self.export_dir / f'{number}.jpg'), frame['image'],
                               [cv2.IMWRITE_JPEG_QUALITY, 100]):
                raise RuntimeError('原图已保存，但 SP25 JPG 导出失败')
            (self.export_dir / f'{number}.txt').write_text(
                ' '.join(format(v, '.17g') for v in sample['q_wxyz']) + '\n')
            print(json.dumps({'event':'capture', **result,
                              'yaw_deg':float(np.degrees(sample['yaw_rad'])),
                              'pitch_deg':float(np.degrees(sample['pitch_rad']))}), flush=True)
            return result

    def preview(self):
        with self.lock:
            frame = None if self.frame is None else self.frame[1]
        if frame is None:
            return None
        display = cv2.rotate(frame, cv2.ROTATE_180)
        # Detection only annotates the preview. Raw saved images retain calibration pixels.
        small = cv2.resize(display, (720, 540), interpolation=cv2.INTER_AREA)
        centers = find_grid(small)
        self.board_visible = centers is not None
        if centers is not None:
            cv2.drawChessboardCorners(small, (7, 7), centers, True)
        success, encoded = cv2.imencode('.jpg', small)
        return encoded.tobytes() if success else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intrinsics', default='calibration/cs016/intrinsics.json')
    parser.add_argument('--config', default='config/ax650_rm27.toml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--port', default='/dev/ttyS4')
    parser.add_argument('--exposure-us', type=float, default=50000)
    parser.add_argument('--total', type=int, default=20)
    parser.add_argument('--http-port', type=int, default=8765)
    args = parser.parse_args()
    args.rotate_display = 180
    os.environ['MVS_EXPOSURE_US'] = str(args.exposure_us)
    cv2.setNumThreads(2)
    capture = SP25Capture(args)
    page = PAGE.replace('__EXPOSURE_MS__', f'{args.exposure_us / 1000:g}')
    page = page.replace('__TOTAL__', str(args.total))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, body, kind='application/json'):
            data = json.dumps(body).encode() if kind == 'application/json' else body
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == '/':
                self.reply(200, page.encode(), 'text/html; charset=utf-8')
            elif self.path == '/status':
                self.reply(200, {'captures':len(capture.saved),
                                'feedback':capture.feedback.status(),
                                'camera_settings':capture.camera_settings,
                                'camera_error':capture.error,
                                'camera_frames':capture.camera_frames,
                                'board_visible':capture.board_visible,
                                'dataset':str(capture.output)})
            elif self.path == '/preview.jpg':
                data = capture.preview()
                if data is None:
                    self.reply(503, {'error':'等待相机图像'})
                else:
                    self.reply(200, data, 'image/jpeg')
            else:
                self.reply(404, {'error':'Not found'})

        def do_POST(self):
            if self.path != '/capture':
                self.reply(404, {'error':'Only manual capture is supported'})
                return
            try:
                self.reply(200, capture.capture_one())
            except (ValueError, RuntimeError, cv2.error) as error:
                self.reply(409, {'error':str(error)})

    server = ThreadingHTTPServer(('127.0.0.1', args.http_port), Handler)
    server.timeout = .2
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    print(f'SP25_CAPTURE_READY http://127.0.0.1:{args.http_port} {args.output}', flush=True)
    try:
        while not stopped.is_set():
            server.handle_request()
    finally:
        server.server_close()
        capture.close()


if __name__ == '__main__':
    main()
