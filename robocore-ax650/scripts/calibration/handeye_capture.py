#!/usr/bin/env python3
"""Capture fixed circle-board poses with a read-only RM27 feedback channel."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import threading
import time
from urllib.parse import urlparse
import cv2
import numpy as np
from circle_grid import find_grid, ordered_grid, object_points
from rm27_feedback import Feedback


PAGE = '''<!doctype html><meta charset="utf-8"><title>CS016 外参采集</title>
<style>
body{margin:0;background:#000;color:#e4ecf4;font:16px sans-serif}
#stage{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}
canvas{width:min(100vw,calc(100vh * 4 / 3));height:auto;max-height:100vh;aspect-ratio:4/3;background:#000}
#toolbar{position:fixed;top:0;left:0;right:0;z-index:2;padding:8px 18px;background:rgba(12,20,30,.78)}
button{padding:8px 14px;margin:4px;font-size:15px}#status{display:inline;white-space:pre-wrap}
summary{cursor:pointer}details p{max-width:1100px}
</style>
<div id="stage"><canvas id="view" width="960" height="720"></canvas></div>
<div id="toolbar"><strong>CS016 外参标定 · 180° 倒装预览 · 7×7 / 20 mm</strong>
<button onclick="freeze()">1. 冻结姿态</button>
<button onclick="save()">2. 点击 O、+X 后保存</button>
<button onclick="live=true;points=[];message('实时预览')">实时预览</button>
<span id="status">正在连接…</span>
<details><summary>操作说明</summary><p>固定标定板，移动云台 yaw / pitch，每个姿态停稳至少 0.7 秒。
在板外贴两个标记：O 对应一个最外角圆点，+X 对应该边另一端的角圆点。
先冻结，再依次点击 O、+X 圆心，最后保存。整轮保持同一块板和同一组标记，不能移动板或底盘。</p></details></div>
<script>
let live=true,points=[],frozen=null,base=null;const canvas=document.querySelector('#view'),ctx=canvas.getContext('2d');
function message(t){document.querySelector('#status').textContent=t}
async function request(path,body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});const v=await r.json();if(!r.ok)throw Error(v.error);return v}
async function draw(path){const r=await fetch(path);if(!r.ok)return;const bmp=await createImageBitmap(await r.blob());ctx.drawImage(bmp,0,0,canvas.width,canvas.height);base=ctx.getImageData(0,0,canvas.width,canvas.height)}
async function freeze(){try{frozen=await request('/freeze');live=false;points=[];await draw('/frozen.jpg?'+frozen.id);message('先点击固定的 O 角圆心，再点击同一边的 +X 角圆心。')}catch(e){message(e.message)}}
canvas.onclick=e=>{if(live||!frozen)return;const r=canvas.getBoundingClientRect();if(points.length===2)points=[];points.push([(e.clientX-r.left)*frozen.width/r.width,(e.clientY-r.top)*frozen.height/r.height]);ctx.putImageData(base,0,0);points.forEach((p,i)=>{const x=p[0]*canvas.width/frozen.width,y=p[1]*canvas.height/frozen.height;ctx.strokeStyle='#ffce40';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y,10,0,7);ctx.stroke();ctx.font='22px sans-serif';ctx.fillStyle='#ffce40';ctx.fillText(i?'X':'O',x+13,y)})};
async function save(){try{if(points.length!==2)throw Error('请先点击 O 和 +X 两个角圆心');const r=await request('/capture',{id:frozen.id,anchors:points});live=true;points=[];message('已保存 '+r.count+' 组。改变 yaw / pitch 后停稳，再采集。')}catch(e){message(e.message)}}
let busy=false;setInterval(async()=>{if(busy||!live)return;busy=true;try{await draw('/preview.jpg?'+Date.now());const s=await(await fetch('/status')).json();message('采集 '+s.captures+' 组 | IMU '+(s.feedback.online?'在线':'离线')+' | 有效反馈 '+s.feedback.frames+' 帧 | 曝光 '+(s.camera_settings.exposure_us||'--')+' μs | '+(s.camera_error||'相机在线')+(s.feedback.error?' | '+s.feedback.error:''))}catch(e){message(e.message)}finally{busy=false}},700);
</script>'''


class Capture:
    def __init__(self, args):
        self.rotate_display = args.rotate_display
        self.intrinsics = json.loads(Path(args.intrinsics).read_text())
        self.output = Path(args.output)
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output/'images').mkdir()
        self.K = np.asarray(self.intrinsics['camera_matrix'], float)
        self.D = np.asarray(self.intrinsics['distortion_coefficients'], float)
        self.size = (self.intrinsics['image_width'], self.intrinsics['image_height'])
        if (self.intrinsics['grid_columns'], self.intrinsics['grid_rows'],
                self.intrinsics['circle_center_spacing_mm']) != (7, 7, 20):
            raise ValueError('This tool requires the calibrated 7x7 / 20 mm circle board')
        (self.output/'intrinsics.json').write_text(json.dumps(self.intrinsics, indent=2))
        source = Path(args.config).read_bytes()
        (self.output/'source.toml').write_bytes(source)
        (self.output/'session.json').write_text(json.dumps({
            'protocol':'995ae3f', 'quaternion':'wxyz, IMU body to absolute',
            'source_config_sha256':hashlib.sha256(source).hexdigest(),
            'board':'fixed symmetric circles 7x7, pitch 0.02 m; O and +X manually identified',
            'sampling':'stationary poses; image and UART timestamps on the same board clock'}, indent=2))
        self.feedback = Feedback(args.port)
        self.lock = threading.Lock()
        self.capture_lock = threading.Lock()
        self.frame = None
        self.frozen = None
        self.error = ''
        self.camera_settings = {}
        self.preview_lut = np.round((np.arange(256)/255.)**.60*255).astype(np.uint8)
        self.camera_frames = 0
        self.camera_dropped = 0
        self.saved = []
        self.stopped = threading.Event()
        from mvs_camera import Camera
        self.camera_worker=Camera(self.intrinsics,self.publish_frame,self.set_camera_error,self.set_camera_settings)
        self.worker = threading.Thread(target=self.camera_worker.run, daemon=True)
        self.worker.start()

    def publish_frame(self,stamp,frame,count):
        self.camera_frames=count
        with self.lock:
            self.frame=(stamp,frame)

    def set_camera_error(self,error):
        self.error=error

    def set_camera_settings(self,settings):
        self.camera_settings=dict(settings)

    def freeze(self):
        with self.capture_lock:
            with self.lock:
                frame = self.frame
            if frame is None or time.monotonic()-frame[0] > .8:
                raise ValueError(self.error or 'Waiting for camera image')
            pose = self.feedback.stationary(frame[0])
            identity = time.monotonic_ns()
            self.frozen = {'id':identity, 'image_time':frame[0], 'image':frame[1], **pose}
            return {'id':identity, 'width':self.size[0], 'height':self.size[1], **pose,
                    'yaw_rad':self.feedback.status()['yaw_rad'], 'pitch_rad':self.feedback.status()['pitch_rad']}

    def capture(self, request):
        with self.capture_lock:
            frame = self.frozen
            if frame is None or request.get('id') != frame['id']:
                raise ValueError('Freeze a new pose first')
            centers = find_grid(frame['image'])
            if centers is None:
                raise ValueError('All 49 circle centers must be clearly visible')
            anchors = np.asarray(request.get('anchors'),float)
            if self.rotate_display == 180 and anchors.shape == (2,2):
                anchors = np.asarray(self.size)-1-anchors
            centers = ordered_grid(centers, anchors)
            ok, rv, tv = cv2.solvePnP(object_points()/1000, centers, self.K, self.D)
            if not ok or tv[2, 0] <= 0:
                raise ValueError('Circle-board pose estimation failed')
            projected, _ = cv2.projectPoints(object_points()/1000, rv, tv, self.K, self.D)
            rms = float(np.sqrt(np.mean(np.sum((projected-centers)**2, axis=2))))
            if not np.isfinite(rms) or rms > 1:
                raise ValueError('Reprojection RMS exceeds 1 px: check clicks, detections, and focus')
            q = np.asarray(frame['q_wxyz'])
            if any(2*np.arccos(np.clip(abs(q @ np.asarray(s['q_wxyz'])),0,1)) < np.radians(2)
                   for s in self.saved):
                raise ValueError('Pose too similar: change yaw or pitch by at least 2 degrees')
            filename = 'images/pose_%03d.png' % (len(self.saved)+1)
            if not cv2.imwrite(str(self.output/filename), frame['image']):
                raise RuntimeError('Cannot save raw image')
            sample = {k:frame[k] for k in ('q_wxyz','image_time','stationary_angle_deg','feedback_age_ms','yaw_rad','pitch_rad')}
            sample.update(image=filename, centers_xy=centers.reshape(-1,2).tolist(),
                          reprojection_rms_px=rms, rvec=rv.ravel().tolist(), tvec_m=tv.ravel().tolist())
            self.saved.append(sample)
            temporary = self.output/'samples.json.tmp'
            temporary.write_text(json.dumps(self.saved, indent=2))
            temporary.replace(self.output/'samples.json')
            self.frozen = None
            return {'count':len(self.saved), 'reprojection_rms_px':rms}

    def image(self, frozen):
        with self.lock:
            frame = self.frozen['image'] if frozen and self.frozen else (None if self.frame is None else self.frame[1])
        if frame is None:
            return None
        if self.rotate_display == 180:
            frame = cv2.rotate(frame,cv2.ROTATE_180)
        frame = cv2.LUT(frame,self.preview_lut)
        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return encoded.tobytes() if ok else None

    def close(self):
        self.stopped.set()
        self.camera_worker.stop()
        self.worker.join(timeout=4)
        self.feedback.close()


def serve(args):
    capture = Capture(args)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, body, kind='application/json'):
            if kind == 'application/json':
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                self.respond(200, PAGE.encode(), 'text/html; charset=utf-8')
            elif path == '/status':
                self.respond(200, {'captures':len(capture.saved), 'feedback':capture.feedback.status(),
                                   'camera_error':capture.error, 'camera_frames_ready':capture.frame is not None,
                                   'camera_settings':capture.camera_settings, 'camera_frames':capture.camera_frames, 'camera_dropped':capture.camera_dropped,
                                   'camera_age_ms':None if capture.frame is None else round((time.monotonic()-capture.frame[0])*1000,1)})
            elif path in ('/preview.jpg','/frozen.jpg'):
                data = capture.image(path == '/frozen.jpg')
                self.respond(200, data, 'image/jpeg') if data else self.respond(503, {'error':'No frame yet'})
            else:
                self.respond(404, {'error':'Not found'})

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 <= length <= 4096:
                    raise ValueError('Request too large')
                request = json.loads(self.rfile.read(length) or b'{}')
                if self.path == '/arm':
                    result = capture.feedback.arm()
                elif self.path == '/hold':
                    result = capture.feedback.command(0,0,hold=True)
                elif self.path == '/command':
                    if capture.frame is None or time.monotonic()-capture.frame[0] > .8 or capture.error:
                        raise ValueError('Cannot move: camera frame is stale')
                    result = capture.feedback.command(float(request['yaw_rad']),float(request['pitch_rad']))
                elif self.path == '/command_delta':
                    if capture.frame is None or time.monotonic()-capture.frame[0] > .8 or capture.error:
                        raise ValueError('Cannot move: camera frame is stale')
                    result = capture.feedback.command_delta(float(request['yaw_delta_rad']),
                                                           float(request['pitch_delta_rad']))
                elif self.path == '/freeze':
                    result = capture.freeze()
                elif self.path == '/capture':
                    result = capture.capture(request)
                else:
                    self.respond(404, {'error':'Not found'})
                    return
                self.respond(200, result)
            except (ValueError, RuntimeError, cv2.error) as error:
                self.respond(409, {'error':str(error)})

    server = ThreadingHTTPServer((os.environ.get('HANDEYE_BIND', '127.0.0.1'), args.http_port), Handler)
    server.timeout = .2
    stopping = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    print('CAPTURE_READY http://127.0.0.1:%d output=%s' % (args.http_port, capture.output), flush=True)
    try:
        while not stopping.is_set():
            server.handle_request()
    finally:
        server.server_close()
        capture.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intrinsics', required=True)
    parser.add_argument('--config', default='config/ax650_rm27.toml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--port', default='/dev/ttyS4')
    parser.add_argument('--http-port', type=int, default=8765)
    parser.add_argument('--rotate-display',type=int,choices=(0,180),default=180)
    cv2.setNumThreads(2)
    serve(parser.parse_args())
