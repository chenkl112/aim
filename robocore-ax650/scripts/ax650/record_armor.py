#!/usr/bin/env python3
"""通过 SSH 采集红色装甲视频；时间戳为取帧后的主机单调时间，不是曝光时间。"""
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

REPO = Path(__file__).resolve().parents[2]


def scalar_section(text, section):
    """读取本项目配置中的简单标量；不修改原始 TOML，也不解析标定数组。"""
    active = False
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('['):
            active = line.split('#', 1)[0].strip() == '[' + section + ']'
        elif active:
            match = re.match(r'(source|width|height|fps|exposure_us|gain_db|enemy_color)\s*=\s*(.+)', line)
            if match:
                values[match[1]] = ast.literal_eval(match[2])
    return values


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='默认读取自瞄 systemd 服务实际加载的 TOML')
    parser.add_argument('--output', type=Path, help='新建目录，默认 records/red-时间戳')
    parser.add_argument('--seconds', type=float, default=10, help='录制秒数；缓冲模式默认 10 秒')
    parser.add_argument('--fps', type=float, default=120, help='缓冲模式相机帧率；实际帧间隔见 frames.csv')
    parser.add_argument('--mode', choices=['buffered', 'stream'], default='buffered',
                        help='buffered: 高速采集到内存后编码；stream: 边采集边编码')
    parser.add_argument('--segment-seconds', type=float, default=10, help='分段时长，默认 10 秒')
    parser.add_argument('--codec', choices=['MJPG', 'FFV1'], default='MJPG',
                        help='MJPG 同 SP25；FFV1 无损但更耗 CPU/磁盘')
    parser.add_argument('--min-free-gb', type=float, default=1)
    parser.add_argument('--no-display', action='store_true', help='关闭 AX650 本机全屏预览（默认开启）')
    parser.add_argument('--preview-gain', type=float, default=8.0,
                        help='只增亮屏幕预览，默认 8 倍；录像原图不变，1 表示原始亮度')
    parser.add_argument('--probe-display', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--check', action='store_true', help='仅检查依赖、配置和编码器，不打开相机')
    args = parser.parse_args(argv)
    for key in ('seconds', 'fps', 'segment_seconds', 'min_free_gb', 'preview_gain'):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0 or (key != 'seconds' and value == 0):
            parser.error(key + ' must be finite and positive (seconds may be zero)')
    if args.fps > 200:
        parser.error('--fps must be <= 200')
    if args.preview_gain > 32:
        parser.error('--preview-gain must be <= 32')
    if args.mode == 'buffered' and args.seconds == 0:
        parser.error('buffered mode requires a finite --seconds; use --mode stream for unlimited capture')
    return args


def effective_camera_config():
    """Follow the effective service command, including systemd drop-in overrides."""
    if os.environ.get('ARMOR_CONFIG'):
        return Path(os.environ['ARMOR_CONFIG']).resolve()
    try:
        result = subprocess.run(['systemctl', 'show', 'robocore-ax650.service',
                                 '--property=ExecStart', '--value'],
                                capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0:
        paths = re.findall(r'(?:^|[\s=])([^\s;{}\"\']+\.toml)(?=\s|;|$)', result.stdout)
        if paths:
            selected = Path(paths[0])
            if not selected.is_absolute():
                selected = REPO / selected
            if not selected.is_file():
                raise FileNotFoundError('Self-aim service config is missing: ' + str(selected))
            return selected.resolve()
    return REPO / 'config/ax650_rm27.toml'


def load_settings(args):
    if args.config is None:
        args.config = effective_camera_config()
    source = args.config.read_bytes()
    camera = scalar_section(source.decode('utf-8-sig'), 'camera')
    if not str(camera.get('source', '')).startswith('mvs://') or not camera['source'][6:]:
        raise ValueError('camera.source must be mvs://SERIAL')
    for key in ('width', 'height'):
        if type(camera.get(key)) is not int or camera[key] <= 0:
            raise ValueError('Invalid camera.' + key)
    for key in ('exposure_us',):
        if not math.isfinite(camera.get(key, 0)) or camera.get(key, 0) <= 0:
            raise ValueError('Invalid camera.' + key)
    if not math.isfinite(camera.get('fps', -1)) or camera.get('fps', -1) < 0:
        raise ValueError('camera.fps must be finite and nonnegative (0 means unlimited)')
    if camera['fps'] > 200 or (camera['fps'] > 0 and args.fps > camera['fps']):
        raise ValueError('Require save FPS <= camera.fps <= 200, or camera.fps = 0')
    if 'gain_db' in camera and (not math.isfinite(camera['gain_db']) or not 0 <= camera['gain_db'] <= 48):
        raise ValueError('camera.gain_db must be finite and between 0 and 48 dB')
    # 颜色标签不会过滤相机画面，完整保存背景和所有目标。
    return source, camera


def check_dependencies(args):
    destination = (args.output or REPO / 'records').resolve()
    if args.output and destination.exists():
        raise FileExistsError('Output directory already exists: ' + str(destination))
    while not destination.exists():
        destination = destination.parent
    if not destination.is_dir():
        raise ValueError('Output parent is not a directory: ' + str(destination))
    if shutil.disk_usage(destination).free < args.min_free_gb * 1024**3:
        raise RuntimeError('Free disk below --min-free-gb')
    import cv2
    import numpy as np
    sys.path.insert(0, '/opt/MVS/Samples/aarch64/Python/MvImport')
    import MvCameraControl_class  # noqa: F401
    with tempfile.TemporaryDirectory(prefix='armor-codec-') as temporary:
        path = str(Path(temporary) / 'probe.avi')
        writer = open_writer(path, args.codec, args.fps, (64, 48))
        if not writer.isOpened():
            raise RuntimeError('Video encoder unavailable: ' + args.codec)
        try:
            writer.write(np.zeros((48, 64, 3), np.uint8))
        finally:
            writer.release()
        reader = cv2.VideoCapture(path)
        try:
            if not reader.read()[0]:
                raise RuntimeError('Encoded test video cannot be read')
        finally:
            reader.release()
    if not args.no_display:
        check_display()


def open_writer(path, codec, fps, size):
    import cv2
    # 使用 libjpeg 编码原尺寸图像，FFmpeg 只封装；板载旧 OpenCV MJPEG 在 1080 行有帧尾错误。
    ffmpeg = shutil.which('ffmpeg')
    if codec == 'MJPG' and ffmpeg:
        return MjpegWriter(ffmpeg, path, fps)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)


class MjpegWriter:
    """逐帧 JPEG 经管道封装 AVI，不二次压缩，保留原图尺寸。"""
    def __init__(self, ffmpeg, path, fps):
        self.closed = False
        self.errors = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                [ffmpeg, '-hide_banner', '-loglevel', 'error', '-n', '-f', 'image2pipe',
                 '-framerate', str(fps), '-vcodec', 'mjpeg', '-i', 'pipe:0',
                 '-an', '-c:v', 'copy', '-f', 'avi', str(path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.errors,
                start_new_session=True)
        except Exception:
            self.errors.close()
            raise

    def isOpened(self):
        return not self.closed and self.process.poll() is None

    def write(self, image):
        import cv2
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError('JPEG encoding failed')
        self.process.stdin.write(encoded.tobytes())
        self.process.stdin.flush()

    def release(self):
        if self.closed:
            return
        self.closed = True
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise RuntimeError('Video finalization timed out')
            if code:
                self.errors.seek(0)
                raise RuntimeError('Video mux failed: ' + self.errors.read().decode(errors='replace')[-1500:])
        finally:
            self.errors.close()


def check_display():
    """单独进程试开窗口，隔离 Qt 无法连接显示器时的 abort，检查时不占用相机。"""
    try:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--probe-display'],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('AX650 display check timed out; check DISPLAY and XAUTHORITY') from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1500:]
        raise RuntimeError('AX650 display unavailable. Check DISPLAY/XAUTHORITY and use an OpenCV '
                           'build with GUI support. Use --no-display only for headless recording.\n' + detail)


def probe_display():
    import cv2
    import numpy as np
    name = 'AX650 recorder display check'
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    try:
        cv2.imshow(name, np.zeros((120, 160, 3), np.uint8))
        cv2.waitKey(50)
    finally:
        cv2.destroyWindow(name)


class ScreenPreview:
    """在采集主线程刷新本机窗口；只绘制独立预览画布，不改动保存的图像。"""
    name = 'AX650 ARMOR RECORDING'

    def __init__(self, gain=1.0):
        import cv2
        self.next_frame = 0.
        self.gain = gain
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        try:
            cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except Exception:
            cv2.destroyWindow(self.name)
            raise

    def show(self, image, elapsed, count):
        import cv2
        import numpy as np
        now = time.monotonic()
        if now < self.next_frame:
            return False
        self.next_frame = now + 1 / 15
        # 16:9 黑边画布保持相机画面比例，降低预览绘制开销。
        canvas = np.zeros((720, 1280, 3), np.uint8)
        height, width = image.shape[:2]
        scale = min(1280 / width, 720 / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        x, y = (1280 - size[0]) // 2, (720 - size[1]) // 2
        view = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        if self.gain != 1:
            view = cv2.convertScaleAbs(view, alpha=self.gain)
        canvas[y:y + size[1], x:x + size[0]] = view
        cv2.rectangle(canvas, (0, 0), (1279, 48), (0, 0, 0), -1)
        cv2.putText(canvas, f'REC  RED ARMOR  {elapsed:.1f}s  frames={count}  VIEW x{self.gain:g}  Q/ESC: save',
                    (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 80, 255), 2, cv2.LINE_AA)
        cv2.imshow(self.name, canvas)
        key = cv2.waitKey(1) & 0xFF
        return key in (27, ord('q'), ord('Q')) or cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) == 0

    def close(self):
        import cv2
        try:
            cv2.destroyWindow(self.name)
        except cv2.error:
            pass  # 用户可能已经关闭窗口。


def write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def record(args, source, camera, frame_source=None):
    import cv2
    if frame_source is None:
        from record_mvs import frames
        frame_source = frames
    cv2.setNumThreads(2)
    output = (args.output or REPO / 'records' / datetime.now().strftime('red-%Y%m%d-%H%M%S-%f')).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source.toml').write_bytes(source)
    (output / 'snapshots').mkdir()
    session = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'target_color': 'red',
        'source_config': str(args.config.resolve()),
        'source_config_sha256': hashlib.sha256(source).hexdigest(),
        'camera_requested': camera, 'save_fps_limit': args.fps, 'codec': args.codec,
        'screen_preview': not args.no_display,
        'screen_preview_gain': args.preview_gain,
        'image_coordinates': 'BGR, rotated 180 degrees, same as live detector, no overlays',
        'timestamps': 'host monotonic seconds after SDK read; not hardware exposure time',
        'pose_data': 'not collected; detection dataset only, not a full tracking replay',
        'snapshot_format': 'lossless PNG once per second, from same source as video',
        'status': 'recording', 'frames': 0, 'segments': [],
    }
    metadata = output / 'session.json'
    write_json(metadata, session)
    stopped = threading.Event()
    stop_reason = ['duration']

    def stop(signum, _frame):
        stop_reason[0] = signal.Signals(signum).name
        stopped.set()

    handlers = {}
    for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        if hasattr(signal, name):
            number = getattr(signal, name)
            handlers[number] = signal.signal(number, stop)
    settings = {}
    intrinsics = dict(camera_id=camera['source'][6:], image_width=camera['width'],
                      image_height=camera['height'], exposure_us=camera['exposure_us'])
    if 'gain_db' in camera:
        intrinsics['gain_db'] = camera['gain_db']
    # 标定脚本的环境变量不能悄悄覆盖此次录制曝光。
    os.environ['MVS_EXPOSURE_US'] = str(camera['exposure_us'])
    stream = frame_source(intrinsics, stopped, settings, fps=camera['fps'])
    writer = None
    count = 0
    first = previous_saved = segment_start = None
    previous_id = None
    missing = 0
    next_snapshot = 0.
    next_report = 0.
    started = time.monotonic()
    error = None
    preview = None
    print('RECORD_DIR=' + str(output), flush=True)
    if getattr(args, 'save_every_frame', False):
        print('Encoding buffered RED armor frames. Wait for SAVED before leaving.', flush=True)
    else:
        print('Recording RED armor. Ctrl+C saves and exits.', flush=True)
    try:
        if not args.no_display:
            preview = ScreenPreview(gain=args.preview_gain)
        with (output / 'frames.csv').open('w', newline='', encoding='utf-8') as table:
            rows = csv.writer(table)
            rows.writerow(['index', 'segment', 'segment_frame', 'time_s', 'host_monotonic_s',
                           'camera_frame_number', 'device_timestamp_ticks', 'missing_camera_frames'])
            for stamp, image in stream:
                stamp = settings.get('host_capture_monotonic', stamp)
                if stopped.is_set():
                    break
                if first is None:
                    first = stamp
                elapsed = stamp - first
                if args.seconds and elapsed >= args.seconds:
                    break
                frame_id = settings.get('frame_number')
                if frame_id is not None and previous_id is not None:
                    gap = (frame_id - previous_id) & 0xFFFFFFFF
                    if 1 < gap < 0x80000000:
                        missing += gap - 1
                previous_id = frame_id
                if (not getattr(args, 'save_every_frame', False) and
                        previous_saved is not None and stamp - previous_saved < 1 / args.fps):
                    continue
                if shutil.disk_usage(output).free < args.min_free_gb * 1024**3:
                    raise RuntimeError('Free disk below --min-free-gb; recording stopped')
                if image.shape != (camera['height'], camera['width'], 3):
                    raise RuntimeError('Camera image size differs from config')
                if settings.get('pixel_type') == 0x01080001:
                    raise RuntimeError('Mono8 cannot diagnose red armor color; use a color pixel format')
                image = cv2.rotate(image, cv2.ROTATE_180)
                if writer is None or elapsed - segment_start >= args.segment_seconds:
                    if writer is not None:
                        writer.release()
                    filename = 'video-%03d.avi' % len(session['segments'])
                    writer = open_writer(output / filename, args.codec, args.fps,
                                         (camera['width'], camera['height']))
                    if not writer.isOpened():
                        raise RuntimeError('Cannot open video writer: ' + filename)
                    segment_start = elapsed
                    session['segments'].append(dict(file=filename, start_s=elapsed, frames=0))
                segment = session['segments'][-1]
                writer.write(image)
                rows.writerow([count, segment['file'], segment['frames'], f'{elapsed:.9f}',
                               f'{stamp:.9f}', frame_id, settings.get('device_timestamp_ticks'), missing])
                segment['frames'] += 1
                segment['end_s'] = elapsed
                count += 1
                previous_saved = stamp
                if elapsed >= next_snapshot:
                    if not cv2.imwrite(str(output / 'snapshots' / ('frame-%06d.png' % (count - 1))), image):
                        raise RuntimeError('Cannot write PNG snapshot')
                    next_snapshot = elapsed + 1
                if elapsed >= next_report:
                    table.flush()
                    session.update(frames=count, camera_readback=settings.copy(), duration_s=elapsed)
                    write_json(metadata, session)
                    measured = (count - 1) / elapsed if elapsed else 0
                    print(f'{elapsed:5.1f}s | saved={count} | actual={measured:.1f} FPS | '
                          f'camera gaps={missing}', flush=True)
                    next_report = elapsed + 2
                if preview is not None and preview.show(image, elapsed, count):
                    stop_reason[0] = 'preview_closed'
                    stopped.set()
                    break
            if count == 0:
                raise RuntimeError('No frames recorded')
            if not stopped.is_set() and (not args.seconds or elapsed < args.seconds):
                raise RuntimeError('Camera stream ended unexpectedly')
    except Exception as exc:
        error = str(exc)
    finally:
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:
                error = error or str(exc)
        try:
            stream.close()
        finally:
            if preview is not None:
                preview.close()
            for number, handler in handlers.items():
                signal.signal(number, handler)
            duration = (previous_saved - first) if count else 0
            session.update(status='error' if error else 'finished', error=error,
                           stop_reason=stop_reason[0], frames=count, duration_s=duration,
                           actual_saved_fps=(count - 1) / duration if duration else 0,
                           wall_seconds=time.monotonic() - started, camera_readback=settings,
                           missing_camera_frames=missing)
            write_json(metadata, session)
    if error:
        raise RuntimeError(error + '; partial dataset: ' + str(output))
    print(f'SAVED {count} frames: {output}', flush=True)
    return output


def main():
    args = arguments()
    if args.probe_display:
        probe_display()
        return
    source, camera = load_settings(args)
    if args.mode == 'buffered':
        from record_burst import memory_plan
        memory_plan(args, camera)
    check_dependencies(args)
    if args.check:
        print(f'CHECK OK: config={args.config}, {camera["source"]}, '
              f'{camera["width"]}x{camera["height"]}, {camera["exposure_us"]} us, '
              f'gain={camera.get("gain_db", "auto")} dB, target=red, codec={args.codec}')
        return
    if args.mode == 'buffered':
        from record_burst import record_buffered
        record_buffered(args, source, camera)
    else:
        record(args, source, camera)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('ERROR: ' + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
