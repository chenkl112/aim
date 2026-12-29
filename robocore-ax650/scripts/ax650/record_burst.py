"""Bounded RAM capture: the camera never waits for JPEG, PNG, disk, or the GUI."""
import copy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import signal
import threading
import time


def memory_plan(args, camera, available=None):
    if not args.seconds or args.seconds <= 0:
        raise ValueError('Buffered recording requires a finite positive --seconds')
    capacity = math.ceil(args.seconds * args.fps * 1.10) + 16
    required = capacity * camera['width'] * camera['height']
    if available is None:
        fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(fields['MemAvailable'].strip().split()[0]) * 1024
    reserve = 768 * 1024**2
    if required > available - reserve:
        limit = max(0, ((available - reserve) // (camera['width'] * camera['height']) - 16)
                    / (args.fps * 1.10))
        raise RuntimeError(f'RAM buffer needs {required / 1024**3:.2f} GiB plus 768 MiB reserve; '
                           f'use --seconds {max(1, int(limit))} or less, or --mode stream')
    return capacity, required


def capture(args, camera, frame_source=None, available=None, preview_factory=None):
    import cv2
    import numpy as np
    if frame_source is None:
        from record_mvs import frames
        frame_source = frames
    if preview_factory is None:
        from record_armor import ScreenPreview
        preview_factory = lambda: ScreenPreview(gain=args.preview_gain)
    capacity, required = memory_plan(args, camera, available)
    cv2.setNumThreads(2)
    # Pre-fault memory before acquisition, so page allocation cannot stall USB reads.
    store = np.empty((capacity, camera['height'], camera['width']), np.uint8)
    store.fill(0)
    stopped, finished = threading.Event(), threading.Event()
    state = dict(count=0, reason='duration', error=None, unexpected_eof=False)
    records, settings = [], {}
    created = datetime.now(timezone.utc).isoformat()
    intrinsics = dict(camera_id=camera['source'][6:], image_width=camera['width'],
                      image_height=camera['height'], exposure_us=camera['exposure_us'])
    if 'gain_db' in camera:
        intrinsics['gain_db'] = camera['gain_db']
    os.environ['MVS_EXPOSURE_US'] = str(camera['exposure_us'])

    def acquire():
        stream = frame_source(intrinsics, stopped, settings, fps=args.fps, raw=True)
        first = None
        try:
            for stamp, raw in stream:
                stamp = settings.get('host_capture_monotonic', stamp)
                if stopped.is_set():
                    break
                if first is None:
                    first = stamp
                if stamp - first >= args.seconds:
                    break
                if raw.shape != store.shape[1:] or raw.dtype != np.uint8:
                    raise RuntimeError('Expected full-resolution 8-bit Bayer data')
                if settings.get('pixel_type') != 0x01080009:
                    raise RuntimeError('Buffered color recording requires BayerRG8')
                index = state['count']
                if index == capacity:
                    raise RuntimeError('RAM buffer full; recording stopped without overwriting frames')
                np.copyto(store[index], raw)
                records.append((stamp, settings.copy()))
                state['count'] = index + 1
            else:
                state['unexpected_eof'] = True
        except Exception as exc:
            state['error'] = str(exc)
        finally:
            try:
                stream.close()
            except Exception as exc:
                state['error'] = state['error'] or str(exc)
            finished.set()

    def stop(signum, _frame):
        state['reason'] = signal.Signals(signum).name
        stopped.set()

    handlers = {}
    for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        if hasattr(signal, name):
            number = getattr(signal, name)
            handlers[number] = signal.signal(number, stop)
    worker = threading.Thread(target=acquire, name='mvs-raw-capture')
    preview = None
    print(f'CAPTURE {args.seconds:g}s at requested {args.fps:g} FPS; '
          f'RAM {required / 1024**3:.2f} GiB. Video encoding follows capture.', flush=True)
    try:
        if not args.no_display:
            preview = preview_factory()
        worker.start()
        next_report = 0.
        while not finished.wait(1 / 60):
            count = state['count']
            if not count:
                continue
            stamp = records[count - 1][0]
            elapsed = stamp - records[0][0]
            if elapsed >= next_report:
                fps = (count - 1) / elapsed if elapsed else 0
                print(f'CAPTURE {elapsed:5.1f}s | frames={count} | actual={fps:.1f} FPS', flush=True)
                next_report = elapsed + 2
            if preview is not None and time.monotonic() >= preview.next_frame:
                image = cv2.cvtColor(store[count - 1], cv2.COLOR_BayerBG2BGR)
                image = cv2.rotate(image, cv2.ROTATE_180)
                if preview.show(image, elapsed, count):
                    state['reason'] = 'preview_closed'
                    stopped.set()
    finally:
        stopped.set()
        if worker.ident is not None:
            worker.join()
        if preview is not None:
            preview.close()
        for number, handler in handlers.items():
            signal.signal(number, handler)
    count = state['count']
    # Evaluate EOF after the main thread has delivered any pending stop signal.
    if state['unexpected_eof'] and state['reason'] == 'duration':
        state['error'] = state['error'] or 'Camera stream ended unexpectedly'
    if not count:
        raise RuntimeError(state['error'] or 'No frames captured')
    duration = records[-1][0] - records[0][0]
    missing = sum(max(0, ((b[1]['frame_number'] - a[1]['frame_number']) & 0xFFFFFFFF) - 1)
                  for a, b in zip(records, records[1:]))
    info = dict(created_utc=created, frames=count, duration_s=duration,
                actual_capture_fps=(count - 1) / duration if duration else 0,
                missing_camera_frames=missing, stop_reason=state['reason'],
                error=state['error'], buffer_bytes=required, queue_dropped_frames=0)
    sample = store[count // 2]
    info['raw_brightness'] = dict(min=int(sample.min()), max=int(sample.max()), mean=float(sample.mean()))
    if info['raw_brightness']['max'] < 32:
        print('SOURCE IMAGE IS VERY DARK: raw max < 32/255. Check lens cap, aperture, '
              'lighting and target direction; the stored image is not display-darkened.', flush=True)
    print(f'CAPTURE DONE: {count} frames, {info["actual_capture_fps"]:.2f} FPS, '
          f'camera gaps={missing}. SAVING VIDEO; please wait for SAVED.', flush=True)
    return store, records, info


def record_buffered(args, source, camera, frame_source=None, available=None, preview_factory=None):
    import cv2
    from record_armor import record, write_json
    store, records, info = capture(args, camera, frame_source, available, preview_factory)

    def buffered_frames(intrinsics, stopped, settings, fps):
        for index, (stamp, snapshot) in enumerate(records):
            if stopped.is_set():
                break
            settings.update(snapshot)
            yield stamp, cv2.cvtColor(store[index], cv2.COLOR_BayerBG2BGR)
        # End of a finite, completely acquired sequence is a clean stop.
        stopped.set()

    export = copy.copy(args)
    export.seconds = 0
    export.no_display = True
    export.save_every_frame = True
    try:
        output = record(export, source, camera, buffered_frames)
    finally:
        del store
    import json
    path = output / 'session.json'
    session = json.loads(path.read_text(encoding='utf-8'))
    session.update(recording_mode='buffered', capture=info, screen_preview=not args.no_display,
                   stop_reason=info['stop_reason'])
    if info['error']:
        session.update(status='error', error=info['error'])
    write_json(path, session)
    if info['error']:
        raise RuntimeError(info['error'] + '; partial dataset: ' + str(output))
    return output
