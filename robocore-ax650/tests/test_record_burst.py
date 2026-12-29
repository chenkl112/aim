"""Verify burst ownership, timing, interruption, and exported frame correspondence."""
import csv
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/ax650'))
import record_armor as recorder
import record_burst as burst


class BurstTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / 'source.toml'
        self.config.write_text('[camera]\nsource="mvs://TEST"\nwidth=64\nheight=48\n'
                               'fps=200.0\nexposure_us=3000.0\n')
        self.args = recorder.arguments(['--config', str(self.config), '--output', str(self.root / 'record'),
                                        '--seconds', '0.095', '--fps', '120', '--no-display',
                                        '--min-free-gb', '0.001'])
        self.source, self.camera = recorder.load_settings(self.args)
        self.closed = False

    def stream(self, intrinsics, stopped, settings, fps, raw):
        self.assertEqual(fps, 120)
        self.assertTrue(raw)
        # A real SDK reuses one backing buffer. Retained frames must own their pixels.
        image = np.zeros((48, 64), np.uint8)
        try:
            for index in range(100):
                image.fill(index * 5 % 256)
                settings.update(frame_number=index, pixel_type=0x01080009,
                                host_capture_monotonic=100 + index / 120,
                                device_timestamp_ticks=index * 1000)
                yield settings['host_capture_monotonic'], image
        finally:
            self.closed = True

    def test_retains_raw_frames_without_aliasing_and_reports_actual_rate(self):
        store, rows, info = burst.capture(self.args, self.camera, self.stream, available=1024**3)
        self.assertEqual(len(rows), 12)
        self.assertTrue(self.closed)
        self.assertAlmostEqual(info['actual_capture_fps'], 120)
        self.assertEqual(info['missing_camera_frames'], 0)
        for index in range(12):
            self.assertTrue(np.all(store[index] == index * 5))

    def test_export_keeps_every_frame_despite_subinterval_host_jitter(self):
        def jitter(*args, **kwargs):
            for stamp, image in self.stream(*args, **kwargs):
                settings = args[2]
                if settings['frame_number'] % 2:
                    settings['host_capture_monotonic'] -= 0.0004
                yield stamp, image

        output = burst.record_buffered(self.args, self.source, self.camera, jitter, available=1024**3)
        session = json.loads((output / 'session.json').read_text())
        with (output / 'frames.csv').open() as table:
            rows = list(csv.DictReader(table))
        self.assertEqual(session['frames'], 12)
        self.assertEqual(len(rows), 12)
        reader = cv2.VideoCapture(str(output / 'video-000.avi'))
        for index in range(12):
            ok, frame = reader.read()
            self.assertTrue(ok)
            self.assertLess(abs(float(frame.mean()) - index * 5), 3)
            self.assertEqual(int(rows[index]['camera_frame_number']), index)
        self.assertFalse(reader.read()[0])
        reader.release()
        self.assertEqual(session['capture']['frames'], session['frames'])
        self.assertEqual(session['recording_mode'], 'buffered')

    def test_camera_failure_exports_available_frames_and_reports_error(self):
        def broken(*args, **kwargs):
            stream = self.stream(*args, **kwargs)
            try:
                yield next(stream)
                yield next(stream)
                raise RuntimeError('USB disconnected')
            finally:
                stream.close()

        with self.assertRaisesRegex(RuntimeError, 'USB disconnected'):
            burst.record_buffered(self.args, self.source, self.camera, broken, available=1024**3)
        session = json.loads((self.args.output / 'session.json').read_text())
        self.assertEqual(session['frames'], 2)
        self.assertEqual(session['status'], 'error')

    def test_memory_rejection_precedes_camera_open(self):
        with self.assertRaisesRegex(RuntimeError, 'RAM buffer needs'):
            burst.capture(self.args, self.camera, self.stream, available=100)
        self.assertFalse(self.closed)

    def test_capture_sigint_retains_completed_frame(self):
        def interrupt(*args, **kwargs):
            stream = self.stream(*args, **kwargs)
            try:
                yield next(stream)
                os.kill(os.getpid(), signal.SIGINT)
                args[1].wait(timeout=2)
                yield next(stream)
            finally:
                stream.close()

        _, rows, info = burst.capture(self.args, self.camera, interrupt, available=1024**3)
        self.assertGreaterEqual(len(rows), 1)
        self.assertEqual(info['stop_reason'], 'SIGINT')
        self.assertIsNone(info['error'])


if __name__ == '__main__':
    unittest.main()
