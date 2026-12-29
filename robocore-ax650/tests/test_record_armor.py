"""无相机测试：使用真实 OpenCV 编解码验证录包，以及模拟 systemd 验证服务恢复。"""
import csv
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('record_armor', ROOT / 'scripts/ax650/record_armor.py')
recorder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recorder)


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / 'config.toml'
        self.config.write_text('[camera]\nsource="mvs://TEST" # serial\nwidth=64\nheight=48\n'
                               'fps=100.0\nexposure_us=5000.0 # microseconds\n'
                               '[tracker]\nenemy_color="red"\n')
        self.args = recorder.arguments(['--config', str(self.config), '--output', str(self.root / 'record'),
                                        '--seconds', '0.5', '--segment-seconds', '0.2',
                                        '--fps', '20', '--min-free-gb', '0.001', '--no-display'])
        self.source, self.camera = recorder.load_settings(self.args)
        self.closed = False

    def stream(self, intrinsics, stopped, settings, fps):
        self.assertEqual(fps, 100)
        self.assertEqual(intrinsics['exposure_us'], 5000)
        try:
            for number in range(100):
                image = np.zeros((48, 64, 3), np.uint8)
                image[:24, :32, 2] = 255
                settings.update(frame_number=number, device_timestamp_ticks=number * 100,
                                host_capture_monotonic=100 + number * 0.051)
                yield 100 + number * 0.051, image
        finally:
            self.closed = True

    def verify_video(self, output):
        with (output / 'frames.csv').open() as table:
            rows = list(csv.DictReader(table))
        session = json.loads((output / 'session.json').read_text())
        total = 0
        for segment in session['segments']:
            reader = cv2.VideoCapture(str(output / segment['file']))
            actual = 0
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                self.assertGreater(frame[36, 48, 2], 200)
                self.assertLess(frame[12, 16, 2], 20)
                actual += 1
            reader.release()
            self.assertEqual(actual, segment['frames'])
            total += actual
        self.assertEqual(total, len(rows))
        self.assertEqual(total, session['frames'])
        self.assertTrue(all(float(b['time_s']) > float(a['time_s']) for a, b in zip(rows, rows[1:])))
        self.assertEqual((output / 'source.toml').read_bytes(), self.source)
        self.assertTrue(self.closed)
        return session

    def test_real_codecs_segments_timestamps_rotation(self):
        for codec in ('MJPG', 'FFV1'):
            with self.subTest(codec=codec):
                self.args.codec = codec
                self.args.output = self.root / codec
                output = recorder.record(self.args, self.source, self.camera, self.stream)
                session = self.verify_video(output)
                self.assertEqual(session['status'], 'finished')
                self.assertEqual(session['frames'], 10)
                self.assertEqual(len(session['segments']), 3)
                self.assertAlmostEqual(session['actual_saved_fps'], 1 / 0.051)
                snapshot = cv2.imread(str(output / 'snapshots/frame-000000.png'))
                self.assertEqual(int(snapshot[36, 48, 2]), 255)

    def test_interrupt_finalizes_video(self):
        def interrupted(*args, **kwargs):
            generator = self.stream(*args, **kwargs)
            try:
                yield next(generator)
                os.kill(os.getpid(), signal.SIGINT)
                yield next(generator)
            finally:
                generator.close()

        output = recorder.record(self.args, self.source, self.camera, interrupted)
        session = self.verify_video(output)
        self.assertEqual(session['stop_reason'], 'SIGINT')
        self.assertEqual(session['frames'], 1)

    def test_camera_error_preserves_partial_video(self):
        def broken(*args, **kwargs):
            generator = self.stream(*args, **kwargs)
            try:
                yield next(generator)
                raise RuntimeError('simulated USB timeout')
            finally:
                generator.close()

        with self.assertRaisesRegex(RuntimeError, 'USB timeout'):
            recorder.record(self.args, self.source, self.camera, broken)
        session = self.verify_video(self.args.output)
        self.assertEqual(session['status'], 'error')

    def test_low_disk_exits_and_closes_camera(self):
        usage = type('Usage', (), {'free': 0})()
        with patch.object(recorder.shutil, 'disk_usage', return_value=usage):
            with self.assertRaisesRegex(RuntimeError, 'Free disk'):
                recorder.record(self.args, self.source, self.camera, self.stream)
        self.assertTrue(self.closed)
        self.assertEqual(json.loads((self.args.output / 'session.json').read_text())['frames'], 0)

    def test_existing_directory_is_preserved(self):
        self.args.output.mkdir()
        marker = self.args.output / 'marker'
        marker.write_text('keep')
        with self.assertRaises(FileExistsError):
            recorder.record(self.args, self.source, self.camera, self.stream)
        self.assertEqual(marker.read_text(), 'keep')

    def test_preview_quit_saves_clean_frame_and_closes_window(self):
        self.args.no_display = False
        with patch.object(cv2, 'namedWindow'), patch.object(cv2, 'setWindowProperty'), \
                patch.object(cv2, 'imshow') as shown, patch.object(cv2, 'waitKey', return_value=ord('q')), \
                patch.object(cv2, 'destroyWindow') as closed:
            output = recorder.record(self.args, self.source, self.camera, self.stream)
        session = self.verify_video(output)
        self.assertEqual(session['stop_reason'], 'preview_closed')
        self.assertEqual(session['frames'], 1)
        self.assertEqual(shown.call_args.args[1].shape, (720, 1280, 3))
        closed.assert_called_once_with(recorder.ScreenPreview.name)
        expected = np.zeros((48, 64, 3), np.uint8)
        expected[24:, 32:, 2] = 255
        actual = cv2.imread(str(output / 'snapshots/frame-000000.png'))
        np.testing.assert_array_equal(actual, expected)

    def test_display_probe_failure_is_reported(self):
        failed = subprocess.CompletedProcess([], -6, '', 'Cannot connect to display')
        with patch.object(recorder.subprocess, 'run', return_value=failed):
            with self.assertRaisesRegex(RuntimeError, 'AX650 display unavailable'):
                recorder.check_display()

    def test_preview_gain_preserves_source_pixels(self):
        original = np.full((48, 64, 3), 12, dtype=np.uint8)
        with patch.object(cv2, 'namedWindow'), patch.object(cv2, 'setWindowProperty'), \
                patch.object(cv2, 'imshow') as shown, patch.object(cv2, 'waitKey', return_value=ord('q')), \
                patch.object(cv2, 'destroyWindow'):
            preview = recorder.ScreenPreview(gain=8)
            self.assertTrue(preview.show(original, 0, 1))
            preview.close()
        self.assertTrue(np.all(original == 12))
        self.assertTrue(np.all(shown.call_args.args[1][360, 640] == 96))

    def test_default_config_follows_effective_service_override(self):
        command = '{ path=/bin/bash ; argv[]=/bin/bash /repo/run_hardware.sh ' + str(self.config) + ' --no-gimbal=true ; }'
        result = subprocess.CompletedProcess([], 0, command, '')
        with patch.dict(os.environ, {}, clear=True), patch.object(recorder.subprocess, 'run', return_value=result):
            self.assertEqual(recorder.effective_camera_config(), self.config.resolve())

    def test_unlimited_camera_fps_and_manual_gain_are_preserved(self):
        self.config.write_text('[camera]\nsource="mvs://TEST"\nwidth=64\nheight=48\n'
                               'fps=0.0\nexposure_us=2000.0\ngain_db=16.98\n')
        self.args.fps = 120
        _, camera = recorder.load_settings(self.args)
        self.assertEqual(camera['fps'], 0)
        self.assertEqual(camera['exposure_us'], 2000)
        self.assertEqual(camera['gain_db'], 16.98)


class ServiceTests(unittest.TestCase):
    def test_service_restored_only_when_originally_active(self):
        for active, code, precheck in ((True, 0, 0), (True, 2, 0), (False, 0, 0), (True, 0, 1)):
            with self.subTest(active=active, code=code, precheck=precheck), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                commands = root / 'commands'
                commands.mkdir()
                log = root / 'calls'
                systemctl = commands / 'systemctl'
                systemctl.write_text('#!/bin/bash\necho "$*" >> "$CALL_LOG"\n'
                                     'if [[ "$1" == is-active ]]; then exit "$ACTIVE_CODE"; fi\n')
                python = commands / 'python'
                python.write_text('#!/bin/bash\nfor arg in "$@"; do\n'
                                  '[[ "$arg" == --check ]] && exit "$PRECHECK_CODE"\ndone\nexit "$RECORD_CODE"\n')
                systemctl.chmod(0o755)
                python.chmod(0o755)
                env = dict(os.environ, PATH=str(commands) + ':' + os.environ['PATH'],
                           ARMOR_PYTHON=str(python), CALL_LOG=str(log),
                           ACTIVE_CODE='0' if active else '3', RECORD_CODE=str(code), PRECHECK_CODE=str(precheck))
                result = subprocess.run(['bash', str(ROOT / 'scripts/ax650/record_armor.sh')],
                                        env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, precheck or code, result.stderr)
                calls = log.read_text() if log.exists() else ''
                self.assertEqual('stop robocore-ax650.service' in calls, active and not precheck)
                self.assertEqual('start robocore-ax650.service' in calls, active and not precheck)


if __name__ == '__main__':
    unittest.main()
