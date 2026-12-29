"""Read-only RM27 995ae3f feedback, with stationary pose sampling."""
import collections
import fcntl
import math
import os
import select
import struct
import termios
import threading
import time
import tty
import numpy as np


def crc16(data):
    value = 0xffff
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ (0x8408 if value & 1 else 0)
    return value


class Feedback:
    def __init__(self, port):
        self.lock = threading.Lock()
        self.samples = collections.deque(maxlen=3000)
        self.count = 0
        self.tx_count = 0
        self.command_lock = threading.Lock()
        self.reference = None
        self.last_command = None
        self.error = ''
        self.stopped = threading.Event()
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        self.original = None
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.original = termios.tcgetattr(self.fd)
            tty.setraw(self.fd)
            attrs = termios.tcgetattr(self.fd)
            attrs[4] = attrs[5] = termios.B1000000
            attrs[2] = (attrs[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB |
                                    termios.CRTSCTS)) | termios.CS8 | termios.CREAD | termios.CLOCAL
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        except Exception:
            self.close()
            raise
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        buffer = bytearray()
        try:
            while not self.stopped.is_set():
                if not select.select([self.fd], [], [], .05)[0]:
                    continue
                chunk = os.read(self.fd, 4096)
                if not chunk:
                    raise RuntimeError('Serial port disconnected')
                buffer.extend(chunk)
                while len(buffer) >= 35:
                    packet = buffer[:35]
                    values = struct.unpack('<B8fH', packet)
                    norm = sum(x*x for x in values[1:5])
                    if (values[0] <= 3 and all(math.isfinite(x) for x in values[1:9]) and
                            .25 <= norm <= 2.25 and crc16(packet[:33]) == values[-1]):
                        stamp = time.monotonic()
                        q = np.asarray(values[1:5], float) / math.sqrt(norm)
                        with self.lock:
                            if self.samples and stamp - self.samples[-1][0] > .1:
                                self.samples.clear()
                            self.samples.append((stamp, q, values[6], values[8], values[5], values[7]))
                            self.count += 1
                        del buffer[:35]
                    else:
                        del buffer[0]
        except Exception as error:
            self.error = str(error)

    def status(self):
        with self.lock:
            age = time.monotonic() - self.samples[-1][0] if self.samples else None
            return {'frames': self.count, 'age_ms': None if age is None else round(age*1000, 1),
                    'online': age is not None and age < .1, 'error': self.error,
                    'yaw_rad':None if not self.samples else self.samples[-1][4],
                    'pitch_rad':None if not self.samples else self.samples[-1][5],
                    'yaw_rate':None if not self.samples else self.samples[-1][2],
                    'pitch_rate':None if not self.samples else self.samples[-1][3],
                    'commands_sent':self.tx_count}

    def arm(self):
        status = self.status()
        if not status['online'] or status['age_ms'] > 50:
            raise ValueError('Cannot arm: missing fresh feedback')
        self.reference = (status['yaw_rad'],status['pitch_rad'])
        self.last_command = self.reference
        return status

    def command_delta(self, yaw_delta, pitch_delta):
        status = self.status()
        if not status['online'] or status['age_ms'] > 50:
            raise ValueError('Cannot command relative angle: stale feedback')
        if not all(math.isfinite(value) for value in (yaw_delta, pitch_delta)):
            raise ValueError('Relative angle must be finite')
        yaw = status['yaw_rad'] + math.remainder(yaw_delta, 2 * math.pi)
        pitch = status['pitch_rad'] + pitch_delta
        return self.command(yaw, pitch)

    def command(self, yaw, pitch, hold=False):
        with self.command_lock:
            status = self.status()
            if not status['online'] or status['age_ms'] > 50:
                raise ValueError('Cannot command: stale feedback')
            if hold:
                yaw,pitch = self.last_command or (status['yaw_rad'],status['pitch_rad'])
            else:
                if self.reference is None or not all(math.isfinite(v) for v in (yaw,pitch)):
                    raise ValueError('Scan not armed or invalid target')
                if abs(math.remainder(yaw-self.reference[0],2*math.pi)) > math.radians(15):
                    raise ValueError('Yaw target exceeds calibration envelope of 15 degrees')
                if (abs(math.remainder(yaw-status['yaw_rad'],2*math.pi)) > math.radians(.6) or
                        abs(pitch-status['pitch_rad']) > math.radians(.6)):
                    raise ValueError('Target step exceeds 0.6 degrees from actual feedback')
                if not math.radians(-17.22+.5) <= pitch <= math.radians(25-.5):
                    raise ValueError('Pitch target is outside firmware limits')
            yaw_delta = math.remainder(yaw - status['yaw_rad'], 2 * math.pi)
            pitch_delta = pitch - status['pitch_rad']
            body = struct.pack('<B6f',1,-yaw_delta,0,0,-pitch_delta,0,0)
            packet = body+struct.pack('<H',crc16(body))
            if os.write(self.fd,packet) != len(packet):
                raise RuntimeError('Incomplete UART control frame')
            self.last_command = (yaw,pitch)
            self.tx_count += 1
            return {'yaw_rad':yaw,'pitch_rad':pitch,'mode':1}

    def stationary(self, image_time):
        with self.lock:
            samples = [s for s in self.samples if image_time - .6 <= s[0] <= image_time + .02]
        if (len(samples) < 10 or image_time - samples[-1][0] > .05 or
                samples[-1][0] - samples[0][0] < .45):
            raise ValueError('No fresh IMU feedback over 0.5 s; check UART10 -> ttyS4, 1 Mbps')
        if max(b[0] - a[0] for a, b in zip(samples, samples[1:])) > .1:
            raise ValueError('IMU feedback gap during exposure')
        quaternions = np.asarray([s[1] for s in samples])
        _, axes = np.linalg.eigh(quaternions.T @ quaternions)
        q = axes[:, -1]
        motion = np.degrees(2*np.arccos(np.clip(np.abs(quaternions @ q), 0, 1))).max()
        if motion > .15 or max(max(abs(s[2]), abs(s[3])) for s in samples) > .02:
            raise ValueError('Gimbal moving: hold the gimbal and board still for at least 0.7 s')
        return {'q_wxyz': q.tolist(),
                'yaw_rad':float(math.atan2(np.mean([math.sin(s[4]) for s in samples]),np.mean([math.cos(s[4]) for s in samples]))),
                'pitch_rad':float(np.mean([s[5] for s in samples])),
                'stationary_angle_deg': float(motion),
                'feedback_age_ms': (image_time-samples[-1][0])*1000}

    def close(self):
        self.stopped.set()
        if hasattr(self, 'thread'):
            self.thread.join(timeout=1)
        if self.original is not None:
            termios.tcsetattr(self.fd, termios.TCSANOW, self.original)
        os.close(self.fd)
