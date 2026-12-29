#!/usr/bin/env python3
import logging
import os
import select
import signal
import subprocess
import time

GPIO = int(os.environ.get('AX650_POWER_GPIO', '121'))
DEBOUNCE_MS = int(os.environ.get('AX650_POWER_DEBOUNCE_MS', '120'))
POLL_MS = int(os.environ.get('AX650_POWER_POLL_MS', '20'))
DRY_RUN = os.environ.get('AX650_POWER_DRY_RUN', '') == '1'
BASE = f'/sys/class/gpio/gpio{GPIO}'
stop = False


def on_signal(_signum, _frame):
    global stop
    stop = True


def write_file(name, value):
    with open(f'{BASE}/{name}', 'w') as output:
        output.write(value)


def read_value():
    with open(f'{BASE}/value') as source:
        return source.read(1) == '1'


def export():
    if not os.path.isdir(BASE):
        try:
            with open('/sys/class/gpio/export', 'w') as output:
                output.write(str(GPIO))
        except OSError as error:
            if not os.path.isdir(BASE):
                raise RuntimeError(f'cannot export GPIO{GPIO}: {error}') from error
    write_file('direction', 'in')
    write_file('active_low', '0')
    write_file('edge', 'falling')


def poweroff():
    logging.warning('PWR_INT1 asserted; requesting system poweroff')
    if DRY_RUN:
        logging.warning('AX650_POWER_DRY_RUN=1; poweroff skipped')
        return
    subprocess.run(['/usr/bin/systemctl', 'poweroff'], check=False)


def main():
    global stop
    logging.basicConfig(level=logging.INFO, format='%(asctime)s ax650-power-button: %(message)s')
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    export()
    # A low level at startup may be a held button or board reset residue. Wait for release.
    released = read_value()
    if not released:
        logging.warning('GPIO%d starts low; waiting for button release', GPIO)
        while not stop and not read_value():
            time.sleep(POLL_MS / 1000)
        released = not stop
    logging.info('GPIO%d ready; button=%s', GPIO, 'released' if released else 'stopped')
    fd = os.open(f'{BASE}/value', os.O_RDONLY | os.O_NONBLOCK)
    try:
        while not stop:
            os.lseek(fd, 0, os.SEEK_SET)
            os.read(fd, 1)
            ready, _, _ = select.select([fd], [], [], POLL_MS / 1000)
            if not ready:
                continue
            os.lseek(fd, 0, os.SEEK_SET)
            if os.read(fd, 1) != b'0':
                continue
            started = time.monotonic()
            while not stop and time.monotonic() - started < DEBOUNCE_MS / 1000:
                if read_value():
                    break
                time.sleep(POLL_MS / 1000)
            else:
                poweroff()
                # Wait for release so a supervisor restart cannot issue repeated requests.
                while not stop and not read_value():
                    time.sleep(POLL_MS / 1000)
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
