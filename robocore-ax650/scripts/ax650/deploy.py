#!/usr/bin/env python3
"""Copy this checkout to the board and build it; run_hardware.sh starts the application."""
import argparse
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import uuid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('host', help='SSH target, e.g. root@board-address')
parser.add_argument('--directory', default='/root/Projects/aim/robocore-ax650')
parser.add_argument('--identity', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
options = ['-o', 'ControlPath=none', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
if args.identity:
    options += ['-i', str(args.identity.expanduser())]
remote_archive = '/tmp/robocore-ax650-' + uuid.uuid4().hex + '.tar.gz'
with tempfile.TemporaryDirectory() as temporary:
    archive = Path(temporary) / 'source.tar.gz'
    with tarfile.open(archive, 'w:gz') as output:
        for name in ('CMakeLists.txt', 'cmake', 'app', 'io', 'tools', 'task', 'config',
                     'assets', 'scripts'):
            output.add(root / name, arcname=name,
                       filter=lambda entry: None if '__pycache__' in entry.name.split('/') else entry)
    subprocess.run(['scp', *options, str(archive), args.host + ':' + remote_archive], check=True)
    directory = shlex.quote(args.directory)
    remote = shlex.quote(remote_archive)
    command = (f'mkdir -p {directory} && tar --touch -xzf {remote} -C {directory} && '
               f'rm {remote} && bash {directory}/scripts/ax650/build_board.sh')
    subprocess.run(['ssh', *options, args.host, command], check=True)
