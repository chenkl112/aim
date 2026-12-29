#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
calib_runtime=${HANDEYE_RUNTIME:-/root/Projects/aim/handeye-runtime}
cd "$repo"
export PYTHONPATH="$calib_runtime/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export GI_TYPELIB_PATH="$calib_runtime/usr/lib/aarch64-linux-gnu/girepository-1.0${GI_TYPELIB_PATH:+:$GI_TYPELIB_PATH}"
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:$calib_runtime/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec /usr/bin/python3 scripts/calibration/handeye_capture.py \
    --intrinsics calibration/cs016/intrinsics.json \
    --output "${1:-calibration/handeye-$(date +%Y%m%d_%H%M%S)}"
