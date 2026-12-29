#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
export DISPLAY=${DISPLAY:-:0}
export XAUTHORITY=${XAUTHORITY:-/var/run/lxdm/lxdm-:0.auth}
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export AX650_CV_THREADS=${AX650_CV_THREADS:-2}
if (( $# == 0 )); then
    set -- config/ax650_vision.toml
fi
exec "$repo/build/vision_preview" "$@"
