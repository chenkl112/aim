#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
export DISPLAY=${DISPLAY:-:0}
export XAUTHORITY=${XAUTHORITY:-/var/run/lxdm/lxdm-:0.auth}
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH=/opt/MVS/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export AX650_CV_THREADS=${AX650_CV_THREADS:-8}
# 视觉预处理线程和推理线程需要并行使用 OpenCV；全局串行会让多线程流水线退化。
export AX650_CV_SERIALIZE=${AX650_CV_SERIALIZE:-0}
if (( $# == 0 )); then
    set -- config/ax650_rm27.toml
fi
exec "$repo/build/auto_aim_sentry" "$@"
