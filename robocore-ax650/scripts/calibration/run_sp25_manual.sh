#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo '用法：bash scripts/calibration/run_sp25_manual.sh [张数，默认20]'
    echo '50 ms曝光，手动移动云台，停稳回车保存一组，q退出。'
    exit 0
fi
poses=${1:-20}
if [[ ! $poses =~ ^[0-9]+$ ]] || (( poses < 15 || poses > 60 )); then
    echo '采集张数请设为15至60，建议20。' >&2
    exit 1
fi
if [[ ! -t 0 ]]; then
    echo '请从交互式SSH终端运行，使用回车拍摄。' >&2
    exit 1
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
calib_runtime=${HANDEYE_RUNTIME:-/root/Projects/aim/handeye-runtime}
export PYTHONPATH="$calib_runtime/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:$calib_runtime/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MVS_EXPOSURE_US=50000

if curl -fsS --max-time 2 http://127.0.0.1:8765/status >/dev/null 2>&1; then
    echo '已有采集服务占用8765端口，请先退出原采集会话，再启动本轮50 ms标定。' >&2
    exit 1
fi
systemctl stop robocore-ax650.service
dataset="calibration/handeye-sp25-manual-$(date +%Y%m%d_%H%M%S)-$$"
capture_log="$dataset.log"
/usr/bin/python3 scripts/calibration/sp25_capture.py \
    --output "$dataset" --exposure-us 50000 --total "$poses" >"$capture_log" 2>&1 &
capture_pid=$!
cleanup() {
    kill -TERM "$capture_pid" 2>/dev/null || true
    wait "$capture_pid" 2>/dev/null || true
    echo "本轮数据保存在 $repo/$dataset"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ready=0
for ((attempt=0; attempt<20; attempt++)); do
    if ! kill -0 "$capture_pid" 2>/dev/null; then
        tail -15 "$capture_log" >&2
        exit 1
    fi
    if curl -fsS --max-time 2 http://127.0.0.1:8765/status >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
if (( ! ready )); then
    tail -15 "$capture_log" >&2
    exit 1
fi

if command -v firefox >/dev/null && [[ -S /tmp/.X11-unix/X0 ]]; then
    DISPLAY=:0 XAUTHORITY=/root/.Xauthority \
        firefox --kiosk --new-window http://127.0.0.1:8765/ \
        >/tmp/sp25-manual-screen.log 2>&1 </dev/null &
fi
echo "标定曝光50 ms；本轮从0张开始。数据目录 $repo/$dataset"
/usr/bin/python3 scripts/calibration/sp25_manual.py --total "$poses"
