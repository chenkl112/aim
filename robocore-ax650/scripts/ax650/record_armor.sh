#!/usr/bin/env bash
# SSH 前台录制；退出后只恢复启动前已运行的自瞄服务。
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
runtime=${HANDEYE_RUNTIME:-/root/Projects/aim/handeye-runtime}
export PYTHONPATH="$runtime/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export MVCAM_COMMON_RUNENV=/opt/MVS/lib
# 始终使用板载屏幕，不沿用 ssh -X 的 localhost 显示转发。
export DISPLAY=${ARMOR_DISPLAY:-:0}
if [[ -z "${XAUTHORITY:-}" ]]; then
    for auth in /var/run/lxdm/lxdm-:0.auth /root/.Xauthority; do
        if [[ -r "$auth" ]]; then
            export XAUTHORITY="$auth"
            break
        fi
    done
fi
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-xcb}
export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:$runtime/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python=${ARMOR_PYTHON:-/usr/bin/python3}
for arg in "$@"; do
    case "$arg" in
        --help|-h|--check) exec "$python" scripts/ax650/record_armor.py "$@" ;;
    esac
done
# 所有依赖检查在停止服务之前完成。
"$python" scripts/ax650/record_armor.py --check "$@"
exec 9>/tmp/robocore-armor-record.lock
flock -n 9 || { echo 'Another armor recorder is running.' >&2; exit 1; }
service=robocore-ax650.service
restore=0
child=''
cleanup() {
    result=$?
    trap - EXIT INT TERM HUP
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    if (( restore )); then
        echo "Restoring $service"
        systemctl start "$service" || { echo 'Service restore failed.' >&2; result=1; }
    fi
    exit "$result"
}
forward_stop() {
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" || true
        child=''
    fi
    exit 0
}
trap cleanup EXIT
trap forward_stop INT TERM HUP
if systemctl is-active --quiet "$service"; then
    restore=1
    echo "Stopping $service to release camera; it will restart when recording ends."
    systemctl stop "$service"
fi
"$python" -u scripts/ax650/record_armor.py "$@" &
child=$!
result=0
wait "$child" || result=$?
child=''
exit "$result"
