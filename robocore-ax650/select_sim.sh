#!/usr/bin/env bash
# Run on the board. Both choices drive the local Gazebo simulation through UART4.
set -euo pipefail
case ${1:-} in
  tgu)
    project=${TGU_SIM_DIR:-/root/Projects/aim/robocore-ax650}
    command=("$project/build/ax650_sim" config/ax650_sim.toml)
    ;;
  shtech)
    project=${SHTECH_SIM_DIR:-/root/Projects/aim/sim-bridge-20261120}
    command=("$project/build/auto-aim")
    ;;
  *) echo 'Usage: select_sim.sh tgu|shtech' >&2; exit 2 ;;
esac
test -x "${command[0]}"
if systemctl cat ax650-sim-aim >/dev/null 2>&1; then
  systemctl stop ax650-sim-aim
fi
systemctl reset-failed ax650-sim-aim 2>/dev/null || true
systemd-run --unit=ax650-sim-aim --property="WorkingDirectory=$project" \
  --property=Restart=always --property=RestartSec=1 "${command[@]}"
