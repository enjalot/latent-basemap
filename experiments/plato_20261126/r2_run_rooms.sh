#!/usr/bin/env bash
# Round 2 T3 + T4 driver: waits for T1's unit to exit (one GPU job at a time), then runs each
# section with a timeout of three times its forecast. Launch under systemd-run --user.
set -euo pipefail
cd /home/enjalot/code/latent-basemap
PY=/data/venvs/latent-basemap/bin/python
S=experiments/plato_20261126/r2_t3_t4_rooms.py
LOG=/data2/latent-basemap-research/plato-20261126-r2/logs
while systemctl --user is-active -q plato-r2-t1; do sleep 15; done
step() {  # name timeout_s args...
  local name=$1 to=$2; shift 2
  echo "$(date -u +%FT%TZ) [r2_rooms] START $name (timeout ${to}s)"
  timeout --signal=TERM --kill-after=60 "$to" "$PY" -u "$S" "$@" >> "$LOG/${name}.log" 2>&1
  echo "$(date -u +%FT%TZ) [r2_rooms] DONE $name"
}
# forecasts: t3 40 min, t3confirm 30 min, t4 20 min
step t3 7200 --section t3
step t3confirm 5400 --section t3confirm
step t4 3600 --section t4
echo "$(date -u +%FT%TZ) [r2_rooms] ALL DONE"
