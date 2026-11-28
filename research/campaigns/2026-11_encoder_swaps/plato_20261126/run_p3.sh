#!/usr/bin/env bash
# P3 driver (takeover): P3a, P3c, then P3b (needs P2 room centroids), each bounded at ~3x forecast.
set -euo pipefail
cd /home/enjalot/code/latent-basemap
PY=/data/venvs/latent-basemap/bin/python
S=experiments/plato_20261126/p3_sae_and_multiling.py
LOG=/data2/latent-basemap-research/plato-20261126/logs
step() {
  local name=$1 to=$2; shift 2
  echo "$(date -u +%FT%TZ) [run_p3] START $name (timeout ${to}s): $*"
  timeout --signal=TERM --kill-after=60 "$to" "$PY" -u "$S" "$@" >> "$LOG/p3_${name}.log" 2>&1
  echo "$(date -u +%FT%TZ) [run_p3] DONE $name"
}
# forecasts: p3a 40 min, p3c 10 min, p3b 25 min
step p3a 7200 --part p3a
step p3c 1800 --part p3c
step p3b 4500 --part p3b
echo "$(date -u +%FT%TZ) [run_p3] ALL DONE"
