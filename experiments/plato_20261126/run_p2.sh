#!/usr/bin/env bash
# P2 driver (takeover): sequential sections, each bounded at ~3x its forecast.
# Launch under systemd-run --user (see the P2 learning page for the exact command).
set -euo pipefail
cd /home/enjalot/code/latent-basemap
PY=/data/venvs/latent-basemap/bin/python
S=experiments/plato_20261126/p2_scale_horizon.py
LOG=/data2/latent-basemap-research/plato-20261126/logs
step() {  # name timeout_s args...
  local name=$1 to=$2; shift 2
  echo "$(date -u +%FT%TZ) [run_p2] START $name (timeout ${to}s): $*"
  timeout --signal=TERM --kill-after=60 "$to" "$PY" -u "$S" "$@" >> "$LOG/p2_${name}.log" 2>&1
  echo "$(date -u +%FT%TZ) [run_p2] DONE $name"
}
# forecasts: neighbors 60 min, 2M/1.5M rooms 80 min, 19.3M confirm 40 min, topology 15 min
step neighbors 10800 --section neighbors
step rooms2m 14400 --section rooms --pairs monet2m_dino_clip monet2m_clip_siglip2 monet2m_dino_siglip2 fineweb15m_jina_qwen3
step rooms19m 7200 --section rooms --pairs monet19m_dino_clip
step topology 2700 --section topology
echo "$(date -u +%FT%TZ) [run_p2] ALL DONE"
