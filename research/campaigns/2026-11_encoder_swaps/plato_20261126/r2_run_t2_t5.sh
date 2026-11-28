#!/usr/bin/env bash
# Round 2 T2 (pairs that met rule T1, text first) then T5. Waits for the rooms driver to exit
# (one GPU job at a time). Each step bounded at three times its forecast; a failed step is logged
# and the next independent step still runs.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
PY=/data/venvs/latent-basemap/bin/python
D=experiments/plato_20261126
LOG=/data2/latent-basemap-research/plato-20261126-r2/logs
while systemctl --user is-active -q plato-r2-rooms; do sleep 15; done
step() {  # name timeout_s script args...
  local name=$1 to=$2; shift 2
  echo "$(date -u +%FT%TZ) [r2_t2t5] START $name (timeout ${to}s)"
  timeout --signal=TERM --kill-after=60 "$to" "$PY" -u "$@" >> "$LOG/${name}.log" 2>&1
  echo "$(date -u +%FT%TZ) [r2_t2t5] END $name rc=$?"
}
# forecasts: t2 text 40 min, t2 vision 60 min, t5 15 min
step t2_nomic_to_jina 7200 $D/r2_t2_upgrade.py --pair nomic_to_jina
step t2_clip_to_dino 10800 $D/r2_t2_upgrade.py --pair clip_to_dino
step t5 2700 $D/r2_t5_captions.py
echo "$(date -u +%FT%TZ) [r2_t2t5] ALL DONE"
