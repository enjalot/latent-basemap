#!/usr/bin/env bash
# Round 2 T2 addendum: surgery arms for translator seeds 43 and 44 (the frozen T2 decision uses
# seed 42 only). Waits for the T2/T5 driver to exit; each step bounded at 3x its forecast (10 / 20 min).
set -uo pipefail
cd /home/enjalot/code/latent-basemap
PY=/data/venvs/latent-basemap/bin/python
D=experiments/plato_20261126
LOG=/data2/latent-basemap-research/plato-20261126-r2/logs
while systemctl --user is-active -q plato-r2-t2t5; do sleep 15; done
step() { local name=$1 to=$2; shift 2
  echo "$(date -u +%FT%TZ) [r2_seedext] START $name (timeout ${to}s)"
  timeout --signal=TERM --kill-after=60 "$to" "$PY" -u "$@" >> "$LOG/${name}.log" 2>&1
  echo "$(date -u +%FT%TZ) [r2_seedext] END $name rc=$?"; }
step t2_seedext_nomic_to_jina 1800 $D/r2_t2_upgrade.py --pair nomic_to_jina --seed-extension
step t2_seedext_clip_to_dino 3600 $D/r2_t2_upgrade.py --pair clip_to_dino --seed-extension
echo "$(date -u +%FT%TZ) [r2_seedext] ALL DONE"
