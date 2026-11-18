#!/bin/bash
# Part L, L1 yardstick: layouts (cuML env), then scores (pinned env).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l1; C=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for a in "openalex 4000000" "minilm 4000000" "monet 4000000" "minilm 8000000" "monet 8000000"; do step $C -m $X yard $a && step $R -m $X yardscore $a; done
echo "=== $(date -u +%H:%M:%S) L1 yard done"
