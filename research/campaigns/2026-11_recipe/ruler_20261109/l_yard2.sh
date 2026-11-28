#!/bin/bash
# Part L, L1 yardstick: rerun MONET 4M after l_yard (its seed 1 ran out of GPU memory; seeds now free memory and cache).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l1; C=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
until grep -q "L1 yard done" /data2/latent-basemap-research/ruler-20261109/l/logs/l-yard.log; do sleep 120; done
step $C -m $X yard monet 4000000 && step $R -m $X yardscore monet 4000000
echo "=== $(date -u +%H:%M:%S) L1 yard2 done"
