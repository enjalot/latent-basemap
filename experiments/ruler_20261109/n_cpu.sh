#!/bin/bash
# MONET 104M world, CPU lane: N5 placement after the GPU search.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.n1; O=/data2/latent-basemap-research/ruler-20261109/n/monet-104m
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
until [ -e $O/search.json ] || grep -q "FAILED" $O/logs/n-gpu.log 2>/dev/null; do sleep 60; done
[ -e $O/search.json ] || { echo "FAILED search missing"; exit 1; }
step $R -m $X place
echo "=== $(date -u +%H:%M:%S) N CPU place done"
