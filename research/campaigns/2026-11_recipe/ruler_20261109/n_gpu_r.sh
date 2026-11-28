#!/bin/bash
# MONET 104M world, GPU lane resumed after search()'s graph step failed (2026-11-19 22:25 UTC): search_rest, then as n_gpu.sh.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.n1; O=/data2/latent-basemap-research/ruler-20261109/n/monet-104m
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
step $R -m $X search_rest || exit 1
step $R -m $X newimg old
until [ -e $O/map/meta.json ] || grep -q "FAILED" $O/logs/n-cpu.log 2>/dev/null; do sleep 60; done
[ -e $O/map/meta.json ] || { echo "FAILED placement missing"; exit 1; }
step $R -m $X client && step $R -m $X queries && step $R -m $X score
step $R -m $X newimg held
echo "=== $(date -u +%H:%M:%S) N GPU done"
