#!/bin/bash
# MONET 104M world, GPU lane: N3 fits, N4 search, N8 old-file test (beside N5's placement on the CPU lane), then N6 client,
# query lookups, N7 scores, N8 held-out test. One GPU job at a time; every step takes the lease (fail-closed wait, 26 GiB cap).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.n1; E=/data2/latent-basemap-research/ruler-20261109/env
O=/data2/latent-basemap-research/ruler-20261109/n/monet-104m
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
for b in 20 18 15 q10; do step $E/emeans/bin/python -m $X fit $b || exit 1; done
step $R -m $X search || exit 1
step $R -m $X newimg old
until [ -e $O/map/meta.json ] || grep -q "FAILED" $O/logs/n-cpu.log 2>/dev/null; do sleep 60; done
[ -e $O/map/meta.json ] || { echo "FAILED placement missing"; exit 1; }
step $R -m $X client && step $R -m $X queries && step $R -m $X score
step $R -m $X newimg held
echo "=== $(date -u +%H:%M:%S) N GPU done"
