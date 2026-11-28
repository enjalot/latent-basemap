#!/bin/bash
# MONET 104M world, CPU lane 2 (N9): containers after the search; then travel and both leaf sets once the map exists.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.n1; E=/data2/latent-basemap-research/ruler-20261109/env
O=/data2/latent-basemap-research/ruler-20261109/n/monet-104m
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
until [ -e $O/search.json ]; do sleep 60; done
step $E/cugraph/bin/python -m $X containers || exit 1
until [ -e $O/map/meta.json ]; do sleep 60; done
step $R -m $X travel & step $R -m $X leaves 18 & step $R -m $X leaves 20 & wait
echo "=== $(date -u +%H:%M:%S) N CPU world done"
