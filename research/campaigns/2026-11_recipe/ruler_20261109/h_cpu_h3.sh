#!/bin/bash
# Part H CPU lane for H3: nested children (after staging frees the CPU), then placement, scores, occupancy and client bytes.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $H/h2/stage.json ]; do sleep 60; done
step $R -m $M.h3 children 14
until [ -e $H/h3/search.json ] && [ -e $H/h3/queries.json ]; do sleep 60; done
for m in flat22 nested8 nested32; do step $R -m $M.h3 place $m 12; done
for m in exact-flat22 d50-flat22 exact-nested8 client-nested8 exact-nested32 client-nested32; do step $R -m $M.h3 score $m; done
step $R -m $M.h3 occupancy
step $R -m $M.h3 client
echo "=== $(date -u +%H:%M:%S) H3 CPU stages done"
