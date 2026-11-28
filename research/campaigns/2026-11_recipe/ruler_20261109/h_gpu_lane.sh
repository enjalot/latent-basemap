#!/bin/bash
# Part H GPU lane: H2's network (data, graph, fit), then the rest of H2, H3 and the H4 queue (appended as they are written).
# Each GPU stage takes the GPU lease itself, so H1's short GPU steps interleave between stages.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.h2 data
step $R -m $M.h2 graph 6000000
step $R -m $M.h2 fit 6000000
echo "=== $(date -u +%H:%M:%S) H2 network done"
if [ -x experiments/ruler_20261109/h_gpu_lane2.sh ]; then exec bash experiments/ruler_20261109/h_gpu_lane2.sh; fi
echo "=== $(date -u +%H:%M:%S) gpu lane part 1 done (no part 2 script)"
