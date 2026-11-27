#!/bin/bash
# Part J GPU lane, part 4: G4's GPU stages (tail search, truth over all eligible rows), then G5 (a network on 2^18 centroids).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; J=/data2/latent-basemap-research/ruler-20261109/j
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $J/g4/population.json ]; do sleep 60; done
step $R -m $M.g4 search
step $R -m $M.g4 truth
echo "=== $(date -u +%H:%M:%S) G4 GPU stages done"
step $R -m $M.j3 g5
echo "=== $(date -u +%H:%M:%S) G5 done"
if [ -e experiments/ruler_20261109/j_gpu_lane5.sh ]; then exec bash experiments/ruler_20261109/j_gpu_lane5.sh; fi
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (no part 5 script)"
