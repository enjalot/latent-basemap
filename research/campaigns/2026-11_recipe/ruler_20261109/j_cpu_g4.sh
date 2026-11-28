#!/bin/bash
# Part J, G4's CPU stages once its GPU stages are done: context, dev-inside, placement with the named chain, table, wider score (chain and network alone).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; L=/data2/latent-basemap-research/ruler-20261109/j/logs
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until grep -q "G4 GPU stages done" $L/j-gpu-lane.log; do sleep 120; done
step $R -m $M.g4 context
step $R -m $M.g4 dev_inside
step $R -m $M.g4 place c21-18-15
step $R -m $M.g4 score c21-18-15
step $R -m $M.g4 wide c21-18-15
step $R -m $M.g4 score network
step $R -m $M.g4 wide network
echo "=== $(date -u +%H:%M:%S) G4 CPU done"
