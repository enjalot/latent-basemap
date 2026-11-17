#!/bin/bash
# Part J, G4 after its first truth step failed (a reader recursion, fixed): truth (GPU, on the lease), context, then the scores once the placement exists.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; G=/data2/latent-basemap-research/ruler-20261109/j/g4
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.g4 truth
step $R -m $M.g4 context
until [ -e "$G/place-c21-18-15.json" ]; do sleep 120; done
step $R -m $M.g4 score c21-18-15
step $R -m $M.g4 wide c21-18-15
step $R -m $M.g4 score network
step $R -m $M.g4 wide network
echo "=== $(date -u +%H:%M:%S) G4 after done"
