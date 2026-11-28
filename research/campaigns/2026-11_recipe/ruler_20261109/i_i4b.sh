#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for b in monet minilm; do step $R -m $M.i4 score2 $b; done
step $R -m $M.i4 report2
echo "=== $(date -u +%H:%M:%S) I4B done"
