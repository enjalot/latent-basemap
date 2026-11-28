#!/bin/bash
# Part G CPU lane C, T5: the client path (CPU), the GPU stage when the lease frees, then scores at both counts.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for b in 18 21; do step $R -m $M.t5 client $b; done
step $R -m $M.t5 gpu
for b in 18 21; do step $R -m $M.t5 score $b; done
echo "=== $(date -u +%H:%M:%S) T5 done"
