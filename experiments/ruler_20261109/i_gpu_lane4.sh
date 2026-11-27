#!/bin/bash
# Part I GPU lane, part 4: Q18 (search, truth) after its first try failed on a host/device type error; then part 5 if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.q18 search
step $R -m $M.q18 truth
echo "=== $(date -u +%H:%M:%S) Q18 GPU stages done (retry)"
if [ -e experiments/ruler_20261109/i_gpu_lane5.sh ]; then exec bash experiments/ruler_20261109/i_gpu_lane5.sh; fi
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (no part 5 script)"
