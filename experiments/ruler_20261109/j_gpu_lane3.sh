#!/bin/bash
# Part J GPU lane, part 3: G3 (MiniLM network at width 4096) and its positions, then part 4 if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.j3 g3fit
step $R -m $M.j3 netpos minilm g3
echo "=== $(date -u +%H:%M:%S) G3 GPU stages done"
if [ -e experiments/ruler_20261109/j_gpu_lane4.sh ]; then exec bash experiments/ruler_20261109/j_gpu_lane4.sh; fi
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (no part 4 script)"
