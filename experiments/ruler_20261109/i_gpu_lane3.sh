#!/bin/bash
# Part I GPU lane, part 3: I2 again after the flat 2^22 fit ran out of memory (in parts), then the rest of the queue (part 4) if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $EM -m $M.i2 flat
step $R -m $M.i2 search
step $R -m $M.i2 queries
echo "=== $(date -u +%H:%M:%S) I2 GPU stages done (parts)"
if [ -e experiments/ruler_20261109/i_gpu_lane4.sh ]; then exec bash experiments/ruler_20261109/i_gpu_lane4.sh; fi
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (no part 4 script)"
