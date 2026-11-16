#!/bin/bash
# Part I GPU lane, part 1: I2 (probe, the 8/32 sample search, the 2^22 fit, the full search, queries), then i_gpu_lane2.sh if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
I=/data2/latent-basemap-research/ruler-20261109/i
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $EM -m $M.i2 probe
step $R -m $M.i2 sample_search
step $R -m $M.i2 sample_queries
step $EM -m $M.i2 flat
until [ -e $I/i2/decide.json ]; do sleep 60; done
step $R -m $M.i2 search
step $R -m $M.i2 queries
echo "=== $(date -u +%H:%M:%S) I2 GPU stages done"
if [ -e experiments/ruler_20261109/i_gpu_lane2.sh ]; then exec bash experiments/ruler_20261109/i_gpu_lane2.sh; fi
echo "=== $(date -u +%H:%M:%S) gpu lane part 1 done (no part 2 script)"
