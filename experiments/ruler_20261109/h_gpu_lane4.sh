#!/bin/bash
# Part H GPU lane, part 4: the H4 queue. Q15 (N2 on MONET) first; later items are appended as h_gpu_lane5.sh.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
if [ -e $H/STOP-QUEUE ]; then echo "queue stopped by $H/STOP-QUEUE"; exit 0; fi
step $R -m $M.q15 graph
step $R -m $M.q15 fit
echo "=== $(date -u +%H:%M:%S) Q15 GPU done"
if [ -x experiments/ruler_20261109/h_gpu_lane5.sh ]; then exec bash experiments/ruler_20261109/h_gpu_lane5.sh; fi
echo "=== $(date -u +%H:%M:%S) gpu lane part 4 done"
