#!/bin/bash
# Part I GPU lane, part 2: the I5 queue. Q18 (search, truth); then i_gpu_lane3.sh (Q16 / Q19 / Q20, written once their forecasts are in) if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
I=/data2/latent-basemap-research/ruler-20261109/i
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $I/q18/population.json ]; do sleep 60; done
step $R -m $M.q18 search
step $R -m $M.q18 truth
echo "=== $(date -u +%H:%M:%S) Q18 GPU stages done"
if [ -e experiments/ruler_20261109/i_gpu_lane3.sh ]; then exec bash experiments/ruler_20261109/i_gpu_lane3.sh; fi
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (no part 3 script)"
