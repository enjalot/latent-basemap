#!/bin/bash
# Part I CPU steps of I2: the 8/32 decision (placement and score of the 4M sample), then after the GPU search: placement, scores, occupancy, client.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
I=/data2/latent-basemap-research/ruler-20261109/i
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $I/i2/sample-search.json ] && [ -e $I/i2/q-top32-exact-k18.npy ]; do sleep 30; done
step $R -m $M.i2 sample_place 12
step $R -m $M.i2 sample_queries
step $R -m $M.i2 sample_score
until [ -e $I/i2/search.json ] && [ -e $I/i2/queries.json ]; do sleep 60; done
P=$(python3 -c "import json;print(json.load(open('$I/i2/decide.json'))['npar'])")
for m in flat22 nested$P; do step $R -m $M.i2 place $m 12; done
for m in exact-flat22 d50-flat22 exact-nested$P client-nested$P; do step $R -m $M.i2 score $m; done
step $R -m $M.i2 occupancy
step $R -m $M.i2 client
echo "=== $(date -u +%H:%M:%S) I2 CPU stages done"
