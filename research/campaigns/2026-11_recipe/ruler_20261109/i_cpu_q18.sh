#!/bin/bash
# Part I, Q18 CPU stages after the GPU truth pass.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
I=/data2/latent-basemap-research/ruler-20261109/i
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $I/q18/search.json ]; do sleep 60; done
step $R -m $M.q18 place 12
until [ -e $I/q18/truth.json ]; do sleep 60; done
step $R -m $M.q18 context
for m in network exact-k21 d50-k21; do step $R -m $M.q18 score $m; done
step $R -m $M.q18 report
echo "=== $(date -u +%H:%M:%S) Q18 done"
