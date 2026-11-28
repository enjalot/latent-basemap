#!/bin/bash
# Part F queue, CPU side: Q4 context and scores once its stream exists; Q5 cells and scores once its searches exist.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; F=/data2/latent-basemap-research/ruler-20261109/f
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -f $F/q4/stream.json ] || [ -f $F/f5/q5/search.json ]; do sleep 60; done
if [ -f $F/q4/stream.json ]; then step $R -m $M.q4 context; for m in network layer-d50 layer-exact; do step $R -m $M.q4 score $m; done; fi
until [ -f $F/f5/q5/search.json ]; do sleep 60; done
for k in 262144 1048576; do for x in exact d50; do step $R -m $M.q5 cell $k $x; done; done
for m in network k262144-exact k262144-d50 k1048576-exact k1048576-d50; do step $R -m $M.q5 score $m; done
if [ ! -f $F/q4/context.npz ]; then until [ -f $F/q4/stream.json ]; do sleep 60; done; step $R -m $M.q4 context; for m in network layer-d50 layer-exact; do step $R -m $M.q4 score $m; done; fi
echo "=== $(date -u +%H:%M:%S) cpu queue done"
