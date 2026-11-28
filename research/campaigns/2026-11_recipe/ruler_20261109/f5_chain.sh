#!/bin/bash
# F5 GPU chain after the graph chunk fix: graph, network fit, layer (e-means runs in the lane), cells and scores.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
step $R -m $M.f5 graph || exit 1
step $R -m $M.f5 fit || exit 1
until [ -f /data2/latent-basemap-research/ruler-20261109/f/f5/emeans-k262144/centroids.npy ]; do sleep 30; done
step $R -m $M.f5 layer || exit 1
for x in exact pq32 d50; do step $R -m $M.f5 cell $x; done
for m in network exact pq32 d50; do step $R -m $M.f5 score $m; done
echo "=== $(date -u +%H:%M:%S) f5 chain done"
