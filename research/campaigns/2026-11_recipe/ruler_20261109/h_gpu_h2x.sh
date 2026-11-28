#!/bin/bash
# Part H GPU: H2's remaining GPU steps. H1's exact 16-NN among the MONET centroids (2^21 parts, 2^18), Q10 containers at 69.7M.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.h2 h1_knn 21p
step $R -m $M.h2 h1_knn 18
step $EM -m $M.h2 q10_fit
step $R -m $M.h2 q10_stream
echo "=== $(date -u +%H:%M:%S) H2 extras GPU done"
