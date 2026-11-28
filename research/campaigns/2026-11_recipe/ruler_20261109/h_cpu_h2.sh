#!/bin/bash
# Part H CPU lane for H2: masses, contexts, placement at each count, client files, scores.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $H/h2/search.json ] && [ -e $H/h2/truth.json ] && [ -e $H/h2/queries.json ]; do sleep 60; done
step $R -m $M.h2 masses
step $R -m $M.h2 context
for c in 18 20 21p 20p; do step $R -m $M.h2 place $c 12; done
step $R -m $M.h2 client
for m in network uc q4 d50-k18 exact-k18 d50-k20 exact-k20 d50-k21p exact-k21p d50-k20p exact-k20p; do step $R -m $M.h2 score $m; done
echo "=== $(date -u +%H:%M:%S) H2 CPU stages done"
