#!/bin/bash
# T1 second build (N6): re-place from the saved neighbor ids, queries, client file, layer scores; network positions when the GPU frees; report.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD; export T1_BUILD=n6
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for b in 21 18; do step $R -m $M.t1 place $b 12; done
step $R -m $M.t1 queries
step $R -m $M.t1 client
for m in d50-k21 exact-k21 d50-k18 exact-k18; do RULER_THREADS=12 step $R -m $M.t1 score $m; done
step $R -m $M.t1 netpos
RULER_THREADS=12 step $R -m $M.t1 score network
step $R -m $M.t1 report
echo "=== $(date -u +%H:%M:%S) t1 n6 done"
