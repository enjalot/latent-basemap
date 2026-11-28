#!/bin/bash
# Part G CPU lane A: T1 after the search (masses, positions, placement), then truth-based scoring.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; G=/data2/latent-basemap-research/ruler-20261109/g
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
waitfor() { until [ -e "$1" ]; do sleep 30; done; }
waitfor $G/t1/search.json
step $R -m $M.t1 masses
for b in 21 18; do step $R -m $M.t1 place $b 12; done
waitfor $G/t1/queries.json
step $R -m $M.t1 client
waitfor $G/t1/truth.json
step $R -m $M.t1 context
for m in network d50-k21 exact-k21 d50-k18 exact-k18; do RULER_THREADS=12 step $R -m $M.t1 score $m; done
echo "=== $(date -u +%H:%M:%S) cpu t1 done"
