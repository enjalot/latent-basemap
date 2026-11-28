#!/bin/bash
# Part G CPU lane B: T2 MiniLM rows, then each centroid cell once its GPU search is written, then scores.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; G=/data2/latent-basemap-research/ruler-20261109/g
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
waitfor() { until [ -e "$1" ]; do sleep 30; done; }
step $R -m $M.t2 data minilm
for ds in openalex minilm; do step $R -m $M.t2 score $ds base; done
for kn in "262144 2000000" "1048576 2000000" "262144 6000000" "1048576 6000000" "2097152 6000000"; do
  for ds in openalex minilm; do
    set -- $kn; k=$1; n=$2
    waitfor $G/t2/$ds/search-k$k-n$n.json
    step $R -m $M.t2 cell $ds $k $n exact; step $R -m $M.t2 cell $ds $k $n d50
    step $R -m $M.t2 score $ds k$k-n$n-exact; step $R -m $M.t2 score $ds k$k-n$n-d50
  done
done
echo "=== $(date -u +%H:%M:%S) cpu t2 centroid cells done"
