#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; I=/data2/latent-basemap-research/ruler-20261109/i
until grep -q "I1 done" $I/logs/i-cpu-lane.log; do sleep 30; done
for c in 20 21p; do for k in c2-d50 c2-d100 c2-d200 c2-d400 refit-d50 refit-d100 opq-d50 pq64-d50; do
  [ -e "$I/i1/per-query/i1:$k-k$c/69722800.npz" ] || { echo "=== $(date -u +%H:%M:%S) retry $k-k$c"; $R -m $M.i1 score $k-k$c || echo "FAILED retry $k-k$c"; }
done; done
$R -m $M.i1 report
echo "=== $(date -u +%H:%M:%S) I1 retry done"
