#!/bin/bash
# Part G CPU lane D: each T2 network once its fit is written: coordinates, the 262K layer under it (exact and d50) at 4M, scores.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; G=/data2/latent-basemap-research/ruler-20261109/g/t2
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
waitfor() { until [ -e "$1" ]; do sleep 60; done; }
for spec in "openalex 2000000" "minilm 6000000" "openalex 6000000"; do
  set -- $spec; ds=$1; n=$2; f=$ds-n$n-w2048-d3-s42
  waitfor $G/$ds/fits/$f/fit.json
  step $R -m $M.t2 netcoords $ds $f
  step $R -m $M.t2 score $ds net-$f 4000000
  for x in exact d50; do step $R -m $M.t2 cell $ds 262144 $n $x $f; step $R -m $M.t2 score $ds k262144-n$n-$x-$f 4000000; done
  step $R -m $M.t2 report
done
echo "=== $(date -u +%H:%M:%S) cpu t2 networks done"
