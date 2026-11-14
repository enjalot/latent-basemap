#!/bin/bash
# Q11 CPU follow-up: each extra MiniLM N2 seed once fitted: coordinates, network alone and under the 262K layer (exact, d50) at 4M.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; G=/data2/latent-basemap-research/ruler-20261109/g/t2
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for s in 43 44; do
  f=minilm-n2000000-w2048-d3-s$s
  until [ -e $G/minilm/fits/$f/fit.json ]; do sleep 60; done
  step $R -m $M.t2 netcoords minilm $f
  step $R -m $M.t2 score minilm net-$f 4000000
  for x in exact d50; do step $R -m $M.t2 cell minilm 262144 2000000 $x $f; step $R -m $M.t2 score minilm k262144-n2000000-$x-$f 4000000; done
done
echo "=== $(date -u +%H:%M:%S) q11 cpu done"
