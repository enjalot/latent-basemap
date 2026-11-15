#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
F=/data2/latent-basemap-research/ruler-20261109/h/h2/monet/fits
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
export RULER_THREADS=10
until [ -e $F/monet-n6000000-w2048-d3-s42/fit.json ]; do sleep 60; done
for n in uc n6; do step $R -m $M.q15 cell $n; step $R -m $M.q15 score $n; done
until [ -e $F/monet-n2000000-w2048-d3-s42/fit.json ]; do sleep 120; done
step $R -m $M.q15 cell n2; step $R -m $M.q15 score n2; step $R -m $M.q15 report
echo "=== $(date -u +%H:%M:%S) Q15 done"
