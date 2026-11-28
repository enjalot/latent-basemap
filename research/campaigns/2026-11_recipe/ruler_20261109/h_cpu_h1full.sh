#!/bin/bash
# Part H, H1 at full size: refine-200 at min_dist 0.5 (the arm closest to the line; passing on MiniLM and OpenAlex) on the
# 84.7M MiniLM N6 build at 2^21 and 2^18, then re-placement and T1's table and occupancy.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
A=refine-200-md0.5-s42
for b in 18 21; do step $R -m $M.h1full prep $b; step $R -m $M.h1full knn $b; done
for b in 18 21; do step env H1_OUT=$H/h1/full $CU -m $M.h1 refine minilm-k$b 200 0.5 42; done
for b in 18 21; do step $R -m $M.h1full place $b $A 12; step $R -m $M.h1full score $b $A; step $R -m $M.h1full occupancy $b $A; done
step $R -m $M.h1full occupancy 21 base
echo "=== $(date -u +%H:%M:%S) H1 full-size MiniLM done"
