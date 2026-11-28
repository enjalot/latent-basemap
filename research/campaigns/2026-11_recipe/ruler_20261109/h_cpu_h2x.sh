#!/bin/bash
# Part H CPU: H1's arm (refine-200, min_dist .5, seed 42) on H2's MONET build at 2^21 parts and 2^18; placement, scores,
# occupancy of every layer, CLIP kept at 69.7M, Q10 Leiden.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/run.sh
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $H/h1/full/monet-k21p/knn.npz ] && [ -e $H/h1/full/monet-k18/knn.npz ]; do sleep 60; done
step env H1_OUT=$H/h1/full $CU -m $M.h1 refine monet-k21p 200 0.5 42 &
step env H1_OUT=$H/h1/full $CU -m $M.h1 refine monet-k18 200 0.5 42 &
wait
until [ -e $H/h2/place-k20p.json ]; do sleep 60; done   # after H2's own placements (CPU contention)
for c in 21p 18; do step $R -m $M.h2 h1_place $c 12; done
until grep -q "H2 CPU stages done" $H/logs/h-cpu-h2.log; do sleep 60; done
for m in d50-k21p@r200 exact-k21p@r200 d50-k18@r200 exact-k18@r200; do step $R -m $M.h2 score $m; done
step $R -m $M.h2 occupancy
step $R -m $M.h2 clip
until [ -e $H/h2/q10/monet/stream.npz ]; do sleep 60; done
step $CG -m $M.h2 q10_leiden
echo "=== $(date -u +%H:%M:%S) H2 extras CPU done"
