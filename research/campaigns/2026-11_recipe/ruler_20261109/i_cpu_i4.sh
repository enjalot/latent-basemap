#!/bin/bash
# Part I, I4: level 2 now (CPU, light), members after I1's scoring, interiors and scores after I3's arms exist.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/run.sh
I=/data2/latent-basemap-research/ruler-20261109/i
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for b in monet minilm; do step $CG -m $M.i4 level2 $b; done
until grep -q "I1 done" $I/logs/i-cpu-lane.log; do sleep 60; done
for b in monet minilm; do step $R -m $M.i4 members $b; done
until [ -e $I/i3/monet-k20/refine-200-md0.5-s42/layer.f32.npy ] && [ -e $I/i3/monet-k20/refine-200-md0.5-s42/place.json ]; do sleep 60; done
for b in monet minilm; do step $CU -m $M.i4 interiors $b; step $R -m $M.i4 score $b; step $R -m $M.i4 client $b; done
step $R -m $M.i4 report
echo "=== $(date -u +%H:%M:%S) I4 done"
