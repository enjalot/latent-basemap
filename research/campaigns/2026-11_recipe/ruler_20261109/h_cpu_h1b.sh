#!/bin/bash
# Part H CPU lane, H1 part b: place and score the refinements (done), then the mass arm once the GPU lease is free.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
export RULER_THREADS=10
for ds in minilm openalex monet; do
  for a in $(ls -d /data2/latent-basemap-research/ruler-20261109/h/h1/$ds/refine-* 2>/dev/null | xargs -n1 basename); do
    step $R -m $M.h1 cell $ds $a; step $R -m $M.h1 score $ds $a
  done
done
step $R -m $M.h1 report
echo "=== $(date -u +%H:%M:%S) H1 refinements done"
for ds in minilm openalex monet; do step $R -m $M.h1 mass_knn $ds 42; step $CU -m $M.h1 mass_copies $ds 42; step $R -m $M.h1 cell $ds mass-s42; step $R -m $M.h1 score $ds mass-s42; done
step $R -m $M.h1 report
echo "=== $(date -u +%H:%M:%S) H1 mass arm done"
