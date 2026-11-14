#!/bin/bash
# Part G CPU lane C: T3 (all variants on three spaces), then T4. T3's deep search takes the GPU lease when it is free.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
export RULER_THREADS=10
for ds in minilm openalex monet; do
  for v in base r0.3 r0.6 r0.8 c3 c5 b0.25 b0.5; do step $R -m $M.t3 cell $ds $v; step $R -m $M.t3 score $ds $v; done
done
for ds in minilm openalex monet; do
  step $R -m $M.t3 deep $ds
  for v in K30 K50; do step $R -m $M.t3 cell $ds $v; step $R -m $M.t3 score $ds $v; done
done
echo "=== $(date -u +%H:%M:%S) T3 done"
for ds in openalex monet; do step $CU -m $M.t4 build $ds; step $R -m $M.t4 score $ds; done
echo "=== $(date -u +%H:%M:%S) T4 arms done"
