#!/bin/bash
# Part H CPU lane: H1 development at 4M (equalize arms, then refinements; UMAP refinements run 4 at a time, single-threaded).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
export RULER_THREADS=10
for ds in minilm openalex monet; do step $R -m $M.h1 knn $ds; step $R -m $M.h1 score $ds base; done
# refinements in the background (cuML env, CPU), 4 at a time
( for ds in minilm openalex monet; do for E in 200 50 20; do for md in 0.1 0.5; do echo "$ds $E $md 42"; done; done; for s in 43 44; do for md in 0.1 0.5; do echo "$ds 200 $md $s"; done; done; done \
  | xargs -P 4 -L 1 bash -c 'echo "=== $(date -u +%H:%M:%S) refine $*"; '"$CU"' -m '"$M"'.h1 refine "$0" "$1" "$2" "$3" || echo "FAILED refine $*"' ) > /data2/latent-basemap-research/ruler-20261109/h/logs/h1-refine.log 2>&1 &
RP=$!
for ds in minilm openalex monet; do
  for D in 6 9 12 15; do step $R -m $M.h1 eq $ds $D; step $R -m $M.h1 cell $ds eq-$D; step $R -m $M.h1 score $ds eq-$D; done
done
for ds in minilm openalex monet; do step $R -m $M.h1 mass_knn $ds 42; step $CU -m $M.h1 mass_copies $ds 42; done
wait $RP
for ds in minilm openalex monet; do
  for a in $(ls -d /data2/latent-basemap-research/ruler-20261109/h/h1/$ds/refine-* /data2/latent-basemap-research/ruler-20261109/h/h1/$ds/mass-* 2>/dev/null | xargs -n1 basename); do
    step $R -m $M.h1 cell $ds $a; step $R -m $M.h1 score $ds $a
  done
done
step $R -m $M.h1 report
echo "=== $(date -u +%H:%M:%S) H1 development part 1 done"
