#!/bin/bash
# Part H CPU lane, H1 part c: refine-200 then equalize, and blends toward the passing refinement (after part b's refinement report).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
export RULER_THREADS=10
until grep -q "H1 refinements done" $H/logs/h-cpu-h1.log; do sleep 60; done
for ds in minilm openalex monet; do
  for D in 12 15; do step $R -m $M.h1 eq $ds $D refine-200-md0.1-s42; a="refine-200-md0.1-s42+eq-$D"; step $R -m $M.h1 cell $ds $a; step $R -m $M.h1 score $ds $a; done
  for F in 0.25 0.5; do step $R -m $M.h1 blend $ds $F refine-200-md0.5-s42; a="blend-$F-refine-200-md0.5-s42"; step $R -m $M.h1 cell $ds $a; step $R -m $M.h1 score $ds $a; done
done
step $R -m $M.h1 report
echo "=== $(date -u +%H:%M:%S) H1 part c done"
