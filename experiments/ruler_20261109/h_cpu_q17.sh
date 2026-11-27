#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until grep -q "H1 full-size MiniLM done" $H/logs/h-cpu-h1full.log; do sleep 60; done
for s in 43 44; do step env H1_OUT=$H/h1/full $CU -m $M.h1 refine minilm-k21 200 0.5 $s; done
for s in 43 44; do A=refine-200-md0.5-s$s; step $R -m $M.h1full place 21 $A 12; step $R -m $M.h1full score 21 $A; step $R -m $M.h1full occupancy 21 $A; done
step $R -m $M.h1full q17
echo "=== $(date -u +%H:%M:%S) Q17 done"
