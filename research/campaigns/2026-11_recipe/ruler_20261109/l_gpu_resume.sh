#!/bin/bash
# Part L GPU lane, resume after the 2026-11-18 driver crash (recovery plan, Phase 3). Replaces the unfinished tail of
# l_gpu.sh / l_yard.sh without the MONET 8M yardstick fit (owner decision D1: skipped). One GPU job at a time; every lease
# goes through the fail-closed wait_gpu_free (f5.py, ad45b58). Ends with the line l_gpu2.sh waits for.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l1; C=/data/latent-basemap/cuml_py
LO=/data2/latent-basemap-research/ruler-20261109/l
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
ready() { for a in ${2//,/ }; do [ -e $LO/l1/$1/maps/c$3-18-15@top=$a/cell.json ] || return 1; done; }
B=net-rows,umap-fresh-s0,umap-net-s0,disp,umap-w50-s0,umap-w200-s0,net-c650,net-c100,umap-netc-s0
echo "=== $(date -u +%H:%M:%S) L1 GPU resume (no MONET 8M yardstick)"
step $R -m $X netc minilm 100000; step $R -m $X netc monet 100000
for s in "minilm 21" "monet 20"; do set -- $s; until ready $1 $B $2; do sleep 120; done; step $R -m $X score $1 $B; done
step $C -m $X yard monet 4000000 && step $R -m $X yardscore monet 4000000
echo "=== $(date -u +%H:%M:%S) L1 GPU done"
