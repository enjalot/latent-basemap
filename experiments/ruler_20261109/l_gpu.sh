#!/bin/bash
# Part L GPU lane, part 1: L1 (tops, MONET truth, yardstick, networks on centroids, scores between fits).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l1; C=/data/latent-basemap/cuml_py
LO=/data2/latent-basemap-research/ruler-20261109/l; MH=/data2/latent-basemap-research/ruler-20261109/m/hunt-monet
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
ready() { for a in ${2//,/ }; do [ -e $LO/l1/$1/maps/c$3-18-15@top=$a/cell.json ] || return 1; done; }
B1=net-rows,umap-fresh-s0,umap-net-s0,disp,umap-w50-s0,umap-w200-s0; B2=net-c650,net-c100,umap-netc-s0
step $C -m $X tops minilm; step $C -m $X tops monet
step $R -m $X truth monet
for a in "openalex 4000000" "minilm 4000000" "monet 4000000" "minilm 8000000" "monet 8000000"; do step $C -m $X yard $a; done
until [ -e $MH/scores/map-chain.npz ] || grep -q "FAILED\|M CPU done" $MH/logs/cpu.log; do sleep 60; done
step $R -m $X netc minilm 650874
ready minilm $B1 21 && step $R -m $X score minilm $B1
step $R -m $X netc monet 650874
ready monet $B1 20 && step $R -m $X score monet $B1
step $R -m $X netc minilm 100000; step $R -m $X netc monet 100000
for s in "minilm 21" "monet 20"; do set -- $s; until ready $1 $B1,$B2 $2; do sleep 120; done; step $R -m $X score $1 $B1,$B2; done
echo "=== $(date -u +%H:%M:%S) L1 GPU done"
