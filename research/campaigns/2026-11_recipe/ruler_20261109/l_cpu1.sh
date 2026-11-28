#!/bin/bash
# Part L CPU lane, L1: chain worlds and full placements (one at a time, 12 processes), per-level error for every seed.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l1; C=/data/latent-basemap/cuml_py; LO=/data2/latent-basemap-research/ruler-20261109/l/l1
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for s in minilm monet; do for a in net-rows umap-fresh-s0 umap-net-s0 disp; do step $R -m $X cell $s $a; done; done
for s in minilm monet; do until [ -e $LO/$s/tops/umap-wide.json ]; do sleep 60; done; for a in umap-w50-s0 umap-w200-s0; do step $R -m $X cell $s $a; done; done
for s in minilm monet; do until [ -e $LO/$s/tops/net-c650.npy ]; do sleep 120; done; step $C -m $X umapnetc $s; for a in net-c650 umap-netc-s0; do step $R -m $X cell $s $a; done; done
for s in minilm monet; do until [ -e $LO/$s/tops/net-c100.npy ]; do sleep 120; done; step $R -m $X cell $s net-c100; done
for s in minilm monet; do for a in net-rows disp net-c650 net-c100 umap-fresh-s0 umap-fresh-s1 umap-fresh-s2 umap-net-s0 umap-net-s1 umap-net-s2 umap-netc-s0 umap-netc-s1 umap-netc-s2 umap-w50-s0 umap-w50-s1 umap-w50-s2 umap-w200-s0 umap-w200-s1 umap-w200-s2; do step $R -m $X levels $s $a; done; done
echo "=== $(date -u +%H:%M:%S) L1 CPU done"
