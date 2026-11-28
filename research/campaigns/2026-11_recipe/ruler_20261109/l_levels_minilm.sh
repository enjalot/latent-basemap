#!/bin/bash
# Part L, L1: MiniLM per-level error for the arms whose tops exist, run beside l_cpu1 while it waits for MONET's GPU tops.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l1
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for a in net-rows disp net-c650 umap-fresh-s0 umap-fresh-s1 umap-fresh-s2 umap-net-s0 umap-net-s1 umap-net-s2 umap-netc-s0 umap-netc-s1 umap-netc-s2 umap-w50-s0 umap-w50-s1 umap-w50-s2 umap-w200-s0 umap-w200-s1 umap-w200-s2; do step $R -m $X levels minilm $a; done
echo "=== $(date -u +%H:%M:%S) L1 MiniLM levels done"
