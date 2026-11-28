#!/bin/bash
# Part L, L1 (recovery addition): score the flat fine file and the network alone with l1.score's strict shares, so the
# pass line's share-at-1% reference is the same measure. Runs after the resume lane prints "L1 GPU done", before L2.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l1; LO=/data2/latent-basemap-research/ruler-20261109/l
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
until grep -q "L1 GPU done" $LO/logs/l-gpu.log; do sleep 60; done
for s in minilm monet; do step $R -m $X cell $s flat; step $R -m $X cell $s network; step $R -m $X score $s flat,network; done
echo "=== $(date -u +%H:%M:%S) L1 refs done"
