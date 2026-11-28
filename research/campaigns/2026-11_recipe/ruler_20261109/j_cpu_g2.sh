#!/bin/bash
# Part J, G2's CPU part: umap-learn layouts started from network positions (8 threads), then the G2 chain maps through
# J1's lane after J1's main list is done.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py; L=/data2/latent-basemap-research/ruler-20261109/j/logs
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for s in openalex4m monet4m minilm4m; do step $CU -m $M.j_umap init $s 15 0,1,2 8; done
for s in minilm monet; do for b in 15 18; do step $CU -m $M.j_umap init $s $b 0,1,2 8; done; done
echo "=== $(date -u +%H:%M:%S) G2 init layouts done"
until grep -q "J1 list done: experiments/ruler_20261109/j1_maps.txt" $L/j-cpu-j1.log; do sleep 120; done
bash experiments/ruler_20261109/j_cpu_j1.sh experiments/ruler_20261109/j1_maps_g2.txt
