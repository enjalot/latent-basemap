#!/bin/bash
# Part J, G5's maps (2^18 and 2^21 positioned by the network trained on 2^18 centroids) through J1's lane, after G5's fit and G4's CPU stages.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; L=/data2/latent-basemap-research/ruler-20261109/j/logs
until grep -q "G5 done" $L/j-gpu-lane.log && grep -q "G4 CPU done" $L/j-cpu-g4.log 2>/dev/null; do sleep 120; done
bash experiments/ruler_20261109/j_cpu_j1.sh experiments/ruler_20261109/j1_maps_g5.txt
