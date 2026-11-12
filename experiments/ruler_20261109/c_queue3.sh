#!/bin/bash
# Part C: the three seeded 262K layout cells at 4M, resumed after the /data2 pause (seed 42 had finished its layout).
set -uo pipefail
R=/home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh
M=experiments.ruler_20261109
for s in 42 1042 2042; do $R -m $M.c_layer c1 262144 $s 0.1 4000000 || echo "FAILED c1 seed $s"; done
