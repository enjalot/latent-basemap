#!/bin/bash
# Part C CPU queue: C0, then C1 cells (1M last), then scoring.
set -uo pipefail
R=/home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh
M=experiments.ruler_20261109
$R -m $M.c_layer c0 || echo "FAILED c0"
$R -m $M.l0_score score C_c0-kmeans-262144-nearest@4000000 C_c0-kmeans-262144-majority@4000000 || echo "FAILED c0 score"
for k in 16384 65536 262144; do $R -m $M.c_layer c1 $k || echo "FAILED c1 $k"; done
for s in 42 1042 2042; do $R -m $M.c_layer c1 262144 $s 0.1 4000000 || echo "FAILED c1 seed $s"; done
$R -m $M.c_layer c1 1000000 || echo "FAILED c1 1000000"
