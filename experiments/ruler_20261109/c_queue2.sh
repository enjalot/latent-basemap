#!/bin/bash
# Part C CPU queue after the owner fix: remaining C1 cells (the 1M cell runs on the GPU later).
set -uo pipefail
R=/home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh
M=experiments.ruler_20261109
for k in 65536 262144; do $R -m $M.c_layer c1 $k || echo "FAILED c1 $k"; done
for s in 42 1042 2042; do $R -m $M.c_layer c1 262144 $s 0.1 4000000 || echo "FAILED c1 seed $s"; done
