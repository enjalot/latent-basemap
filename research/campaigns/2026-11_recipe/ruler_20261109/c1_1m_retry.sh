#!/bin/bash
# C1's 1M-centroid cell after the GPU queue (first attempt ran out of GPU memory in the search), then its scores.
set -uo pipefail
while systemctl --user is-active -q ruler-gpu-cd; do sleep 60; done
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
RULER_TOPK_DEVICE=cuda $R -m $M.c_layer c1 1000000 || echo "FAILED c1 1000000"
$R -m $M.l0_score score C_c1-k1000000-nearest@1000000 C_c1-k1000000-nearest@2000000 C_c1-k1000000-nearest@4000000 C_c1-k1000000-nearest@8000000 || echo "FAILED score c1 1M"
echo "c1 1M done"
