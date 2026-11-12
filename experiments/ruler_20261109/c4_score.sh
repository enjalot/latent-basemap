#!/bin/bash
# C4: once the width-4096 fit completes, project the 2.28M reference tail (CPU) and score R1 at 1M, 2M, 4M and 6.28M.
set -uo pipefail
F=/data2/latent-basemap-research/ruler-20261109/w4/fits/openalex-A4000000-w4096-d3-s42
until [ -f $F/fit.json ] || ! systemctl --user is-active -q ruler-c4-openalex; do sleep 120; done
[ -f $F/fit.json ] || { echo "C4 ended without fit.json"; exit 1; }
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
$R -m $M.r1 project_tail W4_W4096_D3 || echo "FAILED tail"
for N in 1000000 2000000 4000000 6275644; do $R -m $M.r1 score openalex W4_W4096_D3 $N || echo "FAILED score $N"; done
echo "c4 scored"
