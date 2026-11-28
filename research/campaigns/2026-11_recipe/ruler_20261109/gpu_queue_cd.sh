#!/bin/bash
# After C4 releases the GPU lease: C1's 1M-centroid cell (GPU search), then Part D1 fits and evaluations.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
while systemctl --user is-active -q ruler-c1-build1m; do sleep 60; done  # the CPU build of the 1M cell runs first
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
FG="env PYTHONPATH=/data/latent-basemap/toolchains/faiss-v1.14.3-sm120/build/faiss/python:$PWD .venv/bin/python"
RULER_TOPK_DEVICE=cuda $R -m $M.c_layer c1 1000000 || echo "FAILED c1 1000000"
$R -m $M.l0_score score C_c1-k1000000-nearest@1000000 C_c1-k1000000-nearest@2000000 C_c1-k1000000-nearest@4000000 C_c1-k1000000-nearest@8000000 || echo "FAILED score c1 1M"
for k in 65536 262144; do
  for e in 2 5; do PYTHONPATH=$PWD $EM -m $M.d1 fit emeans-$e $k || echo "FAILED fit emeans-$e $k"; done
  $FG -m $M.d1 fit global-lloyd $k || echo "FAILED fit global-lloyd $k"
done
for k in 65536 262144; do
  for a in tiles-lloyd global-lloyd emeans-2 emeans-5; do $R -m $M.d1 evaluate $a $k || echo "FAILED evaluate $a $k"; done
done
S=""; for k in 65536 262144; do for a in global-lloyd emeans-2 emeans-5; do S="$S C_d1-$a-k$k-nearest@4000000"; done; done
$R -m $M.l0_score score $S || echo "FAILED score d1"
echo "queue done"
