#!/bin/bash
# Part H GPU lane, part 2: the rest of H2 (centroids, search, truth, queries), then h_gpu_lane3.sh (H3 and the queue) if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until [ -e $H/h2/stage.json ]; do sleep 30; done
step $R -m $M.h2 tier_perm
step $EM -m $M.h2 emeans_flat 18
step $EM -m $M.h2 coarse
step $EM -m $M.h2 emeans_parts 20p,21p
step $EM -m $M.h2 emeans_flat 20
step $R -m $M.h2 search
step $R -m $M.h2 truth
step $R -m $M.h2 queries
echo "=== $(date -u +%H:%M:%S) H2 GPU stages done"
if [ -x experiments/ruler_20261109/h_gpu_lane3.sh ]; then exec bash experiments/ruler_20261109/h_gpu_lane3.sh; fi
echo "=== $(date -u +%H:%M:%S) gpu lane part 2 done (no part 3 script)"
