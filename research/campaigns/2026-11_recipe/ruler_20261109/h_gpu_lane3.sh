#!/bin/bash
# Part H GPU lane, part 3 (revised 2026-11-15): H3 is skipped on the storage ceiling (forecast ~36 GiB against ~13 GiB left
# under 150 GiB; the original part 3 is kept at h/logs/h_gpu_lane3.original.sh). Runs H2's remaining GPU steps
# (H1's knn on the MONET centroids, Q10 containers on the 69.7M), then the H4 queue (part 4).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
H=/data2/latent-basemap-research/ruler-20261109/h
echo "=== $(date -u +%H:%M:%S) H3 skipped on storage; waiting for H2 extras script"
for i in $(seq 1 60); do [ -x experiments/ruler_20261109/h_gpu_h2x.sh ] && break; sleep 30; done
if [ -x experiments/ruler_20261109/h_gpu_h2x.sh ]; then bash experiments/ruler_20261109/h_gpu_h2x.sh; fi
if [ -x experiments/ruler_20261109/h_gpu_lane4.sh ]; then exec bash experiments/ruler_20261109/h_gpu_lane4.sh; fi
echo "=== $(date -u +%H:%M:%S) gpu lane part 3 done (no part 4 script)"
