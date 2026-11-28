#!/bin/bash
# Part L, L3 names lane: qwen2.5 32b through the system ollama, each run under the GPU lease; then OpenAlex agreement and exports.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l3places; L3=/data2/latent-basemap-research/ruler-20261109/l/l3
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
# names run after L2's GPU lane so L2's CPU placements overlap them (same GPU time in total)
until grep -q "L2 GPU done" /data2/latent-basemap-research/ruler-20261109/l/logs/l-gpu2.log; do sleep 120; done
for s in minilm openalex; do
  until [ -e $L3/$s/passages.json ]; do sleep 120; done
  step $R -m $X names $s
done
step $R -m $X openalex_agree
until grep -q "L3 CPU done" /data2/latent-basemap-research/ruler-20261109/l/logs/l-cpu3.log; do sleep 120; done
for s in minilm openalex monet; do step $R -m $X export $s; done
echo "=== $(date -u +%H:%M:%S) L3 names done"
