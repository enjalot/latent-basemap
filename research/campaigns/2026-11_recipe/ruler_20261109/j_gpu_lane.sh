#!/bin/bash
# Part J GPU lane, part 1: G1 (level fits 2^15 and 2^12 on every population; centroid graphs), then part 2 if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for s in openalex4m monet4m minilm4m minilm monet; do for b in 15 12; do step $EM -m $M.j fit $s $b; done; done
for s in openalex4m monet4m minilm4m minilm monet; do step $R -m $M.j graphs $s; done
echo "=== $(date -u +%H:%M:%S) G1 done"
if [ -e experiments/ruler_20261109/j_gpu_lane2.sh ]; then exec bash experiments/ruler_20261109/j_gpu_lane2.sh; fi
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (no part 2 script)"
