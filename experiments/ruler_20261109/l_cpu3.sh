#!/bin/bash
# Part L CPU lane, L3 (no GPU): shapes, passages, MONET contact sheets.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l3places
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step /data2/hunt-lab/cluster/venv/bin/python -m $X sheets
for s in minilm openalex; do step $R -m $X passages $s; done
for s in openalex monet minilm; do step $R -m $X shape $s; done
echo "=== $(date -u +%H:%M:%S) L3 CPU done"
