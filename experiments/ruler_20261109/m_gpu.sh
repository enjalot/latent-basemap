#!/bin/bash
# Hunt MONET world compute, GPU steps (C3 fits, then the search pass), after C2.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
M=/data2/latent-basemap-research/ruler-20261109/m/hunt-monet; E=/data2/latent-basemap-research/ruler-20261109/env
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; exit 1; }; }
until [ -e $M/pca768.json ]; do sleep 30; done
for b in 18 16 15 q10 e150; do step $E/emeans/bin/python -m experiments.ruler_20261109.m1 fit $b; done
step experiments/ruler_20261109/envrun.sh -m experiments.ruler_20261109.m1 search
echo "=== $(date -u +%H:%M:%S) M GPU done"
