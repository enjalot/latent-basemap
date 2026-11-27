#!/bin/bash
# Part H CPU: stage MONET's population tail through the frozen PCA (after H2's data stage, which uses the same readers).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
H=/data2/latent-basemap-research/ruler-20261109/h
until [ -e $H/h2/data.json ]; do sleep 30; done
echo "=== $(date -u +%H:%M:%S) stage"; experiments/ruler_20261109/envrun.sh -m experiments.ruler_20261109.h2 stage 4 || echo "FAILED stage"
echo "=== $(date -u +%H:%M:%S) stage done"
