#!/bin/bash
# Part F queue (F6) after F5: Q1, Q3 (OpenAlex, then MONET once its 19M read exists), Q4. Q2 is blocked (F3 stopped). Q5 follows separately.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
F=/data2/latent-basemap-research/ruler-20261109/f
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.q1
step $R -m $M.q3 run openalex
until [ -f $F/q3/monet-read.json ]; do sleep 30; done
step $R -m $M.q3 run monet
step $R -m $M.q4 stream
step $R -m $M.q4 context
for m in network layer-d50 layer-exact; do step $R -m $M.q4 score $m; done
echo "=== $(date -u +%H:%M:%S) queue done"
