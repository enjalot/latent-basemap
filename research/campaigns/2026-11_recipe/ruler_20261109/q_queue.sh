#!/bin/bash
# Part F queue (F6), GPU items in plan order after F5: Q1, Q3 (OpenAlex; MONET once its 19M read exists), Q4 stream, Q5 fit and searches.
# Q2 is blocked (F3 stopped). CPU-only scoring for Q4 and Q5 runs in q_cpu.sh.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
F=/data2/latent-basemap-research/ruler-20261109/f
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.q1
step $R -m $M.q3 run openalex
until [ -f $F/q3/monet-read.json ]; do sleep 30; done
step $R -m $M.q3 run monet
step $R -m $M.q4 stream
until [ -f $F/f5/q5/data.json ]; do sleep 30; done
step $EM -m $M.q5 emeans1m
step $R -m $M.q5 search
echo "=== $(date -u +%H:%M:%S) gpu queue done"
