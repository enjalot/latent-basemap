#!/bin/bash
# Part G CPU lane A, second pass: T1 scoring (after the tier-slice fix), occupancy, the report.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for m in network d50-k21 exact-k21 d50-k18 exact-k18; do RULER_THREADS=12 step $R -m $M.t1 score $m; done
step $R -m $M.t1 report
step $R -m $M.t1 occupancy
step $R -m $M.t1 report
echo "=== $(date -u +%H:%M:%S) cpu t1b done"
