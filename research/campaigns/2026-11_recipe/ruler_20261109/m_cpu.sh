#!/bin/bash
# Hunt MONET world compute after the GPU search pass: C4 (top, placement), C5, C6, C7 (map scores take the lease).
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
M=/data2/latent-basemap-research/ruler-20261109/m/hunt-monet; E=/data2/latent-basemap-research/ruler-20261109/env
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.m1
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
until [ -e $M/search.json ]; do sleep 30; done
( step $R -m $X c7map head ) &
step /data/latent-basemap/cuml_py -m $X c4top || exit 1
( step $E/cugraph/bin/python -m $X c5 ) &
step $R -m $X c4place || exit 1
wait
[ -e $M/labels-l2.i32.npy ] || { echo "FAILED c5 missing"; exit 1; }
step $R -m $X c6 16 & step $R -m $X c6 18 & step $R -m $X c7map chain & wait
step $R -m $X c7
echo "=== $(date -u +%H:%M:%S) M CPU done"
