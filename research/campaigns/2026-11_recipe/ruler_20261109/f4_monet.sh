#!/bin/bash
# F4 MONET chain (rerun after the read-only memmap fix); each stage takes the GPU lease.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python; CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/run.sh; CU=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $EM -m $M.f4 prep monet
step $CG -m $M.f4 leiden monet
step $EM -m $M.f4 evaluate monet
step $CU -m $M.f4 interiors monet
step $R -m $M.f4 interior_score monet
echo "=== $(date -u +%H:%M:%S) monet chain done"
