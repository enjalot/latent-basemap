#!/bin/bash
# F4 Leiden with the robust balance rule, both datasets, then evaluation of every container method.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python; CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/run.sh
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for ds in openalex monet; do step $CG -m $M.f4 leiden $ds; done
for ds in openalex monet; do step $EM -m $M.f4 evaluate $ds; done
echo "=== $(date -u +%H:%M:%S) leiden2 done"
