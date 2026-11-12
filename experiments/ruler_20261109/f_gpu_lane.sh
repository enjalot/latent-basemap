#!/bin/bash
# Part F GPU lane after F4 prep (OpenAlex): the rest of F4, then F5. Each stage takes the GPU lease itself.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
export PYTHONPATH=/home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/run.sh
CU=/data/latent-basemap/cuml_py
F=/data2/latent-basemap-research/ruler-20261109/f
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $EM -m $M.f4 prep monet
for ds in openalex monet; do step $CG -m $M.f4 leiden $ds; done
for ds in openalex monet; do step $EM -m $M.f4 evaluate $ds; done
for ds in openalex monet; do step $CU -m $M.f4 interiors $ds; done
for ds in openalex monet; do step $R -m $M.f4 interior_score $ds; done
step $EM -m $M.f4 scale openalex
until [ -f $F/f5/roles.json ]; do sleep 30; done
step $R -m $M.f5 graph
step $R -m $M.f5 fit
step $EM -m $M.f5 emeans
step $R -m $M.f5 layer
echo "=== $(date -u +%H:%M:%S) gpu lane done"
