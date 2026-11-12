#!/bin/bash
# Part F queue, second GPU pass: Q6 to Q9 (added November 12), after q_queue.sh. CPU stages follow their GPU stage here.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python; CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/run.sh; CU=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for ds in openalex monet; do [ -f /data2/latent-basemap-research/ruler-20261109/f/q3/$ds/q3.json ] || step $R -m $M.q3 run $ds; done  # rerun after the score-block fix
for ds in openalex monet; do step $R -m $M.q6 prep_big $ds; step $CU -m $M.q6 gpu $ds; done
for ds in openalex monet; do step $CU -m $M.q7 umap $ds; done
for ds in openalex monet; do F4_Q8=1 step $EM -m $M.f4 prep $ds; F4_Q8=1 step $CG -m $M.f4 leiden $ds; done
for ds in openalex monet; do step $R -m $M.q9 run $ds big; done
echo "=== $(date -u +%H:%M:%S) gpu2 GPU stages done"
# CPU stages
for ds in openalex monet; do step $R -m $M.q7 score $ds; done
for ds in openalex monet; do step $CG -m $M.q8 ari $ds; step $CG -m $M.q8 evoc $ds; done
for ds in openalex monet; do step $CU -m $M.q6 refine $ds; step $R -m $M.q6 score $ds; done
echo "=== $(date -u +%H:%M:%S) gpu2 done"
