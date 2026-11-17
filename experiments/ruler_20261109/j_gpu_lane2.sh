#!/bin/bash
# Part J GPU lane, part 2: J1's short GPU inputs, J2's (2^13 / 2^15 fits, 8M samples, OpenAlex stream), G2's fresh layouts (cuML), then part 3 (G3) if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.j1 shortlists
for s in openalex4m monet4m minilm4m; do step $R -m $M.j1 ref4m $s; done
step $R -m $M.j1 truth monet4m
step $R -m $M.j nestpar
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
for s in minilm monet openalex; do step $EM -m $M.j fit $s 13; done
step $EM -m $M.j fit openalex 15
for s in minilm monet openalex; do step $R -m $M.j2 prep $s; done
for s in minilm monet openalex4m monet4m minilm4m; do step $R -m $M.j3 g2prep $s; done
for s in openalex4m monet4m minilm4m; do step $CU -m $M.j_umap fresh $s 15; done
for s in minilm monet; do for b in 15 18; do step $CU -m $M.j_umap fresh $s $b; done; done
echo "=== $(date -u +%H:%M:%S) G2 fresh layouts done"
if [ -e experiments/ruler_20261109/j_gpu_lane3.sh ]; then exec bash experiments/ruler_20261109/j_gpu_lane3.sh; fi
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (no part 3 script)"
