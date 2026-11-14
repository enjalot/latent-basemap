#!/bin/bash
# Part G GPU queue (T6), after the GPU lane: N6-long if g/t2/n6long.json says so (T2), then Q10, then Q11 if g/q11-go exists.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; G=/data2/latent-basemap-research/ruler-20261109/g
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python; CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/run.sh
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
until grep -q "gpu lane done" $G/logs/g-gpu-lane.log; do sleep 60; done
until [ -e $G/t2/n6long.json ]; do sleep 60; done
if grep -q '"run": true' $G/t2/n6long.json; then step $R -m $M.t2 fit minilm 6000000 1301748; fi
for ds in minilm openalex monet; do step $EM -m $M.q10 fit $ds; step $R -m $M.q10 stream $ds; done
echo "=== $(date -u +%H:%M:%S) Q10 GPU done"
for ds in minilm openalex monet; do step $CG -m $M.q10 leiden $ds; done &
if [ -e $G/q11-go ]; then for s in 43 44; do step $R -m $M.t2 fit minilm 2000000 650874 $s; done; fi
wait
echo "=== $(date -u +%H:%M:%S) queue done"
