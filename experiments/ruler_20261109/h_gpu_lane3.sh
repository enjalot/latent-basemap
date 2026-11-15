#!/bin/bash
# Part H GPU lane, part 3: H3 (2^22 flat or in parts; the search for flat-22 and nested), then h_gpu_lane4.sh (the H4 queue) if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
H=/data2/latent-basemap-research/ruler-20261109/h
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $EM -m $M.h3 probe
if grep -q '"fits": true' $H/h3/probe.json; then
  step $EM -c "
import sys, numpy as np, os; sys.path.insert(0,'/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import d2, t2
g=t2.lease('h3-flat22'); 
try: rec=d2.fit(1<<22)
finally: g.release()
p='/data2/latent-basemap-research/ruler-20261109/d/d2-k4194304/centroids.npy'; os.makedirs('$H/h3/flat22',exist_ok=True)
C=np.load(p); C/=np.linalg.norm(C,axis=1,keepdims=True); np.save('$H/h3/flat22/centroids.npy',C)"
else
  step $EM -m $M.h3 coarse
  step $EM -m $M.h3 fit_parts
fi
until [ -e $H/h3/nested/children.npy ]; do sleep 60; done
step $R -m $M.h3 search
step $R -m $M.h3 queries
echo "=== $(date -u +%H:%M:%S) H3 GPU stages done"
if [ -x experiments/ruler_20261109/h_gpu_lane4.sh ]; then exec bash experiments/ruler_20261109/h_gpu_lane4.sh; fi
echo "=== $(date -u +%H:%M:%S) gpu lane part 3 done (no part 4 script)"
