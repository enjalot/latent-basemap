#!/bin/bash
# Part J CPU lane, J2: EVoC arms (env/cugraph, 6 threads), completion, scores, nesting; noise split after J1's flat maps are scored.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD NUMBA_NUM_THREADS=6 OMP_NUM_THREADS=6
CG=/data2/latent-basemap-research/ruler-20261109/env/cugraph/bin/python; R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; J=/data2/latent-basemap-research/ruler-20261109/j
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for ds in openalex monet minilm; do
  until [ -e $J/j2/$ds/sample.npz ]; do sleep 60; done
  [ $ds = openalex ] && until [ -e $J/j2/openalex/stream.npz ]; do sleep 30; done
  for arm in q10cap q10unc c8192unc c32768unc raw2m raw8m; do step $CG -m $M.j2 evoc $ds $arm; done
  step $CG -m $M.j2 complete $ds
  step $CG -m $M.j2 score $ds
  step $CG -m $M.j2 nesting $ds
done
until [ -e $J/minilm/maps/flat21/table.npz ] && [ -e $J/monet/maps/flat20/table.npz ]; do sleep 120; done
for ds in openalex monet minilm; do step $R -m $M.j2 noise $ds; done
echo "=== $(date -u +%H:%M:%S) J2 done"
