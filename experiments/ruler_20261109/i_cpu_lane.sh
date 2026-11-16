#!/bin/bash
# Part I CPU lane: I1 (the MONET lookup), then i_cpu_lane2.sh (I3, I4) if present.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.i1 fit
step $R -m $M.i1 shortlist
step $R -m $M.i1 cells
K="c2-d50 c2-d100 c2-d200 c2-d400 refit-d50 refit-d100 opq-d50 pq64-d50"
pids=()
for c in 20 21p; do for k in $K; do echo "$k-k$c"; done; done | xargs -P 4 -I{} bash -c "echo '=== '\$(date -u +%H:%M:%S)' score {}'; $R -m $M.i1 score {} || echo 'FAILED score {}'"
step $R -m $M.i1 client
step $R -m $M.i1 report
echo "=== $(date -u +%H:%M:%S) I1 done"
if [ -e experiments/ruler_20261109/i_cpu_lane2.sh ]; then exec bash experiments/ruler_20261109/i_cpu_lane2.sh; fi
echo "=== $(date -u +%H:%M:%S) cpu lane part 1 done (no part 2 script)"
