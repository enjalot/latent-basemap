#!/bin/bash
# Part I queue, Q19 (OpenAlex 18.27M): labels on the CPU while the GPU search runs, then context, queries, placement, scores.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.q19 labels &
step $R -m $M.q19 search
wait
step $R -m $M.q19 context
step $R -m $M.q19 queries_place
step $R -m $M.q19 place 12
for m in network exact d50; do step $R -m $M.q19 score $m; done
for m in network d50; do step $R -m $M.q19 wide $m; done
step $R -m $M.q19 report
echo "=== $(date -u +%H:%M:%S) Q19 done"
echo "=== $(date -u +%H:%M:%S) GPU QUEUE EMPTY (Q16 not run by its rule; Q20 does not fit the GPU)"
