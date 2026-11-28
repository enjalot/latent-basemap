#!/bin/bash
# Part I, revised I3: truth passes (GPU), wider score for every map (CPU, 4 at a time), separation, leaf rules, report.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
for s in openalex4m minilm4m monet minilm; do step $R -m $M.i3w truth $s; done &
TP=$!
until [ -e /data2/latent-basemap-research/ruler-20261109/i/i3w/minilm4m/thr.npy ]; do sleep 30; done
{ for m in net-n2 net-n6 k18-n2 k21-n2 k18-n6 k21-n6; do echo "minilm $m"; done; for m in network k18 k20 k21p; do echo "monet $m"; done; for s in openalex4m minilm4m; do for m in network k262k; do echo "$s $m"; done; done; } | \
  xargs -P 4 -L 1 bash -c "echo '=== '\$(date -u +%H:%M:%S)' wide '\$0' '\$1; $R -m $M.i3w wide \$0 \$1 || echo FAILED wide \$0 \$1"
wait $TP
for m in net-n2 net-n6 k18-n2 k21-n2 k18-n6 k21-n6; do step $R -m $M.i3w sep minilm $m; done
for m in network k18 k20 k21p; do step $R -m $M.i3w sep monet $m; done
for s in monet minilm; do for r in grid octree centroid; do step $R -m $M.i3w leaves $s $r; done; done
step $R -m $M.i3w report
echo "=== $(date -u +%H:%M:%S) I3W done"
