#!/bin/bash
# Part I, I3: refinements now (single-threaded), placements and scores after I1's scoring frees the CPU.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; CU=/data/latent-basemap/cuml_py
I=/data2/latent-basemap-research/ruler-20261109/i
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
step $R -m $M.i3 setup minilm
for md in 0.1 0.25; do step $CU -m $M.i3 refine minilm $md & done
step $R -m $M.i3 setup monet   # GPU lease for the 16-NN: waits between GPU-lane stages
for md in 0.1 0.25 0.5; do step $CU -m $M.i3 refine monet $md & done
wait
for b in minilm monet; do step $R -m $M.i3 blend $b; done
step $R -m $M.i3 truth minilm
step $R -m $M.i3 truth monet
until grep -q "I1 done" $I/logs/i-cpu-lane.log; do sleep 60; done
A="refine-200-md0.1-s42 refine-200-md0.25-s42 refine-200-md0.5-s42 blend-0.5-refine-200-md0.5-s42"
for b in minilm monet; do for a in $A; do step $R -m $M.i3 place $b $a 12; done; done
for b in minilm monet; do for a in $A; do echo "$b $a"; done; done | xargs -P 3 -L 1 bash -c "echo '=== '\$(date -u +%H:%M:%S)' score '\$0' '\$1; $R -m $M.i3 score \$0 \$1 || echo FAILED score \$0 \$1"
for b in minilm monet; do for m in network base $A; do step $R -m $M.i3 occupancy $b $m; step $R -m $M.i3 separation $b $m; done; done
for b in minilm monet; do step $R -m $M.i3 pictures $b; done
step $R -m $M.i3 report
echo "=== $(date -u +%H:%M:%S) I3 done"
