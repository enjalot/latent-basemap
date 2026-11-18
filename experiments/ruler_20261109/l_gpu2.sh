#!/bin/bash
# Part L GPU lane, part 2: L2 on the fresh spaces (after L1's GPU lane). CPU placements run beside it; scores follow.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; X=experiments.ruler_20261109.l2fresh; EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python; C=/data/latent-basemap/cuml_py
LO=/data2/latent-basemap-research/ruler-20261109/l
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || { echo "FAILED $*"; return 1; }; }
until grep -q "L1 GPU done" $LO/logs/l-gpu.log; do sleep 120; done
[ -e $LO/l2/recipe.json ] || { echo "FAILED recipe not frozen"; exit 1; }
for s in fineweb-jina jina30m wiki-minilm; do
  step $R -m $X roles $s && step $R -m $X truth $s && step $EM -m $X fitall $s && step $R -m $X search $s && step $C -m $X top $s || continue
  ( step $R -m $X place $s top-15 >> $LO/logs/l2-place.log 2>&1 ) &
done
wait
for s in fineweb-jina jina30m wiki-minilm; do step $R -m $X score $s top-15; done
for s in fineweb-jina jina30m; do step $R -m $X netref $s && step $R -m $X place $s net-15 && step $R -m $X score $s net-15; done
for s in fineweb-jina jina30m wiki-minilm; do step $C -m experiments.ruler_20261109.l1 yard fresh-$s 4000000 && step $R -m experiments.ruler_20261109.l1 yardscore fresh-$s 4000000; done
echo "=== $(date -u +%H:%M:%S) L2 GPU done"
