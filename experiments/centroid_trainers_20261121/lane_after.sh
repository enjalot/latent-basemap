#!/bin/bash
# After the timed runs: GPU evaluation of the 32,768 sets, I1 maps (UMAP seeds 0 to 2, placement, score), search indexes
# (under timed.lock: 12-thread builds and latency), then the paired N1x test. One step at a time; stops on the first failure.
set -uo pipefail
C=/home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121; O=/data2/latent-basemap-research/centroid-trainers-20261121
R="bash $C/run.sh"; MAPTAGS="lh lhr fem-e1 oemp ogpu"
step(){ echo "=== $(date -u +%FT%TZ) $*"; "$@" || { echo "FAILED $*"; exit 1; }; }
export CT_THREADS=4
for s in wiki monet m128; do step $R emeans evalg.py pass1 $s 32768; done
for s in wiki monet; do step $R emeans evalg.py pass2 $s 32768; done
for s in wiki monet; do step $R emeans evalg.py near $s 32768 $(echo $MAPTAGS | tr ' ' ','); done
for s in wiki monet; do for t in $MAPTAGS; do for u in 0 1 2; do step $R cuml maps.py umap $s $t $u; done; done; done
step bash $C/lane_search.sh
export CT_THREADS=12
for s in wiki monet; do for t in $MAPTAGS; do for u in 0 1 2; do step nice -n 10 $R oct maps.py place $s $t $u; done; done; done
for s in wiki monet; do step $R emeans maps.py score $s $(for t in $MAPTAGS; do for u in 0 1 2; do printf "%s.u%s," $t $u; done; done | sed 's/,$//'); done
echo "=== $(date -u +%FT%TZ) lane done"
