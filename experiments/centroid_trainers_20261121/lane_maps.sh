#!/bin/bash
# I1 maps at 32,768: for each set, three UMAP-seed placements (12 processes, nice 10), then its near15 file is dropped
# (2 bytes x 15 per row, an intermediate); the three maps are scored (GPU) and their layers then kept as float16.
set -uo pipefail
C=/home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121; O=/data2/latent-basemap-research/centroid-trainers-20261121
step(){ echo "=== $(date -u +%FT%TZ) $*"; "$@" || { echo "FAILED $*"; exit 1; }; }
MAPTAGS="lh lhr fem-e1 oemp ogpu"; export CT_THREADS=${CT_THREADS:-12}
for s in wiki monet; do for t in $MAPTAGS; do
  for u in 0 1 2; do step nice -n 10 bash $C/run.sh oct maps.py place $s $t $u; done
  rm -f $O/cents/$s/k32768/$t.s0/near15.u16.npy; echo "dropped near15 $s $t"
  step bash $C/run.sh emeans maps.py score $s $t.u0,$t.u1,$t.u2
  step bash $C/run.sh lance maps.py shrink $s $t.u0,$t.u1,$t.u2
done; done
echo "=== $(date -u +%FT%TZ) maps lane done"
