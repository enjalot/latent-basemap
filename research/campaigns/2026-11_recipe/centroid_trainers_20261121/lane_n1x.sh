#!/bin/bash
# The paired N1x test: L-hr against O-gpu (the best e-means set at 32,768 on both spaces), Leiden containers over each
set -uo pipefail
C=/home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121; O=/data2/latent-basemap-research/centroid-trainers-20261121
step(){ echo "=== $(date -u +%FT%TZ) $*"; "$@" || { echo "FAILED $*"; exit 1; }; }
export CT_THREADS=${CT_THREADS:-6}
for s in wiki monet; do for t in lhr ogpu; do
  df2=$(df -BG --output=avail /data2 | tail -1 | tr -d ' G'); [ "$df2" -lt 160 ] && { echo "STOP: /data2 at ${df2} GiB free"; exit 2; }
  step nice -n 10 bash $C/run.sh lance n1x.py run $s $t
  step bash $C/run.sh oct n1x.py score $s $t
  step bash $C/run.sh lance n1x.py stream $s $t; step bash $C/run.sh cugraph n1x.py leiden $s $t; step bash $C/run.sh lance n1x.py compare $s $t
  step bash $C/run.sh lance n1x.py clean $s $t
done; done
echo "=== $(date -u +%FT%TZ) n1x lane done"
