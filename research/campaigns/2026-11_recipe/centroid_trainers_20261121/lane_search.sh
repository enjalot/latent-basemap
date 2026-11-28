#!/bin/bash
# Search indexes, one at a time, each under timed.lock (12-thread build and latency on a machine nothing else of ours uses)
set -uo pipefail
C=/home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121; O=/data2/latent-basemap-research/centroid-trainers-20261121
export CT_THREADS=12
grep -v '^#' $O/search-sets.txt | while read s k t; do
  for v in asis mean; do
    d=$O/cents/$s/k$k/$t.s0; [ -f $d/part-$v.i32.npy ] || continue
    [ -f $O/search/$s/k$k/$t.$v.json ] && continue
    df2=$(df -BG --output=avail /data2 | tail -1 | tr -d ' G'); [ "$df2" -lt 160 ] && { echo "STOP: /data2 at ${df2} GiB free"; exit 2; }
    echo "=== $(date -u +%FT%TZ) $s $k $t $v"; flock $O/timed.lock bash $C/run.sh lancex idx.py one $s $k $t $v || { echo "FAILED $s $k $t $v"; exit 1; }
  done
done
echo "=== $(date -u +%FT%TZ) search lane done"
