#!/bin/bash
# Stage 1, one space at a time: place all 13 arms (10 workers) -> score 12 arms in 3 lanes of 3 threads -> wider score (10 threads)
# -> delete that space's 4M position arrays. Each lane step waits on load and timed.lock (lane.sh).
set -uo pipefail
L=/home/enjalot/code/latent-basemap/experiments/local_placement_20261121; O=/data2/latent-basemap-research/local-placement-20261121
cd /home/enjalot/code/latent-basemap
for ds in ${SPACES:-openalex monet minilm}; do
  echo "place $ds stage1 all" > $O/tmp/s1-place-$ds.txt
  LP_THREADS=10 OMP_NUM_THREADS=1 RULER_THREADS=1 bash $L/lane.sh $O/tmp/s1-place-$ds.txt || { echo "PLACE FAILED $ds"; exit 1; }
  grep "^score" $L/jobs/stage1-score-$ds.txt | split -n r/3 - $O/tmp/s1-score-$ds-
  pids=()
  for f in $O/tmp/s1-score-$ds-a?; do
    LP_THREADS=3 OMP_NUM_THREADS=3 RULER_THREADS=3 bash $L/lane.sh $f > $f.log 2>&1 & pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  cat $O/tmp/s1-score-$ds-a?.log; [ $rc -ne 0 ] && { echo "SCORE FAILED $ds"; exit 1; }
  echo "wide $ds stage1 all" > $O/tmp/s1-wide-$ds.txt
  LP_THREADS=10 OMP_NUM_THREADS=10 RULER_THREADS=1 bash $L/lane.sh $O/tmp/s1-wide-$ds.txt || { echo "WIDE FAILED $ds"; exit 1; }
  n=$(ls $O/per-query/$ds/*.wide.npz | wc -l); m=$(ls $O/per-query/$ds/*.occupancy.json | wc -l)
  if [ "$n" -eq 13 ] && [ "$m" -eq 13 ]; then rm -f $O/stage1/$ds/*.reference.npy; echo "deleted $ds 4M arrays"; else echo "KEEP $ds arrays: wide=$n occ=$m"; exit 1; fi
  df -BG --output=avail /data2 | tail -1
done
echo "STAGE1 DONE $(date -u +%FT%TZ)"
