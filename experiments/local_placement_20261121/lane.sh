#!/bin/bash
# Run lp.py jobs from a file, one per line, sequentially. Before each job: wait until the 1-min load is <= 24 and the
# trainers benchmark is not holding timed.lock (a shared flock waits out its exclusive hold, then releases at once).
# Usage: lane.sh <jobfile> ; env LP_THREADS / RULER_THREADS / OMP_NUM_THREADS set the per-job threads.
set -uo pipefail
LOCK=/data2/latent-basemap-research/centroid-trainers-20261121/timed.lock
OUT=/data2/latent-basemap-research/local-placement-20261121
export TMPDIR=$OUT/tmp PYTHONPYCACHEPREFIX=$OUT/cache/pycache
export OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} NUMEXPR_NUM_THREADS=${OMP_NUM_THREADS:-1}
while read -r line; do
  [ -z "$line" ] && continue; case "$line" in \#*) continue;; esac
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg)
    if awk "BEGIN{exit !($l <= 24)}"; then break; fi
    echo "$(date -u +%FT%TZ) load $l > 24, waiting"; sleep 60
  done
  flock -s "$LOCK" true
  avail=$(df -BG --output=avail /data2 | tail -1 | tr -d ' G')
  if [ "$avail" -lt 155 ]; then echo "$(date -u +%FT%TZ) /data2 avail ${avail}G < 155G: STOP"; exit 3; fi
  echo "=== $(date -u +%FT%TZ) load $l avail ${avail}G :: $line"
  bash /home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh -m experiments.local_placement_20261121.lp $line
  rc=$?; echo "=== $(date -u +%FT%TZ) rc=$rc :: $line"
  [ $rc -ne 0 ] && exit $rc
done < "$1"
echo "LANE DONE $(date -u +%FT%TZ)"
