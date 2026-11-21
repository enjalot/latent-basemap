#!/bin/bash
# Run a short single-threaded check holding the trainers benchmark's exclusive timed.lock (max 55 s of work).
# Usage: lockrun.sh <python args...>   (runs in the pinned October env via envrun.sh)
set -uo pipefail
LOCK=/data2/latent-basemap-research/centroid-trainers-20261121/timed.lock
OUT=/data2/latent-basemap-research/local-placement-20261121
export LP_HELD=1 LP_THREADS=${LP_THREADS:-1} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RULER_THREADS=1
export TMPDIR=$OUT/tmp PYTHONPYCACHEPREFIX=$OUT/cache/pycache
LIMIT=${LOCK_LIMIT:-55}
echo "lockrun wait $(date -u +%FT%TZ)" >&2
exec flock -x -w 900 "$LOCK" timeout -s KILL "$LIMIT" nice -n 10 bash /home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh "$@"
