#!/bin/bash
# Usage: r6_run.sh <unit-name> <timeout-seconds> <memory-max> <python module path> [args...]
# Runs one round-6 step under systemd-run --user with MemoryMax, a runtime timeout, CPUQuota 800%
# (at most 8 cores while round 5 runs) and 8 math threads; TMPDIR on the round's folder; output
# goes to plato-20261126-r6/logs/<unit-name>.log.
set -euo pipefail
UNIT="$1"; TMO="$2"; MEM="$3"; shift 3
ROOT=/data2/latent-basemap-research/plato-20261126-r6
LOG=$ROOT/logs/${UNIT}.log
mkdir -p $ROOT/tmp $ROOT/logs
systemd-run --user --unit="$UNIT" -p MemoryMax="$MEM" -p CPUQuota=800% -p RuntimeMaxSec="$TMO" \
  --setenv=OMP_NUM_THREADS=8 --setenv=MKL_NUM_THREADS=8 --setenv=OPENBLAS_NUM_THREADS=8 \
  --setenv=TMPDIR=$ROOT/tmp --setenv=HF_HOME=/data/hf --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  --setenv=PYTHONUNBUFFERED=1 --working-directory=/home/enjalot/code/latent-basemap \
  /bin/bash -c "exec /home/enjalot/code/latent-basemap/.venv/bin/python $* >> $LOG 2>&1"
echo "started $UNIT -> $LOG"
