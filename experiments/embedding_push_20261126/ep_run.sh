#!/bin/bash
# Usage: ep_run.sh <unit-name> <runtime-max-seconds> <memory-max> <python module> [args...]
# One campaign step under systemd-run --user: MemoryMax, RuntimeMaxSec (outer bound = 3x forecast plus the
# allowed lease wait; the job's own 3x-forecast timeout starts at lease acquisition, see ep_common.gpu_lease),
# 8-core quota, single-threaded BLAS, TMPDIR in the campaign folder; log to embedding-push-20261126/logs/<unit>.log.
set -euo pipefail
UNIT="$1"; TMO="$2"; MEM="$3"; shift 3
ROOT=/data2/latent-basemap-research/embedding-push-20261126
LOG=$ROOT/logs/${UNIT}.log
systemd-run --user --unit="$UNIT" --collect -p MemoryMax="$MEM" -p CPUQuota=800% -p RuntimeMaxSec="$TMO" \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=HF_HOME=/data/hf --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  --setenv=TMPDIR=$ROOT/tmp --setenv=EP_UNIT="$UNIT" \
  --setenv=PYTHONUNBUFFERED=1 --working-directory=/home/enjalot/code/latent-basemap \
  /bin/bash -c "exec /home/enjalot/code/latent-basemap/.venv/bin/python -m $* >> $LOG 2>&1"
echo "started $UNIT -> $LOG"
