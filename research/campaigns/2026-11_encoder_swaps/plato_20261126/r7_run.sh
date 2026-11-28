#!/bin/bash
# Usage: r7_run.sh <unit-name> <timeout-seconds> <memory-max> <python script path> [args...]
# Runs one round-7 step under systemd-run --user with MemoryMax, a runtime timeout, 12-core quota and
# OMP_NUM_THREADS=1; TMPDIR points at the round-7 folder; output to plato-20261126-r7/logs/<unit>.log.
set -euo pipefail
UNIT="$1"; TMO="$2"; MEM="$3"; shift 3
LOG=/data2/latent-basemap-research/plato-20261126-r7/logs/${UNIT}.log
systemd-run --user --unit="$UNIT" --collect -p MemoryMax="$MEM" -p CPUQuota=1200% -p RuntimeMaxSec="$TMO" \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=HF_HOME=/data/hf --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  --setenv=TMPDIR=/data2/latent-basemap-research/plato-20261126-r7/tmp \
  --setenv=PYTHONUNBUFFERED=1 --working-directory=/home/enjalot/code/latent-basemap \
  /bin/bash -c "exec /home/enjalot/code/latent-basemap/.venv/bin/python $* >> $LOG 2>&1"
echo "started $UNIT -> $LOG"
