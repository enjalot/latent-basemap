#!/bin/bash
# Usage: r4_run.sh <unit-name> <timeout-seconds> <memory-max> <python module path> [args...]
# Runs one round-4 step under systemd-run --user with MemoryMax, a runtime timeout, and
# OMP_NUM_THREADS=1; output goes to plato-20261126-r4/logs/<unit-name>.log.
set -euo pipefail
UNIT="$1"; TMO="$2"; MEM="$3"; shift 3
LOG=/data2/latent-basemap-research/plato-20261126-r4/logs/${UNIT}.log
systemd-run --user --unit="$UNIT" --collect -p MemoryMax="$MEM" -p CPUQuota=1200% -p RuntimeMaxSec="$TMO" \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=HF_HOME=/data/hf --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  --setenv=PYTHONUNBUFFERED=1 --working-directory=/home/enjalot/code/latent-basemap \
  /bin/bash -c "exec /home/enjalot/code/latent-basemap/.venv/bin/python $* >> $LOG 2>&1"
echo "started $UNIT -> $LOG"
