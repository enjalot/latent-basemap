#!/bin/bash
# Usage: br_run.sh <unit-name> <runtime-max-seconds> <memory-max> <python script path> [args...]
# One Mid-Layer Bridge step under systemd-run --user: MemoryMax, RuntimeMaxSec (lease-wait cap +
# 3x forecast; the in-process watchdog enforces 3x forecast from the lease grant), 8-core quota,
# OMP_NUM_THREADS=1, TMPDIR/HF temp on the campaign folder, offline HF; log to logs/<unit>.log.
set -euo pipefail
UNIT="$1"; TMO="$2"; MEM="$3"; shift 3
OUT=/data2/latent-basemap-research/midlayer-bridge-20261126
LOG=$OUT/logs/${UNIT}.log
systemd-run --user --unit="$UNIT" --collect -p MemoryMax="$MEM" -p CPUQuota=800% -p RuntimeMaxSec="$TMO" \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=HF_HOME=/data/hf --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  --setenv=TMPDIR=$OUT/tmp --setenv=HF_HUB_CACHE=/data/hf/hub \
  --setenv=TORCHINDUCTOR_CACHE_DIR=$OUT/tmp/inductor --setenv=TRITON_CACHE_DIR=$OUT/tmp/triton \
  --setenv=PYTHONUNBUFFERED=1 --setenv=PYTHONDONTWRITEBYTECODE=1 --working-directory=/home/enjalot/code/latent-basemap \
  /bin/bash -c "exec /home/enjalot/code/latent-basemap/.venv/bin/python $* >> $LOG 2>&1"
echo "started $UNIT -> $LOG"
