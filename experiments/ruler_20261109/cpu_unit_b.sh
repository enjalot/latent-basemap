#!/bin/bash
# Part B CPU unit in the pinned October environment: 8 threads, low priority, memory-capped.
name=$1; shift
cd /home/enjalot/code/latent-basemap
exec systemd-run --user --unit="$name" --collect --working-directory="$PWD" --property=MemoryMax=64G --property=CPUWeight=20 --nice=10 \
  --setenv=PYTHONUNBUFFERED=1 --setenv=OMP_NUM_THREADS=8 --setenv=MKL_NUM_THREADS=8 --setenv=OPENBLAS_NUM_THREADS=8 --setenv=RULER_THREADS=8 \
  "$PWD/experiments/ruler_20261109/envrun.sh" -m "$@"
