#!/bin/bash
# launch one CPU unit beside a GPU fit: 8 threads, low priority, memory-capped
name=$1; shift
cd /home/enjalot/code/latent-basemap
exec systemd-run --user --unit="$name" --working-directory="$PWD" --property=MemoryMax=56G --property=CPUWeight=20 --nice=10 \
  --setenv=PYTHONUNBUFFERED=1 --setenv=PYTHONPATH="$PWD" --setenv=OMP_NUM_THREADS=8 --setenv=MKL_NUM_THREADS=8 --setenv=RULER_THREADS=8 "$PWD/.venv/bin/python" -m "$@"
