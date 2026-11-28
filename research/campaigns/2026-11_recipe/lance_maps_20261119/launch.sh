#!/bin/bash
# launch.sh <unit-suffix> <MemoryMax> <env> <script> <args...>: one systemd user unit lance-<suffix>, nice 10, log in OUT/logs
set -euo pipefail
OUT=/data2/latent-basemap-research/lance-maps-20261119; D=/home/enjalot/code/latent-basemap/experiments/lance_maps_20261119
u=$1; mem=$2; shift 2
systemd-run --user --collect -u lance-$u --nice=10 -p MemoryMax=$mem -p WorkingDirectory=$D \
  -p StandardOutput=append:$OUT/logs/$u.log -p StandardError=append:$OUT/logs/$u.log \
  /bin/bash $D/run.sh "$@"
echo "launched lance-$u -> $OUT/logs/$u.log"
