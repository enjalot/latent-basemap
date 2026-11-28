#!/bin/bash
# one GPU job at a time: run the given lmg/maps steps in sequence under run.sh (each takes and releases the lease itself)
set -uo pipefail
D=/home/enjalot/code/latent-basemap/experiments/lance_maps_20261119
while [ $# -gt 0 ]; do
  env=$1; shift; args=$1; shift
  echo "=== $(date -u +%T) $env $args"; bash $D/run.sh $env $args || { echo "FAILED $env $args"; exit 1; }
done
echo "=== lane done"
