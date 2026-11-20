#!/bin/bash
# lane.sh <wait-unit|-> <env> "<script args>" [<env> "<script args>"...]: wait for a unit to finish, then run steps in order
set -uo pipefail
D=/home/enjalot/code/latent-basemap/experiments/lance_maps_20261119
w=$1; shift
if [ "$w" != "-" ]; then until [ "$(systemctl --user is-active $w)" != "active" ] && [ "$(systemctl --user is-active $w)" != "activating" ]; do sleep 20; done; fi
while [ $# -gt 0 ]; do
  env=$1; shift; args=$1; shift
  echo "=== $(date -u +%T) $env $args"; bash $D/run.sh $env $D/$args || { echo "FAILED $env $args"; exit 1; }
done
echo "=== $(date -u +%T) lane done"
