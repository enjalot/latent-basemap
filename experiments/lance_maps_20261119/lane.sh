#!/bin/bash
# lane.sh <wait-unit|-> <env> "<script args>" [<env> "<script args>"...]: wait for a unit to finish, then run steps in order
set -uo pipefail
D=/home/enjalot/code/latent-basemap/experiments/lance_maps_20261119
w=$1; shift
if [ "$w" != "-" ]; then until [ "$(systemctl --user is-active $w)" != "active" ] && [ "$(systemctl --user is-active $w)" != "activating" ]; do sleep 20; done; fi
while [ $# -gt 0 ]; do
  env=$1; shift; args=$1; shift
  # three-way sharing (2026-11-22): no step starts while the benchmark's timed.lock is held or the 1-min load is above 28;
  # stop rather than write if /data2 is under 155 GiB
  TL=/data2/latent-basemap-research/centroid-trainers-20261121/timed.lock
  # an env prefixed '!' marks a GPU-bound step (one CPU thread: fits, e-means) that may start while timed.lock is held
  gate=1; case $env in '!'*) env=${env#!}; gate=0 ;; esac
  until { [ $gate = 0 ] || [ ! -e $TL ] || flock -n -s $TL true; } && python3 -c "import sys; sys.exit(float(open('/proc/loadavg').read().split()[0]) > 28)"; do sleep 30; done
  free=$(df -BG --output=avail /data2 | tail -1 | tr -d ' G'); [ "$free" -ge 155 ] || { echo "STOP: /data2 ${free} GiB < 155"; exit 3; }
  echo "=== $(date -u +%T) $env $args"; bash $D/run.sh $env $D/$args || { echo "FAILED $env $args"; exit 1; }
done
echo "=== $(date -u +%T) lane done"
