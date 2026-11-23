#!/bin/bash
# lane.sh <wait-unit|-> <env> "<script args>" ...: steps in order; each waits for the 1-min load <= 28 and stops if /data2 < 155 GiB
set -uo pipefail
D=/home/enjalot/code/latent-basemap/experiments/openalex_search_20261122
w=$1; shift
if [ "$w" != "-" ]; then until [ "$(systemctl --user is-active $w)" != "active" ] && [ "$(systemctl --user is-active $w)" != "activating" ]; do sleep 20; done; fi
while [ $# -gt 0 ]; do
  env=$1; shift; args=$1; shift
  until python3 -c "import sys; sys.exit(float(open('/proc/loadavg').read().split()[0]) > 28)"; do sleep 30; done
  free=$(df -BG --output=avail /data2 | tail -1 | tr -d ' G'); [ "$free" -ge 155 ] || { echo "STOP: /data2 ${free} GiB < 155"; exit 3; }
  echo "=== $(date -u +%T) $env $args"; bash $D/run.sh $env $args || { echo "FAILED $env $args"; exit 1; }
done
echo "=== $(date -u +%T) lane done"
