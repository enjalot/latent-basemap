#!/bin/bash
# golane.sh <unit-suffix> <wait-unit|-> steps...: lane.sh in its own systemd unit (nice 10, MemoryMax 60G)
u=$1; shift; OUT=/data2/latent-basemap-research/lance-maps-20261119
systemd-run --user --collect -u lance-$u --nice=10 -p MemoryMax=60G ${LM_THREADS:+-E LM_THREADS=$LM_THREADS} ${LM_FINE_ROWS:+-E LM_FINE_ROWS=$LM_FINE_ROWS} ${LM_NQS:+-E LM_NQS=$LM_NQS} -p StandardOutput=append:$OUT/logs/$u.log -p StandardError=append:$OUT/logs/$u.log /bin/bash /home/enjalot/code/latent-basemap/experiments/lance_maps_20261119/lane.sh "$@"
