#!/bin/bash
# golane.sh <unit-suffix> <wait-unit|-> steps...: lane.sh in its own systemd unit (nice 10, MemoryMax 80G)
u=$1; shift; OUT=/data2/latent-basemap-research/openalex-search-20261122
systemd-run --user --collect -u oas-$u --nice=10 -p MemoryMax=${OS_MEM:-80G} ${OS_THREADS:+-E OS_THREADS=$OS_THREADS} ${OS_HTTP:+-E OS_HTTP=$OS_HTTP} ${OS_URLP:+-E OS_URLP=$OS_URLP} ${OS_TAG:+-E OS_TAG=$OS_TAG} -p StandardOutput=append:$OUT/logs/$u.log -p StandardError=append:$OUT/logs/$u.log /bin/bash /home/enjalot/code/latent-basemap/experiments/openalex_search_20261122/lane.sh "$@"
