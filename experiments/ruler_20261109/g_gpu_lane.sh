#!/bin/bash
# Part G GPU lane: T1 (after its search pass), then T2. Each stage takes the GPU lease itself; CPU stages run in g_cpu_lane.sh.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
G=/data2/latent-basemap-research/ruler-20261109/g
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
waitfor() { until [ -e "$1" ]; do sleep 30; done; }
waitfor $G/t1/search.json
waitfor $G/t1/population.json
step $R -m $M.t1 queries
step $R -m $M.t1 truth
echo "=== $(date -u +%H:%M:%S) T1 GPU stages done"
# T2 centroids
waitfor $G/t2/openalex/data.json
for kn in "262144 2000000" "1048576 2000000" "262144 6000000" "1048576 6000000" "2097152 6000000"; do
  step $EM -m $M.t2 emeans openalex $kn; step $R -m $M.t2 search openalex $kn
done
waitfor $G/t2/minilm/data.json
for kn in "262144 2000000" "1048576 2000000"; do step $R -m $M.t2 search minilm $kn; done
for kn in "262144 6000000" "1048576 6000000" "2097152 6000000"; do
  step $EM -m $M.t2 emeans minilm $kn; step $R -m $M.t2 search minilm $kn
done
echo "=== $(date -u +%H:%M:%S) T2 centroids done"
# T2 networks
step $R -m $M.t2 graph openalex 2000000
step $R -m $M.t2 fit openalex 2000000
step $R -m $M.t2 graph openalex 6000000
step $R -m $M.t2 graph minilm 6000000
step $R -m $M.t2 fit minilm 6000000
step $R -m $M.t2 fit openalex 6000000
echo "=== $(date -u +%H:%M:%S) gpu lane done"
