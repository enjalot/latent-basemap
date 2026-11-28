#!/bin/bash
# E1 GPU work: 262K first (measured), then the 1M e-means fit and the 65K and 1M searches.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
$R -m $M.e1 gpu 262144 || { echo "FAILED gpu 262144"; exit 1; }
[ "${1:-}" = "first" ] && exit 0
PYTHONPATH=$PWD $EM -m $M.d1 fit emeans-5 1000000 || echo "FAILED fit emeans-5 1000000"
$R -m $M.e1 gpu 65536 || echo "FAILED gpu 65536"
$R -m $M.e1 gpu 1000000 || echo "FAILED gpu 1000000"
echo "gpu queue done"
