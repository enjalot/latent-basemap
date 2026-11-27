#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
EM=/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python
for k in 262144 65536; do
  PYTHONPATH=$PWD $EM -m $M.e3 fit $k || { echo "FAILED fit $k"; continue; }
  $R -m $M.e3 gpu $k || echo "FAILED gpu $k"
done
echo "e3 gpu done"
