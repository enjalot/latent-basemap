#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
$R -m $M.e1 cell net3 262144 || echo "FAILED cell net3"
$R -m $M.l0_score score E_e1-net3-k262144@4000000 || echo "FAILED score net3"
echo "first done"
