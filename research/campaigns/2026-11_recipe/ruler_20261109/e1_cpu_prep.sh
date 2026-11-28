#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
$R -m $M.e1 network UC_W2048_D2 || echo "FAILED network D2"
$R -m $M.e1 train_positions || echo "FAILED train positions"
$R -m $M.l0_score score E_net-UC_W2048_D2@1000000 E_net-UC_W2048_D2@2000000 E_net-UC_W2048_D2@4000000 E_net-UC_W2048_D2@8000000 || echo "FAILED score D2"
echo "prep done"
