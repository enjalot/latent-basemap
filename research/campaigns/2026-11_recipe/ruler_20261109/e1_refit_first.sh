#!/bin/bash
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh
$R -c "from experiments.ruler_20261109 import e1; e1.refit(262144, 2, 42)" || echo "FAILED refit2"
echo "refit first done"
