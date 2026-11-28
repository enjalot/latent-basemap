#!/bin/bash
set -uo pipefail
R=/home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh
for c in uniform-2000000-j42 uniform-2000000-j1042 uniform-2000000-j2042; do $R -m experiments.ruler_20261109.l2 $c || echo "FAILED $c"; done
$R -m experiments.ruler_20261109.l0_score score L2_uniform-2000000-j42@4000000 L2_uniform-2000000-j1042@4000000 L2_uniform-2000000-j2042@4000000 || echo "FAILED score"
