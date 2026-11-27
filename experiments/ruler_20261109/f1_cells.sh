#!/bin/bash
# Place and score F1 cells in order (L0 instrument at 4M).
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
for x in "$@"; do
  $R -m $M.f1 cell "$x" || { echo "FAILED cell $x"; continue; }
  $R -m $M.l0_score score "F_f1-$x@4000000" || echo "FAILED score $x"
done
echo "f1 cells done: $*"
