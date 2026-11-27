#!/bin/bash
# F2: place MONET query cells, score on R1 at 4M, then CLIP for all of them plus E3's rows.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
S=""
for x in "$@"; do
  $R -m $M.f2 cell "$x" || { echo "FAILED cell $x"; continue; }
  $R -c "from experiments.ruler_20261109 import r1; r1.score('monet', 'F_f2-$x', 4000000)" || echo "FAILED score $x"
  S="$S F_f2-$x"
done
$R -m $M.f2 clip E_e3-net3-k262144-pq32 E_e3-net3-k262144-exact $S || echo "FAILED clip"
echo "f2 done: $*"
