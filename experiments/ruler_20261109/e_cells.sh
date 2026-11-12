#!/bin/bash
# Build, place and score Part E cells in order. Spec: e1:<arm>:<k>:<seed> or e2:<x>.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
for spec in "$@"; do
  IFS=: read -r part a b c <<<"$spec"
  if [ "$part" = e1 ]; then
    name="e1-$a-k$b"; [ "${c:-0}" != 0 ] && name="$name-s$c"
    $R -m $M.e1 cell "$a" "$b" "${c:-0}" || { echo "FAILED cell $spec"; continue; }
    n=$($R -c "import json;print(json.load(open('/data2/latent-basemap-research/ruler-20261109/e/$name/cell.json'))['references'])" | tail -1)
    if [ "$n" = 8000000 ]; then T="1000000 2000000 4000000 8000000"; else T="4000000"; fi
  elif [ "$part" = e2n ]; then  # e2n:<x>:<arm>
    name="e2-$b-$a"; $R -m $M.e2 notile "$a" "$b" || { echo "FAILED cell $spec"; continue; }; T="4000000"
  else
    name="e2-$a"; $R -m $M.e2 cell "$a" || { echo "FAILED cell $spec"; continue; }; T="4000000"
  fi
  S=""; for t in $T; do S="$S E_$name@$t"; done
  $R -m $M.l0_score score $S || echo "FAILED score $spec"
done
echo "cells done: $*"
