#!/bin/bash
# Resume the work the /data2 guard stopped (Nov 11, 11:26 PM ET) once /data2 has >= 70 GiB free:
# D1 emeans-5 at 262K (evaluate, swap, score), then C1's 1M-centroid cell and its scores. Stops again under 58 GiB.
set -uo pipefail
free() { df --output=avail -BG /data2 | tail -1 | tr -dc 0-9; }
# outputs of these cells are symlinked to /data overflow; no wait on /data2
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
guard() { while kill -0 $1 2>/dev/null; do [ "$(free)" -lt 20 ] && { kill $1; echo "DISK GUARD killed $2"; }; sleep 30; done; }
run() { "$@" & p=$!; guard $p "$*" & g=$!; wait $p; s=$?; kill $g 2>/dev/null; return $s; }
run $R -m $M.d1 evaluate emeans-5 262144 || echo "FAILED evaluate emeans-5 262144"
run $R -m $M.l0_score score C_d1-emeans-5-k262144-nearest@4000000 || echo "FAILED score d1 emeans-5 262144"
RULER_TOPK_DEVICE=cuda run $R -m $M.c_layer c1 1000000 || echo "FAILED c1 1000000"
run $R -m $M.l0_score score C_c1-k1000000-nearest@1000000 C_c1-k1000000-nearest@2000000 C_c1-k1000000-nearest@4000000 C_c1-k1000000-nearest@8000000 || echo "FAILED score c1 1M"
echo "resume done"
