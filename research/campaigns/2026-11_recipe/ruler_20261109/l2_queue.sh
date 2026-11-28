#!/bin/bash
set -uo pipefail
R=/home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh
for c in all-4000000 uniform-65536 uniform-1000000 uniform-2000000 fps-65536 fps-262144 fps-1000000 fps-2000000 kmeans-65536 kmeans-262144 kmeans-1000000 kmeans-2000000 uniform-2000000-s1042 uniform-2000000-s2042; do $R -m experiments.ruler_20261109.l2 $c || echo "FAILED $c"; done
$R -m experiments.ruler_20261109.l0_score score L2_uniform-262144@4000000 L2_all-4000000@4000000 L2_uniform-65536@4000000 L2_uniform-1000000@4000000 L2_uniform-2000000@4000000 L2_fps-65536@4000000 L2_fps-262144@4000000 L2_fps-1000000@4000000 L2_fps-2000000@4000000 L2_kmeans-65536@4000000 L2_kmeans-262144@4000000 L2_kmeans-1000000@4000000 L2_kmeans-2000000@4000000 L2_uniform-2000000-s1042@4000000 L2_uniform-2000000-s2042@4000000 || echo "FAILED score"
