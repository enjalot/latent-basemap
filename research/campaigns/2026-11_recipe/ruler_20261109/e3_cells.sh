#!/bin/bash
# E3 cells with the arm E1 named (net3), then R1 MONET scores at 1M/2M/4M and the CLIP second opinion.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109
for k in 262144 65536; do for lk in pq32 exact; do
  $R -m $M.e3 cell net3 $k $lk || { echo "FAILED cell $k $lk"; continue; }
  for N in 1000000 2000000 4000000; do $R -m $M.r1 score monet E_e3-net3-k$k-$lk $N || echo "FAILED score $k $lk $N"; done
done; done
$R -m $M.e3 clip UC_W2048_D3 E_e3-net3-k262144-pq32 E_e3-net3-k262144-exact E_e3-net3-k65536-pq32 E_e3-net3-k65536-exact || echo "FAILED clip"
echo "e3 cells done"
