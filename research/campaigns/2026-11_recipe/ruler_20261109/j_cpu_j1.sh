#!/bin/bash
# Part J CPU lane, J1: 4M development cells, then the full-size chains. Cells run one at a time (12 processes);
# scores (wider score, table, separation, leaf share, per-level error) follow each cell, up to 3 maps at once.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; export PYTHONPATH=$PWD RULER_THREADS=12
R=experiments/ruler_20261109/envrun.sh; M=experiments.ruler_20261109; J=/data2/latent-basemap-research/ruler-20261109/j
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "FAILED $*"; }
LIST=${1:-experiments/ruler_20261109/j1_maps.txt}
# inputs from the GPU lane
until [ -e $J/minilm4m/q-top50-pq32-l12.npy ] && [ -e $J/minilm4m/top15-ref-l12.npy ] && [ -e $J/i3w/monet4m/thr.npy ] && [ -e $J/monet/graphs/graphs.json ]; do sleep 60; done
score() {
  s=$1; m=$2
  until [ -e $J/$s/maps/$m/cell.json ] || [ -e $J/$s/maps/$m/FAILED ]; do sleep 30; done
  [ -e $J/$s/maps/$m/FAILED ] && return
  step $R -m $M.j1 wide $s $m; step $R -m $M.j1 table $s $m
  case $s in minilm|monet) step $R -m $M.j1 sep $s $m; step $R -m $M.j1 leafshare $s $m;; esac
  case $m in network*) ;; *) step $R -m $M.j1 levels $s $m;; esac
}
( while read s m; do [ -z "$s" ] && continue; step $R -m $M.j1 cell $s $m || true; [ -e $J/$s/maps/$m/cell.json ] || { mkdir -p $J/$s/maps/$m; touch $J/$s/maps/$m/FAILED; }; done < $LIST ) &
CP=$!
while read s m; do
  [ -z "$s" ] && continue
  while [ $(jobs -rp | wc -l) -ge 4 ]; do wait -n; done   # the cell loop + 3 score jobs
  score $s $m &
done < $LIST
wait
echo "=== $(date -u +%H:%M:%S) J1 list done: $LIST"
