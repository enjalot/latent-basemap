#!/bin/bash
# Part J, G3's maps through J1's lane, after the G2 list and once G3's positions exist.
set -uo pipefail
cd /home/enjalot/code/latent-basemap; L=/data2/latent-basemap-research/ruler-20261109/j/logs; J=/data2/latent-basemap-research/ruler-20261109/j
until grep -q "J1 list done: experiments/ruler_20261109/j1_maps_g2.txt" $L/j-cpu-g2.log && [ -e $J/minilm/net-g3/netpos.json ]; do sleep 120; done
bash experiments/ruler_20261109/j_cpu_j1.sh experiments/ruler_20261109/j1_maps_g3.txt
