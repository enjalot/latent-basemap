#!/bin/bash
# D3 after D2 releases the GPU.
set -uo pipefail
while systemctl --user is-active -q ruler-d2; do sleep 60; done
cd /home/enjalot/code/latent-basemap
PYTHONPATH=$PWD /data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python -m experiments.ruler_20261109.d3 || echo "FAILED d3"
echo "d3 done"
