#!/bin/bash
# D3 bottom-up after the D2 retry (first try ran out of GPU memory in the flat search).
set -uo pipefail
while systemctl --user is-active -q ruler-d2b; do sleep 60; done
cd /home/enjalot/code/latent-basemap
PYTHONPATH=$PWD /data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python -m experiments.ruler_20261109.d3 bottom-up || echo "FAILED d3 bottom-up"
echo "d3b done"
