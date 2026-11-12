#!/bin/bash
# D2's 2^21 fit after D3 (the first attempt was killed for host memory at an 8.4M-row batch; batches now stream as 1M-row pieces).
set -uo pipefail
while systemctl --user is-active -q ruler-d3; do sleep 60; done
cd /home/enjalot/code/latent-basemap
PYTHONPATH=$PWD /data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python -m experiments.ruler_20261109.d2 || echo "FAILED d2"
echo "d2 done"
