#!/bin/bash
# L1 arms in sequence, each a full placement chain with its own lookup.
set -euo pipefail
for arm in pca96-f32 pca96-int8 pq32; do
  /home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh -m experiments.ruler_20261109.l0_chain $arm
done
