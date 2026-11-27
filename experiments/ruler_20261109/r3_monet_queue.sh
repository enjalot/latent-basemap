#!/bin/bash
# MONET R3 fits. Frozen-PCA digests were written under OpenBLAS 0.3.31.188.0 (numpy 2.4.6); the shared
# .venv moved to numpy 2.5.4 on 2026-11-09, which changes float16 PCA bytes. Overlay the matching numpy only.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
export PYTHONPATH=/data2/latent-basemap-research/ruler-20261109/scratch/numpy-overlay/2.4.6
for cell in "monet 2 43" "monet 2 44" "monet 2 45" "monet 3 42" "monet 3 43" "monet 3 44"; do
  .venv/bin/python -m experiments.ruler_20261109.fit_seed $cell || echo "FAILED $cell"
done
