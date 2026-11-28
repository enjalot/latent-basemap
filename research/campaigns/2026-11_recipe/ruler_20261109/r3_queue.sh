#!/bin/bash
# Remaining R3 fits, MONET 3D last so it is the first thing dropped if time runs short.
set -uo pipefail
cd /home/enjalot/code/latent-basemap
for cell in "openalex 2 44" "openalex 2 45" "monet 2 43" "monet 2 44" "monet 2 45" "openalex 3 42" "openalex 3 43" "openalex 3 44" "monet 3 42" "monet 3 43" "monet 3 44"; do
  .venv/bin/python -m experiments.ruler_20261109.fit_seed $cell || echo "FAILED $cell"
done
