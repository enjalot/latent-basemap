#!/bin/bash
# Round 5: R2 then K1 in one unit (each takes its own GPU lease).
set -euo pipefail
cd /home/enjalot/code/latent-basemap
.venv/bin/python experiments/plato_20261126/r5_r2.py
.venv/bin/python experiments/plato_20261126/r5_k1.py
