#!/bin/bash
set -euo pipefail
cd /home/enjalot/code/latent-basemap
until ! systemctl --user is-active -q ruler-r2-chain; do sleep 5; done
.venv/bin/python -m experiments.ruler_20261109.r4_prepare
