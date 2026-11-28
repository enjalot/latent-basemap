#!/bin/bash
set -euo pipefail
cd /home/enjalot/code/latent-basemap
PY=.venv/bin/python
until ! systemctl --user is-active -q ruler-r1-chain; do sleep 5; done
$PY -m experiments.ruler_20261109.r2 context
$PY -m experiments.ruler_20261109.r2 project
$PY -m experiments.ruler_20261109.r2 score
