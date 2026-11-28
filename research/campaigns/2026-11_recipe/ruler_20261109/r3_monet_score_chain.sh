#!/bin/bash
set -euo pipefail
cd /home/enjalot/code/latent-basemap
until ! systemctl --user is-active -q ruler-r3-monet; do sleep 30; done
.venv/bin/python -m experiments.ruler_20261109.r3_score score_all
.venv/bin/python -m experiments.ruler_20261109.r3_score pairs
.venv/bin/python -m experiments.ruler_20261109.r3_report
