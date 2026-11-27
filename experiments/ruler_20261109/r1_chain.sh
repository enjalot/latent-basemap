#!/bin/bash
# Waits for the OpenAlex context, then projects the tail and scores every map at every tier.
set -euo pipefail
cd /home/enjalot/code/latent-basemap
PY=.venv/bin/python
until ! systemctl --user is-active -q ruler-ctx-oa; do sleep 5; done
$PY -m experiments.ruler_20261109.r1 project_tail
$PY -m experiments.ruler_20261109.r1 score_all openalex
$PY -m experiments.ruler_20261109.r1 score_all monet
