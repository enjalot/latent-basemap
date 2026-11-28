#!/bin/bash
# E4: build the viewer text pack (latent-craft staging pipeline), audit it, then the reading view and field composition.
set -euo pipefail
PY=/home/enjalot/code/latent-craft/pipeline/.venv/bin/python
S=/home/enjalot/code/latent-scope-3d-staging/pipeline
P=/data2/latent-basemap-research/ruler-20261109/e/e4-viewer/text/openalex-ruler-net3-4m-512-20261112
cd $S
$PY scripts/build_text_map.py --coords2 /data2/latent-basemap-research/ruler-20261109/e/e4-input/coords2/coords.npy --coords3 /data2/latent-basemap-research/ruler-20261109/e/e4-input/coords3/coords.npy --embeddings /data2/latent-basemap-research/ruler-20261109/e/e4-input/embeddings --chunks-root /data2/latent-basemap-research/ruler-20261109/e/e4-input/chunks --output $P --dataset-id openalex-ruler-net3-4m-512-20261112 --voxels 512 --workers 8
$PY scripts/audit_text_map.py $P
$PY scripts/build_text_view.py $P $P/views/reading-v2
$PY scripts/build_text_view.py $P $P/views/reading-v2 --audit
$PY scripts/build_text_composition.py $P $P/views/composition-v1
$PY scripts/build_text_composition.py $P $P/views/composition-v1 --audit
echo "e4 build done"
