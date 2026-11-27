#!/bin/bash
# PR #11300's Python package (maturin develop --release --uv) into env-pr, then the PR's Python e-means tests once
set -euo pipefail
source /home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121/buildenv.sh
cd $O/src/lance-pr/python; echo "=== $(date -u +%FT%TZ) commit $(git rev-parse HEAD)"
export VIRTUAL_ENV=$O/env-pr PATH=$O/env-pr/bin:/home/enjalot/.local/bin:$PATH CARGO_BUILD_JOBS=8 PROTOC=$O/env-pr/bin/protoc
maturin develop --release --uv > $O/logs/maturin-full.log 2>&1 || { grep -n -B3 -A15 "^error" $O/logs/maturin-full.log | head -80; exit 1; }
du -sh $CARGO_TARGET_DIR
python -c "import lance; print('pylance', lance.__version__, lance.__file__)"
echo "=== $(date -u +%FT%TZ) PR e-means tests"
cd $O/src/lance-pr/python && python -m pytest -q -p no:cacheprovider python/tests/test_indices.py -k "e_means" 2>&1 | tail -15
echo "=== $(date -u +%FT%TZ) done"
