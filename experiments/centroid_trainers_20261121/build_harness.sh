#!/bin/bash
# lance_harness (release) against the PR checkout's lance-index; then the PR's Python package (maturin, release) into env-pr
set -euo pipefail
source /home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121/buildenv.sh
H=/home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121/lance_harness
echo "=== $(date -u +%FT%TZ) harness"
cargo build --release --offline -j 8 --manifest-path $H/Cargo.toml 2>&1 | tail -5
mkdir -p $O/bin; cp $CARGO_TARGET_DIR/release/lance_harness $O/bin/; ls -la $O/bin
du -sh $CARGO_TARGET_DIR
if [ "${SKIP_PY:-0}" = 1 ]; then exit 0; fi
echo "=== $(date -u +%FT%TZ) python package (maturin develop --release)"
cd $O/src/lance-pr/python
VIRTUAL_ENV=$O/env-pr PATH=$O/env-pr/bin:$PATH CARGO_BUILD_JOBS=8 maturin develop --release 2>&1 | tail -8
du -sh $CARGO_TARGET_DIR
echo "=== $(date -u +%FT%TZ) done"
