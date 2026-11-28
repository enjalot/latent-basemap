#!/bin/bash
# PR #11300's own native e-means unit tests (lance-index, release profile so the harness build reuses the dependencies)
set -euo pipefail
source /home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121/buildenv.sh
cd $O/src/lance-pr
echo "=== $(date -u +%FT%TZ) commit $(git rev-parse HEAD)"
cargo test --release --locked -j 8 -p lance-index --lib -- e_means 2>&1
echo "=== $(date -u +%FT%TZ) done"; du -sh $CARGO_TARGET_DIR $CARGO_HOME
