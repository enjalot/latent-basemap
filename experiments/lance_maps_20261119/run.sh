#!/bin/bash
# Launch one step of the Lance maps plan. Usage: run.sh <env> <module.py> <args...>
#   env: lance (OUT/env, pinned pylance/lancedb) | oct (ruler's pinned October env, via envrun.sh) | emeans | cuml | cugraph
# Threads: 12, or 8 while the 1-minute load is above 28 (the sharing rule); recorded in every Cost record.
set -euo pipefail
OUT=/data2/latent-basemap-research/lance-maps-20261119
E=/data2/latent-basemap-research/ruler-20261109/env
envname=$1; shift
load=$(cut -d' ' -f1 /proc/loadavg)
T=${LM_THREADS:-$(python3 -c "print(8 if $load > 28 else 12)")}
export LANCE_CPU_THREADS=$T RAYON_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T NUMBA_NUM_THREADS=$T RULER_THREADS=$T
export LANCE_IO_THREADS=${LANCE_IO_THREADS:-8} LANCE_INCLUDE_VECTOR_CENTROIDS=true
export UV_CACHE_DIR=/data/cache/uv PIP_CACHE_DIR=/data2/latent-basemap-research/lance-maps-20261119/cache/pip HF_HOME=/data2/latent-basemap-research/lance-maps-20261119/cache/hf
export TMPDIR=$OUT/tmp; mkdir -p $TMPDIR
cd /home/enjalot/code/latent-basemap/experiments/lance_maps_20261119
export PYTHONPATH=/home/enjalot/code/latent-basemap:/home/enjalot/code/latent-basemap/experiments/lance_maps_20261119
echo "=== $(date -u +%FT%TZ) env=$envname threads=$T load=$load args=$*"
if [ "$envname" = lanceinfo ]; then export LANCE_LOG=info; envname=lance; fi
if [ "$envname" = lancedfx ]; then export LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled; envname=lance; echo "LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled"; fi
case $envname in
  lance)
    want=$(cat $OUT/env-freeze.sha256); have=$(/home/enjalot/.local/bin/uv pip freeze --python $OUT/env/bin/python 2>/dev/null | sha256sum | cut -c1-64)
    [ "$want" = "$have" ] || { echo "LANCE ENV CHANGED $have != $want" >&2; exit 97; }
    exec $OUT/env/bin/python "$@" ;;
  oct) exec /home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh "$@" ;;
  emeans) exec $E/emeans/bin/python "$@" ;;
  cugraph) exec $E/cugraph/bin/python "$@" ;;
  cuml) exec /data/latent-basemap/cuml_py "$@" ;;
  *) echo "unknown env $envname" >&2; exit 2 ;;
esac
