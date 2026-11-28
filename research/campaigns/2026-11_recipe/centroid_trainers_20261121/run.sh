#!/bin/bash
# run.sh <env> <script.py> <args...>: one step in a named environment, threads pinned to CT_THREADS (default 12).
#   lance  the Lance run's pinned env (pylance 14.0.3, lancedb 0.41.0, faiss-cpu 1.16.0), freeze hash checked
#   lancex the same with LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled
#   emeans the ruler's e-means env (torch, faiss contrib Emeans GPU)   oct  the ruler's October env (torch, t3)
#   cuml   cuML launcher                                               pr   the PR #11300 build env
set -euo pipefail
O=/data2/latent-basemap-research/centroid-trainers-20261121
LMO=/data2/latent-basemap-research/lance-maps-20261119
E=/data2/latent-basemap-research/ruler-20261109/env
envname=$1; shift
T=${CT_THREADS:-12}
export LANCE_CPU_THREADS=$T RAYON_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T NUMBA_NUM_THREADS=$T RULER_THREADS=$T
export LANCE_IO_THREADS=${LANCE_IO_THREADS:-8} LANCE_INCLUDE_VECTOR_CENTROIDS=true
export UV_CACHE_DIR=/data/cache/uv PIP_CACHE_DIR=$O/cache/pip HF_HOME=$O/cache/hf XDG_CACHE_HOME=$O/cache TMPDIR=$O/tmp
mkdir -p $TMPDIR
cd /home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121
export PYTHONPATH=/home/enjalot/code/latent-basemap:/home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121
echo "=== $(date -u +%FT%TZ) env=$envname threads=$T load=$(cut -d' ' -f1 /proc/loadavg) args=$*"
if [ "$envname" = lancex ]; then export LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled; envname=lance; echo "LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled"; fi
case $envname in
  lance)
    want=$(cat $LMO/env-freeze.sha256); have=$(/home/enjalot/.local/bin/uv pip freeze --python $LMO/env/bin/python 2>/dev/null | sha256sum | cut -c1-64)
    [ "$want" = "$have" ] || { echo "LANCE ENV CHANGED $have != $want" >&2; exit 97; }
    exec $LMO/env/bin/python "$@" ;;
  pr) exec $O/env-pr/bin/python "$@" ;;
  emeans) exec $E/emeans/bin/python "$@" ;;
  cugraph) exec $E/cugraph/bin/python "$@" ;;
  oct)
    want=$(cat $E/oct-freeze.sha256); have=$(/home/enjalot/.local/bin/uv pip freeze --python $E/oct/bin/python 2>/dev/null | sha256sum | cut -c1-64)
    [ "$want" = "$have" ] || { echo "OCT ENV CHANGED" >&2; exit 97; }
    exec $E/oct/bin/python "$@" ;;
  cuml) exec /data/latent-basemap/cuml_py "$@" ;;
  sys) exec python3 "$@" ;;
  *) echo "unknown env $envname" >&2; exit 2 ;;
esac
