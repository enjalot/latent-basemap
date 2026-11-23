#!/bin/bash
# run.sh <env> <script.py> <args...>   env: env (this plan's: pylance 14.0.3, lancedb 0.41.0, torch cpu) | oct (ruler's October env, read-only, via envrun.sh)
set -euo pipefail
OUT=/data2/latent-basemap-research/openalex-search-20261122
T=${OS_THREADS:-12}; export OS_HTTP OS_URLP OS_TAG
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T RAYON_NUM_THREADS=$T LANCE_CPU_THREADS=$T NUMBA_NUM_THREADS=$T RULER_THREADS=$T LANCE_IO_THREADS=${LANCE_IO_THREADS:-8}
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/data/hf UV_CACHE_DIR=/data/cache/uv TMPDIR=$OUT/tmp
export PYTHONPATH=/home/enjalot/code/latent-basemap:/home/enjalot/code/latent-basemap/experiments/openalex_search_20261122
cd /home/enjalot/code/latent-basemap/experiments/openalex_search_20261122
e=$1; shift; s=$1; shift; [[ $s = /* ]] || s=$PWD/$s; set -- "$s" "$@"
echo "=== $(date -u +%FT%TZ) env=$e threads=$T load=$(cut -d' ' -f1 /proc/loadavg) args=$*"
case $e in
  env) want=$(cat $OUT/env-freeze.sha256); have=$(/home/enjalot/.local/bin/uv pip freeze --python $OUT/env/bin/python 2>/dev/null | sha256sum | cut -c1-64)
       [ "$want" = "$have" ] || { echo "ENV CHANGED" >&2; exit 97; }; exec $OUT/env/bin/python "$@" ;;
  oct) exec /home/enjalot/code/latent-basemap/experiments/ruler_20261109/envrun.sh "$@" ;;
  *) echo "unknown env $e" >&2; exit 2 ;;
esac
