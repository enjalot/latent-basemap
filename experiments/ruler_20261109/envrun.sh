#!/bin/bash
# Part B launcher: run a module in the pinned October environment, after checking its package list.
set -euo pipefail
E=/data2/latent-basemap-research/ruler-20261109/env
want=$(cat $E/oct-freeze.sha256)
have=$(/home/enjalot/.local/bin/uv pip freeze --python $E/oct/bin/python 2>/dev/null | sha256sum | cut -c1-64)
if [ "$want" != "$have" ]; then echo "ENVIRONMENT CHANGED: $have != $want" >&2; exit 97; fi
echo "env ok $want"
cd /home/enjalot/code/latent-basemap
export PYTHONPATH=/home/enjalot/code/latent-basemap${PYTHONPATH:+:$PYTHONPATH}
exec $E/oct/bin/python "$@"
