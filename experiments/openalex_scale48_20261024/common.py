from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path('/data/latent-basemap/sandbox/openalex-scale48-20261024')
WINDOW = Path('/data/latent-basemap/sandbox/openalex-windows-20261024')
OLDROOT = Path('/data2/latent-basemap-research/tile-zoom-20261022')
REPO = Path('/home/enjalot/code/latent-basemap')
LABS = Path('/home/enjalot/code/latent-labs')
BENCH = Path('/data2/latent-basemap-research/benchmark-20261019')
RANK = Path('/data2/latent-basemap-research/ranking-zoom-20261021')
PYTHON = str(REPO / '.venv/bin/python')

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def bind(path):
    return dict(path=str(path), sha256=sha(path))

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    os.replace(temp, path)

def immutable(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'immutable artifact changed: {path}'
    else:
        write(path, value)

PRIOR = Path('/data2/latent-basemap-research/tile-zoom-round2-20261022')
LEGACY = Path('/data/openalex-denseon/20261012T073823Z')
MODULE = 'experiments.openalex_scale48_20261024'
