from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REPO = Path('/home/enjalot/code/latent-basemap')
LABS = Path('/home/enjalot/code/latent-labs')
ENTRY = LABS / 'research/campaigns/basemap-universality-capacity'
DOCS = ENTRY/'batch2'
PREV = Path('/data2/latent-basemap-research/universality-capacity-20261028')
PREV_SECONDARY = Path('/data/latent-basemap/sandbox/universality-capacity-20261028')
ROOT = Path('/data/latent-basemap/sandbox/universality-capacity-batch2-20261029')
PRIOR = Path('/data2/latent-basemap-research/scale-explained-20261026')
SCALE48 = Path('/data/latent-basemap/sandbox/openalex-scale48-20261024')
RANK = Path('/data2/latent-basemap-research/ranking-zoom-20261021')
BENCH = Path('/data2/latent-basemap-research/benchmark-20261019')
MODULE = 'experiments.universality_capacity_20261029'
PYTHON = str(REPO / '.venv/bin/python')
GIB = 1024 ** 3


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def bind(path):
    return {'path': str(path), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def checked(binding):
    assert bind(binding['path']) == binding, f'Changed artifact: {binding["path"]}'
    return Path(binding['path'])


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temp, path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'Immutable record already exists: {path}'
    else:
        write(path, value)

SECONDARY = ROOT/'artifacts'
RUNTIME = REPO/'experiments/universality_capacity_20261029'
