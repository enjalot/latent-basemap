from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REPO = Path('/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/scale-explained-20261026')
PRIOR = Path('/data/latent-basemap/sandbox/openalex-scale48-20261024')
RANK = Path('/data2/latent-basemap-research/ranking-zoom-20261021')
BENCH = Path('/data2/latent-basemap-research/benchmark-20261019')
MODULE = 'experiments.scale_explained_20261026'
PYTHON = str(REPO / '.venv/bin/python')
TSNE_PYTHON = '/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(path):
    return {'path': str(path), 'sha256': sha(path)}


def checked(binding):
    assert bind(binding['path']) == binding, f'Changed input: {binding["path"]}'
    return Path(binding['path'])


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temporary, path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'Immutable record already exists: {path}'
    else:
        write(path, value)
