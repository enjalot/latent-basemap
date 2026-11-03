from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REPO = Path('/home/enjalot/code/latent-basemap')
LABS = Path('/home/enjalot/code/latent-labs')
ROOT = Path('/data2/latent-basemap-research/structured-basemap-20261031')
PREV = Path('/data2/latent-basemap-research/universality-capacity-20261028')
PREV_SECONDARY = Path('/data/latent-basemap/sandbox/universality-capacity-20261028')
DOCS = LABS/'research/campaigns/basemap-structured-20261031'
DESIGN = LABS/'research/campaigns/basemap-architecture-20261030'
RUNTIME = REPO/'experiments/structured_basemap_20261031'
MODULE = 'experiments.structured_basemap_20261031'
PYTHON = str(REPO/'.venv/bin/python')
GIB = 1024**3


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def read(path):
    return json.loads(Path(path).read_text())


def checked(binding):
    path = Path(binding['path'])
    assert sha(path) == binding['sha256'], f'Changed binding: {path}'
    return path


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    os.replace(temporary, path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'Immutable record exists: {path}'
    else:
        write(path, value)
