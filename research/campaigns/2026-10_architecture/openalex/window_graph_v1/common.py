"""Bounded training-only window graph preparation."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parent.parent
STUDY = C / 'window-graph-v1'
CODE = C / 'window-graph-code-v1'
COVERAGE = C / 'hierarchical-preflight-v1'
SOURCE = C / 'large-tsne-2m-v1/graph'


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def memory_available():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024


def disk_guard(root=ROOT, additional_bytes=0):
    assert shutil.disk_usage(root).free >= 150 * 2**30 + additional_bytes, 'disk floor'


def guard():
    assert time.time() < read(STUDY / 'window.json')['deadline_timestamp'], 'deadline'
    assert memory_available() >= 16 * 2**30, 'host floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 12 * 2**30, 'RSS limit'
    disk_guard()


def progress(stage, **details):
    guard()
    write_json(STUDY / 'progress.json', {'status': stage, 'utc': now(), 'pid': os.getpid(), **details})
