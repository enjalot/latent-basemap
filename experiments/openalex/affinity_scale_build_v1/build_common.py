"""Shared bounded CPU preparation; original fits and graph stay immutable."""
from datetime import datetime, timezone
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parent.parent
STUDY = C / 'affinity-scale-build-v1'
CODE = C / 'affinity-scale-build-code-v1'
GRAPH = C / 'large-tsne-2m-v1/graph'
PARENT = C / 'large-tsne-2m-v1/fits/p100-2d-s0'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(p, value):
    p = Path(p)
    temporary = p.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(p)


def memory_available():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024


def guard():
    assert time.time() < read(STUDY / 'window.json')['deadline_timestamp']
    assert memory_available() >= 16 * 2**30
    assert shutil.disk_usage(C).free >= 150 * 2**30


def drop(array, writable=False):
    if writable:
        array.flush()
    array._mmap.madvise(mmap.MADV_DONTNEED)


def progress(stage, **kwargs):
    guard()
    write(STUDY / 'progress.json', {'status': stage, 'utc': now(), 'pid': os.getpid(), **kwargs})
