"""Bounded row-block affinity preparation; no coordinate fitting."""
from datetime import datetime, timezone
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import time

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'support4m-affinity-v1'
CODE = C / 'support4m-affinity-code-v1'
GRAPH = C / 'support4m-graph-v1'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, record):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def memory_available():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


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
    write(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(), 'utc': now(), **kwargs})
