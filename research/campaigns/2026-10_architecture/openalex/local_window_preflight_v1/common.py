from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parent.parent
STUDY = C / 'local-window-preflight-v1'
CODE = C / 'local-window-preflight-code-v1'
VENDOR = C / 'window-umap-source-v1'
COVERAGE = C / 'hierarchical-preflight-v1'
GRAPH = C / 'large-tsne-2m-v1/graph'
sys.path.insert(0, str(VENDOR))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def memory_available():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024


def guard():
    assert time.time() < read(STUDY / 'window.json')['deadline_timestamp']
    assert memory_available() >= 16 * 2**30
    assert shutil.disk_usage(C).free > 150 * 2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 12 * 2**30


def progress(stage, **details):
    guard()
    write(STUDY / 'progress.json', {'status': stage, 'utc': now(), 'pid': os.getpid(), **details})
