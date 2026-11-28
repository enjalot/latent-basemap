from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import time

H = Path('/data/latent-basemap/sandbox/hierarchy-20261018')
C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parent.parent


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def guard(deadline=None):
    contract = read(H / 'contract.json')
    assert time.time() < min(deadline or float('inf'), contract['deadline_timestamp']), 'campaign deadline'
    for volume in ['/data', '/data2']:
        assert shutil.disk_usage(volume).free >= 150 * 2**30, f'{volume} free-space floor'
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    assert available >= 16 * 2**30, 'available host memory floor'
    return available


def checked(path, expected):
    actual = sha(path)
    assert actual == expected, (str(path), actual, expected)


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'state': fields[0], 'start_ticks': fields[19], 'process_group': int(fields[2])}
    except (FileNotFoundError, ProcessLookupError):
        return None
