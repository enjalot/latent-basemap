"""Isolated state and resource helpers for the 24-hour transfer campaign."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

H = Path('/data/latent-basemap/sandbox/hierarchy-transfer-20261018')
PRIOR = Path('/data/latent-basemap/sandbox/hierarchy-20261018')
OA = Path('/data/openalex-denseon/20261012T073823Z')
C = OA / 'research/fidelity-20261017'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(pid):
    try:
        x = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'state': x[0], 'start_ticks': x[19], 'process_group': int(x[2])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(record):
    x = identity(record['pid'])
    return bool(x and x['start_ticks'] == record['start_ticks'] and x['state'] != 'Z')


def resource_snapshot():
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))) * 1024
    return {'available_host_bytes': available,
            'free_bytes': {v: shutil.disk_usage(v).free for v in ['/data', '/data2']}}


def guard():
    contract = read(H / 'contract.json')
    deadline = min(contract['deadline_timestamp'], float(os.environ.get('TRANSFER_DEADLINE', 'inf')))
    assert time.time() < deadline, 'original campaign/study deadline'
    state = resource_snapshot()
    assert state['available_host_bytes'] >= 16 * 2**30, '16 GiB available RAM floor'
    assert min(state['free_bytes'].values()) >= 150 * 2**30, '150 GiB disk floors'
    return state


def array_sha(a):
    import numpy as np
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
