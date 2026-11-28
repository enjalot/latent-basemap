"""Complete previously registered4M/12M density endpoints without waiting for optional1M fits."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'deferred-native-density-v2'
FROZEN = C/'priority-code-v1'
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json, disk_guard
from campaign_density import PANEL, load_panel, source_store, normalized
from gpu import GpuLease


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def guard(deadline=1792283127):
    disk_guard(ROOT)
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))*1024
    if available < 16*2**30:
        raise MemoryError('Host floor')
    if time.time() >= deadline:
        raise TimeoutError('Registered deadline')


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def qualify():
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    if sha256(STUDY/'contract.json') != execution['contract_sha256']:
        raise ValueError('Changed contract')
    for directory, expected in [(Path(__file__).parent, execution['manifest_sha256']),
                                (FROZEN, plan['priority_manifest_sha256'])]:
        if sha256(directory/'manifest.json') != expected:
            raise ValueError('Changed manifest')
        for name, digest in read(directory/'manifest.json').items():
            if sha256(directory/name) != digest:
                raise ValueError('Changed worker')
    for name, expected in plan['input_sha256'].items():
        if sha256(Path(name)) != expected:
            raise ValueError('Changed input '+name)
    return plan
