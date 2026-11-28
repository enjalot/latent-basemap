"""Fixed, descriptive diagnostic of completed stitched training coordinates."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import time

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'window-anchor-diagnostic-v1'
CODE = C / 'window-anchor-diagnostic-code-v1'
TRAIN = C / 'training-generalization-v1'
PRIOR = C / 'tsne-anchor-diagnostic-v1'
WINDOW = C / 'window-refinement-v1'
GRAPH = ROOT / 'training/uniform-2000000/graph'
SEARCH = C / 'large-tsne-2m-v1/placement-search'
BUDGETS = [15, 30, 50, 100, 250, 500, 1000, 2000, 16000]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def guard():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    deadline = read(STUDY / 'window.json')['deadline_timestamp']
    assert time.time() < min(deadline, 1792283127), 'Time limit'
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    assert available >= 16 * 2**30, 'Host floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 4 * 2**30, 'Own RSS'
    assert shutil.disk_usage(C).free >= 150.1 * 2**30, 'Disk floor and reservation'


def qualify():
    plan = read(STUDY / 'contract.json')
    execution = read(STUDY / 'execution.json')
    assert sha(STUDY / 'contract.json') == execution['contract_sha256']
    for folder, digest in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        assert sha(Path(folder) / 'manifest.json') == digest
        for name, expected in read(Path(folder) / 'manifest.json').items():
            assert sha(Path(folder) / name) == expected
    for path, digest in plan['input_sha256'].items():
        guard()
        assert sha(path) == digest, path
    return plan
