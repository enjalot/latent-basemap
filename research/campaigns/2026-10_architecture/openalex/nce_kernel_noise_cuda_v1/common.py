"""Bounded training-only CUDA qualification for the global-p100 NCE factorial."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'nce-kernel-noise-cuda-v1'
CODE = C / 'nce-kernel-noise-cuda-code-v1'
GRAPH = C / 'large-tsne-2m-v1/graph'
CDF = C / 'affinity-sampler-prep-v2/conditional-cdf.f64.npy'
N = 2000000
POS = 1638
POOL = 1024
M = {'low': 14746 / 1638, 'high': 500.}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text())


def sha256(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(p, value):
    p = Path(p)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def memory_available():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def disk_guard(root=ROOT, *unused):
    assert shutil.disk_usage(root).free > 150 * 2**30, 'Disk floor'


def guard():
    disk_guard()
    assert memory_available() >= 16 * 2**30, 'Host available floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 16 * 2**30, 'Own RSS cap'
    deadline = read(STUDY / 'window.json')['deadline_timestamp'] if (STUDY / 'window.json').exists() else 1792283127
    assert time.time() < min(deadline, 1792283127), 'Campaign or qualification deadline'


def cases():
    return [{'name': f'{d}d-{kernel}-{ratio}', 'dimension': d, 'kernel': kernel,
             'ratio': ratio, 'm': M[ratio]} for d in [2, 3] for kernel in ['native', 'student'] for ratio in M]


def qualify(inputs=True):
    plan, ex = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    assert sha256(STUDY / 'contract.json') == ex['contract_sha256']
    assert sha256(CODE / 'manifest.json') == ex['manifest_sha256']
    for name, digest in read(CODE / 'manifest.json').items():
        assert sha256(CODE / name) == digest, name
    if inputs:
        for name, digest in plan['input_sha256'].items():
            guard()
            assert sha256(name) == digest, name
    assert plan['cases'] == cases()
    return plan


def binding(case):
    return {'case': case, 'contract_sha256': sha256(STUDY / 'contract.json'),
            'parent_total_updates': 300000, 'positive_count': POS, 'noise_pool_size': POOL,
            'sampler_seed': 2026101822 + case['dimension'],
            'normalizer_initialization': read(STUDY / f'normalizer-{case["dimension"]}d.json')[case['kernel']]['log_mean_kernel']}
