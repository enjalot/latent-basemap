"""Frozen direct-NCE experiment, distinct from the discarded CUDA canaries."""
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
STUDY = C / 'nce-weight-continuation-v1'
Q = STUDY / 'qualification'
PARENT = C / 'nce-kernel-noise-training-v1'
PARENT_CODE = C / 'nce-kernel-noise-training-code-v1'
CODE = C / 'nce-weight-continuation-code-v1'
PREFLIGHT = C / 'nce-kernel-noise-cuda-v1'
GRAPH = C / 'large-tsne-2m-v1/graph'
CDF = C / 'affinity-sampler-prep-v2/conditional-cdf.f64.npy'
REVISION = '1f8903dca4664006d6c9ed633a4a017918ddf0c2'
GIB = 2**30
N, POS, POOL = 2000000, 1638, 1024
M = {'low': 14746/1638, 'high': 500.}
CAMPAIGN_END = 1792283127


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
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)


def memory_available():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:')))*1024


def disk_guard(root=ROOT, *unused):
    assert shutil.disk_usage(root).free >= 150*GIB, 'Disk floor'


def guard(stage='whole'):
    disk_guard()
    assert memory_available() >= 16*GIB, 'Host available floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 16*GIB, 'Own RSS limit'
    end = CAMPAIGN_END-60
    if stage == 'qualification':
        end = min(end, read(Q/'window.json')['deadline_timestamp'])
    if (STUDY/'window.json').exists():
        w = read(STUDY/'window.json')
        end = min(end, w['fit_deadline_timestamp'] if stage == 'fit' else w['deadline_timestamp'])
    assert time.time() < end, 'Registered time cap'


def cases():
    return [{'name': parent+'-'+schedule, 'parent': parent, 'dimension': d,
             'kernel': kernel, 'm': 500., 'schedule': schedule}
            for d,kernel,parent in [(2,'native','2d-native-high'),(3,'student','3d-student-high')]
            for schedule in ['constant500','loganneal500to9']]


def parent_path(case):
    return PARENT/'fits'/case['parent']/'u100000/checkpoint.pt'


def binding(case):
    original = read(parent_path(case).parent/'complete.json')['binding']
    return {**original, 'case':case, 'contract_sha256':sha256(STUDY/'contract.json'),
            'continuation_parent_checkpoint_sha256':sha256(parent_path(case)),
            'continuation_parent_NCE_updates':100000}


def qualify(inputs=True):
    plan, ex = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    assert sha256(STUDY/'contract.json') == ex['contract_sha256']
    for directory, expected in {str(CODE): ex['manifest_sha256'], **plan['dependency_manifests_sha256']}.items():
        path = Path(directory)
        assert sha256(path/'manifest.json') == expected
        for name, digest in read(path/'manifest.json').items():
            assert sha256(path/name) == digest, name
    if inputs:
        for path, digest in plan['input_sha256'].items():
            guard()
            assert sha256(path) == digest, path
    assert plan['cases'] == cases() and plan['additional_updates'] == 100000
    assert plan['bootstrap_family_size'] == 126 and plan['bootstrap_seed'] == 2026101840
    return plan


def roles():
    panel = C/'density-2m-v1'
    plan = read(panel/'contract.json')
    assert read(panel/'panel-audit.json')['contract_sha256'] == sha256(panel/'contract.json')
    for name, digest in plan['prepared_files'].items():
        assert sha256(panel/name) == digest
    train = np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')
    refs = np.load(panel/'reference_store_rows.u32.npy')
    queries = np.load(panel/'query_store_rows.u32.npy')
    assert train.shape == refs.shape == (N,) and train.min() >= 260000
    np.testing.assert_array_equal(queries, np.arange(250000,255000))
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    assert not np.any((refs >= 250000) & (refs < 260000))
    assert np.intersect1d(train, refs).size == 0
    return train, np.concatenate([refs, queries])
