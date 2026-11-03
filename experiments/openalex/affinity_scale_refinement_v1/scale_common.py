"""Fixed 2M affinity-scale comparison, using retained native geometry."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parent.parent
STUDY = C / 'affinity-scale-refinement-v1'
CODE = C / 'affinity-scale-refinement-code-v1'
AFFINITY = C / 'affinity-scale-build-v1'
SCALES = ['p30', 'mean30_100']
CASES = [(case, d) for case in SCALES for d in [2, 3]]
SEARCH = C / 'large-tsne-2m-v1/placement-search'
DEPENDENCIES = [C / n for n in ['priority-code-v1', 'native-local-cap-code-v1',
    'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1',
    'native-refinement-transport-math-code-v1', 'compact-tsne-state-code-v2',
    'affine-totalcap-3d200-code-v1']]
for p in DEPENDENCIES:
    sys.path.insert(0, str(p))
from compact_tsne_state import capture, restore, same, save
from totalcap import totalcap, scalar_cap
from refinement_transport import transport

START = {2: 0, 3: 0}
TARGET = {2: 50, 3: 200}
METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
CONTROLS = ['direct', 'incumbent', 'translation']
MATH_PATHS = {2: C / 'affine-bounded-code-v1/affine_displacement.py',
              3: C / 'affine-bounded-3d200-code-v1/affine_displacement.py'}
_MATH = {}


def math_module(d):
    if d not in _MATH:
        spec = importlib.util.spec_from_file_location(f'qualified_affine_{d}d', MATH_PATHS[d])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MATH[d] = module
    return _MATH[d]


def paths(d):
    leader = C / ('affine-bounded-v1' if d == 2 else 'affine-totalcap-3d200-v1')
    case = 'ridge010-cap2' if d == 2 else 'totalcap5'
    return {'direct': C / f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy',
        'native': C / f'training-generalization-v1/native-{d}d-training.f32.npy',
        'initial': C / ('native-refinement-transport-v1' if d == 2 else 'native-refinement-3d-v2') / 'initialization.f64.npy',
        'incumbent_map': leader / f'maps/{case}/coordinates.f32.npy',
        'incumbent_scores': leader / f'scores/{case}', 'leader': leader}


def read(p):
    return json.loads(Path(p).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(p, record):
    p = Path(p)
    temporary = p.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(p)


def checked(p, digest):
    assert sha256(p) == digest, str(p)


def array_sha(a):
    h = hashlib.sha256()
    buf = memoryview(a).cast('B')
    for start in range(0, len(buf), 8 * 2**20):
        h.update(buf[start:start + 8 * 2**20])
    return h.hexdigest()


def guard(deadline=1792283127, rss_gib=64):
    assert time.time() < min(deadline, 1792283127), 'deadline'
    assert shutil.disk_usage(C).free > 150 * 2**30, 'disk floor'
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    assert available >= 16 * 2**30, 'host available floor'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= rss_gib * 2**30, 'RSS limit'


def qualify(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    checked(STUDY / 'contract.json', execution['contract_sha256'])
    for folder, digest in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        directory = Path(folder)
        checked(directory / 'manifest.json', digest)
        for name, value in read(directory / 'manifest.json').items():
            checked(directory / name, value)
    if inputs:
        for path, digest in plan['input_sha256'].items():
            guard()
            checked(path, digest)
    return plan


def window():
    return read(STUDY / ('fit-window.json' if (STUDY / 'fit-window.json').exists() else 'window.json'))


def geometry(d, checkpoint):
    p = paths(d)
    initial = np.load(p['initial'])
    final = np.load(checkpoint / 'anchors.f64.npy')
    native = np.asarray(np.load(p['native']), dtype=np.float64)
    assert native.shape == initial.shape == final.shape == (2000000, d)
    scale = 11.051044154855315 if d == 2 else 14.144474107966042
    return native, (final - initial) / scale


def case_key(case, d):
    return f'{case}-{d}d'
