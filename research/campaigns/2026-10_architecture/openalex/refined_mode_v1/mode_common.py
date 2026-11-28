"""Fixed absolute mode placement onto the retained short-refinement anchors."""
from datetime import datetime, timezone
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'refined-mode-v1'
CODE = C / 'refined-mode-code-v1'
TRAIN = C / 'training-generalization-v1'
SEARCH = C / 'large-tsne-2m-v1/placement-search'
DIAGNOSTIC = C / 'tsne-anchor-diagnostic-v1'
DEPENDENCIES = [C / n for n in ['priority-code-v1', 'native-local-cap-code-v1',
    'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1', 'affine-totalcap-3d200-code-v1']]
for directory in DEPENDENCIES:
    sys.path.insert(0, str(directory))
from common import sha256, write_json
from local_placement_probe import mode_place
from totalcap import totalcap, scalar_cap

METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
CONTROLS = ['direct', 'incumbent', 'uncapped']


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def paths(dimension):
    prior = C / ('native-refinement-transport-v1' if dimension == 2 else 'native-refinement-3d-v2')
    steps = 50 if dimension == 2 else 200
    incumbent = C / ('affine-bounded-v1' if dimension == 2 else 'affine-totalcap-3d200-v1')
    variant = 'ridge010-cap2' if dimension == 2 else 'totalcap5'
    return {'prior': prior, 'snapshot': prior / f'fit/i{steps:05d}',
            'native': TRAIN / f'native-{dimension}d-training.f32.npy',
            'direct': C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000/coordinates.f32.npy',
            'direct_scores': C / f'native-local-cap-v1/control-{dimension}d',
            'incumbent': incumbent / f'maps/{variant}/coordinates.f32.npy',
            'incumbent_receipt': incumbent / f'maps/{variant}/complete.json',
            'incumbent_scores': incumbent / f'scores/{variant}'}


def guard(started):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU isolation required')
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    if available < 16 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 12 * 2**30:
        raise MemoryError('Host resource guard')
    if shutil.disk_usage(C).free < 150.5 * 2**30:
        raise OSError('Disk floor plus study reservation')
    if time.monotonic() - started > 3600 or time.time() >= 1792283127:
        raise TimeoutError('Study or campaign deadline')


def geometry(dimension):
    p = paths(dimension)
    native = np.load(p['native']).astype(np.float64)
    initial = np.load(p['prior'] / 'initialization.f64.npy')
    final = np.load(p['snapshot'] / 'anchors.f64.npy')
    scale = read(p['prior'] / 'contract.json')['scale']
    assert native.shape == initial.shape == final.shape == (2000000, dimension)
    np.testing.assert_allclose(initial, (native - native.mean(0)) * scale, atol=1e-12, rtol=0)
    framed = native + (final - initial) / scale
    np.testing.assert_allclose(framed, final / scale + native.mean(0), atol=1e-12, rtol=0)
    assert np.isfinite(framed).all()
    return framed


def scalar_mode(similarity, neighbors, points, bandwidth):
    """Independent scalar sums for the mode initialization and three shifts."""
    answers = []
    for sim, ids in zip(similarity, neighbors):
        selected = points[ids].astype(np.float64).tolist()
        weights = [math.exp((float(s) - float(sim[0])) / .05) for s in sim]
        total = math.fsum(weights)
        weights = [w / total for w in weights]
        def kernel(a, b):
            return math.exp(-math.fsum((x-y)**2 for x, y in zip(a, b)) / (2 * bandwidth**2))
        density = [math.fsum(w * kernel(y, candidate) for w, y in zip(weights, selected))
                   for candidate in selected]
        center = selected[max(range(len(selected)), key=lambda i: density[i])]
        for _ in range(3):
            local = [w * kernel(y, center) for w, y in zip(weights, selected)]
            total = math.fsum(local)
            center = [math.fsum(w * y[j] for w, y in zip(local, selected)) / total
                      for j in range(len(center))]
        answers.append(center)
    return np.asarray(answers, dtype=np.float32)


def fixtures():
    errors = {}
    for dimension in [2, 3]:
        rng = np.random.default_rng(2026101801 + dimension)
        points = rng.normal(size=(60, dimension))
        nearest = np.arange(60).reshape(2, 30)
        similarity = np.tile(np.linspace(.9, .2, 30), (2, 1))
        expected = scalar_mode(similarity, nearest, points, .75)
        actual = mode_place(similarity, nearest, points, .75)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-7)
        np.testing.assert_array_equal(mode_place(similarity, nearest, points * 2, 1.5), actual * 2)
        translated = mode_place(similarity, nearest, points + np.arange(dimension), .75)
        np.testing.assert_allclose(translated, actual + np.arange(dimension), atol=2e-6, rtol=1e-7)
        np.testing.assert_array_equal(mode_place(similarity, nearest, np.zeros_like(points), 1), np.zeros_like(actual))
        base = np.zeros((3, dimension), dtype=np.float32)
        raw = base.copy()
        raw[:, 0] = [0, 5, 7]
        capped, active = totalcap(base, raw)
        np.testing.assert_array_equal(active, [False, False, True])
        np.testing.assert_array_equal(capped, scalar_cap(base, raw))
        np.testing.assert_array_equal(capped[:, 0], [0, 5, 5])
        errors[str(dimension)] = float(np.max(np.abs(expected - actual)))
    return {'status': 'passed', 'scalar_mode_errors': errors,
            'translation_isotropic_scale_collapsed_controls_and_cap_boundary': 'passed'}


def qualify(started):
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    assert sha256(STUDY / 'contract.json') == execution['contract_sha256']
    for folder, digest in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        assert sha256(Path(folder) / 'manifest.json') == digest
        for name, expected in read(Path(folder) / 'manifest.json').items():
            assert sha256(Path(folder) / name) == expected
    for path, digest in plan['input_sha256'].items():
        guard(started)
        assert sha256(path) == digest, path
    assert plan['family_size'] == 54 and plan['controls'] == CONTROLS
    assert plan['dimensions'] == [2, 3] and plan['total_cap'] == 5
    assert plan['bootstrap_resamples'] == 100000 and plan['bootstrap_seed'] == 2026101803
    return plan
