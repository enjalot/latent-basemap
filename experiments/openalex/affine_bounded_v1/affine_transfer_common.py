"""Bounded CPU-only affine-displacement follow-up to the fixed2D50 snapshot."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY, CODE = C/'affine-bounded-v1', C/'affine-bounded-code-v1'
PRIOR = C/'native-refinement-transport-v1'
AFFINE = C/'affine-transfer-v1'
UNCAPPED = AFFINE/'maps/ridge010/coordinates.f32.npy'
DEPENDENCIES = [C/name for name in ['priority-code-v1', 'native-local-cap-code-v1',
    'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1',
    'native-refinement-transport-math-code-v1']]
for folder in DEPENDENCIES:
    sys.path.insert(0, str(folder))
from common import ROOT, sha256, write_json, disk_guard
from campaign_priority import identity, alive

RIDGES = [.1]
METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
DIRECT = C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy'
NATIVE = C/'training-generalization-v1/native-2d-training.f32.npy'
SNAPSHOT = PRIOR/'fit/i00050'
TRANSLATION = PRIOR/'maps/i00050-uncapped/coordinates.f32.npy'
SEARCH = C/'large-tsne-2m-v1/placement-search'


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, digest):
    if sha256(Path(path)) != digest:
        raise ValueError('Changed affine-transfer input: '+str(path))


def guard(deadline=1792283127, rss_gib=8):
    disk_guard(ROOT, 2**30)
    available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                         if s.startswith('MemAvailable:')))*1024
    if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > rss_gib*2**30:
        raise MemoryError('Affine-transfer host limit')
    if time.time() >= min(deadline, 1792283127):
        raise TimeoutError('Affine-transfer deadline')


def qualify(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    for folder, digest in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        directory = Path(folder); checked(directory/'manifest.json', digest)
        for name, expected in read(directory/'manifest.json').items():
            checked(directory/name, expected)
    assert plan['ridges'] == RIDGES and plan['family_size'] == 27
    if inputs:
        for path, digest in plan['input_sha256'].items():
            guard(); checked(path, digest)
    return plan


def require_decision():
    decision = read(STUDY/'decision.json')
    checked(STUDY/'contract.json', decision['contract_sha256'])
    checked(CODE/'manifest.json', decision['manifest_sha256'])
    assert decision['decision'] == 'run_fixed50_bounded_affine_transfer'
    assert decision['review_summary'] and not decision['automatic_further_extension']
    for required in [PRIOR/'summary.json', PRIOR/'result-audit.json', PRIOR/'terminal.json',
                     STUDY/'math-qualification.json', STUDY/'preparation.json',
                     AFFINE/'summary.json', AFFINE/'result-audit.json', AFFINE/'terminal.json',
                     AFFINE/'geometry-diagnostic-v1/complete.json']:
        assert str(required) in decision['evidence_sha256']
    for path, digest in decision['evidence_sha256'].items():
        checked(path, digest)
    assert read(PRIOR/'result-audit.json')['status'] == 'passed'
    assert read(PRIOR/'terminal.json')['all_children_exited']
    assert read(AFFINE/'terminal.json')['all_children_exited'] and read(AFFINE/'result-audit.json')['status']=='passed'
    for process in read(STUDY/'contract.json')['wait_for_actual_exit']:
        if alive(process):
            raise RuntimeError('Prior2D fit/scoring remains live')
    return decision


def window():
    w = read(STUDY/'window.json')
    checked(STUDY/'contract.json', w['contract_sha256'])
    checked(STUDY/'decision.json', w['decision_sha256'])
    return w


def name(ridge):
    return 'ridge010-cap2'


def geometry():
    initial = np.load(PRIOR/'initialization.f64.npy')
    final = np.load(SNAPSHOT/'anchors.f64.npy')
    native = np.asarray(np.load(NATIVE), dtype=np.float64)
    assert initial.shape == final.shape == native.shape == (2000000, 2)
    assert all(np.isfinite(x).all() for x in [initial, final, native])
    return native, (final-initial)/read(PRIOR/'contract.json')['scale']
