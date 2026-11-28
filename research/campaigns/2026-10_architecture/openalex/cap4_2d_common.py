"""One prospective2D cap increase, with original and learned training controls."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY, CODE = C/'2d-cap4-v1', C/'2d-cap4-code-v1'
DEPENDENCIES = [C/name for name in ['priority-code-v1', 'native-local-cap-code-v1',
    'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1']]
for folder in DEPENDENCIES:
    sys.path.insert(0, str(folder))
from common import ROOT, sha256, write_json, disk_guard
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import capped_coordinates, paired_bootstrap
from audit_native_init_result import verify_metrics, explicit_bootstrap
from campaign_density_score import truth_arrays

METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
SEED, DRAWS, FAMILY = 2026101745, 100000, 63
DEFINITIONS = [('original4', 'original0', 'primary'), ('original4', 'original2', 'incremental'),
    ('learned4', 'learned0', 'primary'), ('learned4', 'original0', 'primary'),
    ('learned4', 'learned2', 'incremental'), ('learned4', 'original4', 'descriptive'),
    ('interaction', None, 'descriptive')]


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed cap4 input: '+str(path))


def paths(branch):
    if branch == 'original':
        return {'direct': C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy',
            'mode': C/'native-anchor-placement-2m-v1/2d/coordinates.f32.npy',
            'radius': C/'native-local-cap-v1/radius-2d.f64.npy',
            'anchors': C/'training-generalization-v1/native-2d-training.f32.npy',
            'control0': C/'native-local-cap-v1/control-2d', 'control2': C/'native-local-cap-v1/2d-cap200',
            'cap2': C/'native-local-cap-v1/2d-cap200/coordinates.f32.npy'}
    assert branch == 'learned'
    previous = C/'normalization-local-cap-v1'
    return {'direct': C/'normalization-density-v1/maps/learned_logit-2d/coordinates.f32.npy',
        'mode': previous/'geometry-2d/mode.f32.npy', 'radius': previous/'geometry-2d/radius.f64.npy',
        'anchors': previous/'geometry-2d/anchors.f32.npy', 'control0': previous/'2d-learned-direct',
        'control2': previous/'2d-learned-cap2', 'cap2': previous/'2d-learned-cap2/coordinates.f32.npy'}


class Guard:
    def __init__(self):
        self.deadline = read(STUDY/'window.json')['deadline_timestamp']; self.last = 0.

    def __call__(self, stage='working', **details):
        disk_guard(ROOT, .25*2**30)
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                             if x.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('CPU cap4 resource limit')
        if time.time() >= min(self.deadline, 1792283127):
            raise TimeoutError('Original cap4 or campaign deadline')
        if time.monotonic()-self.last > 5:
            write_json(STUDY/'progress.json', {'status': stage, 'pid': os.getpid(), 'updated_utc': now(), **details})
            self.last = time.monotonic()


def qualify(check):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    for name, digest in {str(CODE): execution['manifest_sha256'], **plan['dependency_manifests']}.items():
        folder = Path(name); checked(folder/'manifest.json', digest)
        for file, expected in read(folder/'manifest.json').items():
            checked(folder/file, expected)
    for name, digest in plan['input_sha256'].items():
        check('qualifying'); checked(name, digest)
    assert plan['new_multiplier'] == 4. and plan['family_size'] == FAMILY
    anchors = np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert len(anchors) == len(refs) == 2000000
    assert not np.intersect1d(anchors, np.concatenate([refs, queries])).size
    for array in [anchors, refs]:
        assert not np.any((array >= 255000) & (array < 260000))
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], queries)
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    return plan, metadata, truths


def contrasts(values):
    parts = []
    for candidate, control, _ in DEFINITIONS:
        if candidate == 'interaction':
            parts.append((values['learned4']-values['learned2'])-(values['original4']-values['original2']))
        else:
            parts.append(values[candidate]-values[control])
    return np.concatenate(parts, axis=1)


def macro_minimum(candidate, control):
    return min(float(np.min(np.asarray(candidate[p]['cohort_macro'][f])-control[p]['cohort_macro'][f]))
               for p in BUDGETS for f in ['field', 'decade', 'type'])


def screen(mean, intervals, macro, kind):
    keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and macro >= -.01
    positive = min(intervals[[0, 4], 0]) > 0
    improve = min(mean[[0, 4]]) >= .01 if kind == 'primary' else min(mean[[0, 4]]) > 0
    return {'retention_passed': bool(keep), 'tight_requirement_passed': bool(positive and improve),
            'passed': bool(keep and positive and improve)}
