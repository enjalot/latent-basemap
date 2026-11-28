"""Fixed two-factor development comparison: learned normalization and cap2."""
from datetime import datetime, timezone
import json
import mmap
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'normalization-local-cap-v1'
CODE = C/'normalization-local-cap-code-v1'
DEPENDENCIES = [C/name for name in ['priority-code-v1', 'native-local-cap-code-v1',
    'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1']]
for directory in DEPENDENCIES:
    sys.path.insert(0, str(directory))
from common import ROOT, sha256, write_json, disk_guard
from native import make_model
from train import normalized
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import capped_coordinates, paired_bootstrap
from local_placement_probe import mode_place
from audit_native_init_result import verify_metrics, scalar_placement, explicit_bootstrap
from campaign_density_score import truth_arrays

METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
SEED, DRAWS, FAMILY = 2026101741, 100000, 72


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError('Changed input: '+str(path))


class Guard:
    def __init__(self):
        self.started = time.monotonic()
        self.deadline = read(STUDY/'window.json')['deadline_timestamp']
        self.last = 0.

    def __call__(self, stage='working', **detail):
        disk_guard(ROOT, 2**30)
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                             if x.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('CPU combination resource limit')
        if time.time() >= min(self.deadline, 1792283127):
            raise TimeoutError('Original CPU combination window expired')
        if time.monotonic()-self.last > 5:
            write_json(STUDY/'progress.json', {'status': stage, 'pid': os.getpid(),
                'updated_utc': now(), 'seconds': time.monotonic()-self.started, **detail})
            self.last = time.monotonic()


def qualify(check):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    checked(CODE/'manifest.json', execution['manifest_sha256'])
    for directory, digest in [(CODE, execution['manifest_sha256'])]+[
            (Path(path), digest) for path, digest in plan['dependency_manifests'].items()]:
        checked(directory/'manifest.json', digest)
        for name, expected in read(directory/'manifest.json').items():
            checked(directory/name, expected)
    for path, digest in plan['input_sha256'].items():
        check('qualifying_inputs'); checked(path, digest)
    assert plan['bootstrap_family_size'] == FAMILY and plan['multiplier'] == 2.
    anchors = np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(anchors, np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert len(anchors) == len(refs) == 2000000
    assert not np.intersect1d(anchors, np.concatenate([refs, queries])).size
    assert not np.any((anchors >= 255000) & (anchors < 260000))
    assert not np.any((refs >= 255000) & (refs < 260000))
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], queries)
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    return plan, anchors, np.concatenate([refs, queries]), metadata, truths


def learned_path(dimension):
    return C/f'normalization-density-v1/maps/learned_logit-{dimension}d/coordinates.f32.npy'


def model(dimension):
    result = make_model(dimension, device='cpu').eval()
    path = C/f'normalization-v1/fits/learned_logit-{dimension}d/u0300000/model.pt'
    result.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model'])
    return result


def project(net, source, ids, check):
    result = np.empty((len(ids), net.proj_out.out_features), dtype=np.float32)
    with torch.inference_mode():
        for begin in range(0, len(ids), 4096):
            check('cpu_projection', rows=begin, total=len(ids))
            end = min(begin+4096, len(ids))
            batch = normalized(source[ids[begin:end]]).astype(np.float32)
            source._mmap.madvise(mmap.MADV_DONTNEED)
            result[begin:end] = net(torch.from_numpy(batch)).numpy()
    assert np.isfinite(result).all()
    return result


def cohort_difference(candidate, control):
    return min(float(np.min(np.asarray(candidate[p]['cohort_macro'][f])-control[p]['cohort_macro'][f]))
               for p in BUDGETS for f in ['field', 'decade', 'type'])


def contrasts(values):
    columns, definitions = [], []
    for d in [2, 3]:
        for control in ['learned-direct', 'original-direct', 'original-cap2']:
            columns.append(values[f'{d}d-learned-cap2']-values[f'{d}d-{control}'])
            definitions.append({'dimension': d, 'candidate': 'learned-cap2', 'control': control})
        columns.append((values[f'{d}d-learned-cap2']-values[f'{d}d-learned-direct'])-
                       (values[f'{d}d-original-cap2']-values[f'{d}d-original-direct']))
        definitions.append({'dimension': d, 'candidate': 'interaction', 'control': None})
    return np.concatenate(columns, axis=1), definitions


def decision(mean, intervals, cohort_minimum, control):
    retained = min(mean[j] for j in [1, 2, 5, 6, 7]) >= -.005
    retained = retained and min(mean[3], mean[8]) >= -.005 and cohort_minimum >= -.01
    if control == 'original-cap2':
        improvement = all(mean[j] >= .005 and intervals[j][0] > 0 for j in [2, 7])
        improvement = improvement and min(mean[0], mean[4]) >= -.005
    else:
        improvement = all(mean[j] >= .01 and intervals[j][0] > 0 for j in [0, 4])
    return {'passed': bool(retained and improvement), 'retention_passed': bool(retained),
            'improvement_passed': bool(improvement)}
