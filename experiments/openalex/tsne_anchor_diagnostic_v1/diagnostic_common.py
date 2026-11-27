"""Read-only geometry diagnostic of six fixed, completed OpenAlex layouts."""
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
STUDY = C / 'tsne-anchor-diagnostic-v1'
CODE = C / 'tsne-anchor-diagnostic-code-v1'
TRAIN = C / 'training-generalization-v1'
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


def guard(started):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU isolation required')
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    if available < 16 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
        raise MemoryError('Host resource guard')
    if shutil.disk_usage(C).free < 150.1 * 2**30:
        raise OSError('Disk floor plus diagnostic reservation')
    if time.monotonic() - started > 1800 or time.time() >= 1792283127:
        raise TimeoutError('Diagnostic or campaign deadline')


def cases():
    rows = []
    for dimension in [2, 3]:
        rows.append({'name': f'native-{dimension}d', 'dimension': dimension, 'kind': 'native',
                     'anchors': str(TRAIN / f'native-{dimension}d-training.f32.npy'),
                     'queries': str(TRAIN / f'native-{dimension}d-query.f32.npy'),
                     'receipt': str(TRAIN / f'native-{dimension}d-complete.json')})
        prior = C / ('native-refinement-transport-v1' if dimension == 2 else 'native-refinement-3d-v2')
        steps = 50 if dimension == 2 else 200
        leader = C / ('affine-bounded-v1' if dimension == 2 else 'affine-totalcap-3d200-v1')
        variant = 'ridge010-cap2' if dimension == 2 else 'totalcap5'
        rows.append({'name': f'refined-{dimension}d', 'dimension': dimension, 'kind': 'refined',
                     'steps': steps, 'anchors': str(prior / f'fit/i{steps:05d}/anchors.f64.npy'),
                     'receipt': str(prior / f'fit/i{steps:05d}/complete.json'),
                     'initial': str(prior / 'initialization.f64.npy'),
                     'parent_contract': str(prior / 'contract.json'),
                     'queries': str(leader / f'maps/{variant}/coordinates.f32.npy'),
                     'query_receipt': str(leader / f'maps/{variant}/complete.json'),
                     'direct': str(C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000/coordinates.f32.npy'),
                     'query_rule': 'ridge0.1 affine displacement, linear term <=2sigma; 3D final total cap5; 2D cap5 inactive'})
        full = C / ('large-tsne-2m-v1/fits/p100-2d-s0/i02250' if dimension == 2 else 'large-tsne-3d-completion-v1')
        snapshot = full if dimension == 2 else full / 'fit'
        rows.append({'name': f'pca-tsne-{dimension}d', 'dimension': dimension, 'kind': 'pca-tsne',
                     'steps': 2250, 'anchors': str(snapshot / 'anchors.f32.npy'),
                     'receipt': str(snapshot / 'complete.json'),
                     'queries': str(full / 'placed' / ('evaluation-density.f32.npy' if dimension == 2 else 'coordinates.f32.npy')),
                     'query_receipt': str(full / 'placed/complete.json'),
                     'query_rule': 'saved mode30 tau0.05, three mean shifts, no jitter'})
    return rows
