"""Preserve the2M coordinate prefix; add2M CPU projections without training."""
from datetime import datetime, timezone
import gc
import json
import mmap
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
GRAPH = C / 'support4m-graph-v1'
STUDY = C / 'support4m-projection-v1'
CODE = C / 'support4m-projection-code-v1'
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
sys.path.insert(0, str(C / 'priority-code-v1'))
from common import sha256, write_json
from train import normalized
import native


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def guard(started):
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    assert available > 16 * 2**30 and shutil.disk_usage(C).free > 150.5 * 2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 8 * 2**30
    assert time.monotonic() - started < 1800 and time.time() < 1792283127
    assert not torch.cuda.is_initialized()


def run():
    started = time.monotonic()
    assert not (STUDY / 'native-2d.f32.npy').exists() and not (STUDY / 'complete.json').exists()
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    assert sha256(STUDY / 'contract.json') == execution['contract_sha256']
    assert sha256(CODE / 'manifest.json') == execution['manifest_sha256']
    for name, digest in read(CODE / 'manifest.json').items():
        assert sha256(CODE / name) == digest
    dependency = C / 'priority-code-v1'
    assert sha256(dependency / 'manifest.json') == plan['dependency_manifest_sha256']
    for name, digest in read(dependency / 'manifest.json').items():
        assert sha256(dependency / name) == digest
    for path, digest in plan['input_sha256'].items():
        guard(started)
        assert sha256(Path(path)) == digest
    assert plan['rows'] == 4000000 and plan['cpu_batch_size'] == 4096
    original = read(ROOT / 'training/uniform-2000000/native-2d/complete.json')
    for name in ['native.py', 'train.py']:
        assert sha256(dependency / name) == original['code_sha256'][name]
    architecture = Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')
    assert sha256(architecture) == original['code_sha256']['mlp.py']
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ids = np.load(GRAPH / 'anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(ids, np.load(ROOT / 'training/uniform-4000000/graph/store_rows.u32.npy'))
    np.testing.assert_array_equal(ids[:2000000], np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy'))
    assert np.all(ids >= 260000)
    store = np.load(ROOT / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    assert store.shape == (24260000, 768) and store.dtype == np.float16
    results = {}
    for dimension in [2, 3]:
        guard(started)
        dimension_started = time.monotonic()
        prior = C / f'dose/constant-{dimension}d/u0300000'
        model = native.make_model(dimension, device='cpu').eval()
        model.load_state_dict(torch.load(prior / 'model.pt', map_location='cpu', weights_only=False)['model'])
        old = np.load(C / f'training-generalization-v1/native-{dimension}d-training.f32.npy', mmap_mode='r')
        def batch(begin, end):
            inputs = normalized(store[ids[begin:end]]).astype(np.float32)
            store._mmap.madvise(mmap.MADV_DONTNEED)
            with torch.inference_mode():
                result = model(torch.from_numpy(inputs)).numpy()
            return result
        old_witnesses = []
        for begin, end in [(0, 4096), (999424, 1003520), (1998848, 2000000)]:
            guard(started)
            actual = batch(begin, end)
            np.testing.assert_array_equal(actual.view(np.uint32), old[begin:end].view(np.uint32))
            old_witnesses.append([begin, end])
        out = np.lib.format.open_memmap(STUDY / f'native-{dimension}d.f32.npy', mode='w+', dtype=np.float32, shape=(4000000, dimension))
        out[:2000000] = old
        for begin in range(2000000, 4000000, 4096):
            guard(started)
            end = min(begin + 4096, 4000000)
            out[begin:end] = batch(begin, end)
            if (begin - 2000000) % 65536 == 0:
                write_json(STUDY / 'progress.json', {'status': 'projecting', 'dimension': dimension, 'rows': end,
                    'pid': os.getpid(), 'seconds': time.monotonic() - started, 'updated_utc': now()})
        out.flush()
        np.testing.assert_array_equal(out[:2000000].view(np.uint32), old.view(np.uint32))
        assert np.isfinite(out).all()
        new_witnesses = []
        for begin in [2000000, 2999424, 3998848]:
            end = min(begin + 4096, 4000000)
            actual = batch(begin, end)
            np.testing.assert_array_equal(actual.view(np.uint32), out[begin:end].view(np.uint32))
            new_witnesses.append([begin, end])
        points = np.asarray(out, dtype=np.float64)
        center = points.mean(0)
        scale = plan['scale'][str(dimension)]
        initial = (points - center) * scale
        assert np.isfinite(initial).all()
        np.testing.assert_allclose(initial / scale + center, points, atol=1e-12, rtol=0)
        np.save(STUDY / f'initialization-{dimension}d.f64.npy', initial)
        record = {'status': 'complete', 'dimension': dimension, 'rows': 4000000,
            'model_sha256': sha256(prior / 'model.pt'), 'old_prefix_bit_identical': True,
            'old_CPU_batch_replays': old_witnesses, 'new_CPU_batch_replays': new_witnesses,
            'mean_native_coordinates': center.tolist(), 'scale': scale,
            'native_sha256': sha256(STUDY / f'native-{dimension}d.f32.npy'),
            'initialization_sha256': sha256(STUDY / f'initialization-{dimension}d.f64.npy'),
            'seconds': time.monotonic() - dimension_started, 'completed_utc': now(),
            'coordinate_fit_admitted': False, 'GPU_used': False, 'final_test_queries_used': False}
        write_json(STUDY / f'complete-{dimension}d.json', record)
        results[str(dimension)] = record
        del model, old, out, points, initial
        gc.collect()
    guard(started)
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    assert stored < .5 * 2**30
    write_json(STUDY / 'complete.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'results': results,
        'seconds': time.monotonic() - started, 'stored_bytes': stored,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'GPU_used': False, 'coordinate_fit_admitted': False, 'final_test_queries_used': False})
    print(json.dumps(read(STUDY / 'complete.json')))


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception:
        if STUDY.exists() and not (STUDY / 'failure.json').exists():
            write_json(STUDY / 'failure.json', {'status': 'failed', 'utc': now(), 'traceback': traceback.format_exc()})
        raise
