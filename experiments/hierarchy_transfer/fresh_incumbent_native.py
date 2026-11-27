"""Query-only native inference and recomputed common-population source truth."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import argparse
import gc
import importlib.util
import inspect
from pathlib import Path
import sys
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, C, OA, guard, read, sha
from gpu import Lease
from fresh_incumbent_math import Strong
from fresh_validation_math import subset_truth
from incumbent_native import normalize
from source_search import source_truth

def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); s = Strong(intent_name)
    vectors, rows = s.queries(out)
    legacy = read(H/'openalex-incumbent-intent-v2.json')
    anchors = np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')
    assert not np.intersect1d(rows, anchors).size
    raw = np.load(OA/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    np.testing.assert_array_equal(normalize(raw[rows]), vectors)
    original = normalize(raw[:16384]).astype(np.float16).astype(np.float32)
    model_inputs = vectors.astype(np.float16).astype(np.float32)
    path = C/'code-v1/native.py'; s.w.bind(path, legacy['native_source_sha256'])
    sys.path.append('/home/enjalot/code/latent-basemap')
    spec = importlib.util.spec_from_file_location('fresh_retained_native', path)
    native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    s.w.bind(Path(inspect.getfile(native.ResidualBottleneckMLP)), legacy['model_class_source_sha256'])
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    checks = []
    with threadpool_limits(limits=2), Lease('hierarchy-transfer-fresh-retained-native') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for d in [2, 3]:
            lease.check(); modelpath = Path(legacy['native_heads'][str(d)]['path'])
            s.w.bind(modelpath, legacy['native_heads'][str(d)]['sha256'])
            model = native.make_model(d).eval()
            model.load_state_dict(torch.load(modelpath, map_location='cpu', weights_only=False)['model'])
            with torch.inference_mode(): old = model(torch.from_numpy(original).cuda()).cpu().numpy()
            expected = np.load(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy', mmap_mode='r')[:16384]
            np.testing.assert_array_equal(old, expected)
            batch = np.zeros((16384, 768), np.float32); batch[:len(rows)] = model_inputs
            with torch.inference_mode(): result = model(torch.from_numpy(batch).cuda()).cpu().numpy()[:len(rows)]
            assert np.isfinite(result).all()
            if s.mode == 'development_canary':
                np.testing.assert_array_equal(result, s.old_array(H/'incumbent-native-v2', f'native-{d}d.f32.npy', True)[s.nref+s.positions])
            np.save(out/f'native-{d}d.f32.npy', result); np.save(out/f'old32-native-{d}d.f32.npy', old[:32])
            checks.append({'dimension': d, 'original16384_bitexact': True, 'old_query_bitexact': s.mode == 'development_canary', 'queries': len(rows)})
            del model; gc.collect(); torch.cuda.empty_cache()
        references = s.old_array(H/'incumbent-roles-v2/openalex', 'reference-vectors.f32.npy')
        ids, mass, ip, qualification = source_truth(references, vectors, lease)
    if s.mode == 'development_canary':
        oldtruth = [s.old_array(H/'incumbent-roles-v2/openalex', f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
        for a, b in zip((ip, ids, mass), subset_truth(*oldtruth, s.positions)): np.testing.assert_array_equal(a, b)
    for f, value in [('truth-indptr.i64.npy', ip), ('truth-indices.i32.npy', ids), ('truth-weights.f64.npy', mass),
                     ('query-rows.u32.npy', rows), ('query-family.npy', s.families), ('role-positions.i32.npy', s.positions)]: np.save(out/f, value)
    s.finish(out, seconds=time.monotonic()-tick, queries=len(rows), checks=checks, source_truth_qualification=qualification,
        native_bitexact=s.mode == 'development_canary', common_truth_bitexact=s.mode == 'development_canary',
        fresh_vectors_opened=s.mode == 'fresh')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True); run(p.parse_args().intent_name)
