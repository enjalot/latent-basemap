"""Replay retained OpenAlex native engines on the new, identical evaluation roles."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import gc
import importlib.util
import inspect
from pathlib import Path
import sys
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, C, OA, guard, read, write, sha, now
from gpu import Lease


def normalize(raw):
    result = np.array(raw, np.float32)
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'openalex-incumbent-intent-v2.json')
    write(out/'intent.json', intent)
    roles = H/'incumbent-roles-v2/openalex'
    rr = read(roles/'complete.json')
    nref, nq = rr['references'], rr['queries']
    for filename in ['reference-vectors.f32.npy', 'query-vectors.f32.npy', 'reference-rows.u32.npy', 'query-rows.u32.npy']:
        assert sha(roles/filename) == rr['files'][filename]
    vectors = np.concatenate([np.load(roles/'reference-vectors.f32.npy'), np.load(roles/'query-vectors.f32.npy')])
    rows = np.r_[np.load(roles/'reference-rows.u32.npy'), np.load(roles/'query-rows.u32.npy')]
    assert len(rows) == nref+nq and len(np.unique(rows)) == len(rows)
    anchors_path = C/'support4m-graph-v1/anchor_store_rows.u32.npy'
    assert sha(anchors_path) == intent['anchor_rows_sha256']
    anchors = np.load(anchors_path)
    assert not np.intersect1d(rows, anchors, assume_unique=True).size
    assert not np.any((rows >= 255000) & (rows < 260000))
    raw = np.load(OA/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    witness = np.unique(np.r_[np.linspace(0, nref-1, 32).astype(int), nref+np.linspace(0, nq-1, 32).astype(int)])
    np.testing.assert_array_equal(normalize(raw[rows[witness]]), vectors[witness])
    original = normalize(raw[:16384]).astype(np.float16).astype(np.float32)
    vectors = vectors.astype(np.float16).astype(np.float32)
    path = C/'code-v1/native.py'
    assert sha(path) == intent['native_source_sha256']
    sys.path.append('/home/enjalot/code/latent-basemap')
    spec = importlib.util.spec_from_file_location('transfer_retained_native', path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    model_source = Path(inspect.getfile(native.ResidualBottleneckMLP))
    assert sha(model_source) == intent['model_class_source_sha256']
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with threadpool_limits(limits=2), Lease('hierarchy-transfer-openalex-native-incumbents') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for d in [2, 3]:
            guard()
            modelpath = Path(intent['native_heads'][str(d)]['path'])
            assert sha(modelpath) == intent['native_heads'][str(d)]['sha256']
            model = native.make_model(d).eval()
            model.load_state_dict(torch.load(modelpath, map_location='cpu', weights_only=False)['model'])
            with torch.inference_mode():
                observed = model(torch.from_numpy(original).cuda()).cpu().numpy()
            prior = np.load(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy', mmap_mode='r')[:16384]
            np.testing.assert_array_equal(observed.view(np.uint32), prior.view(np.uint32))
            np.save(out/f'old32-native-{d}d.f32.npy', observed[:32])
            output = np.empty((len(rows), d), np.float32)
            for begin in range(0, len(rows), 16384):
                lease.check()
                end = min(begin+16384, len(rows))
                batch = np.zeros((16384, 768), np.float32)
                batch[:end-begin] = vectors[begin:end]
                with torch.inference_mode():
                    output[begin:end] = model(torch.from_numpy(batch).cuda()).cpu().numpy()[:end-begin]
                write(out/'progress.json', {'status': 'incumbent_native_projection', 'utc': now(), 'dimension': d, 'rows': end, 'total': len(rows)})
            assert np.isfinite(output).all()
            np.save(out/f'native-{d}d.f32.npy', output)
            records.append({'dimension': d, 'original16384_reference_rows_bit_exact': True,
                            'new_rows': len(rows), 'model_sha256': sha(modelpath), 'batch_rows': 16384})
            del model
            gc.collect()
            torch.cuda.empty_cache()
    np.save(out/'store-rows.u32.npy', rows)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'dimensions': records, 'raw_source_normalization_witnesses': witness.tolist(),
          'all_new_reference_and_query_IDs_disjoint_from4Msupport': True,
          'role_receipt_sha256': sha(roles/'complete.json'), 'model_class_source_sha256': sha(model_source),
          'files': {p.name: sha(p) for p in out.glob('*.npy')},
          'scope': 'Retained native engines replayed before projection of current development references/queries. '
                   'No prior confirmation reused as fresh, no sealed final5K inputs opened, no new map scores.'})


if __name__ == '__main__':
    run()
