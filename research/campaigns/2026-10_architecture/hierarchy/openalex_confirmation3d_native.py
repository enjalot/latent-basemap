"""Replay the incumbent native GPU engine before projecting new confirmation IDs."""
import importlib.util
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import sys
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from openalex_confirmation_roles import normalize

OUT = H/'openalex-confirmation3d-native-v3'
ROLES = H/'openalex-confirmation3d-roles-v3'


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    from openalex_confirmation3d_common import gate
    if not gate(OUT, 'native'): return
    started = time.monotonic(); plan = read(H/'openalex-confirmation3d-native-intent-v3.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    assert read(ROLES/'terminal.json')['status'] == 'complete'
    for name, digest in read(ROLES/'summary.json')['files'].items(): checked(ROLES/name, digest)
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    source = C/'code-v1/native.py'; spec = importlib.util.spec_from_file_location('hierarchy_native_confirm', source)
    native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    query = np.load(ROLES/'query-vectors.f32.npy').astype(np.float16).astype(np.float32)
    store = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    original = normalize(store[:16384]).astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(original[:4096], np.load(ROLES/'reference-witness-vectors.f32.npy').astype(np.float16).astype(np.float32))
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    modelpath = C/'dose/constant-3d/u0300000/model.pt'
    with Lease('hierarchy-openalex-confirmation3d-native') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        model = native.make_model(3).eval(); model.load_state_dict(torch.load(modelpath, map_location='cpu', weights_only=False)['model'])
        with torch.inference_mode(): observed = model(torch.from_numpy(original).cuda()).cpu().numpy()
        prior = np.load(C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy', mmap_mode='r')[:16384]
        np.testing.assert_array_equal(observed.view(np.uint32), prior.view(np.uint32)); lease.check()
        batch = np.zeros((16384, 768), np.float32); batch[:5000] = query
        with torch.inference_mode(): points = model(torch.from_numpy(batch).cuda()).cpu().numpy()[:5000].copy()
        assert np.isfinite(points).all(); lease.check()
        np.save(OUT/'native-3d.f32.npy', points); np.save(OUT/'witness-native-3d.f32.npy', observed[:32])
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'dimension': 3, 'queries': 5000, 'original16384_reference_rows_replay_bitexact': True,
          'original_input_normalization_and_fp16_rounding_reproduced': True, 'batch_shape': 16384,
          'model_sha256': sha(modelpath), 'role_summary_sha256': sha(ROLES/'summary.json'),
          'files': {p.name: sha(p) for p in OUT.glob('*.npy')}, 'sampled_whole_device_peak_bytes': lease.peak,
          'confirmation_quality_opened': False, 'final_test_queries_used': False,
          'scope': 'Native3D query projection only; fixed incumbent inference engine first reproduced on its complete original16384-row batch. No source or map quality on new queries.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
