"""Project only the added reference rows for the six final objective heads."""
import os
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import signal
import time
from pathlib import Path
import numpy as np

from normalization_density_common import (C, ROOT, FROZEN, STUDY, NORMAL, ARMS,
    PANEL, read, checked, sha256, write_json, qualify_code, qualify_models,
    load_panel, fit_path, guard, now)
from campaign_density import source_store, normalized
from gpu import GpuLease


def run():
    started = time.monotonic()
    plan = qualify_code()
    terminal = C / 'normalization-runtime-recovery-v1/gpu-queue-terminal.json'
    if read(terminal)['reason'] != 'all_production_stages_complete':
        raise ValueError('Training GPU queue has not completed')
    admission = read(STUDY / 'input-admission.json')
    bindings = qualify_models()
    if bindings != admission['model_inputs_sha256']:
        raise ValueError('Final models changed after admission')
    _, refs, queries = load_panel()
    original = read(ROOT / 'training/uniform-2000000/native-2d/complete.json')
    for name in ['native.py', 'train.py']:
        checked(FROZEN / name, original['code_sha256'][name])
    checked(Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py'),
            original['code_sha256']['mlp.py'])
    source = source_store()
    import torch
    import native
    arrays, parents, models, specs, witnesses = {}, {}, {}, {}, {}
    cap = plan['gpu_projection_elapsed_cap_seconds']
    guard(started, cap)
    with GpuLease('openalex-normalization-density-final300k', ROOT) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        for dimension in [2, 3]:
            for arm in ARMS:
                name = f'{arm}-{dimension}d'
                path = fit_path(arm, dimension)
                receipt = read(path / 'complete.json')
                saved = torch.load(path / 'model.pt', map_location='cpu', weights_only=False)
                if saved['completed_total'] != 300000 or saved['binding'] != read(path.parent / 'contract.json'):
                    raise ValueError('Model payload differs from final fit')
                if receipt['torch_version'] != torch.__version__ or receipt['cuda_version'] != torch.version.cuda:
                    raise ValueError('Inference runtime changed')
                model = native.make_model(dimension).eval()
                model.load_state_dict(saved['model'])
                models[name] = model
                parents[name] = np.load(path / 'evaluation.f32.npy')
                folder = STUDY / 'maps' / name
                folder.mkdir(parents=True, exist_ok=False)
                points = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+',
                    dtype=np.float32, shape=(2005000, dimension))
                points[:] = np.nan
                points[:250000], points[2000000:] = parents[name][:250000], parents[name][250000:]
                arrays[name] = points
                specs[name] = {'arm': arm, 'dimension': dimension, 'fit_receipt_sha256': sha256(path / 'complete.json'),
                    'model_sha256': receipt['files']['model.pt'], 'parent_coordinates_sha256': receipt['files']['evaluation.f32.npy']}
        with torch.inference_mode():
            for begin in range(250000, len(refs), 16384):
                guard(started, cap)
                end = min(begin+16384, len(refs))
                inputs = normalized(source[refs[begin:end]]).astype(np.float16).astype(np.float32)
                device = torch.from_numpy(inputs).cuda()
                for name, model in models.items():
                    values = model(device).cpu().numpy()
                    if not np.isfinite(values).all():
                        raise ValueError('Nonfinite inference')
                    arrays[name][begin:end] = values
                lease.check()
                write_json(STUDY / 'projection-progress.json', {'status': 'projecting', 'pid': os.getpid(),
                    'added_rows': end-250000, 'total_added_rows': 1750000,
                    'seconds': time.monotonic()-started, 'updated_utc': now()})
            rows = np.array([250000, 250001, 1111111, 1999999])
            inputs = normalized(source[refs[rows]]).astype(np.float16).astype(np.float32)
            device = torch.from_numpy(inputs).cuda()
            for name, model in models.items():
                small = model(device).cpu().numpy()
                expected = arrays[name][rows]
                np.testing.assert_allclose(small, expected, atol=1e-5, rtol=1e-5)
                witnesses[name] = {'status': 'passed', 'reference_indices': rows.tolist(),
                    'max_absolute_difference': float(np.max(np.abs(small-expected))), 'rtol': 1e-5, 'atol': 1e-5}
        guard(started, cap)
        lease.check(force=True)
    outputs = {}
    for name, points in arrays.items():
        np.testing.assert_array_equal(points[:250000], parents[name][:250000])
        np.testing.assert_array_equal(points[2000000:], parents[name][250000:])
        if not np.isfinite(points).all():
            raise ValueError('Incomplete map')
        points.flush()
        folder = STUDY / 'maps' / name
        write_json(folder / 'complete.json', {'status': 'complete', **specs[name],
            'study_contract_sha256': sha256(STUDY / 'contract.json'),
            'panel_contract_sha256': sha256(PANEL / 'contract.json'),
            'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'),
            'references': 2000000, 'queries': 5000, 'original_prefix_and_queries_byte_exact': True,
            'batch_shape_witnesses': witnesses[name], 'code_sha256': sha256(Path(__file__)),
            'final_test_queries_used': False})
        outputs[name] = sha256(folder / 'complete.json')
    guard(started, cap)
    write_json(STUDY / 'projection-complete.json', {'status': 'complete', 'completed_utc': now(),
        'map_receipt_sha256': outputs, 'input_admission_sha256': sha256(STUDY / 'input-admission.json'),
        'seconds': time.monotonic()-started, 'peak_device_bytes': lease.peak_bytes,
        'final_test_queries_used': False})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Projection stopped; partial outputs retained')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        run()
    except Exception as exc:
        write_json(STUDY / 'projection-error.json', {'status': 'failed', 'error': repr(exc), 'updated_utc': now()})
        raise
