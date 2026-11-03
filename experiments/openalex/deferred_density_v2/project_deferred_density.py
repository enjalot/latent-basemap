"""Project only the added1.75M references for four original trained heads."""
import os
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import signal
import time
import numpy as np
from deferred_density_common import (C, STUDY, ROOT, PANEL, FROZEN, read, now, guard,
    qualify, sha256, write_json, load_panel, source_store, normalized, GpuLease)


def run():
    started = time.monotonic()
    plan = qualify()
    deadline = read(STUDY/'window.json')['projection_deadline_timestamp']
    contract, refs, queries = load_panel()
    if len(refs) != 2000000 or len(queries) != 5000:
        raise ValueError('Unexpected panel')
    if any((PANEL/'maps'/name).exists() for name in plan['endpoints']):
        raise FileExistsError('Existing scientific output')
    import torch
    import native
    from score_validation import load_endpoint
    source = source_store()
    arrays, original, models, witness = {}, {}, {}, {}
    for endpoint, info in plan['endpoints'].items():
        folder = PANEL/'maps'/endpoint
        folder.mkdir()
        points, binding = load_endpoint(ROOT, endpoint)
        if binding != info['old_projection_binding']:
            raise ValueError('Changed original projection')
        original[endpoint] = points
        arrays[endpoint] = np.lib.format.open_memmap(folder/'coordinates.f32.npy', mode='w+',
            dtype=np.float32, shape=(2005000, info['dimension']))
        arrays[endpoint][:] = np.nan
        arrays[endpoint][:250000] = points[:250000]
        arrays[endpoint][2000000:] = points[250000:]
    guard(deadline)
    with GpuLease('openalex-deferred-4m12m-density', ROOT) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        for endpoint, info in plan['endpoints'].items():
            model = native.make_model(info['dimension']).eval()
            model.load_state_dict(torch.load(info['model'], map_location='cpu', weights_only=False)['model'])
            models[endpoint] = model
        with torch.inference_mode():
            for begin in range(250000, 2000000, 16384):
                guard(deadline)
                end = min(begin+16384, 2000000)
                inputs = torch.from_numpy(normalized(source[refs[begin:end]]).astype(np.float16).astype(np.float32)).cuda()
                for endpoint, model in models.items():
                    arrays[endpoint][begin:end] = model(inputs).cpu().numpy()
                lease.check()
                write_json(STUDY/'projection-progress.json', {'status': 'projecting', 'added_rows': end-250000,
                    'pid': os.getpid(), 'seconds': time.monotonic()-started, 'updated_utc': now()})
            witness_rows = np.array([0, 271, 249999, 250000, 1000000, 1999999, 2000000, 2004999])
            store_rows = np.concatenate([refs, queries])[witness_rows]
            batch = torch.from_numpy(normalized(source[store_rows]).astype(np.float16).astype(np.float32)).cuda()
            for endpoint, model in models.items():
                expected = model(batch).cpu().numpy()
                saved = arrays[endpoint][witness_rows]
                np.testing.assert_allclose(saved, expected, rtol=1e-5, atol=1e-5)
                witness[endpoint] = {'rows': witness_rows.tolist(), 'max_abs_error': float(np.max(abs(saved-expected)))}
        lease.check(force=True)
        peak = lease.peak_bytes
    for endpoint, info in plan['endpoints'].items():
        array = arrays[endpoint]
        array.flush()
        if not np.isfinite(array).all():
            raise ValueError('Incomplete projected references')
        np.testing.assert_array_equal(array[:250000], original[endpoint][:250000])
        np.testing.assert_array_equal(array[2000000:], original[endpoint][250000:])
        folder = PANEL/'maps'/endpoint
        write_json(folder/'complete.json', {'status': 'complete', 'endpoint': endpoint,
            'dimension': info['dimension'], 'references': 2000000, 'queries': 5000,
            'panel_contract_sha256': sha256(PANEL/'contract.json'),
            'deferred_execution_contract_sha256': sha256(STUDY/'contract.json'),
            'coordinate_sha256': sha256(folder/'coordinates.f32.npy'), 'model_sha256': info['model_sha256'],
            'fit_receipt_sha256': info['fit_receipt_sha256'], 'projection_witnesses': witness[endpoint],
            'old_projection_binding': info['old_projection_binding'],
            'original_reference_and_query_coordinates_reproduced_exactly': True,
            'final_test_queries_used': False})
    write_json(STUDY/'projection-complete.json', {'status': 'complete', 'seconds': time.monotonic()-started,
        'completed_utc': now(), 'peak_device_bytes': peak, 'endpoint_receipt_sha256': {
            endpoint: sha256(PANEL/'maps'/endpoint/'complete.json') for endpoint in plan['endpoints']},
        'final_test_queries_used': False})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('Projection interrupted; partial output retained')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        run()
    except BaseException as exc:
        if not (STUDY/'projection-error.json').exists():
            write_json(STUDY/'projection-error.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
