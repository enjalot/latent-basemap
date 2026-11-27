"""Supplement the native worker's unchanged255K output with the dense panel."""
import argparse
from dose_extension_common import *
from gpu import GpuLease


def run(dimension):
    plan = qualify(False)
    window = read(STUDY/'window.json')
    checked(STUDY/'contract.json', window['contract_sha256'])
    checked(STUDY/'decision.json', window['decision_sha256'])
    if not alive(window['controller']):
        raise RuntimeError('Admitted controller is not live')
    resource_check(window['fit_deadline_timestamp'])
    snapshot = branch(dimension)/'u0400000'; receipt = read(snapshot/'complete.json')
    assert receipt['completed_total'] == 400000 and receipt['segment_start_updates'] == 300000
    assert receipt['segment_successful_updates'] == 100000 and not receipt['final_test_queries_used']
    for name in ['model.pt', 'evaluation.f32.npy']:
        checked(snapshot/name, receipt['files'][name])
    _, rows = row_roles()
    destination = STUDY/'maps'/f'{dimension}d-400k'; destination.mkdir(parents=True, exist_ok=False)
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    original = np.load(snapshot/'evaluation.f32.npy')
    assert original.shape == (255000, dimension)
    points = np.lib.format.open_memmap(destination/'coordinates.f32.npy', mode='w+',
                                      dtype=np.float32, shape=(2005000, dimension))
    points[:250000] = original[:250000]; points[2000000:] = original[250000:]
    started = time.monotonic()
    with GpuLease(f'openalex-dose400k-density-{dimension}d', ROOT) as lease:
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        net = make_model(dimension).eval()
        net.load_state_dict(torch.load(snapshot/'model.pt', map_location='cpu', weights_only=False)['model'])
        with torch.inference_mode():
            for begin in range(250000, 2000000, 16384):
                resource_check(window['fit_deadline_timestamp']); lease.check()
                end = min(begin+16384, 2000000)
                inputs = normalized(source[rows[begin:end]]).astype(np.float32)
                points[begin:end] = net(torch.from_numpy(inputs).cuda()).cpu().numpy()
            indices = np.array([0, 271, 249999, 250000, 1000000, 1999999, 2000000, 2004999])
            inputs = normalized(source[rows[indices]]).astype(np.float32)
            witness = net(torch.from_numpy(inputs).cuda()).cpu().numpy()
        np.testing.assert_allclose(witness, points[indices], atol=1e-5, rtol=1e-5)
        assert np.isfinite(points).all(); points.flush(); lease.check(force=True)
    np.testing.assert_array_equal(points[:250000], original[:250000])
    np.testing.assert_array_equal(points[2000000:], original[250000:])
    write_json(destination/'complete.json', {'status': 'complete', 'dimension': dimension,
        'updates': 400000, 'fit_receipt_sha256': sha256(snapshot/'complete.json'),
        'model_sha256': receipt['files']['model.pt'], 'original_coordinates_sha256': receipt['files']['evaluation.f32.npy'],
        'coordinates_sha256': sha256(destination/'coordinates.f32.npy'),
        'study_contract_sha256': sha256(STUDY/'contract.json'),
        'window_sha256': sha256(STUDY/'window.json'), 'worker_sha256': sha256(Path(__file__)),
        'original_prefix_and_query_tail_byte_exact': True, 'witness_rows': indices.tolist(),
        'max_GPU_batch_shape_difference': float(np.max(abs(witness-points[indices]))),
        'seconds': time.monotonic()-started, 'peak_device_bytes': lease.peak_bytes,
        'completed_utc': now(), 'final_test_queries_used': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    run(parser.parse_args().dimension)
