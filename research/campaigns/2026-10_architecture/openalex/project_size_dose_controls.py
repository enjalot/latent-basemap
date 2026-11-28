"""Add dense-panel references for immutable 2M 100K/200K controls."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import torch
from size_dose_common import *
from size_dose_gpu import setup, project_with_witness
from gpu import GpuLease
import native


def run():
    qualify(False); window = admitted(require_cuda=True)
    check = lambda: guard(window['fit_deadline_timestamp'], 48)
    qualify(True, window['fit_deadline_timestamp'])
    _, rows = row_roles(); source = np.load(SOURCE, mmap_mode='r')
    with GpuLease('openalex-matched-size-control-projections', ROOT) as lease:
        setup()
        def guarded():
            check(); lease.check()
        for d in [2, 3]:
            for dose in [100000, 200000]:
                fit, path = endpoint_paths(2, d, dose)
                path.parent.mkdir(parents=True, exist_ok=False)
                receipt = read(fit/'complete.json')
                checked(fit/'model.pt', receipt['files']['model.pt'])
                checked(fit/'evaluation.f32.npy', receipt['files']['evaluation.f32.npy'])
                exported = torch.load(fit/'model.pt', map_location='cpu', weights_only=False)
                model = native.make_model(d); model.load_state_dict(exported['model'])
                points, witness = project_with_witness(model, source, rows, guarded)
                old = np.load(fit/'evaluation.f32.npy')
                assert old.shape == (255000, d)
                # Rebatching the query tail can change the final few float32 bits.
                np.testing.assert_allclose(np.concatenate([points[:250000], points[2000000:]]), old,
                                           atol=1e-5, rtol=1e-5)
                points[:250000] = old[:250000]; points[2000000:] = old[250000:]
                np.save(path, points)
                write_json(path.parent/'complete.json', {'status': 'complete',
                    'contract_sha256': sha256(STUDY/'contract.json'), 'window_sha256': sha256(STUDY/'window.json'),
                    'model_sha256': receipt['files']['model.pt'], 'fit_receipt_sha256': sha256(fit/'complete.json'),
                    'coordinate_sha256': sha256(path), 'projection_witness': witness,
                    'old_reference_and_query_coordinates_copied_exactly': True,
                    'dimension': d, 'updates': dose, 'final_test_queries_used': False})
                del model, exported
                torch.cuda.empty_cache()
        lease.check(force=True)


if __name__ == '__main__':
    run()
