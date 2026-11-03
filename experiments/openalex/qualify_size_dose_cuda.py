"""Full-resident 12M native restart/timing checks; all updates are discarded."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import gc
import time
import torch
from size_dose_common import *
from size_dose_state import TrainingState, digest
from size_dose_gpu import setup, load_training
from train import save_checkpoint
from gpu import GpuLease


def run():
    started = time.monotonic()
    plan = qualify(False); window = admitted()
    deadline = min(time.time()+plan['qualification_seconds'], window['fit_deadline_timestamp'])
    check = lambda: guard(deadline, 48)
    output = STUDY/'cuda-qualification'
    output.mkdir(exist_ok=False)
    qualify(True, deadline)
    records = []
    with GpuLease('openalex-matched-size-12m-qualification', ROOT) as lease:
        setup()
        source, vectors, neighbors, rows = load_training(lease, check)
        def guarded():
            check(); lease.check()
        for d in [2, 3]:
            saved = torch.load(parent(d)/'checkpoint.pt', map_location='cpu', weights_only=False)
            parent_hash = digest(saved)
            binding = {'dimension': d, 'scope': 'discarded_full12m_restart_qualification',
                       'contract_sha256': sha256(STUDY/'contract.json')}
            state = TrainingState(saved, binding)
            state.advance(vectors, neighbors, 128, guarded)
            continuous = state.snapshot()
            assert digest(saved) == parent_hash
            del state; gc.collect(); torch.cuda.empty_cache()
            state = TrainingState(saved, binding)
            state.advance(vectors, neighbors, 64, guarded)
            mid = state.snapshot(); mid_hash = digest(mid)
            path = output/f'{d}d-middle.pt'
            save_checkpoint(path, mid)
            del state; gc.collect(); torch.cuda.empty_cache()
            restored = torch.load(path, map_location='cpu', weights_only=False)
            assert digest(restored) == mid_hash
            state = TrainingState(restored, binding, own=True)
            state.advance(vectors, neighbors, 64, guarded)
            split = state.snapshot()
            assert digest(continuous) == digest(split)
            assert digest(saved) == parent_hash and digest(mid) == digest(restored) == mid_hash
            assert continuous['completed_total'] == split['completed_total'] == 90128
            del state, continuous, split, mid, restored; gc.collect(); torch.cuda.empty_cache()
            state = TrainingState(saved, binding)
            torch.cuda.synchronize(); before = time.monotonic()
            state.advance(vectors, neighbors, 1024, guarded)
            torch.cuda.synchronize(); elapsed = time.monotonic()-before
            assert digest(saved) == parent_hash
            record = {'dimension': d, 'continuous_and_serialized_restart_identical': True,
                'model_optimizer_scaler_private_and_global_RNG_exact': True,
                'caller_parent_and_middle_state_unchanged': True,
                'qualification_updates_discarded': 128+128+1024,
                'timed_updates': 1024, 'timing_seconds': elapsed, 'updates_per_second': 1024/elapsed,
                'middle_checkpoint_sha256': sha256(path)}
            records.append(record)
            del state, saved; gc.collect(); torch.cuda.empty_cache()
        lease.check(force=True)
    forecast = sum(210000/r['updates_per_second'] for r in records)
    write_json(STUDY/'cuda-qualification.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'window_sha256': sha256(STUDY/'window.json'),
        'worker_sha256': sha256(Path(__file__)), 'records': records,
        'forecast_training_seconds_both_heads': forecast,
        'forecast_with_20percent_and_600seconds': 1.2*forecast+600,
        'peak_device_bytes': lease.peak_bytes, 'seconds': time.monotonic()-started,
        'evaluation_coordinates_read': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    run()
