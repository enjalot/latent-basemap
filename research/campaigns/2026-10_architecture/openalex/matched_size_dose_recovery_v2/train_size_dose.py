"""One immutable milestone on the native 12M continuation trajectory."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import argparse
import signal
import time
import torch
from size_dose_common import *
from size_dose_state import TrainingState, digest
from size_dose_gpu import setup, load_training, project_with_witness
from train import save_checkpoint
from safe_gpu_lease import WaitingGpuLease
import native


def run(dimension, target):
    plan = qualify(False); window = admitted(require_cuda=True)
    deadline = window['fit_deadline_timestamp']
    check = lambda: guard(deadline, 48)
    qualify(True, deadline)
    assert dimension==3 and target==300000
    out = branch(dimension); out.mkdir(parents=True, exist_ok=True)
    destination = snapshot(dimension, target)
    if destination.exists():
        raise FileExistsError('Preserve completed or interrupted milestone')
    previous = 90000 if target == 100000 else DOSES[DOSES.index(target)-1]
    source_path = parent(dimension) if previous == 90000 else snapshot(dimension, previous)
    source_receipt = read(source_path/'complete.json')
    expected = (source_receipt['files']['checkpoint.pt']['sha256'] if previous == 90000
                else source_receipt['files']['checkpoint.pt'])
    checked(source_path/'checkpoint.pt', expected)
    binding = {'dimension': dimension, 'training_rows': 12000000, 'parent_total_updates': 90000,
        'maximum_total_updates': 300000, 'recipe': native.CONFIG,
        'continuation_parent_checkpoint_sha256': expected,
        'parent_checkpoint_sha256': read(parent(dimension)/'complete.json')['files']['checkpoint.pt']['sha256'],
        'study_contract_sha256': sha256(STUDY/'contract.json'),
        'window_sha256': sha256(STUDY/'window.json'),
        'cuda_qualification_sha256': sha256(STUDY/'cuda-qualification.json'),
        'worker_sha256': sha256(Path(__file__)), 'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda}
    if (out/'contract.json').exists():
        assert read(out/'contract.json') == binding
    else:
        write_json(out/'contract.json', binding)
    # A segment may only start once. Preserve any interrupted rolling checkpoint.
    segment = out/f'segment-{target}'
    segment.mkdir(exist_ok=False)
    requested = False
    def stop(*unused):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    with WaitingGpuLease(f'openalex-matched-size-recovery-{dimension}d-{target}', ROOT, deadline, STUDY/'gpu-admission.jsonl') as lease:
        setup()
        source, vectors, neighbors, rows = load_training(lease, check)
        saved = torch.load(source_path/'checkpoint.pt', map_location='cpu', weights_only=False)
        original_hash = digest(saved)
        state = exact_parent_state(saved, binding)
        assert state.completed == previous
        started = time.monotonic()
        checkpoint = segment/'checkpoint.pt'
        def guarded():
            check(); lease.check()
            if requested:
                raise InterruptedError('Checkpointed interruption')
        try:
            while state.completed < target:
                stats = state.advance(vectors, neighbors, min(100, target-state.completed), guarded)
                if state.completed % 5000 == 0:
                    save_checkpoint(checkpoint, state.snapshot())
                write_json(out/'progress.json', {'status': 'training', 'pid': os.getpid(),
                    'completed_total': state.completed, 'target': target, 'updated_utc': now(),
                    'segment_start': previous, 'seconds': time.monotonic()-started,
                    'updates_per_second': (state.completed-previous)/(time.monotonic()-started), **stats})
        except BaseException:
            save_checkpoint(checkpoint, state.snapshot())
            raise
        fit_seconds = time.monotonic()-started
        final = state.snapshot()
        assert digest(saved) == original_hash
        save_checkpoint(checkpoint, final)
        destination.mkdir(exist_ok=False)
        os.link(checkpoint, destination/'checkpoint.pt')
        save_checkpoint(destination/'model.pt', {'binding': binding, 'completed_total': state.completed,
                                                'model': final['model']})
        before = digest(state.snapshot())
        points, witness = project_with_witness(state.model, source, rows, guarded)
        assert before == digest(state.snapshot())
        assert points.shape == (2005000, dimension)
        np.save(destination/'coordinates.f32.npy', points)
        np.save(destination/'evaluation.f32.npy', np.concatenate([points[:250000], points[2000000:]]))
        lease.check(force=True)
    checked(source_path/'checkpoint.pt', expected)
    write_json(destination/'complete.json', {**binding, 'status': 'complete',
        'completed_total': target, 'segment_start_updates': previous,
        'fit_seconds': fit_seconds, 'peak_device_bytes': lease.peak_bytes,
        'projection_witness': witness, 'training_state_unchanged_by_projection': True,
        'completed_utc': now(), 'final_test_queries_used': False,
        'files': {p.name: sha256(p) for p in destination.iterdir() if p.suffix in ['.pt', '.npy']}})
    write_json(out/'progress.json', {'status': 'milestone_complete', 'completed_total': target,
                                    'receipt': str(destination/'complete.json'), 'updated_utc': now()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    parser.add_argument('--target', type=int, choices=DOSES, required=True)
    args = parser.parse_args(); run(args.dimension, args.target)
