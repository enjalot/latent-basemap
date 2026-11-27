"""Bounded production wrapper around the separately qualified attraction step.

Existing attempts are never restarted here. Interrupted rolling checkpoints
are retained for a separately recorded continuation decision.
"""
import argparse
import json
import os
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import signal
import time

import numpy as np
import torch

from affinity_study_common import (C, ROOT, STUDY, CUDA_STUDY, read, now, checked,
    sha256, write_json, qualified_code, qualified_inputs, qualified_admission,
    case_name, cases, row_roles, original_projection, resource_check)
from affinity_study_inference import infer_rows
from affinity_training_state import TrainingState
from gpu import GpuLease
from train import normalized, save_checkpoint
import native


def run(dimension, width, weighted):
    process_start = time.monotonic()
    plan = qualified_code()
    if (dimension, width, weighted) not in cases():
        raise ValueError('Unregistered positive law or dimension')
    window = qualified_admission(plan)
    deadline = window['fit_deadline_timestamp']
    resource_check(deadline)
    qualified_inputs(plan, lambda: resource_check(deadline))
    ids, evaluation_ids = row_roles()
    parent = C / f'dose/constant-{dimension}d/u0200000'
    parent_receipt = read(parent/'complete.json')
    checked(parent/'complete.json', plan['parents'][str(dimension)]['receipt_sha256'])
    checked(parent/'checkpoint.pt', plan['parents'][str(dimension)]['checkpoint_sha256'])
    if parent_receipt['torch_version'] != torch.__version__ or parent_receipt['cuda_version'] != torch.version.cuda:
        raise ValueError('Changed parent training runtime')
    binding = {'dimension': dimension, 'width': width, 'weighted': weighted, 'recipe': plan['recipe'],
        'scope': 'production_attraction_study', 'training_rows': 2000000,
        'parent_total_updates': 200000, 'maximum_total_updates': 300000,
        'parent_checkpoint_sha256': sha256(parent/'checkpoint.pt'),
        'study_contract_sha256': sha256(STUDY/'contract.json'),
        'execution_sha256': sha256(STUDY/'execution.json'),
        'window_sha256': sha256(STUDY/'window.json'),
        'cuda_qualification_sha256': sha256(CUDA_STUDY/'complete.json'),
        'worker_sha256': sha256(Path(__file__)),
        'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
        'positive_slots': 1638, 'batch_size': 16384,
        'noise': 'uniform_self_allowed' if plan['recipe'] == 'native' else 'uniform_ordered_nonself',
        'positive_sampling': 'uniform_sources_commonFP64draws_common300graph',
        'original_parent_recipe': native.CONFIG}
    out = STUDY/'fits'/case_name(dimension, width, weighted)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'contract.json', binding)
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    requested = False
    def stop(*unused):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    state = None
    cumulative_fit_seconds = 0.
    cumulative_checkpoint_seconds = 0.
    last_resource = 0.
    last_progress = time.monotonic()
    checkpoint = out/'checkpoint.pt'
    with GpuLease(f'openalex-attraction-{out.name}', ROOT) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        def check():
            nonlocal last_resource
            if requested:
                raise InterruptedError('Attraction worker stop requested')
            if time.time() >= deadline:
                raise TimeoutError('Original attraction fit window expired')
            if time.monotonic()-last_resource >= 2:
                resource_check(deadline)
                lease.check()
                last_resource = time.monotonic()
        def save():
            nonlocal cumulative_checkpoint_seconds
            start = time.monotonic()
            saved = state.snapshot()
            saved['cumulative_fit_seconds'] = cumulative_fit_seconds
            saved['cumulative_checkpoint_seconds_before_this_save'] = cumulative_checkpoint_seconds
            save_checkpoint(checkpoint, saved)
            cumulative_checkpoint_seconds += time.monotonic()-start
            return saved
        try:
            vectors = torch.empty((2000000, 768), dtype=torch.float16, device='cuda')
            for begin in range(0, len(ids), 32768):
                check()
                end = min(begin+32768, len(ids))
                vectors[begin:end] = torch.from_numpy(normalized(source[ids[begin:end]])).cuda()
            neighbors = torch.from_numpy(np.array(np.load(C/'large-tsne-2m-v1/graph/neighbors.u32.npy', mmap_mode='r'),
                                                 dtype=np.int32)).cuda()
            cdf = torch.from_numpy(np.array(np.load(C/'affinity-sampler-prep-v2/conditional-cdf.f64.npy', mmap_mode='r'),
                                           copy=True)).cuda()
            if neighbors.shape != (2000000, 300) or cdf.shape != neighbors.shape or cdf.dtype != torch.float64:
                raise ValueError('Changed resident graph or probability representation')
            parent_state = torch.load(parent/'checkpoint.pt', map_location='cpu', weights_only=False)
            state = TrainingState(parent_state, binding)
            del parent_state
            resident_bytes = sum(x.numel()*x.element_size() for x in [vectors, neighbors, cdf])
            if resident_bytes != 10272000000:
                raise ValueError('Unexpected resident training tensors')
            for target in plan['milestones_total_updates']:
                segment_start_updates = state.completed
                segment_fit_start = cumulative_fit_seconds
                while state.completed < target:
                    # Preserve the qualified successful-update loop and identical RNG cadence.
                    count = min(100, target-state.completed, 5000-state.completed % 5000)
                    began = time.monotonic()
                    try:
                        stats = state.advance(vectors, neighbors, cdf, count, check)
                    finally:
                        cumulative_fit_seconds += time.monotonic()-began
                    if state.completed % 5000 == 0:
                        save()
                    if time.monotonic()-last_progress >= 15:
                        progress = {'status': 'training', 'pid': os.getpid(), 'updated_utc': now(),
                            'completed_total': state.completed, 'target': target,
                            'successful_updates_from_parent': state.completed-200000,
                            'cumulative_fit_seconds': cumulative_fit_seconds,
                            'updates_per_second': (state.completed-200000)/cumulative_fit_seconds,
                            'overflow_retries_total': state.overflows, 'beta': float(state.beta.detach()), **stats}
                        write_json(out/'progress.json', progress)
                        with (out/'trace.jsonl').open('a') as stream:
                            stream.write(json.dumps(progress)+'\n')
                        print(json.dumps(progress), flush=True)
                        last_progress = time.monotonic()
                saved = save()
                snapshot = out/f'u{target:07d}'
                snapshot.mkdir(exist_ok=False)
                os.link(checkpoint, snapshot/'checkpoint.pt')
                save_checkpoint(snapshot/'model.pt', {'binding': binding, 'completed_total': target,
                    'model': saved['model'], 'beta': saved['beta']})
                del saved
                check()
                projection_start = time.monotonic()
                points = infer_rows(state.model, source, evaluation_ids, check)
                witnesses = np.array([0, 271, 249999, 250000, 1999999, 2000000, 2000271, 2004999])
                replay = infer_rows(state.model, source, evaluation_ids[witnesses], check, batch_size=3)
                np.testing.assert_allclose(points[witnesses], replay, rtol=1e-5, atol=1e-5)
                np.save(snapshot/'evaluation-density.f32.npy', points)
                np.save(snapshot/'evaluation.f32.npy', original_projection(points))
                projection_seconds = time.monotonic()-projection_start
                lease.check(force=True)
                result = {**binding, 'status': 'complete', 'completed_total': state.completed,
                    'segment_start_updates': segment_start_updates,
                    'segment_successful_updates': target-segment_start_updates,
                    'segment_fit_seconds': cumulative_fit_seconds-segment_fit_start,
                    'cumulative_fit_seconds': cumulative_fit_seconds,
                    'cumulative_checkpoint_seconds': cumulative_checkpoint_seconds,
                    'projection_seconds': projection_seconds,
                    'elapsed_seconds_this_process': time.monotonic()-process_start,
                    'overflow_retries_total': state.overflows, 'beta': float(state.beta.detach()),
                    'positive_pair_draws_from_parent': (target-200000)*1638,
                    'noise_pair_draws_from_parent': (target-200000)*14746,
                    'resident_training_tensor_bytes': resident_bytes, 'peak_device_bytes': lease.peak_bytes,
                    'projection_witness_rows': witnesses.tolist(),
                    'projection_witness_max_absolute_error': float(np.max(abs(points[witnesses]-replay))),
                    'evaluation_row_order': 'fixed2Mreferences_then5Kdevelopmentqueries',
                    'panel_contract_sha256': sha256(C/'density-2m-v1/contract.json'),
                    'final_test_queries_used': False, 'completed_utc': now(),
                    'files': {p.name: sha256(p) for p in snapshot.iterdir() if p.suffix in ['.pt', '.npy']}}
                write_json(snapshot/'complete.json', result)
                write_json(out/'progress.json', {'status': 'milestone_complete', 'pid': os.getpid(),
                    'completed_total': target, 'updated_utc': now(), 'receipt': str(snapshot/'complete.json')})
                del points, replay
        except BaseException as exc:
            checkpoint_error = None
            if state is not None:
                try:
                    save()
                except BaseException as failure:
                    checkpoint_error = repr(failure)
            write_json(out/'error.json', {'status': 'incomplete', 'error': repr(exc),
                'checkpoint_error': checkpoint_error, 'completed_total': state.completed if state else None,
                'updated_utc': now(), 'pid': os.getpid(), 'automatic_resume': False})
            raise
    write_json(out/'complete.json', {'status': 'complete', 'completed_utc': now(),
        'completed_total': 300000, 'elapsed_seconds': time.monotonic()-process_start,
        'milestone_receipts_sha256': {str(t): sha256(out/f'u{t:07d}/complete.json') for t in [250000, 300000]},
        'final_test_queries_used': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    parser.add_argument('--width', type=int, choices=[15, 300], required=True)
    parser.add_argument('--weighted', action='store_true')
    args = parser.parse_args()
    run(args.dimension, args.width, args.weighted)
