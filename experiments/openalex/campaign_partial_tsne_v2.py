"""Refine new-point mode placements against fixed p100/750 t-SNE anchors."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import signal
import time
import numpy as np
import psutil
from scipy import sparse
from openTSNE import TSNEEmbedding, PartialTSNEEmbedding, OptimizationInterrupt, affinity
from threadpoolctl import threadpool_limits

from common import ROOT, disk_guard, sha256, write_json
from campaign_tsne import save_state

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def load_inputs(dimension):
    parent = CAMPAIGN / f'tsne/p100-{dimension}d-s0/i00750'
    fit = json.loads((parent / 'complete.json').read_text())
    mode = parent / 'mode30_tau005_nojitter'
    score = json.loads((mode / 'score.json').read_text())
    if fit['status'] != 'complete' or score['status'] != 'complete' or score['final_test_queries_used']:
        raise ValueError('Unqualified parent placement')
    if sha256(parent / 'anchors.f32.npy') != fit['coordinate_sha256']:
        raise ValueError('Changed anchor layout')
    if sha256(mode / 'evaluation.f32.npy') != score['binding']['coordinates_sha256']:
        raise ValueError('Changed mode initialization')
    lookup = ROOT / 'research/local-fidelity-v1/placement'
    search = json.loads((lookup / 'search-complete.json').read_text())
    for name, digest in search['files'].items():
        if sha256(lookup / name) != digest:
            raise ValueError('Changed shared anchor search')
    arrays = [np.load(parent / 'anchors.f32.npy'), np.load(mode / 'evaluation.f32.npy'),
        np.load(lookup / 'nearest.u32.npy'), np.load(lookup / 'cosine.f32.npy')]
    if arrays[0].shape != (291556, dimension) or arrays[1].shape != (255000, dimension):
        raise ValueError('Changed anchor/evaluation roles')
    return arrays, {'parent_fit_sha256': sha256(parent / 'complete.json'),
        'parent_mode_score_sha256': sha256(mode / 'score.json'),
        'anchor_search_sha256': sha256(lookup / 'search-complete.json')}


def fixed_reference(anchors, jobs=16):
    """Only coordinates participate in fixed-reference gradients; no anchor refit."""
    original = np.asarray(anchors, dtype=np.float64)
    shift = (original.max(axis=0) + original.min(axis=0)) / 2
    reference = TSNEEmbedding(original - shift,
        affinity.PrecomputedAffinities(sparse.csr_matrix((len(original), len(original))), normalize=False),
        negative_gradient_method='fft' if original.shape[1] == 2 else 'bh',
        theta=.5, dof=1, n_jobs=jobs, random_state=0)
    if original.shape[1] == 2:
        before = np.array(reference)
        reference.prepare_interpolation_grid()
        grid_shift = before[0] - reference[0]
        np.testing.assert_allclose(before - reference, np.broadcast_to(grid_shift, before.shape), atol=1e-12, rtol=0)
        shift += grid_shift
    np.testing.assert_allclose(reference + shift, original, atol=1e-12, rtol=0)
    return reference, shift


def probabilities(nearest, similarity, anchors, jobs=16):
    distance = np.maximum(0, 1 - np.asarray(similarity, dtype=np.float64))
    matrix = affinity.joint_probabilities_nn(np.asarray(nearest, dtype=np.int64), distance,
        [5], symmetrize=False, normalization='point-wise', n_reference_samples=anchors, n_jobs=jobs)
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1, atol=1e-12, rtol=0)
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError('Invalid conditional affinities')
    return matrix


def new_partial(initial, reference, shift, matrix, jobs=16):
    return PartialTSNEEmbedding(np.asarray(initial, dtype=np.float64) - shift, reference, matrix.copy(),
        negative_gradient_method='fft' if initial.shape[1] == 2 else 'bh',
        theta=.5, dof=1, n_jobs=jobs, learning_rate=.1, momentum=.8,
        max_grad_norm=.25, max_step_norm=None)


def pack_partial(partial):
    return {'coordinates': np.array(partial), 'reference': partial.reference_embedding,
        'affinities': partial.P, 'optimizer': partial.optimizer,
        'parameters': dict(partial.gradient_descent_params), 'kl_divergence': partial.kl_divergence}


def restore_partial(saved):
    partial = PartialTSNEEmbedding(saved['coordinates'], saved['reference'], saved['affinities'],
        optimizer=saved['optimizer'], **saved['parameters'])
    partial.kl_divergence = saved['kl_divergence']
    return partial


def optimize(partial, steps, **kwargs):
    return partial.optimize(steps, exaggeration=1.5, learning_rate=.1, momentum=.8,
        max_grad_norm=.25, max_step_norm=None, inplace=True, propagate_exception=True, **kwargs)


def pilot(dimension):
    started = time.monotonic()
    arrays, binding = load_inputs(dimension)
    anchors, initial, nearest, similarity = arrays
    # References only; no quality score or final queries are inspected in this gate.
    initial, nearest, similarity = initial[:256], nearest[:256], similarity[:256]
    with threadpool_limits(limits=2, user_api='blas'):
        reference, shift = fixed_reference(anchors, jobs=4)
        matrix = probabilities(nearest, similarity, len(anchors), jobs=4)
        original = np.array(reference)
        full = new_partial(initial, reference, shift, matrix, jobs=4)
        optimize(full, 50)
        split = []
        for a, b in [(0, 128), (128, 256)]:
            part = new_partial(initial[a:b], reference, shift, matrix[a:b], jobs=4)
            optimize(part, 50); split.append(np.array(part))
        reverse = new_partial(initial[::-1], reference, shift, matrix[::-1], jobs=4)
        optimize(reverse, 50)
        split = np.concatenate(split)
        np.testing.assert_allclose(full, split, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(full, reverse[::-1], atol=1e-10, rtol=1e-12)
        restored = restore_partial(pickle.loads(pickle.dumps(pack_partial(full))))
        optimize(full, 50); optimize(restored, 50)
        np.testing.assert_array_equal(full, restored)
        np.testing.assert_array_equal(full.optimizer.gains, restored.optimizer.gains)
        np.testing.assert_array_equal(full.optimizer.update, restored.optimizer.update)
        np.testing.assert_array_equal(reference, original)
        if not np.isfinite(full).all():
            raise ValueError('Nonfinite partial placement')
    result = {'status': 'passed', 'dimension': dimension, 'binding': binding,
        'worker_sha256': sha256(Path(__file__)), 'references_only': 256,
        'split_batch_max_absolute_difference': float(np.max(np.abs(split - reverse[::-1]))),
        'batch_and_order_tolerance': {'atol': 1e-10, 'rtol': 1e-12},
        'matched50_step_pickle_resume_coordinates_momentum_gains': 'exact',
        'reference_coordinates_unchanged': True, 'seconds': time.monotonic() - started,
        'final_test_queries_used': False, 'quality_scores_computed': False}
    write_json(CAMPAIGN / f'partial-tsne-pilot-{dimension}d.json', result)
    print(json.dumps(result), flush=True)


def run(dimension):
    plan = json.loads((CAMPAIGN / 'partial-tsne-contract.json').read_text())
    pilot_receipt = json.loads((CAMPAIGN / f'partial-tsne-pilot-{dimension}d.json').read_text())
    if pilot_receipt['status'] != 'passed' or pilot_receipt['worker_sha256'] != sha256(Path(__file__)):
        raise ValueError('Fixed-reference placement gate is not qualified')
    arrays, parent_binding = load_inputs(dimension)
    if parent_binding != pilot_receipt['binding']:
        raise ValueError('Parent changed after partial-placement gate')
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    out = CAMPAIGN / f'partial-tsne/p100-{dimension}d-s0-i00750'
    out.mkdir(parents=True, exist_ok=True)
    binding = {**parent_binding, 'dimension': dimension, 'type': 'partial_tsne',
        'perplexity': 5, 'source_neighbors': 30, 'learning_rate': .1, 'momentum': .8,
        'exaggeration': 1.5, 'early_exaggeration_iterations': 0,
        'max_grad_norm': .25, 'max_step_norm': None, 'initialization': 'unchanged mode30_tau005_nojitter',
        'negative_gradient_method': 'fft' if dimension == 2 else 'bh',
        'reference_behavior': 'anchors fixed; each new point ignores all other new points',
        'frame': 'center anchors and initial positions together; restore original translation on export',
        'range_limit': 'standard openTSNE interpolation-disc limit in2D; none in3D',
        'contract_sha256': sha256(CAMPAIGN / 'partial-tsne-contract.json'),
        'worker_sha256': sha256(Path(__file__)), 'final_test_queries_used': False}
    if (out / 'contract.json').exists() and json.loads((out / 'contract.json').read_text()) != binding:
        raise ValueError('Partial placement binding changed')
    write_json(out / 'contract.json', binding)
    requested = False
    def stop(*args):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    anchors, initial, nearest, similarity = arrays
    completed = 0
    checkpoint = out / 'state.pkl'
    with threadpool_limits(limits=4, user_api='blas'):
        if checkpoint.exists():
            saved = pickle.loads(checkpoint.read_bytes())
            if saved['binding'] != binding:
                raise ValueError('Partial checkpoint binding changed')
            partial, shift, completed = restore_partial(saved['partial_state']), saved['shift'], saved['completed_iterations']
        else:
            reference, shift = fixed_reference(anchors)
            matrix = probabilities(nearest, similarity, len(anchors))
            partial = new_partial(initial, reference, shift, matrix)
        fixed = np.array(partial.reference_embedding)
        while completed < 250:
            if requested or time.time() >= deadline:
                break
            def callback(iteration, error, points):
                write_json(out / 'progress.json', {'status': 'optimizing', 'iterations': completed + iteration,
                    'seconds_this_process': time.monotonic() - started, 'pid': os.getpid(),
                    'updated_utc': datetime.now(timezone.utc).isoformat()})
                disk_guard(ROOT)
                if psutil.virtual_memory().available < 16 * 2**30:
                    raise MemoryError('Host memory below16GiB floor')
                return requested or time.time() >= deadline
            try:
                optimize(partial, 50, callbacks=callback, callbacks_every_iters=10)
                completed += 50
            except OptimizationInterrupt:
                # The last full chunk remains the resumable state; do not mislabel partial updates.
                write_json(out / 'progress.json', {'status': 'interrupted', 'last_complete_iterations': completed})
                return
            np.testing.assert_array_equal(partial.reference_embedding, fixed)
            if not np.isfinite(partial).all():
                raise ValueError('Nonfinite partial coordinates')
            save_state(checkpoint, {'binding': binding, 'partial_state': pack_partial(partial), 'shift': shift, 'completed_iterations': completed})
            if completed in [50, 250]:
                snapshot = out / f'i{completed:05d}'
                snapshot.mkdir(exist_ok=False)
                points = np.asarray(partial + shift, dtype=np.float32)
                np.save(snapshot / 'evaluation.f32.npy', points)
                record = {**binding, 'status': 'complete', 'iterations': completed,
                    'coordinate_sha256': sha256(snapshot / 'evaluation.f32.npy'),
                    'seconds_this_process': time.monotonic() - started,
                    'reference_coordinates_unchanged': True, 'created_utc': datetime.now(timezone.utc).isoformat()}
                write_json(snapshot / 'complete.json', record)
                from campaign_score import evaluate
                evaluate(points, snapshot, {**binding, 'iterations': completed,
                    'coordinates_sha256': record['coordinate_sha256'],
                    'fit_receipt_sha256': sha256(snapshot / 'complete.json')})
    state = {'status': 'complete' if completed == 250 else 'checkpointed', 'completed_iterations': completed,
        'seconds_this_process': time.monotonic() - started, 'updated_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out / 'progress.json', state)
    if completed == 250:
        write_json(out / 'complete.json', {**binding, **state})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    (pilot if args.pilot else run)(args.dimension)
