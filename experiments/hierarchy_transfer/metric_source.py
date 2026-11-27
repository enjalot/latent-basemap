"""Training-only metric interventions, retaining original-source truth as primary."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from gpu import Lease
from profiles import nearest, metrics, spectrum
from source_search import normalized, support_neighbors, source_truth


def parameters(x):
    unit = normalized(x)
    mean = unit.mean(0)
    centered = unit-mean
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.)
    ridge = .1*float(eigenvalues.mean())
    assert ridge > 0
    weights = (eigenvalues+ridge)**(-.25)
    matrix = (eigenvectors*weights) @ eigenvectors.T
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12, rtol=0)
    # A translation-only control must preserve Euclidean distances.
    a = np.arange(128)
    b = (a*499+7919) % len(unit)
    before = np.sum((unit[a]-unit[b])**2, axis=1)
    after = np.sum((centered[a]-centered[b])**2, axis=1)
    error = float(np.max(abs(before-after)))
    assert error < 1e-12
    return mean, matrix, eigenvalues, eigenvectors, weights, ridge, error


def apply(raw, mean, matrix):
    result = np.empty(raw.shape, np.float32)
    for begin in range(0, len(raw), 8192):
        guard()
        block = normalized(raw[begin:begin+8192])-mean
        if matrix is not None:
            block = block @ matrix
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        assert np.isfinite(block).all() and np.all(norms > 1e-12)
        result[begin:begin+len(block)] = block/norms
    return result


def truth_overlap(old, new):
    old_ip, old_ids, old_mass = old
    new_ip, new_ids, new_mass = new
    assert len(old_ip) == len(new_ip)
    result = np.empty(len(old_ip)-1)
    for q in range(len(result)):
        alo, ahi = old_ip[q:q+2]
        blo, bhi = new_ip[q:q+2]
        _, a, b = np.intersect1d(old_ids[alo:ahi], new_ids[blo:bhi], return_indices=True)
        result[q] = np.minimum(old_mass[alo:ahi][a], new_mass[blo:bhi][b]).sum()/15
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'metric-source-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with threadpool_limits(limits=2):
        for name in intent['panels']:
            guard()
            training = H/'training-panels-v1'/name
            roles = H/'evaluation-panels-v1'/name
            tr, rr = read(training/'complete.json'), read(roles/'complete.json')
            assert sha(training/'vectors.f32.npy') == tr['files']['vectors.f32.npy']
            for filename in ['reference-vectors.f32.npy', 'query-vectors.f32.npy']:
                assert sha(roles/filename) == rr['files'][filename]
            raw_training = np.array(np.load(training/'vectors.f32.npy', mmap_mode='r')[:65536])
            raw_reference = np.load(roles/'reference-vectors.f32.npy')
            raw_query = np.load(roles/'query-vectors.f32.npy')
            mean, white, eigenvalues, eigenvectors, weights, ridge, invariant_error = parameters(raw_training)
            parent = out/name
            parent.mkdir()
            for filename, array in [('mean.f64.npy', mean), ('partial-whitening.f64.npy', white),
                                    ('original-covariance-eigenvalues.f64.npy', eigenvalues)]:
                np.save(parent/filename, array)
            oldroot = H/'source-search-v1'/name
            oldreceipt = read(oldroot/'complete.json')
            oldtruth = []
            for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
                assert sha(oldroot/filename) == oldreceipt['files'][filename]
                oldtruth.append(np.load(oldroot/filename))
            write(parent/'transform.json', {'status': 'complete', 'utc': now(), 'fit_rows': 65536,
                  'training_only': True, 'ridge': ridge, 'matrix_eigenvalue_quantiles': np.quantile(weights, [0, .5, 1]).tolist(),
                  'translation_invariance_max_squared_distance_error': invariant_error,
                  'training_receipt_sha256': sha(training/'complete.json'),
                  'files': {p.name: sha(p) for p in parent.glob('*.npy')}})
            for arm in intent['arms']:
                start = time.monotonic()
                folder = parent/arm
                folder.mkdir()
                matrix = None if arm == 'center-renorm' else white
                x = apply(raw_training, mean, matrix)
                ref = apply(raw_reference, mean, matrix)
                query = apply(raw_query, mean, matrix)
                # Independent eigenbasis forward path on actual heldout inputs.
                chosen = np.unique(np.linspace(0, len(query)-1, 32).astype(int))
                witness = normalized(raw_query[chosen])-mean
                if matrix is not None:
                    witness = ((witness @ eigenvectors)*weights) @ eigenvectors.T
                witness /= np.linalg.norm(witness, axis=1, keepdims=True)
                error = float(np.max(abs(query[chosen].astype(float)-witness)))
                assert error < 6e-8
                np.save(folder/'training-vectors.f32.npy', x)
                with Lease('hierarchy-transfer-metric-source') as lease:
                    torch.cuda.set_per_process_memory_fraction(.8)
                    nn, cos, graph_check = nearest(x, 50, lease, folder)
                    nn_support, cos_support, neighbor_check = support_neighbors(x, np.concatenate([ref, query]), lease, folder)
                    truth_ids, truth_weights, truth_ip, truth_check = source_truth(ref, query, lease)
                geometry, _ = metrics(x, nn, cos)
                spec, ev = spectrum(x)
                shared = truth_overlap(oldtruth, [truth_ip, truth_ids, truth_weights])
                arrays = [('neighbors.i32.npy', nn), ('cosine.f64.npy', cos),
                          ('nearest-support.i32.npy', nn_support), ('support-cosine.f64.npy', cos_support),
                          ('transformed-truth-indptr.i64.npy', truth_ip), ('transformed-truth-indices.i32.npy', truth_ids),
                          ('transformed-truth-weights.f64.npy', truth_weights),
                          ('original-truth-overlap.f64.npy', shared), ('covariance-eigenvalues.f64.npy', ev)]
                for filename, array in arrays:
                    np.save(folder/filename, array)
                r = {'status': 'complete', 'utc': now(), 'name': name, 'arm': arm,
                     'training_rows': 65536, 'reference_rows': len(ref), 'query_rows': len(query),
                     'spectrum': spec, **geometry, 'graph_qualification': graph_check,
                     'support_neighbor_qualification': neighbor_check, 'transformed_truth_qualification': truth_check,
                     'forward_check': {'actual_query_witnesses': len(chosen), 'max_error': error,
                                       'oracle': 'FP64 centered input, independent eigenbasis multiplication, normalize'},
                     'mean_original_truth_shared_mass': float(shared.mean()),
                     'original_truth_overlap_quantiles': np.quantile(shared, [0, .1, .5, .9, 1]).tolist(),
                     'original_truth_receipt_sha256': sha(oldroot/'complete.json'),
                     'transform_receipt_sha256': sha(parent/'transform.json'),
                     'role_receipt_sha256': sha(roles/'complete.json'),
                     'seconds': time.monotonic()-start,
                     'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                     'map_quality_scored': False,
                     'scope': 'Metric intervention changes neighbor task. Future map comparisons use ORIGINAL source truth '
                              'as primary and transformed truth as a separate diagnostic. No isotropy-implies-quality claim.'}
                write(folder/'complete.json', r)
                records.append({'name': name, 'arm': arm, 'receipt_sha256': sha(folder/'complete.json')})
                write(out/'progress.json', {'status': 'metric_interventions', 'utc': now(), 'complete': len(records), 'total': 16})
                print({'complete': name, 'arm': arm, 'seconds': r['seconds']}, flush=True)
                del x, ref, query, nn, cos, nn_support, cos_support
            del raw_training, raw_reference, raw_query
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'cases': records, 'map_quality_scored': False})


if __name__ == '__main__':
    run()
