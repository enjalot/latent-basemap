"""Cross-score original/transformed maps against both neighbor tasks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from projection import project, wrapper_single
from score_math import map_recall, audit, BUDGETS
from inference import bootstrap, intervals


def truth(root, prefix=''):
    receipt = read(root/'complete.json')
    result = []
    for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
        path = root/(prefix+filename)
        assert sha(path) == receipt['files'][path.name]
        result.append(np.load(path))
    return result


def one(name, dimension, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, dimension, Path(out))


def inner(name, dimension, out):
    tick = time.monotonic()
    key = f'{name}-{dimension}d'
    folder = out/key
    folder.mkdir()
    intent = read(H/'metric-map-intent-v1.json')
    baseline = H/'static-evaluation-v2'/key
    br = read(baseline/'complete.json')
    for filename in ['whole250-projected.f32.npy', 'whole250-recall.f64.npy', 'query-boundary.bool.npy']:
        assert sha(baseline/filename) == br['files'][filename]
    original_points = np.load(baseline/'whole250-projected.f32.npy')
    original_scores = np.load(baseline/'whole250-recall.f64.npy')
    assert br['source_search_receipt_sha256'] == sha(H/'source-search-v1'/name/'complete.json')
    old_truth = truth(H/'source-search-v1'/name)
    nref = 262144
    records, differences = {}, []
    for arm in intent['arms']:
        guard()
        dest = folder/arm
        dest.mkdir()
        source = H/'metric-source-v1'/name/arm
        sr = read(source/'complete.json')
        assert sr['original_truth_receipt_sha256'] == sha(H/'source-search-v1'/name/'complete.json')
        assert sr['role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
        for filename in ['nearest-support.i32.npy', 'support-cosine.f64.npy']:
            assert sha(source/filename) == sr['files'][filename]
        nn = np.load(source/'nearest-support.i32.npy')
        cos = np.load(source/'support-cosine.f64.npy')
        fits = H/'metric-maps-v1'/key/arm
        fr = read(fits/'complete.json')
        assert sha(fits/'whole250.f32.npy') == fr['files']['whole250.f32.npy']
        coordinate = np.load(fits/'whole250.f32.npy')
        canary = project(coordinate, nn[-8:], cos[-8:], batch=8, parallel=True)
        np.testing.assert_array_equal(canary, project(coordinate, nn[-8:], cos[-8:], batch=4, parallel=False))
        np.testing.assert_array_equal(canary[:1], wrapper_single(coordinate, nn[-8:-7], cos[-8:-7]))
        start = time.monotonic()
        def progress(done, total):
            write(folder/'progress.json', {'status': 'metric_projection', 'utc': now(), 'arm': arm, 'rows': done, 'total': total})
        points = project(coordinate, nn, cos, batch=256, parallel=True, progress=progress)
        projection_seconds = time.monotonic()-start
        np.save(dest/'projected.f32.npy', points)
        new_truth = truth(source, prefix='transformed-')
        scores, checks = {}, {}
        configurations = [('new_map_original_truth', points, old_truth),
                          ('new_map_transformed_truth', points, new_truth),
                          ('original_map_transformed_truth', original_points, new_truth)]
        for label, coordinate0, truth0 in configurations:
            values, diag = map_recall(coordinate0[:nref], coordinate0[nref:], *truth0, workers=2)
            witness = audit(coordinate0[:nref], coordinate0[nref:], *truth0, values)
            np.save(dest/f'{label}-recall.f64.npy', values)
            scores[label] = values
            checks[label] = {'ties': diag, 'full_distance_witnesses': witness}
        differences.append(scores['new_map_original_truth']-original_scores)
        records[arm] = {'means': {'original_map_original_truth': original_scores.mean(0).tolist(),
                                  **{label: values.mean(0).tolist() for label, values in scores.items()}},
                        'checks': checks, 'projection_seconds': projection_seconds,
                        'actual_eight_query_serial_parallel_batch_exact': True, 'public_single_query_exact': True,
                        'source_receipt_sha256': sha(source/'complete.json'), 'fit_receipt_sha256': sha(fits/'complete.json'),
                        'original_truth_shared_mass': sr['mean_original_truth_shared_mass'],
                        'files': {p.name: sha(p) for p in dest.glob('*.npy')}}
        write(dest/'complete.json', {'status': 'complete', 'utc': now(), **records[arm]})
    delta = np.concatenate(differences, axis=1)
    assert delta.shape == (2048, 8)
    family = np.load(H/'evaluation-panels-v1'/name/'query-family.npy')
    assert len(np.unique(family)) == len(delta)
    replicates, qualified = bootstrap(delta, 202610181620)
    np.save(folder/'original-truth-paired-bootstrap.f64.npy', replicates)
    ci = intervals(replicates, 8)
    columns = [{'arm': arm, 'budget': b} for arm in intent['arms'] for b in BUDGETS]
    for i, column in enumerate(columns):
        column.update(delta=float(delta[:, i].mean()), conditional_family_adjusted95_interval=ci[i].tolist())
    axes = read(H/'cohorts-v1'/name/'labels.json')
    boundary = np.load(baseline/'query-boundary.bool.npy')
    axes['original_source_boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
    cohorts = {}
    for axis, labels in axes.items():
        labels = np.asarray(labels)
        groups = {}
        eligible = []
        for label in np.unique(labels):
            mask = labels == label
            means = delta[mask].mean(0)
            groups[str(label)] = {'queries': int(mask.sum()), 'eligible': bool(mask.sum() >= 40),
                                  'original_truth_delta_means': means.tolist()}
            if mask.sum() >= 40:
                eligible.append(means)
        cohorts[axis] = {'groups': groups,
                        'equal_eligible_group_macro': np.mean(eligible, axis=0).tolist() if eligible else None,
                        'worst_eligible_group_delta': np.min(eligible, axis=0).tolist() if eligible else None}
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
              'arms': records, 'original_truth_primary_contrasts': columns, 'cohorts': cohorts,
              'bootstrap': {**qualified, 'family_size': 8, 'conditional_on': 'one fitted support and reference population'},
              'original_map_receipt_sha256': sha(baseline/'complete.json'),
              'source_roles_sha256': sha(H/'evaluation-panels-v1'/name/'complete.json'),
              'seconds': time.monotonic()-tick,
              'scope': 'Fixed cross-dataset metric intervention. Original-source fidelity is primary; '
                       'transformed-source scores diagnose task changes. Cohort means are descriptive, not noninferiority.'}
    write(folder/'complete.json', result)
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'metric-map-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in [2, 3]]
        for future in as_completed(futures):
            result = future.result()
            records.append({'name': result['name'], 'dimension': result['dimension'],
                'receipt_sha256': sha(out/f"{result['name']}-{result['dimension']}d"/'complete.json')})
            write(out/'progress.json', {'status': 'metric_comparisons', 'utc': now(), 'complete': len(records), 'total': 16})
            print({'complete': result['name'], 'dimension': result['dimension']}, flush=True)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
