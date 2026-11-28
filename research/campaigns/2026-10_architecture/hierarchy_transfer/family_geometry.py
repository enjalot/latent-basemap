"""Training-graph family repetition and common-population neighbor geometry."""
import csv
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha


def eligible(pair):
    return np.isfinite(pair).all(axis=1) & (pair[:, 0] > 1e-7) & (pair[:, 1] > pair[:, 0]+1e-9)


def mle(pair, mask):
    if not np.any(mask):
        return None
    ratio = np.log(pair[mask, 1]/pair[mask, 0])
    assert np.isfinite(ratio).all() and np.all(ratio > 0)
    return float(len(ratio)/ratio.sum())


def compute(neighbors, distances, family, check_guard=True):
    n, k = neighbors.shape
    assert distances.shape == (n, k) and len(family) == n and k >= 2
    assert neighbors.min() >= 0 and neighbors.max() < n
    assert np.isfinite(distances).all()
    assert np.all(np.diff(distances, axis=1) >= -1e-10)
    _, codes, counts = np.unique(family, return_inverse=True, return_counts=True)
    codes = codes.astype(np.int32)
    different_ids = np.full((n, 2), -1, np.int32)
    different_distances = np.full((n, 2), np.nan, np.float64)
    budgets = [x for x in [1, 2, 15, 50] if x <= k]
    same_count = np.empty((n, len(budgets)), np.uint8)
    different_count = np.empty(n, np.uint8)
    for begin in range(0, n, 4096):
        if check_guard:
            guard()
        end = min(n, begin+4096)
        same = codes[neighbors[begin:end]] == codes[begin:end, None]
        for j, budget in enumerate(budgets):
            same_count[begin:end, j] = same[:, :budget].sum(1)
        other = ~same
        different_count[begin:end] = other.sum(1)
        first = np.argmax(other, axis=1)
        second = np.argmax(other & (np.arange(k)[None, :] > first[:, None]), axis=1)
        positions = np.column_stack([first, second])
        enough = other.sum(1) >= 2
        selected_ids = np.take_along_axis(neighbors[begin:end], positions, axis=1)
        selected_distances = np.take_along_axis(distances[begin:end], positions, axis=1)
        different_ids[begin:end][enough] = selected_ids[enough]
        different_distances[begin:end][enough] = selected_distances[enough]
    witness = np.unique(np.linspace(0, n-1, min(n, 64)).astype(int))
    for q in witness:
        keep = [j for j, index in enumerate(neighbors[q]) if family[index] != family[q]]
        expected_ids = neighbors[q, keep[:2]] if len(keep) >= 2 else [-1, -1]
        expected_distances = distances[q, keep[:2]] if len(keep) >= 2 else [np.nan, np.nan]
        np.testing.assert_array_equal(different_ids[q], expected_ids)
        np.testing.assert_allclose(different_distances[q], expected_distances, atol=0, rtol=0, equal_nan=True)
        assert different_count[q] == len(keep)
        for j, budget in enumerate(budgets):
            assert same_count[q, j] == sum(family[index] == family[q] for index in neighbors[q, :budget])
    raw_pair = distances[:, :2]
    raw, outside = eligible(raw_pair), eligible(different_distances)
    common = raw & outside
    identity = len(counts) == n
    if identity:
        np.testing.assert_array_equal(different_ids, neighbors[:, :2])
        np.testing.assert_array_equal(different_distances, raw_pair)
        assert not np.any(same_count)
    repeated = counts[codes] > 1
    strata = {}
    for label, mask in [('all_rows', np.ones(n, bool)), ('family_repeated_in_support', repeated),
                        ('family_singleton_in_support', ~repeated)]:
        if not np.any(mask):
            strata[label] = {'rows': 0, 'assessable': False}
            continue
        shared = common & mask
        strata[label] = {'rows': int(mask.sum()), 'assessable': True,
                        'same_family_neighbor_fractions': {str(b): float(same_count[mask, j].mean()/b) for j, b in enumerate(budgets)},
                        'original_eligible_rows': int((raw & mask).sum()), 'outside_family_eligible_rows': int((outside & mask).sum()),
                        'common_eligible_rows': int(shared.sum()),
                        'original_TWONN_MLE': mle(raw_pair, raw & mask),
                        'original_TWONN_on_common_rows': mle(raw_pair, shared),
                        'outside_own_family_TWONN_on_common_rows': mle(different_distances, shared)}
    summary = {'rows': n, 'neighbors_available': k, 'unique_families': len(counts),
               'rows_in_repeated_families': int(repeated.sum()), 'family_size_quantiles': np.quantile(counts, [0, .5, .9, .99, 1]).tolist(),
               'missing_two_outside_family_neighbors': int((different_count < 2).sum()),
               'original_ineligible': int((~raw).sum()), 'outside_own_family_ineligible': int((~outside).sum()),
               'original_eligible_but_outside_ineligible': int((raw & ~outside).sum()),
               'outside_eligible_but_original_ineligible': int((outside & ~raw).sum()),
               'same_family_fraction_quantiles': {str(b): np.quantile(same_count[:, j]/b, [0, .5, .9, .99, 1]).tolist() for j, b in enumerate(budgets)},
               'strata': strata, 'no_repeated_family_identity_check': identity,
               'independent_scalar_rows': witness.tolist()}
    return different_ids, different_distances, summary


def fixture():
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(202610182100)
    x = rng.normal(size=(24, 5))
    x[3] = x[2]
    distance = cdist(x, x)
    np.fill_diagonal(distance, np.inf)
    neighbors = np.argsort(distance, axis=1, kind='stable')[:, :20]
    ordered = np.take_along_axis(distance, neighbors, axis=1)
    records = []
    for name, family in [('distinct', np.arange(len(x))), ('repeated', np.arange(len(x))//3), ('single_family', np.zeros(len(x), int))]:
        ids, dd, r = compute(neighbors, ordered, family, check_guard=False)
        for q in range(len(x)):
            order = sorted((float(distance[q, j]), j) for j in range(len(x)) if j != q and family[j] != family[q])
            if len(order) >= 2:
                np.testing.assert_array_equal(ids[q], [j for _, j in order[:2]])
                np.testing.assert_array_equal(dd[q], [v for v, _ in order[:2]])
            else:
                assert np.all(ids[q] == -1) and np.isnan(dd[q]).all()
        records.append({'case': name, 'dense_distance_oracle_rows': len(x), 'summary': r})
    return {'status': 'passed', 'fixtures': records}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'family-geometry-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with threadpool_limits(limits=2):
        write(out/'math-qualification.json', fixture())
        for name in intent['panels']:
            train = H/'training-panels-v1'/name
            tr = read(train/'complete.json')
            family_path = train/'family.npy'
            if not family_path.exists():
                family_path = train/'source-rows.u32.npy'
            assert sha(family_path) == tr['files'][family_path.name]
            family = np.load(family_path)
            for rows, stage in [(65536, 'profiles-v1'), (262144, 'scale-profiles-v1')]:
                guard()
                start = time.monotonic()
                source = H/stage/name
                sr = read(source/'complete.json')
                assert sr['rows'] == rows and sr['training_receipt_sha256'] == sha(train/'complete.json')
                for filename in ['neighbors.i32.npy', 'cosine.f64.npy']:
                    assert sha(source/filename) == sr['files'][filename]
                neighbors = np.load(source/'neighbors.i32.npy')
                distances = np.sqrt(np.maximum(0, 2-2*np.load(source/'cosine.f64.npy')))
                ids, dd, values = compute(neighbors, distances, family[:rows])
                observed = values['strata']['all_rows']['original_TWONN_MLE']
                assert abs(observed-sr['twonn_untrimmed_MLE']) < 2e-11
                assert values['strata']['all_rows']['original_eligible_rows'] == sr['twonn_eligible_rows']
                folder = out/f'{name}-{rows}'
                folder.mkdir()
                np.save(folder/'outside-own-family-neighbors.i32.npy', ids)
                np.save(folder/'outside-own-family-distances.f64.npy', dd)
                result = {'status': 'complete', 'utc': now(), 'name': name, 'training_rows': rows,
                          **values, 'source_profile_receipt_sha256': sha(source/'complete.json'),
                          'training_receipt_sha256': sha(train/'complete.json'), 'family_sha256': sha(family_path),
                          'original_profile_replay_error': abs(observed-sr['twonn_untrimmed_MLE']),
                          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-start,
                          'scope': 'Training descriptor only. First two outside-own-family neighbors are extracted from qualified k50; missing rows are reported, not searched beyond k50. Other families may still supply multiple neighbors. Exclusion changes the neighbor task; this is not a certified intrinsic dimension or a causal model explanation.'}
                write(folder/'complete.json', result)
                records.append({'name': name, 'training_rows': rows, 'receipt_sha256': sha(folder/'complete.json'),
                                'all_rows': result['strata']['all_rows']})
                write(out/'progress.json', {'status': 'training_family_geometry', 'utc': now(), 'complete': len(records), 'total': 16})
    with (out/'family-geometry.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['representation', 'training_rows', 'same_family_at1_fraction', 'same_family_at15_fraction',
                         'original_TWONN_MLE', 'common_eligible_rows', 'original_common_TWONN_MLE', 'outside_own_family_common_TWONN_MLE'])
        for r in records:
            x = r['all_rows']
            writer.writerow([r['name'], r['training_rows'], x['same_family_neighbor_fractions']['1'], x['same_family_neighbor_fractions']['15'],
                             x['original_TWONN_MLE'], x['common_eligible_rows'], x['original_TWONN_on_common_rows'], x['outside_own_family_TWONN_on_common_rows']])
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records,
                              'csv_sha256': sha(out/'family-geometry.csv'), 'no_new_map_quality_or_fitting': True})


if __name__ == '__main__':
    run()
