"""Training-only qualification of common-support p30 and averaged p30/p100."""
from datetime import datetime, timezone
import hashlib
import json
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback
import numpy as np
from openTSNE import TSNE, affinity, nearest_neighbors, _tsne
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S = C / 'affinity-scale-preflight-v1'
CODE = C / 'affinity-scale-preflight-code-v1'
sys.path.insert(0, str(C / 'priority-code-v1'))
from campaign_affinity_numerics import raw_solver_witness


def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def guard(start):
    assert time.monotonic() - start < 600 and time.time() < 1792283127
    assert shutil.disk_usage(C).free > 150.05 * 2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 3 * 2**30
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    assert available > 16 * 2**30


def raw(distances, p):
    return np.asarray(_tsne.compute_gaussian_perplexity(np.ascontiguousarray(distances, dtype=np.float64), np.array([float(p)]), num_threads=4))


def run():
    started = time.monotonic()
    plan, execution = read(S / 'contract.json'), read(S / 'execution.json')
    assert sha(S / 'contract.json') == execution['contract_sha256']
    assert sha(CODE / 'manifest.json') == execution['manifest_sha256']
    for name, value in read(CODE / 'manifest.json').items():
        assert sha(CODE / name) == value
    for path, value in plan['input_sha256'].items():
        guard(started)
        assert sha(path) == value
    # A small real training subset supplies the affinity fixture, never evaluation queries.
    vectors = np.asarray(np.load(C / 'large-tsne-2m-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')[:1024], dtype=np.float64)
    distances = np.maximum(0, 1 - vectors @ vectors.T)
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1, kind='stable')[:, :300].astype(np.int32)
    distances = np.take_along_axis(distances, neighbors, axis=1)
    components = {p: affinity.joint_probabilities_nn(neighbors, distances, [p], n_jobs=4) for p in [30, 100]}
    expected = components[30] + components[100]
    expected /= np.sum(expected)
    official = affinity.Multiscale(perplexities=[30, 100], n_jobs=4, random_state=0,
        knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors, distances)).P
    for key in ['data', 'indices', 'indptr']:
        np.testing.assert_array_equal(getattr(expected, key), getattr(official, key))
    fixture = {'rows': 1024, 'common_k': 300, 'official_Multiscale_values_and_index_order_exact': True,
        'normalized_mixture_mass': float(official.sum()), 'optimizers': {}}
    rng = np.random.default_rng(plan['seed'])
    for d in [2, 3]:
        initial = rng.normal(0, .01, size=(1024, d))
        for case, matrix in [('p30', components[30]), ('mean30_100', official)]:
            points = None
            for width in [32, 64]:
                guard(started)
                P = matrix.copy()
                P.indices, P.indptr = P.indices.astype(f'int{width}'), P.indptr.astype(f'int{width}')
                aff = affinity.PrecomputedAffinities(P, normalize=False)
                model = TSNE(n_components=d, perplexity=100, learning_rate='auto', n_jobs=4, random_state=0,
                    initial_momentum=.8, final_momentum=.8, negative_gradient_method='fft' if d == 2 else 'bh',
                    theta=.5, dof=1, max_step_norm=5)
                embedding = model.prepare_initial(affinities=aff, initialization=initial.copy())
                embedding.optimize(5, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
                assert np.isfinite(embedding).all()
                if points is None:
                    points = np.array(embedding)
                else:
                    np.testing.assert_array_equal(embedding, points)
            fixture['optimizers'][f'{case}-{d}d'] = {'int32_vs_int64_coordinates_exact': True, 'discarded_updates_per_width': 5}
    # Fixed corpus rows inspect the new target law, without projecting any new map.
    rows = np.sort(rng.choice(2000000, 512, replace=False))
    full_dist = np.load(C / 'large-tsne-2m-v1/graph/cosine-distance.f32.npy', mmap_mode='r')
    chosen_dist = np.array(full_dist[rows], dtype=np.float64)
    c30, c100 = raw(chosen_dist, 30), raw(chosen_dist, 100)
    cmix = .5 * c30 + .5 * c100
    assert np.allclose(cmix.sum(axis=1), 1, atol=1e-13, rtol=0)
    c90 = raw(chosen_dist[:, :90], 30)
    truncation_tv = .5 * (np.abs(c30[:, :90] - c90).sum(axis=1) + c30[:, 90:].sum(axis=1))
    laws, witnesses = {}, []
    for name, values in [('p30', c30), ('p100', c100), ('mean30_100', cmix)]:
        normalized = values / values.sum(axis=1, keepdims=True)
        realized = np.exp(-np.sum(normalized * np.log(np.maximum(normalized, np.finfo(float).tiny)), axis=1))
        laws[name] = {'mean_first15_conditional_mass': float(values[:, :15].sum(axis=1).mean()),
            'mean_first90_conditional_mass': float(values[:, :90].sum(axis=1).mean()),
            'perplexity_range': [float(realized.min()), float(realized.max())],
            'mean_conditional_TV_from_p100': float(.5 * np.abs(values - c100).sum(axis=1).mean())}
        if name != 'mean30_100':
            target = 30 if name == 'p30' else 100
            selected = np.unique(np.r_[[0, 1, 271, 511], np.argmax(abs(realized - target))])
            for index in selected:
                oracle, detail = raw_solver_witness(chosen_dist[index], target)
                error = float(np.max(np.abs(oracle - values[index])))
                assert error < 2e-8
                witnesses.append({'corpus_anchor_index': int(rows[index]), 'perplexity': target,
                    'maximum_probability_error': error, 'solver': detail})
    assert abs(laws['mean30_100']['mean_conditional_TV_from_p100'] - .5 * laws['p30']['mean_conditional_TV_from_p100']) < 1e-14
    np.save(S / 'corpus_probe_indices.u32.npy', rows.astype(np.uint32))
    # Persistent upper bounds for two new matrices; the existing p100 is read, not copied to disk.
    n, k = 2000000, 300
    parts = {'p30_FP64_conditional_workspace': n * k * 8,
        'p30_joint_FP64_int32_upper': 2 * n * k * 12 + (n + 1) * 4,
        'mixture_joint_FP64_int32_upper': 2 * n * k * 12 + (n + 1) * 4,
        'four_fits_compact_states_three_copies': 2 * 3 * n * 5 * 8 * 3,
        'two_rules_coordinate_maps_both_scales': 2 * 2 * 2005000 * 5 * 4,
        'score_bootstrap_code_headroom': 2 * 2**30}
    upper = sum(parts.values()) / 2**30
    assert 2 * n * k < np.iinfo(np.int32).max
    prior_seconds = [read(C / path)['fit_seconds'] for path in [
        'native-refinement-transport-v1/fit/i00050/complete.json', 'native-refinement-3d-v2/fit/i00200/complete.json']]
    guard(started)
    record = {'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha(S / 'contract.json'), 'fixture': fixture,
        '512_fixed_training_probe_laws': laws, 'corpus_scalar_witnesses': witnesses,
        'p30_k300_vs_k90_conditional_TV_mean': float(truncation_tv.mean()),
        'p30_k300_vs_k90_conditional_TV_maximum': float(truncation_tv.max()),
        'storage_components_bytes': parts, 'persistent_upper_gib': upper,
        'suggested_full_followup_reservation_gib': 40,
        'rough_fit_forecast_not_admission': {'two_dimensions_two_scales_seconds': 2 * sum(prior_seconds),
            'with50percent_margin_and600seconds': 3 * sum(prior_seconds) + 600,
            'limitation': 'Fullnew-affinity restart/timing and current CPU contention still need qualification.'},
        'prior_small_support_multiscale_counterevidence': 'Completed291556-anchor PCA2250 mixture retained a broad-recovery gap;new direction would change initialization,support andplacement. It is not an unchanged repeat.',
        'seconds': time.monotonic() - started, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'no_new_quality_scores': True, 'no_corpus_fit_admitted': True, 'no_full_affinity_build_admitted': True,
        'GPU_used': False, 'final_test_queries_used': False}
    write(S / 'complete.json', record)
    print(json.dumps({key: record[key] for key in ['status', 'seconds', 'peak_RSS_bytes', 'persistent_upper_gib', 'suggested_full_followup_reservation_gib']}))


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException:
        write(S / 'failure.json', {'status': 'failed', 'traceback': traceback.format_exc()})
        raise
