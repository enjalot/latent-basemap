"""Four fixed training-only windows: fit timing, graph recall, saved alignment."""
import gc
import importlib.metadata
import mmap
import numpy as np
import scipy
import numba
import sklearn
from threadpoolctl import threadpool_limits
from common import *
import umap
import pynndescent
from local_math import alignment_fixture, fit_window


def graph_witnesses(features, model, d, center_id):
    n = len(features)
    neighbors = np.asarray(model._knn_indices)
    distances = np.asarray(model._knn_dists)
    assert neighbors.shape == distances.shape == (n, 15)
    assert np.all((neighbors >= 0) & (neighbors < n)) and np.isfinite(distances).all()
    assert (distances >= 0).all()
    selected = np.random.default_rng(2026101814 + d*128 + center_id).choice(n, 32, replace=False)
    # Exact cosine on normalized FP32 features, recomputed in FP64.
    exact = features.astype(np.float64)
    exact /= np.linalg.norm(exact, axis=1, keepdims=True)
    values, errors, tie_counts, self_present = [], [], [], []
    for q in selected:
        distance = np.clip(1-exact @ exact[q], 0, 2)
        distance[q] = np.inf
        radius = np.partition(distance, 13)[13]
        inside = distance < radius - 1e-12
        boundary = abs(distance-radius) <= 1e-12
        assert inside.sum() <= 14 <= (inside|boundary).sum()
        retained = neighbors[q][neighbors[q] != q][:14]
        assert len(retained) == 14 and len(np.unique(retained)) == 14
        mass = np.count_nonzero(inside[retained]) + np.count_nonzero(boundary[retained])*(14-inside.sum())/boundary.sum()
        values.append(float(mass/14));tie_counts.append(int(boundary.sum()))
        self_present.append(bool(q in neighbors[q]))
        expected = np.clip(1-exact[neighbors[q]] @ exact[q], 0, 2)
        errors.append(float(abs(expected-distances[q]).max()))
    assert max(errors) < 2e-6
    return {'mean_exact_source_k14_recall': float(np.mean(values)),
            'p10_exact_source_k14_recall': float(np.quantile(values,.1)),
            'per_query_recall': values, 'query_local_rows': selected.tolist(),
            'complete_truth_boundary_ties': tie_counts, 'sampled_self_present': self_present,
            'maximum_cosine_distance_error': max(errors),
            'interpretation': 'Sampled training-window ANN recall, not development map quality.'}


def run():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert Path(umap.__file__).resolve().parent == VENDOR / 'umap'
    assert Path(pynndescent.__file__).resolve().parent == VENDOR / 'pynndescent'
    execution, plan = read(STUDY / 'execution.json'), read(STUDY / 'contract.json')
    assert sha(STUDY / 'contract.json') == execution['contract_sha256']
    for folder, digest in [(CODE, execution['manifest_sha256']), (VENDOR, plan['vendor_manifest_sha256'])]:
        assert sha(folder / 'manifest.json') == digest
        for name, value in read(folder / 'manifest.json').items():
            assert sha(folder / name) == value
    for path, digest in plan['input_sha256'].items():
        guard();assert sha(path) == digest
    fixture = alignment_fixture()
    numba.set_num_threads(4)
    vectors = np.load(GRAPH / 'anchor-vectors.f32.npy', mmap_mode='r')
    roles = np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')
    assert vectors.shape == (2000000,768) and roles.shape == (2000000,) and roles.min() >= 260000
    results = []
    for d, center_id in plan['fixed_windows']:
        key = f'{d}d-c{center_id:03d}'
        progress('fit_window', case=key)
        native = np.load(C / f'training-generalization-v1/native-{d}d-training.f32.npy')
        windows = np.load(COVERAGE / f'windows-{d}d.u32.npy', mmap_mode='r')
        center = np.load(COVERAGE / f'centers-{d}d.f64.npy')[center_id]
        ids = np.array(windows[center_id])
        assert ids.shape == (47059,) and len(np.unique(ids)) == len(ids)
        assert np.all(roles[ids] >= 260000)
        features = np.array(vectors[ids], dtype=np.float32)
        assert np.isfinite(features).all() and np.max(abs(np.linalg.norm(features,axis=1)-1)) < 1e-6
        coordinates = native[ids].astype(np.float64)
        begin = time.monotonic()
        graph_folder = C / 'window-graph-v1/graphs' / key
        graph_receipt = read(graph_folder / 'complete.json')
        for filename, digest in graph_receipt['files'].items():
            assert sha(graph_folder / filename) == digest
        np.testing.assert_array_equal(ids, np.load(graph_folder / 'anchor_indices.u32.npy'))
        precomputed = (np.load(graph_folder / 'knn-indices.i32.npy'), np.load(graph_folder / 'knn-distances.f32.npy'))
        local, aligned, transform, model, fit_seconds, bandwidth = fit_window(features, coordinates, center, center_id, precomputed)
        np.testing.assert_array_equal(model._knn_indices, precomputed[0])
        np.testing.assert_array_equal(model._knn_dists, precomputed[1])
        progress('audit_window_graph', case=key, fit_seconds=fit_seconds)
        graph_audit = graph_witnesses(features, model, d, center_id)
        folder = STUDY / key;folder.mkdir()
        np.save(folder / 'anchor_indices.u32.npy', ids)
        np.save(folder / 'local.f32.npy', local)
        np.save(folder / 'aligned.f64.npy', aligned)
        np.save(folder / 'knn-indices.i32.npy', model._knn_indices.astype(np.int32))
        np.save(folder / 'knn-distances.f32.npy', model._knn_dists.astype(np.float32))
        record = {'status': 'complete', 'completed_utc': now(), 'dimension': d, 'center_id': center_id,
            'points': len(ids), 'source_dimension': 768, 'optimizer': 'local development UMAP Adam snapshot',
            'n_epochs': 200, 'seed': center_id, 'cpu_threads': 4,
            'fit_seconds': fit_seconds, 'window_seconds_including_audit': time.monotonic()-begin,
            'alignment': transform, 'alignment_bandwidth': bandwidth,
            'displacement_quantiles_0_50_90_99_100': np.quantile(np.linalg.norm(aligned-coordinates,axis=1),[0,.5,.9,.99,1]).tolist(),
            'graph_audit': graph_audit, 'precomputed_graph_receipt_sha256': sha(graph_folder / 'complete.json'),
            'input_training_only': True, 'no_development_quality_read': True, 'final_test_queries_used': False,
            'files': {p.name:sha(p) for p in folder.iterdir()}}
        write(folder / 'complete.json', record)
        results.append(record)
        del features, coordinates, local, aligned, model, native, precomputed
        vectors._mmap.madvise(mmap.MADV_DONTNEED)
        gc.collect()
    # The first window can include one-time Numba compilation. Use the fixed
    # second window for repeated costs and retain the first window as startup.
    forecast = sum(next(r['fit_seconds'] for r in results if r['dimension']==d and r['center_id']==0)
                   + 127*next(r['fit_seconds'] for r in results if r['dimension']==d and r['center_id']==64)
                   for d in [2,3])
    guarded = 1.5*forecast + 600
    graph_pass = all(r['graph_audit']['mean_exact_source_k14_recall']>=.95 and r['graph_audit']['p10_exact_source_k14_recall']>=.9 for r in results)
    for folder in [VENDOR,CODE]:
        for name, digest in read(folder/'manifest.json').items():assert sha(folder/name)==digest
    guard()
    write(STUDY / 'complete.json', {'status':'complete', 'completed_utc':now(), 'contract_sha256':sha(STUDY/'contract.json'),
        'alignment_fixture':fixture, 'windows':results, 'sampled_graph_gate_passed':graph_pass,
        'full128_windows_each_dimension_fit_forecast_seconds':forecast,
        'forecast_with50percent_and600seconds':guarded,
        'forecast_is_not_admission_or_quality_evidence':True,
        'seconds':time.monotonic()-started,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'versions':{k:importlib.metadata.version(k) for k in ['umap-learn','numpy','scipy','scikit-learn','numba','pynndescent']},
        'no_full2M_window_study_admitted':True,'GPU_used':False,'final_test_queries_used':False})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
