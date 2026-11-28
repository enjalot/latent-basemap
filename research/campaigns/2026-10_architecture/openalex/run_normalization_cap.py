"""Bounded CPU execution; immutable learned models and existing source lookup."""
import signal
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from normalization_cap_common import *


def preflight(source, anchor_ids, evaluation_ids, check):
    rows = np.array([0, 1, 271, 249999, 250000, 1999999, 2000000, 2004999])
    results = {}
    for d in [2, 3]:
        net = model(d)
        actual = project(net, source, evaluation_ids[rows], check)
        expected = np.load(learned_path(d), mmap_mode='r')[rows]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        project(net, source, anchor_ids[:4096], check)
        started = time.monotonic()
        project(net, source, anchor_ids[:32768], check)
        seconds = time.monotonic()-started
        results[str(d)] = {'rows': 32768, 'seconds': seconds,
            'projected_2m_seconds': seconds*2000000/32768,
            'cpu_gpu_witness_rows': rows.tolist(),
            'cpu_gpu_max_absolute_difference': float(np.max(abs(actual-expected))),
            'atol': 1e-5, 'rtol': 1e-5}
    # 50% projection margin plus ten minutes for geometry, scoring and audit.
    forecast = 1.5*sum(r['projected_2m_seconds'] for r in results.values())+600
    remaining = read(STUDY/'window.json')['deadline_timestamp']-time.time()
    if forecast > remaining:
        raise TimeoutError('CPU inference forecast exceeds remaining original window')
    write_json(STUDY/'preflight.json', {'status': 'passed', 'results': results,
        'forecast_with_headroom_seconds': forecast, 'remaining_window_seconds': remaining,
        'no_new_quality_scores_computed': True, 'final_test_queries_used': False})


def geometry(d, source, anchor_ids, check):
    folder = STUDY/f'geometry-{d}d'
    folder.mkdir()
    started = time.monotonic()
    anchors = project(model(d), source, anchor_ids, check)
    projection_seconds = time.monotonic()-started
    np.save(folder/'anchors.f32.npy', anchors)
    tree = cKDTree(anchors.astype(np.float64))
    check('spacing', dimension=d)
    spacing = tree.query(anchors.astype(np.float64), k=2, workers=4)[0][:, 1]
    bandwidth = 2*float(np.median(spacing))
    assert np.isfinite(bandwidth) and bandwidth > 0
    direct = np.load(learned_path(d), mmap_mode='r')
    nearest = np.load(C/'large-tsne-2m-v1/placement-search/nearest.u32.npy', mmap_mode='r')
    similarity = np.load(C/'large-tsne-2m-v1/placement-search/cosine.f32.npy', mmap_mode='r')
    assert direct.shape == (2005000, d) and nearest.shape == similarity.shape == (2005000, 30)
    placed = np.lib.format.open_memmap(folder/'mode.f32.npy', mode='w+', dtype=np.float32, shape=direct.shape)
    radii = np.lib.format.open_memmap(folder/'radius.f64.npy', mode='w+', dtype=np.float64, shape=(len(direct),))
    target = STUDY/f'{d}d-learned-cap2'
    target.mkdir()
    capped = np.lib.format.open_memmap(target/'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=direct.shape)
    fractions = np.empty(len(direct))
    for begin in range(0, len(direct), 1024):
        check('placing_and_capping', dimension=d, rows=begin)
        end = min(begin+1024, len(direct))
        placed[begin:end] = mode_place(similarity[begin:end], nearest[begin:end], anchors, bandwidth)
        radii[begin:end] = tree.query(direct[begin:end].astype(np.float64), k=[15], workers=4)[0][:, 0]
        capped[begin:end], fractions[begin:end] = capped_coordinates(direct[begin:end], placed[begin:end], radii[begin:end], 2.)
    for array in [placed, radii, capped]:
        array.flush()
        assert np.isfinite(array).all()
    receipt = {'status': 'complete', 'dimension': d, 'bandwidth': bandwidth,
        'projection_seconds': projection_seconds, 'total_geometry_seconds': time.monotonic()-started,
        'fraction_quantiles': np.quantile(fractions, [0, .1, .5, .9, 1]).tolist(),
        'fraction_fully_moved': float(np.mean(fractions == 1)),
        'contract_sha256': sha256(STUDY/'contract.json'),
        'files': {name: sha256(folder/name) for name in ['anchors.f32.npy', 'mode.f32.npy', 'radius.f64.npy']},
        'coordinates_sha256': sha256(target/'coordinates.f32.npy'),
        'direct_coordinates_sha256': sha256(learned_path(d)), 'final_test_queries_used': False}
    write_json(folder/'complete.json', receipt)
    return capped


def run():
    if (STUDY/'window.json').exists():
        raise FileExistsError('Original attempt already started; no window reset')
    started = time.monotonic()
    write_json(STUDY/'window.json', {'status': 'started', 'created_utc': now(),
        'start_timestamp': time.time(), 'deadline_timestamp': min(time.time()+1800, 1792283127),
        'pid': os.getpid(), 'contract_sha256': sha256(STUDY/'contract.json')})
    check = Guard()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU wall-time cap')))
    signal.setitimer(signal.ITIMER_REAL, 1800)
    try:
        plan, anchor_ids, evaluation_ids, metadata, truths = qualify(check)
        torch.set_num_threads(4)
        source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
        preflight(source, anchor_ids, evaluation_ids, check)
        values, records = {}, {}
        for d in [2, 3]:
            for name, folder, coordinate in [
                ('original-direct', C/f'native-local-cap-v1/control-{d}d', C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy'),
                ('original-cap2', C/f'native-local-cap-v1/{d}d-cap200', C/f'native-local-cap-v1/{d}d-cap200/coordinates.f32.npy')]:
                key = f'{d}d-{name}'
                values[key], records[key], _ = verify_metrics(folder, np.load(coordinate), metadata, truths, check)
            capped = geometry(d, source, anchor_ids, check)
            for name, coordinate in [('learned-direct', learned_path(d)),
                                     ('learned-cap2', STUDY/f'{d}d-learned-cap2/coordinates.f32.npy')]:
                key = f'{d}d-{name}'; folder = STUDY/key
                if name == 'learned-direct':
                    folder.mkdir()
                binding = {'contract_sha256': sha256(STUDY/'contract.json'),
                    'coordinate_sha256': sha256(coordinate), 'dimension': d, 'kind': name}
                values[key], records[key] = score(np.load(coordinate, mmap_mode='r'), folder, binding, metadata, truths, check)
                if name == 'learned-direct':
                    for panel, previous in [('original250k', C/f'normalization-v1/fits/learned_logit-{d}d/u0300000'),
                                            ('density2m', C/f'normalization-density-v1/scores/learned_logit-{d}d')]:
                        for array in ['recall.f64.npy', 'continuity.f64.npy']:
                            np.testing.assert_array_equal(np.load(folder/panel/array), np.load(previous/array))
                write_json(folder/'complete.json', {'status': 'complete', 'binding': binding,
                    'means': values[key].mean(axis=0).tolist(),
                    'scores': {panel: sha256(folder/panel/'score.json') for panel in BUDGETS},
                    'final_test_queries_used': False})
            del capped
        delta, definitions = contrasts(values)
        assert delta.shape == (5000, FAMILY)
        bootstrap = paired_bootstrap(delta, DRAWS, SEED, check)
        intervals = np.quantile(bootstrap, [.025/FAMILY, 1-.025/FAMILY], axis=0).T
        np.save(STUDY/'paired-query-differences.f64.npy', delta)
        np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
        comparisons = []
        for i, definition in enumerate(definitions):
            d = definition['dimension']; mean = delta[:, i*9:(i+1)*9].mean(axis=0)
            ci = intervals[i*9:(i+1)*9]
            row = {**definition, 'difference': mean.tolist(), 'family95_intervals': ci.tolist()}
            if definition['control'] is not None:
                minimum = cohort_difference(records[f'{d}d-learned-cap2'], records[f"{d}d-{definition['control']}"])
                row.update({'minimum_cohort_macro_difference': minimum,
                            'screen': decision(mean, ci, minimum, definition['control'])})
            comparisons.append(row)
        write_json(STUDY/'summary.json', {'status': 'complete', 'completed_utc': now(),
            'contract_sha256': sha256(STUDY/'contract.json'), 'comparisons': comparisons,
            'candidate_passed': {str(d): all(r['screen']['passed'] for r in comparisons if r['dimension'] == d and r['control']) for d in [2, 3]},
            'means': {key: value.mean(axis=0).tolist() for key, value in values.items()},
            'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy'),
            'paired_query_differences_sha256': sha256(STUDY/'paired-query-differences.f64.npy'),
            'seconds_before_audit': time.monotonic()-started,
            'interpretation': 'Adaptive development screen; no automatic promotion or held-out confirmation.',
            'final_test_queries_used': False, 'gpu_used': False})
        from audit_normalization_cap import audit
        audit(check, anchor_ids, evaluation_ids, metadata, truths, source)
        write_json(STUDY/'terminal.json', {'status': 'complete_and_audited', 'completed_utc': now(),
            'seconds': time.monotonic()-started, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'stored_bytes': sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file()),
            'summary_sha256': sha256(STUDY/'summary.json'), 'audit_sha256': sha256(STUDY/'result-audit.json')})
        print(read(STUDY/'terminal.json'), flush=True)
    except BaseException as error:
        write_json(STUDY/'error.json', {'status': 'failed', 'error': repr(error), 'utc': now(),
            'seconds': time.monotonic()-started, 'preserve_outputs': True})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
