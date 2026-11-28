"""Score the completed3D trajectory and three fixed controls on both panels."""
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from tsne_completion_common import *
from campaign_native_local_cap import score, BUDGETS
from local_placement_probe import mode_place
from local_cap_geometry import paired_bootstrap
from campaign_density_score import truth_arrays


def roles():
    anchors = np.load(BASELINE/'anchor_store_rows.u32.npy')
    np.testing.assert_array_equal(anchors, np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    assert len(anchors) == len(refs) == 2000000
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert not np.intersect1d(anchors, np.concatenate([refs, queries])).size
    assert not any(np.any((array >= 255000) & (array < 260000)) for array in [anchors, refs])
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], queries)
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    return metadata, truths


def place(check):
    fit = read(STUDY/'fit/complete.json')
    assert fit['status'] == 'complete' and fit['actual_completed_updates'] == 2250
    checked(STUDY/'fit/anchors.f32.npy', fit['coordinate_sha256'])
    anchors = np.load(STUDY/'fit/anchors.f32.npy')
    assert anchors.shape == (2000000, 3) and np.isfinite(anchors).all()
    check(stage='bandwidth')
    positions = anchors.astype(np.float64)
    spacing = cKDTree(positions).query(positions, k=2, workers=4)[0][:, 1]
    bandwidth = 2*float(np.median(spacing)); assert np.isfinite(bandwidth) and bandwidth > 0
    nearest = np.load(BASELINE/'placement-search/nearest.u32.npy', mmap_mode='r')
    similarity = np.load(BASELINE/'placement-search/cosine.f32.npy', mmap_mode='r')
    assert nearest.shape == similarity.shape == (2005000, 30)
    folder = STUDY/'placed'; folder.mkdir()
    points = np.lib.format.open_memmap(folder/'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=(2005000, 3))
    for begin in range(0, len(points), 512):
        check(stage='placing', rows=begin); end = min(begin+512, len(points))
        points[begin:end] = mode_place(similarity[begin:end], nearest[begin:end], anchors, bandwidth)
    points.flush(); assert np.isfinite(points).all()
    write_json(folder/'complete.json', {'status': 'complete', 'bandwidth': bandwidth,
        'fit_receipt_sha256': sha256(STUDY/'fit/complete.json'),
        'search_receipt_sha256': sha256(BASELINE/'placement-search/complete.json'),
        'coordinate_sha256': sha256(folder/'coordinates.f32.npy'),
        'rule': 'mode30_tau005_nojitter', 'references': 2000000, 'queries': 5000,
        'final_test_queries_used': False})


def run():
    started = time.monotonic(); plan = qualified(); reviewed_parent(plan)
    state = read(STUDY/'state-audit.json'); assert state['status'] == 'passed'
    check = Guard('score', min(time.time()+900, read(STUDY/'window.json')['deadline_timestamp']), rss_gib=8)
    metadata, truths = roles(); place(check)
    values, records = {}, {}
    coordinates = {'completed2250': STUDY/'placed/coordinates.f32.npy', **control_coordinates()}
    for key, coordinate in coordinates.items():
        folder = STUDY/'scores'/key; folder.mkdir(parents=True)
        binding = {'contract_sha256': sha256(STUDY/'contract.json'), 'name': key,
                   'coordinate_sha256': sha256(coordinate), 'dimension': 3}
        values[key], records[key] = score(np.load(coordinate, mmap_mode='r'), folder, binding, metadata, truths, check)
        if key in CONTROLS:
            previous = PARENT/'i01250' if key == 'previous1250' else (
                C/'native-local-cap-v1/control-3d' if key == 'native300K' else C/'normalization-local-cap-v1/3d-learned-cap2')
            for panel in BUDGETS:
                np.testing.assert_array_equal(np.load(folder/panel/'recall.f64.npy'), np.load(previous/panel/'recall.f64.npy'))
                if key != 'previous1250':
                    np.testing.assert_array_equal(np.load(folder/panel/'continuity.f64.npy'), np.load(previous/panel/'continuity.f64.npy'))
        write_json(folder/'complete.json', {'status': 'complete', 'binding': binding,
            'scores': {panel: sha256(folder/panel/'score.json') for panel in BUDGETS},
            'final_test_queries_used': False})
    delta = np.concatenate([values['completed2250']-values[key] for key in CONTROLS], axis=1)
    assert delta.shape == (5000, FAMILY)
    bootstrap = paired_bootstrap(delta, DRAWS, SEED, check)
    intervals = np.quantile(bootstrap, [.025/FAMILY, 1-.025/FAMILY], axis=0).T
    np.save(STUDY/'paired-query-differences.f64.npy', delta)
    np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
    comparisons = []
    for i, control in enumerate(CONTROLS):
        mean = delta[:, i*9:(i+1)*9].mean(axis=0); ci = intervals[i*9:(i+1)*9]
        macro = min(float(np.min(np.asarray(records['completed2250'][p]['cohort_macro'][f])-records[control][p]['cohort_macro'][f]))
                    for p in BUDGETS for f in ['field', 'decade', 'type'])
        row = {'control': control, 'difference': mean.tolist(), 'family95_intervals': ci.tolist(),
               'minimum_cohort_macro_difference': macro}
        if control != 'previous1250':
            row['screen'] = {'both_tight_gain_ge_1pp_and_family_lower_gt0': bool(all(mean[j] >= .01 and ci[j, 0] > 0 for j in [0, 4])),
                'wider_and_continuity_retained': bool(min(mean[j] for j in [1, 2, 3, 5, 6, 7, 8]) >= -.005),
                'all_cohort_macros_retained': bool(macro >= -.01)}
            row['screen_passed'] = all(row['screen'].values())
        comparisons.append(row)
    write_json(STUDY/'summary.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'state_audit_sha256': sha256(STUDY/'state-audit.json'),
        'means': {key: value.mean(axis=0).tolist() for key, value in values.items()},
        'comparisons': comparisons, 'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy'),
        'paired_query_differences_sha256': sha256(STUDY/'paired-query-differences.f64.npy'),
        'seconds_before_metric_audit': time.monotonic()-started,
        'interpretation': 'Completion of the existing trajectory in a separately bounded run. Fixed fits and reused development queries; no automatic promotion.',
        'final_test_queries_used': False, 'gpu_used': False})
    from audit_tsne_completion import metrics_audit
    metrics_audit(check, metadata, truths)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
