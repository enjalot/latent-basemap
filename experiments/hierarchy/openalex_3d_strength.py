"""Fixed 3D blend-strength response on exposed development; no new selection."""
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *

OUT = H/'openalex-3d-strength-v1'
OLD = H/'openalex-full3d-scores-v2'
MAPS = H/'openalex-full3d-insert-v2/maps'
CASES = {'weight025': .25, 'weight050': .50, 'weight075': .75,
         'selected085': .85, 'local100': 1.}


def run():
    start = time.monotonic(); plan = read(H/'openalex-3d-strength-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    assert not read(H/'openalex-3d-audit-v3/summary.json')['full3D_development_screen_passed']
    assert not (H/'openalex-confirmation3d-selection-v1.json').exists()
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    base = np.load(controls(3)['native'][0]); incumbent = np.load(controls(3)['selected'][0])
    local = np.load(MAPS/'local100/coordinates.f32.npy')
    assert base.shape == incumbent.shape == local.shape == (2005000, 3)
    values = {}; records = {}
    values['selected'], records['selected'], _ = verify_metrics(controls(3)['selected'][1], incumbent, metadata, truths, check)
    for case in ['selected085', 'local100']:
        path = MAPS/case/'coordinates.f32.npy'; checked(path, read(path.parent/'complete.json')['coordinate_sha256'])
        values[case], records[case], _ = verify_metrics(OLD/'scores'/case, np.load(path), metadata, truths, check)
    for weight, expected in [(0., incumbent), (.85, np.load(MAPS/'selected085/coordinates.f32.npy')), (1., local)]:
        proposed = ((1-weight)*incumbent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
        rebuilt, _ = totalcap(base, proposed); np.testing.assert_array_equal(rebuilt, expected)
    write(OUT/'quality-opened.json', {'utc': now(), 'intent_sha256': sha(H/'openalex-3d-strength-intent-v1.json'),
          'exposed_development_only': True, 'original85decision_unchanged': True, 'confirmation_admission': False})
    for case, weight in CASES.items():
        if case in values: continue
        check(); tick = time.monotonic(); folder = OUT/'maps'/case; folder.mkdir(parents=True)
        proposed = ((1-weight)*incumbent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
        points, active = totalcap(base, proposed)
        np.testing.assert_allclose(scalar_cap(base, proposed), points, atol=2e-6, rtol=1e-7)
        assert np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
        np.save(folder/'coordinates.f32.npy', points)
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': 3, 'rows': len(points),
              'local_weight': weight, 'incumbent_weight': 1-weight, 'coordinate_sha256': sha(folder/'coordinates.f32.npy'),
              'native_cap5_active': int(active.sum()), 'same_rule_for_all_references_and_queries': True,
              'local_coordinate_sha256': sha(MAPS/'local100/coordinates.f32.npy'),
              'incumbent_coordinate_sha256': sha(controls(3)['selected'][0]),
              'exposed_development_only': True, 'confirmation_admission': False, 'production_promotion': False})
        scores = OUT/'scores'/case; scores.mkdir(parents=True)
        values[case], records[case] = score(points, scores, {'coordinate_sha256': sha(folder/'coordinates.f32.npy'),
            'map_receipt_sha256': sha(folder/'complete.json')}, metadata, truths, check)
        np.save(scores/'values.f64.npy', values[case])
        write(scores/'complete.json', {'status': 'complete', 'utc': now(), 'values_sha256': sha(scores/'values.f64.npy'),
              'coordinate_sha256': sha(folder/'coordinates.f32.npy'), 'scores': {p: sha(scores/p/'score.json') for p in BUDGETS}})
        write(OUT/'progress.json', {'status': 'fixed_3D_strength_response', 'utc': now(), 'completed_case': case, 'seconds': time.monotonic()-tick})
    centers = np.load(C/'hierarchical-preflight-v1/centers-3d.f64.npy')
    dist = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = dist[:, 0] > .8*dist[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    delta = np.concatenate([values[case]-values['selected'] for case in CASES], axis=1); assert delta.shape == (5000, 45)
    boot = paired_bootstrap(delta, 100000, 2026102005, check)
    replay = explicit_bootstrap(delta, 256, 2026102005, check); np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
    intervals = np.quantile(boot, [.025/45, 1-.025/45], axis=0).T
    np.save(OUT/'differences.f64.npy', delta); np.save(OUT/'bootstrap.f64.npy', boot); comparisons = []
    for i, (case, weight) in enumerate(CASES.items()):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); ci = intervals[i*9:i*9+9]
        worst = macro(records[case], records['selected']); boundary = {label: change[mask].mean(0).tolist() for label, mask in masks.items()}
        gain = min(mean[[0, 4]]) >= .005 and min(ci[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
        comparisons.append({'candidate': case, 'local_weight': weight, 'control': 'selected',
              'difference': mean.tolist(), 'family95_intervals': ci.tolist(), 'minimum_cohort_macro_difference': worst,
              'boundary_differences': boundary, 'tight_gain_passed': bool(gain), 'retention_passed': bool(keep),
              'development_diagnostic_passed': bool(gain and keep)})
    assert not (H/'openalex-confirmation3d-selection-v1.json').exists()
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'metrics': METRICS, 'means': {k: v.mean(0).tolist() for k, v in values.items()}, 'comparisons': comparisons,
          'boundary_counts': {k: int(v.sum()) for k, v in masks.items()}, 'family_size': 45, 'bootstrap_seed': 2026102005,
          'bootstrap_draws': 100000, 'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max()),
          'followup_motivated_by_exposed_development': True, 'original85decision_unchanged': True,
          'confirmation_admission': False, 'new_confirmation_used': False, 'final_test_queries_used': False,
          'production_promotion': False, 'selected_candidate': None,
          'scope': 'Three fixed additional3D strengths25/50/75percent plus existing85/100endpoints against incumbent, all5000olddevelopmentqueries andsame250K/2Mreferences. One45metric pairedfamily, originaltight/broad/cohort/seam/cap guards. A diagnostic response curve, no fallback into the failed85percent confirmation protocol, no bestweight orproduction selection.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
