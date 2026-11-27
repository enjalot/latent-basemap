"""Independent second-seed map construction and paired statistics audit."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha
import audit_comparisons as audit
from audit_openalex_blends import scalar_clip

OUT = H/'openalex-secondary-seed-audit-v1'
STUDY = H/'openalex-secondary-seed-scores-v1'
FIT = H/'openalex-secondary-seed-v1'


def run():
    start = time.monotonic(); plan = read(H/'openalex-secondary-seed-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (STUDY/'terminal.json').exists(): audit.check(); time.sleep(5)
    summary = audit.terminal(STUDY); fitted = audit.terminal(FIT)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    metadata = read(ROOT/'validation/query-metadata.json'); audit.bind(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    qualification = read(FIT/'qualification.json'); audit.bind(FIT/'qualification.json')
    assert qualification['old_seed_actual94118_row_200epoch_replay_bitexact'] and qualification['raw_and_aligned_maps_bitexact']
    for name in ['local.f32.npy', 'aligned.f64.npy']:
        p = FIT/'qualification/2d-w000'/name; old = H/'openalex-4m-full-fit-v1/2d-w000'/name
        audit.bind(p); audit.bind(old); np.testing.assert_array_equal(np.load(p), np.load(old))
    route = np.load(H/'openalex-local-routes-v1/geometry-route.i16.npy'); audit.bind(H/'openalex-local-routes-v1/geometry-route.i16.npy')
    native = np.load(audit.controls(2)['native'][0]); incumbent = np.load(audit.controls(2)['selected'][0])
    assembled = np.empty_like(native); seen = np.zeros(len(native), np.uint8)
    assert len(fitted['regions']) == 128 and [r['window'] for r in fitted['regions']] == list(range(128))
    for w, record in enumerate(fitted['regions']):
        audit.check(); key = f'2d-w{w:03d}'; fit = FIT/'fits'/key; placed = FIT/'placements'/key
        fr = audit.receipt(fit); pr = audit.receipt(placed)
        audit.bind(fit/'complete.json', record['fit_receipt_sha256']); audit.bind(placed/'complete.json', record['placement_receipt_sha256'])
        assert record['seed'] == pr['seed'] == 2026101962+2*128+w
        assert fr['epochs'] == 200 and fr['negative_sample_rate'] == 60 and fr['rows'] == 94118
        assert fr['graph_receipt_sha256'] == read(H/'openalex-4m-full-fit-v1'/key/'complete.json')['graph_receipt_sha256']
        audit.bind(H/'openalex-4m-full-fit-v1'/key/'complete.json')
        assert pr['alignment'] == fr['alignment'] and pr['fixed_reference_unchanged'] and pr['first_batch_replay_bitexact']
        if w == 0: assert pr['public_single_query_replay_bitexact']
        raw = np.load(fit/'local.f32.npy'); a = fr['alignment']
        np.testing.assert_array_equal(a['scale']*raw.astype(np.float64) @ np.asarray(a['rotation'])+a['offset'], np.load(fit/'aligned.f64.npy'))
        rows = np.load(placed/'map-rows.u32.npy'); np.testing.assert_array_equal(rows, np.flatnonzero(route == w))
        coordinates = np.load(placed/'coordinates.f32.npy'); assert coordinates.shape == (len(rows), 2)
        assembled[rows] = coordinates; seen[rows] += 1
    assert np.all(seen == 1)
    for case in ['local', 'selected085']:
        folder = FIT/'maps'/case; rec = audit.receipt(folder); audit.bind(folder/'coordinates.f32.npy', rec['coordinate_sha256'])
    np.testing.assert_array_equal(assembled, np.load(FIT/'maps/local/coordinates.f32.npy'))
    proposed = ((1-.85)*incumbent.astype(np.float64)+.85*assembled.astype(np.float64)).astype(np.float32)
    scalar_clip(native, proposed, np.load(FIT/'maps/selected085/coordinates.f32.npy'))
    pairs = {'selected': audit.controls(2)['selected'],
             'primary_seed': (H/'openalex-placement-mix-v1/maps/selected085/coordinates.f32.npy', H/'openalex-placement-mix-v1/scores/selected085'),
             'secondary_seed': (FIT/'maps/selected085/coordinates.f32.npy', STUDY/'scores/secondary_seed')}
    values = {}; macros = {}
    for case, (path, scores) in pairs.items():
        values[case], macros[case] = audit.openalex_values(scores, path, metadata, require_aggregate_receipt=case != 'primary_seed')
        audit.close(values[case].mean(0), summary['means'][case])
    order = ['selected', 'primary_seed']; assert [r['control'] for r in summary['comparisons']] == order
    delta = np.concatenate([values['secondary_seed']-values[c] for c in order], axis=1); assert delta.shape == (5000, 18)
    audit.bind(STUDY/'differences.f64.npy'); np.testing.assert_array_equal(delta, np.load(STUDY/'differences.f64.npy'))
    audit.bind(STUDY/'bootstrap.f64.npy'); boot = np.load(STUDY/'bootstrap.f64.npy'); assert boot.shape == (100000, 18)
    rng = np.random.default_rng(2026101963)
    for i in range(100000):
        if i % 2000 == 0: audit.check()
        rows = rng.integers(0, 5000, 5000); audit.close(delta[rows].mean(0), boot[i])
    ci = np.quantile(boot, [.025/18, 1-.025/18], axis=0).T
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy'); audit.bind(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    dist = np.sort(np.linalg.norm(native[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = dist[:, 0] > .8*dist[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    assert summary['boundary_counts'] == {k: int(v.sum()) for k, v in masks.items()}
    for i, item in enumerate(summary['comparisons']):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        worst = float(np.min(macros['secondary_seed']-macros[item['control']])); audit.close(worst, item['minimum_cohort_macro_difference'])
        boundary = []
        for label, mask in masks.items():
            actual = change[mask].mean(0); audit.close(actual, item['boundary_differences'][label]); boundary.extend(actual)
        if item['control'] == 'selected':
            gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
            keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(boundary) >= -.01
            assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
            assert bool(gain and keep) == item['development_screen_passed']
        else:
            keep = min(mean) >= -.005 and worst >= -.01 and min(boundary) >= -.01
            assert bool(keep) == item['point_estimate_stability_passed'] and not item['statistical_noninferiority_claim']
    assert summary['family_size'] == 18 and summary['bootstrap_seed'] == 2026101963
    assert summary['development_screen_passed'] == summary['comparisons'][0]['development_screen_passed']
    assert summary['point_estimate_stability_passed'] == summary['comparisons'][1]['point_estimate_stability_passed']
    assert not any(summary[k] for k in ['confirmation_quality_opened', 'final_test_queries_used', 'seed_selection_performed', 'production_promotion'])
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'full2005000_row_local_and85mixture_reconstruction': True, 'all128_seed_graph_alignment_receipts_checked': True,
          'family_size': 18, 'independent_bootstrap_draws': 100000, 'all_gates_reproduced': True,
          'maximum_arithmetic_difference': audit.MAX_ERROR, 'development_screen_passed': summary['development_screen_passed'],
          'point_estimate_stability_passed': summary['point_estimate_stability_passed'],
          'confirmation_quality_opened': False, 'production_promotion': False,
          'scope': 'Independent fullmap/geometry/seed/graph/role/18family arithmetic audit on olddevelopment. Bound publickernel and exhaustive-distance witnesses; no newconfirmation or bestseed selection.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
