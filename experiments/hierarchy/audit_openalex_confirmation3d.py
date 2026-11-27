"""Independent frozen-confirmation geometry, identity, metric and decision audit."""
import math
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha
import audit_comparisons as audit
from audit_openalex_blends import scalar_clip

OUT = H/'openalex-confirmation3d-audit-v3'
STUDY = H/'openalex-confirmation3d-scores-v3'
ROLES = H/'openalex-confirmation3d-roles-v3'
SEARCH = H/'openalex-confirmation3d-search-v3'
LOCAL = H/'openalex-confirmation3d-local-v3'
PARENT = H/'openalex-confirmation3d-incumbent-v3'
NATIVE = H/'openalex-confirmation3d-native-v3'
TRUTH = H/'openalex-confirmation3d-truth-v3'
WITNESSES = [17, 83, 619, 1023, 2047, 3171, 4081, 4973]


def distances_witness(points, folder, panel):
    """Full distances and sorted ranks, without production tree/scoring code."""
    n = 250000 if panel == 'original250k' else 2000000
    ref = points[:n].astype(np.float64); queries = points[2000000:].astype(np.float64)
    truth = TRUTH/panel; ptr = np.load(truth/'offsets.u64.npy')
    ids = np.load(truth/'reference_indices.u32.npy'); mass = np.load(truth/'mass.f64.npy')
    record = read(folder/panel/'score.json'); budgets = record['budgets']
    recall = np.load(folder/panel/'recall.f64.npy'); continuity = np.load(folder/panel/'continuity.f64.npy')
    for row in WITNESSES:
        audit.check(); delta = ref-queries[row]
        dist = np.sqrt(delta[:, 0]**2+delta[:, 1]**2+delta[:, 2]**2); ordered = np.sort(dist)
        begin, end = ptr[row:row+2]; relevant = ids[begin:end]; weights = mass[begin:end]
        actual = []
        for budget in budgets:
            boundary = ordered[budget-1]; eps = 8*np.finfo(np.float64).eps*max(1., boundary)
            inside = np.searchsorted(ordered, boundary-eps, side='right')
            outside = np.searchsorted(ordered, boundary+eps, side='right')
            assert inside < budget <= outside
            credit = (budget-inside)/(outside-inside)
            inclusion = [1. if dist[i] <= boundary-eps else credit if dist[i] <= boundary+eps else 0. for i in relevant]
            actual.append(math.fsum(float(w)*v for w, v in zip(weights, inclusion))/15)
        audit.close(actual, recall[row])
        penalties = []
        for i, weight in zip(relevant, weights):
            radius = dist[i]; eps = 8*np.finfo(np.float64).eps*max(1., radius)
            low = int(np.searchsorted(ordered, radius-eps, side='right'))
            high = int(np.searchsorted(ordered, radius+eps, side='right')); assert high > low
            penalty = math.fsum(max(0, rank-15) for rank in range(low+1, high+1))/(high-low)
            penalties.append(float(weight)*penalty)
        denominator = sum(rank-15 for rank in range(n-14, n+1))
        audit.close(1-math.fsum(penalties)/denominator, continuity[row])


def run():
    from openalex_confirmation3d_common import gate
    if not gate(OUT, 'audit'): return
    start = time.monotonic(); plan = read(H/'openalex-confirmation3d-audit-intent-v3.json'); write(OUT/'contract.json', plan)
    while not (STUDY/'terminal.json').exists(): audit.check(); time.sleep(5)
    summary = audit.terminal(STUDY)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    selection = read(H/'openalex-confirmation3d-selection-v1.json')
    assert selection['candidate'] == 'selected085' and selection['bootstrap_seed'] == 2026101974
    upstream = {}
    for folder in [ROLES, SEARCH, LOCAL, PARENT, NATIVE, TRUTH]:
        record = audit.terminal(folder); upstream[folder.name] = record
        for name, digest in record.get('files', {}).items(): audit.bind(folder/name, digest)
    roles = upstream[ROLES.name]; ids = np.load(ROLES/'query_store_rows.u32.npy'); sourceids = np.load(ROLES/'query_source_rows.u32.npy')
    assert len(ids) == 5000 and np.all(np.diff(ids) > 0) and ids.min() >= 15000000
    metadata = read(ROLES/'query-metadata.json')
    np.testing.assert_array_equal(ids, [r['store_row'] for r in metadata]); np.testing.assert_array_equal(sourceids, [r['row'] for r in metadata])
    audit.bind(ROLES/'input-bindings.json', roles['input_bindings_sha256'])
    bindings = read(ROLES/'input-bindings.json')
    for item in roles['exclusions']:
        p = item['path']; audit.bind(p, bindings[p]); other = np.load(p, mmap_mode='r')
        assert not np.isin(ids, other).any(), p
    previous2D = H/'openalex-confirmation-roles-v1/query_store_rows.u32.npy'
    assert str(previous2D) in bindings
    audit.bind(previous2D, bindings[str(previous2D)])
    assert not np.intersect1d(ids, np.load(previous2D)).size
    assert roles['selection_seed'] == 2026101973
    roots = {p: TRUTH/p for p in ['original250k', 'density2m']}
    for panel, folder in roots.items():
        record = audit.receipt(folder); assert record['query_role_sha256'] == audit.bind(ROLES/'query_store_rows.u32.npy')
        ptr = np.load(folder/'offsets.u64.npy'); mass = np.load(folder/'mass.f64.npy')
        audit.close(np.add.reduceat(mass, ptr[:-1].astype(np.int64)), np.full(5000, 15.))
    route = np.load(SEARCH/'geometry-route.i16.npy'); audit.bind(SEARCH/'geometry-route.i16.npy', upstream[SEARCH.name]['geometry_route_sha256'])
    centers = np.load(C/'hierarchical-preflight-v1/centers-3d.f64.npy'); audit.bind(C/'hierarchical-preflight-v1/centers-3d.f64.npy')
    native = np.load(NATIVE/'native-3d.f32.npy'); reconstructed = np.empty_like(native); seen = np.zeros(5000, np.uint8)
    for row in range(5000):
        ds = [math.dist(native[row], center) for center in centers]
        assert route[row] == min(range(128), key=lambda j: (ds[j], j))
    audit.receipt(SEARCH/'global')
    for w in range(128):
        key = f'3d-w{w:03d}'; sr = audit.receipt(SEARCH/key); lr = audit.receipt(LOCAL/key)
        assert sr['gate_passed'] and sr['all_routed_queries_CPU_audited']
        audit.bind(SEARCH/key/'complete.json', lr['search_receipt_sha256'])
        fit = H/'openalex-full3d-fits-v1'/key; fr = audit.receipt(fit)
        audit.bind(fit/'complete.json', lr['fit_receipt_sha256']); assert fr['alignment'] == lr['alignment']
        rows = np.load(SEARCH/key/'query-rows.u32.npy'); np.testing.assert_array_equal(rows, np.flatnonzero(route == w))
        raw = np.load(LOCAL/key/'raw-query.f32.npy'); actual = np.load(LOCAL/key/'coordinates.f32.npy'); a = lr['alignment']
        proposed = (a['scale']*raw.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']).astype(np.float32)
        if len(rows): scalar_clip(native[rows], proposed, actual)
        reconstructed[rows] = actual; seen[rows] += 1
    assert np.all(seen == 1)
    np.testing.assert_array_equal(reconstructed, np.load(LOCAL/'local-3d.f32.npy'))
    incumbent = np.load(PARENT/'selected-3d.f32.npy'); weight = .85
    proposed = ((1-weight)*incumbent.astype(np.float64)+weight*reconstructed.astype(np.float64)).astype(np.float32)
    scalar_clip(native, proposed, np.load(LOCAL/'selected085-3d.f32.npy'))
    originals = {case: pair[0] for case, pair in audit.controls(3).items()}
    originals.update(selected085=H/'openalex-full3d-insert-v2/maps/selected085/coordinates.f32.npy')
    newqueries = {'native': native, 'affine4M': np.load(PARENT/'affine4M-3d.f32.npy'), 'selected': incumbent,
                  'selected085': np.load(LOCAL/'selected085-3d.f32.npy')}
    values = {}; macros = {}
    for case, source in originals.items():
        audit.check(); folder = STUDY/'maps'/case; record = audit.receipt(folder)
        audit.bind(source, record['source_reference_map_sha256']); path = folder/'coordinates.f32.npy'
        audit.bind(path, record['coordinate_sha256']); points = np.load(path, mmap_mode='r')
        assert points.shape == (2005000, 3)
        np.testing.assert_array_equal(points[:2000000], np.load(source, mmap_mode='r')[:2000000])
        np.testing.assert_array_equal(points[2000000:], newqueries[case])
        values[case], macros[case] = audit.openalex_values(STUDY/'scores'/case, path, metadata, truth_roots=roots)
        audit.close(values[case].mean(0), summary['means'][case])
        for panel in roots: distances_witness(points, STUDY/'scores'/case, panel)
    order = ['selected', 'affine4M', 'native']; assert [v['control'] for v in summary['comparisons']] == order
    delta = np.concatenate([values['selected085']-values[c] for c in order], axis=1)
    audit.bind(STUDY/'differences.f64.npy'); np.testing.assert_array_equal(delta, np.load(STUDY/'differences.f64.npy'))
    audit.bind(STUDY/'bootstrap.f64.npy'); boot = np.load(STUDY/'bootstrap.f64.npy'); assert boot.shape == (100000, 27)
    rng = np.random.default_rng(2026101974)
    # Replay all100K draws, explicitly gathering paired rows; no production BLAS bootstrap.
    for i in range(100000):
        if i % 1000 == 0:
            audit.check(); write(OUT/'progress.json', {'status': 'independent_bootstrap_replay', 'utc': now(), 'draws': i, 'total': 100000})
        rows = rng.integers(0, 5000, 5000); audit.close(delta[rows].mean(0), boot[i])
    intervals = np.quantile(boot, [.025/27, 1-.025/27], axis=0).T
    distances = np.sort(np.linalg.norm(native.astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distances[:, 0] > .8*distances[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    assert summary['boundary_counts'] == {k: int(v.sum()) for k, v in masks.items()}
    for i, item in enumerate(summary['comparisons']):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); ci = intervals[i*9:i*9+9]
        audit.close(mean, item['difference']); audit.close(ci, item['family95_intervals'])
        worst = float(np.min(macros['selected085']-macros[item['control']]))
        audit.close(worst, item['minimum_cohort_macro_difference']); boundary = []
        for name, mask in masks.items():
            actual = change[mask].mean(0); audit.close(actual, item['boundary_differences'][name]); boundary.extend(actual)
        gain = min(mean[[0, 4]]) >= .005 and min(ci[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(boundary) >= -.01
        assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
        assert bool(gain and keep) == item['confirmation_screen_passed']
    opened = read(STUDY/'quality-opened.json'); audit.bind(STUDY/'quality-opened.json', summary['quality_opened_receipt_sha256'])
    assert selection['utc'] < roles['utc'] < opened['utc']
    assert summary['confirmation_screen_passed'] == summary['comparisons'][0]['confirmation_screen_passed']
    assert summary['selection_unchanged'] and summary['confirmation_quality_opened'] and not summary['production_promotion'] and not summary['final_test_queries_used']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'all5000_routes_scalar_replayed': True, 'all5000_local_coordinates_reconstructed': True,
          'four_complete_maps_and_metadata_reconstructed': True, 'role_exclusions_rechecked': len(roles['exclusions']),
          'prior_hierarchy2D_confirmation_excluded': True,
          'new_exhaustive_map_witness_queries_each_panel_and_case': WITNESSES,
          'independent_bootstrap_draws': 100000, 'family_size': 27, 'all_gates_reproduced': True,
          'maximum_arithmetic_difference': audit.MAX_ERROR, 'confirmation_screen_passed': summary['confirmation_screen_passed'],
          'score_summary_sha256': audit.bind(STUDY/'summary.json'), 'production_promotion': False,
          'scope': 'Independent identity exclusions, all local query geometry, fixed reference prefixes, four maps,64 full-distance recall/continuity witnesses, every bootstrap draw, cohorts, boundaries and unchanged gates. No production scoring/placement code imported; no reselection.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
