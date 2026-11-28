"""Independent construction, full-distance and statistical audits of both3D tests."""
import math
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha
import audit_comparisons as audit
from audit_openalex_blends import scalar_clip

OUT = H/'openalex-3d-audit-v3'
WINDOWS = list(range(0, 128, 16))
FULL_WITNESSES = [17, 83, 619, 1023, 2047, 3171, 4081, 4973]


def wait(folder, success=True):
    while not (folder/'terminal.json').exists(): audit.check(); time.sleep(5)
    if success: return audit.terminal(folder)


def distances_witness(points, folder, panel, witnesses):
    n = 250000 if panel == 'original250k' else 2000000
    truth = ROOT/'validation/source-truth' if panel == 'original250k' else C/'density-2m-v1/source-truth'
    for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']: audit.bind(truth/name)
    ptr = np.load(truth/'offsets.u64.npy'); relevant_all = np.load(truth/'reference_indices.u32.npy'); mass = np.load(truth/'mass.f64.npy')
    ref = points[:n].astype(np.float64); query = points[2000000:].astype(np.float64)
    report = read(folder/panel/'score.json'); recall = np.load(folder/panel/'recall.f64.npy'); continuity = np.load(folder/panel/'continuity.f64.npy')
    for row in witnesses:
        audit.check(); delta = ref-query[row]; distance = np.sqrt(delta[:, 0]**2+delta[:, 1]**2+delta[:, 2]**2)
        ordered = np.sort(distance); begin, end = ptr[row:row+2]; relevant = relevant_all[begin:end]; weights = mass[begin:end]
        actual = []
        for k in report['budgets']:
            boundary = ordered[k-1]; eps = 8*np.finfo(np.float64).eps*max(1., boundary)
            inside = int(np.searchsorted(ordered, boundary-eps, side='right')); outside = int(np.searchsorted(ordered, boundary+eps, side='right'))
            assert inside < k <= outside; credit = (k-inside)/(outside-inside)
            inclusion = [1. if distance[i] <= boundary-eps else credit if distance[i] <= boundary+eps else 0. for i in relevant]
            actual.append(math.fsum(float(w)*p for w, p in zip(weights, inclusion))/15)
        audit.close(actual, recall[row]); penalties = []
        for i, weight in zip(relevant, weights):
            radius = distance[i]; eps = 8*np.finfo(np.float64).eps*max(1., radius)
            low = int(np.searchsorted(ordered, radius-eps, side='right')); high = int(np.searchsorted(ordered, radius+eps, side='right')); assert high > low
            penalty = math.fsum(max(0, rank-15) for rank in range(low+1, high+1))/(high-low)
            penalties.append(float(weight)*penalty)
        denominator = sum(rank-15 for rank in range(n-14, n+1))
        audit.close(1-math.fsum(penalties)/denominator, continuity[row])


def subset_macros(folder, metadata, selected):
    # The cohort guard covers every saved recall budget, including budgets
    # absent from the nine primary mean/CI metrics. Form independent weights
    # over eligible groups and apply them to the complete raw metric matrix.
    arrays = []
    for panel in ['original250k', 'density2m']:
        for name in ['recall.f64.npy', 'continuity.f64.npy']:
            path = folder/panel/name; audit.bind(path)
            values = np.load(path); assert len(values) == 5000
            arrays.append(values.reshape(5000, -1))
    all_values = np.concatenate(arrays, axis=1)
    pieces = []; counts = {}
    for field in ['field', 'decade', 'type']:
        labels = np.asarray([r[field] or 'unknown' for r in metadata]); groups = []
        for label in sorted(set(labels[selected])):
            rows = selected[labels[selected] == label]
            if len(rows) >= 20: groups.append(rows)
        assert groups; counts[field] = len(groups)
        weights = np.zeros(5000, np.float64)
        for group in groups: weights[group] = 1./(len(groups)*len(group))
        pieces.extend(weights @ all_values)
    return np.asarray(pieces), counts


def study(full):
    start = time.monotonic(); label = 'full' if full else 'pilot'
    score = H/('openalex-full3d-scores-v2' if full else 'openalex-3d-transfer-scores-v1')
    maps = H/('openalex-full3d-insert-v2' if full else 'openalex-3d-transfer-insert-v1')
    search = H/('openalex-full3d-search-v2' if full else 'openalex-3d-transfer-search-v1')
    fits = H/('openalex-full3d-fits-v1' if full else 'openalex-4m-window-pilot-v1')
    graphs = H/('openalex-full3d-graphs-v1' if full else 'openalex-4m-window-graphs-pilot-v1')
    summary = wait(score); placed = audit.terminal(maps); sr = audit.terminal(search)
    audit.terminal(fits); audit.terminal(graphs)
    for name, digest in sr['files'].items(): audit.bind(search/name, digest)
    route = np.load(search/'geometry-route.i16.npy'); ids = np.load(search/'evaluation-store-rows.u32.npy')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy'); queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    for p in [C/'density-2m-v1/reference_store_rows.u32.npy', C/'density-2m-v1/query_store_rows.u32.npy', C/'support4m-graph-v1/anchor_store_rows.u32.npy']: audit.bind(p)
    np.testing.assert_array_equal(queries, np.arange(250000, 255000)); np.testing.assert_array_equal(ids, np.r_[refs, queries])
    anchors = np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy'); assert not np.intersect1d(ids, anchors).size
    native = np.load(audit.controls(3)['native'][0]); incumbent = np.load(audit.controls(3)['selected'][0])
    centerspath = C/'hierarchical-preflight-v1/centers-3d.f64.npy'; audit.bind(centerspath); centers = np.load(centerspath)
    witnesses = np.load(search/'route-witness-map-rows.u32.npy'); assert len(witnesses) == 4096
    # All5000development routes and the preselected4096reference/query route witnesses.
    for row in np.union1d(witnesses, np.arange(2000000, 2005000)):
        ds = [math.sqrt(math.fsum((float(x)-float(y))**2 for x, y in zip(native[row], center))) for center in centers]
        assert route[row] == min(range(128), key=lambda j: (ds[j], j))
    windows = list(range(128)) if full else WINDOWS; active = np.isin(route, windows)
    local = incumbent.copy(); seen = np.zeros(len(native), np.uint8); pilot_parity_rows = 0
    for w in windows:
        audit.check(); key = f'3d-w{w:03d}'; gr = audit.receipt(graphs/key); fr = audit.receipt(fits/key)
        qr = audit.receipt(search/key); pr = audit.receipt(maps/key)
        assert gr['graph_gate_passed'] and qr['local_source_search_gate_passed']
        assert (gr['dimension'], gr['window'], gr['rows']) == (3, w, 94118)
        assert (fr['dimension'], fr['window'], fr['epochs'], fr['negative_sample_rate']) == (3, w, 200, 60)
        gh = audit.bind(graphs/key/'complete.json'); assert gh == fr['graph_receipt_sha256'] == qr['graph_receipt_sha256']
        audit.bind(fits/key/'complete.json', pr['fit_receipt_sha256']); audit.bind(search/key/'complete.json', pr['search_receipt_sha256'])
        assert fr['alignment'] == pr['alignment'] and pr['fixed_reference_unchanged'] and pr['batch_replay_and_public_single_query_bitexact']
        for folder in [graphs/key, search/key]:
            recall = np.load(folder/'audit-recall.f64.npy'); assert recall.shape == (128, 2)
            assert min(recall.mean(0)) >= .995 and min(np.quantile(recall, .1, axis=0)) >= .99
        rows = np.load(maps/key/'map-rows.u32.npy'); np.testing.assert_array_equal(rows, np.flatnonzero(route == w))
        np.testing.assert_array_equal(rows, np.load(search/key/'map-rows.u32.npy'))
        a = fr['alignment']; rawfit = np.load(fits/key/'local.f32.npy')
        np.testing.assert_array_equal(a['scale']*rawfit.astype(np.float64) @ np.asarray(a['rotation'])+a['offset'], np.load(fits/key/'aligned.f64.npy'))
        raw = np.load(maps/key/'raw-query.f32.npy'); actual = np.load(maps/key/'coordinates.f32.npy')
        proposed = (a['scale']*raw.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']).astype(np.float32)
        clipped = scalar_clip(native[rows], proposed, actual); assert clipped == pr['native_cap5_active']
        if full and w in WINDOWS:
            for name in ['raw-query.f32.npy', 'coordinates.f32.npy', 'map-rows.u32.npy']:
                old = H/'openalex-3d-transfer-insert-v1'/key/name; audit.bind(old); np.testing.assert_array_equal(np.load(old), np.load(maps/key/name))
            pilot_parity_rows += len(rows)
        local[rows] = actual; seen[rows] += 1
    np.testing.assert_array_equal(seen, active.astype(np.uint8)); np.testing.assert_array_equal(local[~active], incumbent[~active])
    pairs = audit.controls(3)
    for case in ['local100', 'selected085']:
        path = maps/f'maps/{case}/coordinates.f32.npy'; rec = audit.receipt(path.parent); audit.bind(path, rec['coordinate_sha256'])
        assert rec['same_rule_for_references_and_queries']; pairs[case] = (path, score/'scores'/case)
    np.testing.assert_array_equal(local, np.load(pairs['local100'][0]))
    proposed = ((1-.85)*incumbent.astype(np.float64)+.85*local.astype(np.float64)).astype(np.float32)
    scalar_clip(native, proposed, np.load(pairs['selected085'][0]))
    metadata = read(ROOT/'validation/query-metadata.json'); audit.bind(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], queries)
    selected = np.arange(5000) if full else np.flatnonzero(np.isin(route[-5000:], WINDOWS))
    if not full:
        np.testing.assert_array_equal(selected, np.load(search/'pilot-query-local.u32.npy'))
        assert len(selected) == summary['pilot_queries']
    witnessrows = FULL_WITNESSES if full else [int(np.flatnonzero(route[-5000:] == w)[0]) for w in WINDOWS]
    values = {}; macros = {}; subgroup = {}; groupcounts = None
    for case, (path, folder) in pairs.items():
        values[case], macros[case] = audit.openalex_values(folder, path, metadata)
        audit.close(values[case].mean(0), summary['means' if full else 'full5000_descriptive_means'][case])
        subgroup[case], groups = subset_macros(folder, metadata, selected)
        if groupcounts is None: groupcounts = groups
        assert groupcounts == groups
        if not full: audit.close(values[case][selected].mean(0), summary['pilot_means'][case])
        for panel in ['original250k', 'density2m']: distances_witness(np.load(path), folder, panel, witnessrows)
    order = ['selected', 'affine4M', 'native']; assert [r['control'] for r in summary['comparisons']] == order
    delta = np.concatenate([(values['selected085']-values[c])[selected] for c in order], axis=1)
    audit.bind(score/'differences.f64.npy'); np.testing.assert_array_equal(delta, np.load(score/'differences.f64.npy'))
    audit.bind(score/'bootstrap.f64.npy'); boot = np.load(score/'bootstrap.f64.npy'); assert boot.shape == (100000, 27)
    seed = 2026101972 if full else 2026101965; rng = np.random.default_rng(seed)
    for i in range(100000):
        if i % 2000 == 0:
            audit.check(); write(OUT/'progress.json', {'status': 'auditing_3D_explicit_bootstrap', 'study': label, 'utc': now(), 'draws': i, 'total': 100000})
        rows = rng.integers(0, len(selected), len(selected)); audit.close(delta[rows].mean(0), boot[i])
    ci = np.quantile(boot, [.025/27, 1-.025/27], axis=0).T
    distances = np.sort(np.linalg.norm(native[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distances[:, 0] > .8*distances[:, 1]; masks = {'seam': seam[selected], 'interior': ~seam[selected]}
    assert summary['boundary_counts'] == {k: int(v.sum()) for k, v in masks.items()}
    for i, item in enumerate(summary['comparisons']):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        worst = float(np.min((macros if full else subgroup)['selected085']-(macros if full else subgroup)[item['control']]))
        audit.close(worst, item['minimum_cohort_macro_difference']); boundary = []
        for label, mask in masks.items():
            actual = change[mask].mean(0); audit.close(actual, item['boundary_differences'][label]); boundary.extend(actual)
        gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(boundary) >= -.01
        assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
        if full: assert bool(gain and keep) == item['development_screen_passed']
        else:
            assert item['cohort_groups'] == groupcounts
            bywindow = {str(w): change[route[-5000:][selected] == w].mean(0) for w in WINDOWS}
            for w, actual in bywindow.items(): audit.close(actual, item['window_differences'][w])
            counts = [sum(row[k] >= 0 for row in bywindow.values()) for k in [0, 4]]
            assert counts == item['nonnegative_windows_original_dense_B15']; consistent = min(counts) >= math.ceil(.75*len(bywindow))
            assert bool(consistent) == item['region_consistency_passed'] and bool(gain and keep and consistent) == item['pilot_followup_admitted']
    if full:
        assert summary['development_screen_passed'] == summary['comparisons'][0]['development_screen_passed']
        audit.close((values['local100']-values['selected']).mean(0), summary['purelocal_minus_incumbent_descriptive'])
    else:
        change = (values['selected085']-values['selected']).mean(0); worst = float(np.min(macros['selected085']-macros['selected']))
        audit.close(change, summary['full5000_incumbent_difference']); audit.close(worst, summary['full5000_minimum_cohort_macro_difference'])
        keep = min(change) >= -.005 and worst >= -.01; assert bool(keep) == summary['full5000_retention_passed']
        assert bool(keep and summary['comparisons'][0]['pilot_followup_admitted']) == summary['full3D_followup_admitted']
        audit.close((values['local100']-values['selected'])[selected].mean(0), summary['purelocal_minus_incumbent_pilot_descriptive'])
    assert summary['family_size'] == 27 and summary['bootstrap_seed'] == seed and summary['bootstrap_draws'] == 100000
    assert not any(summary[k] for k in ['new_confirmation_used', 'final_test_queries_used', 'production_promotion'])
    label = 'full' if full else 'pilot'; write(OUT/f'{label}-bindings.json', audit.BINDINGS)
    result = {'status': 'passed', 'utc': now(), 'study': score.name, 'active_seconds': time.monotonic()-start,
              'full_map_assembly_and_scalar_cap': True, 'windows': len(windows), 'rows': 2005000,
              'all5000_development_routes_and4096_fixed_witnesses_scalar_checked': True,
              'new_independent_full_distance_query_panel_map_witnesses': len(witnessrows)*2*len(pairs),
              'independent_explicit_bootstrap_draws': 100000, 'family_size': 27, 'all_gates_reproduced': True,
              'pilot_coordinate_rows_reproduced_bitexact': pilot_parity_rows,
              'screen_passed': summary['development_screen_passed'] if full else summary['full3D_followup_admitted'],
              'maximum_arithmetic_difference': audit.MAX_ERROR, 'bound_artifacts': len(audit.BINDINGS),
              'bindings_sha256': sha(OUT/f'{label}-bindings.json'), 'score_summary_sha256': audit.bind(score/'summary.json'),
              'production_promotion': False}
    write(OUT/f'{label}-audit.json', result); return result


def run():
    queued = time.monotonic(); plan = read(H/'openalex-3d-audit-intent-v3.json'); write(OUT/'contract.json', plan)
    wait(H/'openalex-3d-audit-v2', success=False)
    # Wait for twelve fit CPUs to exit before rerunning the four-CPU audit.
    wait(H/'openalex-full3d-fits-v1')
    wait(H/'openalex-parallel-insert-canary-v1', success=False)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    results = [study(False), study(True)]
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-queued, 'studies': results,
          'all_gates_reproduced': True, 'full3D_development_screen_passed': results[1]['screen_passed'],
          'new_confirmation_used': False, 'final_test_queries_used': False, 'production_promotion': False,
          'scope': 'Independent 3D geometry/role/graph/search bindings, fullmap raw-query similarity andscalarcap reconstruction,80newfull-distance recall/continuitywitnesses perstudy,all100000explicit pairedbootstrapdraws per27family,cohorts/seams/windows/decisions. Sourcegraph exhaustive128witness arrays are bound andgates rechecked, not recomputed from embeddings. Pilot andfullreplication remain distinct prospective tests.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
