"""Independent full coordinate and 45-family audit of the 3D strength response."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha
import audit_comparisons as audit
from audit_openalex_blends import scalar_clip
from audit_openalex_3d import distances_witness

OUT = H/'openalex-3d-strength-audit-v1'
STUDY = H/'openalex-3d-strength-v1'
CASES = {'weight025': .25, 'weight050': .50, 'weight075': .75,
         'selected085': .85, 'local100': 1.}
WITNESSES = [29, 197, 701, 1429, 2381, 3499, 4273, 4909]


def run():
    start = time.monotonic(); plan = read(H/'openalex-3d-strength-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    while not (STUDY/'terminal.json').exists(): audit.check(); time.sleep(5)
    summary = audit.terminal(STUDY); oldaudit = audit.terminal(H/'openalex-3d-audit-v3')
    assert oldaudit['all_gates_reproduced'] and not oldaudit['full3D_development_screen_passed']
    assert not (H/'openalex-confirmation3d-selection-v1.json').exists()
    metadata = read(ROOT/'validation/query-metadata.json'); audit.bind(ROOT/'validation/query-metadata.json')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy'); queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    for n in ['reference_store_rows.u32.npy', 'query_store_rows.u32.npy', 'query_source_rows.u32.npy']: audit.bind(C/'density-2m-v1'/n)
    np.testing.assert_array_equal(queries, np.arange(250000, 255000)); np.testing.assert_array_equal([r['store_row'] for r in metadata], queries)
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    assert len(refs) == 2000000 and not np.intersect1d(refs, np.arange(250000, 260000)).size
    pairs = {'selected': audit.controls(3)['selected']}
    base = np.load(audit.controls(3)['native'][0]); incumbent = np.load(pairs['selected'][0])
    localpath = H/'openalex-full3d-insert-v2/maps/local100/coordinates.f32.npy'; local = np.load(localpath); audit.bind(localpath)
    for case, weight in CASES.items():
        old = case in ['selected085', 'local100']
        folder = H/'openalex-full3d-insert-v2/maps'/case if old else STUDY/'maps'/case
        rec = audit.receipt(folder); path = folder/'coordinates.f32.npy'; audit.bind(path, rec['coordinate_sha256']); actual = np.load(path)
        proposed = np.empty_like(base)
        for axis in range(3): proposed[:, axis] = ((1-weight)*incumbent[:, axis].astype(np.float64)+weight*local[:, axis].astype(np.float64)).astype(np.float32)
        clipped = scalar_clip(base, proposed, actual)
        if not old:
            assert weight == rec['local_weight'] and 1-weight == rec['incumbent_weight'] and clipped == rec['native_cap5_active']
            assert rec['same_rule_for_all_references_and_queries'] and rec['rows'] == len(refs)+len(queries)
            audit.bind(localpath, rec['local_coordinate_sha256']); audit.bind(pairs['selected'][0], rec['incumbent_coordinate_sha256'])
        pairs[case] = (path, H/'openalex-full3d-scores-v2/scores'/case if old else STUDY/'scores'/case)
    values = {}; macros = {}; witnesses = 0
    for case, (path, folder) in pairs.items():
        values[case], macros[case] = audit.openalex_values(folder, path, metadata)
        audit.close(values[case].mean(0), summary['means'][case])
        for panel in ['original250k', 'density2m']:
            distances_witness(np.load(path), folder, panel, WITNESSES); witnesses += len(WITNESSES)
    assert [r['candidate'] for r in summary['comparisons']] == list(CASES)
    delta = np.concatenate([values[case]-values['selected'] for case in CASES], axis=1)
    audit.bind(STUDY/'differences.f64.npy'); np.testing.assert_array_equal(delta, np.load(STUDY/'differences.f64.npy'))
    audit.bind(STUDY/'bootstrap.f64.npy'); boot = np.load(STUDY/'bootstrap.f64.npy'); assert boot.shape == (100000, 45)
    rng = np.random.default_rng(2026102005)
    for i in range(100000):
        if i % 2000 == 0:
            audit.check(); write(OUT/'progress.json', {'status': 'independent_3D_strength_bootstrap', 'utc': now(), 'draws': i, 'total': 100000})
        rows = rng.integers(0, 5000, 5000); audit.close(delta[rows].mean(0), boot[i])
    ci = np.quantile(boot, [.025/45, 1-.025/45], axis=0).T
    centerspath = C/'hierarchical-preflight-v1/centers-3d.f64.npy'; audit.bind(centerspath); centers = np.load(centerspath)
    distance = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distance[:, 0] > .8*distance[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    assert summary['boundary_counts'] == {k: int(v.sum()) for k, v in masks.items()}
    passed = []
    for i, item in enumerate(summary['comparisons']):
        assert item['control'] == 'selected' and item['local_weight'] == CASES[item['candidate']]
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        worst = float(np.min(macros[item['candidate']]-macros['selected'])); audit.close(worst, item['minimum_cohort_macro_difference'])
        boundary = []
        for label, mask in masks.items():
            actual = change[mask].mean(0); audit.close(actual, item['boundary_differences'][label]); boundary.extend(actual)
        gain = bool(min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0)
        keep = bool(min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(boundary) >= -.01)
        assert item['tight_gain_passed'] == gain and item['retention_passed'] == keep and item['development_diagnostic_passed'] == (gain and keep)
        if gain and keep: passed.append(item['candidate'])
    assert summary['family_size'] == 45 and summary['bootstrap_seed'] == 2026102005 and summary['bootstrap_draws'] == 100000
    assert summary['original85decision_unchanged'] and summary['selected_candidate'] is None
    assert not any(summary[k] for k in ['confirmation_admission', 'new_confirmation_used', 'final_test_queries_used', 'production_promotion'])
    assert not (H/'openalex-confirmation3d-selection-v1.json').exists()
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-start,
          'all2005000coordinates_each_strength_reconstructed': True, 'full_distance_recall_and_continuity_witnesses': witnesses,
          'all45metrics_and100000paired_draws_reproduced': True, 'all_gates_reproduced': True,
          'development_diagnostic_passes': passed, 'maximum_arithmetic_difference': audit.MAX_ERROR,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'original85decision_unchanged': True, 'selected_candidate': None, 'confirmation_admission': False,
          'new_confirmation_used': False, 'production_promotion': False,
          'scope': 'Independent geometry/oldroles/cap/newdistance/continuity/cohort/seam/45family audit of exposed-development response curve. No replacement into failed85confirmation protocol ornewweightselection.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
