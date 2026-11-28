"""Independent audit of the two OpenAlex local-insertion maps and 54 contrasts."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha
import audit_comparisons as audit

OUT = H/'openalex-local-audit-v1'


def run():
    started = time.monotonic(); plan = read(H/'openalex-local-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    root = H/'openalex-local-scores-v1'; summary = audit.terminal(root)
    maps = H/'openalex-local-insert-v1'; ms = audit.terminal(maps)
    assert not ms['final_test_queries_used'] and not summary['final_test_queries_used'] and not summary['new_confirmation_used']
    metadata = read(ROOT/'validation/query-metadata.json'); audit.bind(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    pairs = audit.controls(2)
    for case in ['geometry', 'sourcevote']:
        pairs[case] = (maps/f'maps/{case}/coordinates.f32.npy', root/f'scores/{case}')
    values = {}; macros = {}
    for case, (coords, folder) in pairs.items():
        values[case], macros[case] = audit.openalex_values(folder, coords, metadata)
        audit.close(values[case].mean(0), summary['means'][case])
    native = np.load(audit.controls(2)['native'][0]); centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    distances = np.sort(np.linalg.norm(native[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distances[:, 0] > .8*distances[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    assert summary['boundary_counts'] == {k: int(v.sum()) for k, v in masks.items()}
    routes_root = H/'openalex-local-routes-v1'; rs = audit.terminal(routes_root)
    for name, digest in rs['files'].items(): audit.bind(routes_root/name, digest)
    rebuilt = {case: np.empty_like(native) for case in ['geometry', 'sourcevote']}
    seen = {case: np.zeros(len(native), np.uint8) for case in rebuilt}
    routes = {'geometry': np.load(routes_root/'geometry-route.i16.npy'), 'sourcevote': np.load(routes_root/'source-vote-route.i16.npy')}
    for w in range(128):
        key = f'2d-w{w:03d}'; folder = maps/key; rec = audit.receipt(folder)
        search = H/'openalex-local-search-v1'/key; sr = audit.receipt(search)
        rows = np.load(search/'map-rows.u32.npy'); points = np.load(folder/'coordinates.f32.npy')
        assert points.shape == (len(rows), 2) and np.isfinite(points).all()
        assert np.linalg.norm(points.astype(np.float64)-native[rows], axis=1).max() <= 5
        for case in rebuilt:
            take = routes[case][rows] == w; selected = rows[take]
            rebuilt[case][selected] = points[take]; seen[case][selected] += 1
    for case, points in rebuilt.items():
        assert np.all(seen[case] == 1)
        np.testing.assert_array_equal(points, np.load(pairs[case][0]))
    delta = np.concatenate([values[r['candidate']]-values[r['control']] for r in summary['comparisons']], axis=1)
    assert delta.shape == (5000, 54)
    intervals = audit.bootstrap_audit(delta, root, '', summary['bootstrap_seed'], 54)
    for i, item in enumerate(summary['comparisons']):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); ci = intervals[i*9:i*9+9]
        audit.close(mean, item['difference']); audit.close(ci, item['family95_intervals'])
        worst = float(np.min(macros[item['candidate']]-macros[item['control']]))
        audit.close(worst, item['minimum_cohort_macro_difference']); boundary = []
        for name, mask in masks.items():
            actual = change[mask].mean(0); audit.close(actual, item['boundary_differences'][name]); boundary.extend(actual)
        gain = min(mean[[0, 4]]) >= .005 and min(ci[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(boundary) >= -.01
        assert bool(gain) == item['tight_gain_passed'] and bool(keep) == item['retention_passed']
        assert bool(gain and keep) == item['screen_passed']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'bound_artifacts': len(audit.BINDINGS), 'reassembled_maps': 2, 'rows_each': len(native),
          'family_size': 54, 'comparisons': 6, 'bootstrap_explicit_draws': 256,
          'all_gates_reproduced': True, 'maximum_arithmetic_difference': audit.MAX_ERROR,
          'bindings_sha256': sha(OUT/'bindings.json'), 'scope': 'Independent saved-map assembly, cap, score arrays, cohort, boundary, CI and decision audit. No new quality or confirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
