"""Independent construction and statistics audit of the OpenAlex blend families."""
import math
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha
import audit_comparisons as audit

OUT = H/'openalex-blend-audit-v2'


def scalar_clip(base, proposed, actual):
    lengths = np.linalg.norm(proposed.astype(np.float64)-base, axis=1); active = lengths > 5
    np.testing.assert_array_equal(actual[~active], proposed[~active])
    for row in np.flatnonzero(active):
        delta = [float(b)-float(a) for a, b in zip(base[row], proposed[row])]
        length = math.sqrt(math.fsum(x*x for x in delta))
        expected = np.array([float(a)+x*5/length for a, x in zip(base[row], delta)], np.float32)
        for _ in range(17):
            if math.sqrt(math.fsum((float(a)-float(b))**2 for a, b in zip(expected, base[row]))) <= 5: break
            expected = np.array([np.nextafter(a, b) for a, b in zip(expected, base[row])], np.float32)
        np.testing.assert_allclose(expected, actual[row], atol=2e-6, rtol=1e-7)
    assert np.linalg.norm(actual.astype(np.float64)-base, axis=1).max() <= 5
    return int(active.sum())


def study(root):
    summary = audit.terminal(root); metadata = read(ROOT/'validation/query-metadata.json'); audit.bind(ROOT/'validation/query-metadata.json')
    pairs = audit.controls(2)
    pairs['geometry'] = (H/'openalex-local-insert-v1/maps/geometry/coordinates.f32.npy', H/'openalex-local-scores-v1/scores/geometry')
    if root.name == 'openalex-placement-mix-v1':
        pairs['shared_support_conditional'] = (H/'openalex-4m-full-scores-v1/maps/hard/conditional/coordinates.f32.npy', H/'openalex-4m-full-scores-v1/scores/conditional')
    cases = sorted(set(r['candidate'] for r in summary['comparisons']))
    for case in cases: pairs[case] = (root/f'maps/{case}/coordinates.f32.npy', root/f'scores/{case}')
    values = {}; macros = {}
    for case, (coords, folder) in pairs.items():
        values[case], macros[case] = audit.openalex_values(folder, coords, metadata, require_aggregate_receipt=case not in cases)
        audit.close(values[case].mean(0), summary['means'][case])
    base = np.load(pairs['native'][0]); incumbent = np.load(pairs['selected'][0]); local = np.load(pairs['geometry'][0])
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy'); audit.bind(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    for case in cases:
        path = pairs[case][0]; record = read(path.parent/'complete.json'); audit.bind(path.parent/'complete.json')
        parent = np.load(pairs['shared_support_conditional'][0]) if case.startswith('shared') else incumbent
        if case == 'seam075':
            wp = root/'native-margin-local-weight.f64.npy'; audit.bind(wp, record['native_margin_weight_sha256'])
            weight = np.load(wp); assert weight.shape == (len(base), 1) and weight.min() >= .75 and weight.max() <= 1
            witness = np.sort(np.random.default_rng(2026101959).choice(len(base), 4096, replace=False))
            for row in witness:
                distance = sorted(math.hypot(float(base[row, 0])-x, float(base[row, 1])-y) for x, y in centers)
                ratio = distance[0]/distance[1] if distance[1] else 1
                t = max(0., min(1., (ratio-.7)/.2)); expected = .75+.25*t*t*(3-2*t)
                assert abs(expected-weight[row, 0]) <= 1e-15
        else: weight = record['local_weight']
        proposed = ((1-weight)*parent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
        active = scalar_clip(base, proposed, np.load(path)); assert active == record['native_cap5_active']
    distances = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distances[:, 0] > .8*distances[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    assert summary['boundary_counts'] == {k: int(v.sum()) for k, v in masks.items()}
    delta = np.concatenate([values[r['candidate']]-values[r['control']] for r in summary['comparisons']], axis=1)
    family = summary['family_size']; assert delta.shape == (5000, family)
    intervals = audit.bootstrap_audit(delta, root, '', summary['bootstrap_seed'], family); admitted = []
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
        if gain and keep and item['control'] == 'selected': admitted.append(item['candidate'])
    assert admitted == summary['admitted_on_development_only']
    assert not summary['final_test_queries_used'] and not summary['new_confirmation_used'] and not summary['production_promotion']
    return {'study': root.name, 'family_size': family, 'maps_reconstructed': len(cases), 'seam_scalar_witnesses': 4096 if 'seam075' in cases else 0,
            'missing_aggregate_receipts_handled_by_independent_reconstruction': cases,
            'development_admitted': admitted, 'summary_sha256': audit.bind(root/'summary.json')}


def run():
    start = time.monotonic(); plan = read(H/'openalex-blend-audit-intent-v2.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    studies = [study(H/name) for name in ['openalex-local-blend-v1', 'openalex-placement-mix-v1']]
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'studies': studies, 'bound_artifacts': len(audit.BINDINGS), 'all_gates_reproduced': True,
          'bootstrap_explicit_draws_each_family': 256, 'maximum_arithmetic_difference': audit.MAX_ERROR,
          'bindings_sha256': sha(OUT/'bindings.json'), 'scope': 'Independent mixture geometry, cap, saved metrics/cohorts/boundary, paired intervals and decisions. No new quality or confirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
