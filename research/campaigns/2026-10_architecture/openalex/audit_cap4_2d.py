"""Replay geometry, six-cell contrasts, explicit resampling and decisions."""
from cap4_2d_common import *


def audit(check, metadata, truths):
    started = time.monotonic(); summary = read(STUDY/'summary.json')
    checked(STUDY/'contract.json', summary['contract_sha256'])
    checked(STUDY/'bootstrap-differences.f64.npy', summary['bootstrap_sha256'])
    checked(STUDY/'paired-query-differences.f64.npy', summary['paired_query_differences_sha256'])
    values, records, witnesses, geometry = {}, {}, {}, {}
    for branch in ['original', 'learned']:
        item = paths(branch); folder = STUDY/(branch+'4')
        direct, target = np.load(item['direct']), np.load(item['mode'])
        radius, anchors = np.load(item['radius']), np.load(item['anchors']).astype(np.float64)
        points = np.load(folder/'coordinates.f32.npy')
        assert direct.shape == target.shape == points.shape == (2005000, 2)
        assert anchors.shape == (2000000, 2) and radius.shape == (2005000,)
        assert all(np.isfinite(x).all() for x in [direct, target, points, anchors, radius])
        assert np.all(radius >= 0)
        completion = read(folder/'complete.json'); binding = completion['binding']
        checked(STUDY/'contract.json', binding['contract_sha256'])
        checked(folder/'coordinates.f32.npy', binding['coordinate_sha256'])
        checked(folder/'geometry.json', completion['geometry_sha256'])
        assert binding == read(folder/'geometry.json')['binding']
        for key in ['direct', 'mode', 'radius', 'anchors']:
            checked(item[key], binding[key+'_sha256'])
        selected = [0, 1, 250000, 1999999, 2000000, 2004999]
        for row in selected:
            check('auditing_exhaustive_radius', branch=branch, row=row)
            distances = np.sqrt(np.sum((anchors-direct[row].astype(np.float64))**2, axis=1))
            np.testing.assert_allclose(radius[row], np.partition(distances, 14)[14], atol=1e-14, rtol=1e-12)
            displacement = [float(target[row, j])-float(direct[row, j]) for j in range(2)]
            length = sum(v*v for v in displacement)**.5
            fraction = min(1., 4*float(radius[row])/length) if length else 0.
            scalar = np.array([float(direct[row, j])+fraction*displacement[j] for j in range(2)], dtype=np.float32)
            np.testing.assert_array_equal(points[row], scalar)
        fractions = np.empty(len(direct)); maximum_excess = 0.
        for begin in range(0, len(direct), 16384):
            check('auditing_all_coordinates', branch=branch)
            end = min(begin+16384, len(direct)); old = direct[begin:end].astype(np.float64)
            movement = target[begin:end].astype(np.float64)-old
            length = np.sqrt(np.sum(movement*movement, axis=1))
            factor = np.zeros(len(old)); positive = length > 0
            factor[positive] = np.minimum(1., 4*radius[begin:end][positive]/length[positive])
            fractions[begin:end] = factor
            np.testing.assert_array_equal((old+factor[:, None]*movement).astype(np.float32), points[begin:end])
            excess = np.sqrt(np.sum((points[begin:end].astype(np.float64)-old)**2, axis=1))-4*radius[begin:end]
            assert np.all(excess <= 4*np.finfo(np.float32).eps*np.maximum(1., np.sqrt(np.sum(old*old, axis=1))))
            maximum_excess = max(maximum_excess, float(excess.max()))
        record = read(folder/'geometry.json')
        np.testing.assert_equal(np.quantile(fractions, [0, .1, .5, .9, 1]), record['fraction_quantiles'])
        np.testing.assert_equal(np.quantile(fractions[2000000:], [0, .1, .5, .9, 1]), record['query_fraction_quantiles'])
        np.testing.assert_equal(np.mean(fractions == 1), record['fraction_fully_moved'])
        geometry[branch] = {'all_coordinates_reproduced_exactly': True, 'exhaustive_radius_and_scalar_rows': selected,
                            'maximum_float32_movement_excess': maximum_excess}
        for level, coordinate in [(0, direct), (2, np.load(item['cap2'])), (4, points)]:
            key = branch+str(level); score_folder = folder if level == 4 else item[f'control{level}']
            values[key], records[key], witnesses[key] = verify_metrics(score_folder, coordinate, metadata, truths, check)
            np.testing.assert_allclose(values[key].mean(axis=0), summary['means'][key], atol=1e-14, rtol=0)
            for panel in BUDGETS:
                path = folder/'coordinates.f32.npy' if level == 4 else item['direct' if level == 0 else 'cap2']
                checked(path, records[key][panel]['binding']['coordinate_sha256'])
                if level == 4:
                    checked(folder/panel/'score.json', completion['score_sha256'][panel])
                    assert records[key][panel]['binding'] == binding
    names = ['original0', 'original2', 'original4', 'learned0', 'learned2', 'learned4']
    matrix = np.array([[-1, 0, 1, 0, 0, 0], [0, -1, 1, 0, 0, 0], [0, 0, 0, -1, 0, 1],
        [-1, 0, 0, 0, 0, 1], [0, 0, 0, 0, -1, 1], [0, 0, -1, 0, 0, 1], [0, 1, -1, 0, -1, 1]])
    delta = np.einsum('ck,kqm->qcm', matrix, np.stack([values[key] for key in names])).reshape(5000, FAMILY)
    np.testing.assert_allclose(delta, np.load(STUDY/'paired-query-differences.f64.npy'), atol=4e-16, rtol=0)
    replay = explicit_bootstrap(delta, DRAWS, SEED, check)
    production = np.load(STUDY/'bootstrap-differences.f64.npy')
    np.testing.assert_allclose(replay, production, atol=5e-14, rtol=0)
    ci = np.quantile(replay, [.025/FAMILY, 1-.025/FAMILY], axis=0).T
    decisions = []
    assert len(summary['comparisons']) == 7
    for i, row in enumerate(summary['comparisons']):
        assert (row['candidate'], row['control'], row['kind']) == DEFINITIONS[i]
        mean, intervals = delta[:, i*9:(i+1)*9].mean(axis=0), ci[i*9:(i+1)*9]
        np.testing.assert_allclose(mean, row['difference'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(intervals, row['family95_intervals'], atol=5e-14, rtol=0)
        if row['control'] is None:
            continue
        a, b = records[row['candidate']], records[row['control']]
        minimum = min(float(np.min(np.asarray(a[p]['cohort_macro'][f])-np.asarray(b[p]['cohort_macro'][f])))
                      for p in BUDGETS for f in ['field', 'decade', 'type'])
        np.testing.assert_equal(minimum, row['minimum_cohort_macro_difference'])
        if row['kind'] == 'descriptive':
            assert 'screen' not in row
            continue
        retained = all(mean[j] >= -.005 for j in [1, 2, 3, 5, 6, 7, 8]) and minimum >= -.01
        improved = all(intervals[j, 0] > 0 for j in [0, 4])
        improved = improved and all(mean[j] >= .01 if row['kind'] == 'primary' else mean[j] > 0 for j in [0, 4])
        assert row['screen'] == {'retention_passed': bool(retained), 'tight_requirement_passed': bool(improved),
                                  'passed': bool(retained and improved)}
        decisions.append((row['candidate'], bool(retained and improved)))
    assert summary['candidate_passed'] == {branch+'4': all(passed for name, passed in decisions if name == branch+'4')
                                           for branch in ['original', 'learned']}
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'worker_sha256': sha256(Path(__file__)),
        'geometry': geometry, 'metric_witnesses': witnesses, 'all63_contrasts_intervals_and_decisions_reproduced': True,
        'explicit_vs_frequency_bootstrap_max_abs': float(np.max(abs(replay-production))),
        'seconds': time.monotonic()-started, 'final_test_queries_used': False})
