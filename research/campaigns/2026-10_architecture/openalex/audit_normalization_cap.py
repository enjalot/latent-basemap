"""Separate geometry, coefficient-matrix, resampling and decision calculations."""
from scipy.spatial import cKDTree
from normalization_cap_common import *


def audit(check, anchor_ids, evaluation_ids, metadata, truths, source):
    started = time.monotonic()
    summary = read(STUDY/'summary.json')
    checked(STUDY/'contract.json', summary['contract_sha256'])
    checked(STUDY/'bootstrap-differences.f64.npy', summary['bootstrap_sha256'])
    checked(STUDY/'paired-query-differences.f64.npy', summary['paired_query_differences_sha256'])
    values, records, witnesses = {}, {}, {}
    nearest = np.load(C/'large-tsne-2m-v1/placement-search/nearest.u32.npy', mmap_mode='r')
    similarity = np.load(C/'large-tsne-2m-v1/placement-search/cosine.f32.npy', mmap_mode='r')
    geometry_audits = {}
    for d in [2, 3]:
        check('auditing_geometry', dimension=d)
        folder = STUDY/f'geometry-{d}d'; receipt = read(folder/'complete.json')
        checked(STUDY/'contract.json', receipt['contract_sha256'])
        for name, digest in receipt['files'].items():
            checked(folder/name, digest)
        checked(learned_path(d), receipt['direct_coordinates_sha256'])
        checked(STUDY/f'{d}d-learned-cap2/coordinates.f32.npy', receipt['coordinates_sha256'])
        anchors = np.load(folder/'anchors.f32.npy')
        direct = np.load(learned_path(d))
        placed = np.load(folder/'mode.f32.npy')
        radii = np.load(folder/'radius.f64.npy')
        capped = np.load(STUDY/f'{d}d-learned-cap2/coordinates.f32.npy')
        assert anchors.shape == (2000000, d) and direct.shape == placed.shape == capped.shape == (2005000, d)
        assert radii.shape == (2005000,) and np.all(radii >= 0)
        positions = anchors.astype(np.float64)
        spacing = cKDTree(positions).query(positions, k=2, workers=4)[0][:, 1]
        np.testing.assert_equal(2*float(np.median(spacing)), receipt['bandwidth'])
        selected = [0, 1, 271, 250000, 1999999, 2000000, 2004999]
        for row in selected:
            check('auditing_mode_and_radius', dimension=d, row=row)
            np.testing.assert_allclose(placed[row], scalar_placement(similarity[row], nearest[row], anchors,
                                       receipt['bandwidth']), atol=1e-7, rtol=1e-7)
            all_distances = np.sqrt(np.sum((positions-direct[row].astype(np.float64))**2, axis=1))
            np.testing.assert_allclose(radii[row], np.partition(all_distances, 14)[14], atol=1e-14, rtol=1e-12)
        maximum_excess = 0.
        for begin in range(0, len(direct), 16384):
            check('auditing_full_cap_formula', dimension=d)
            end = min(begin+16384, len(direct))
            old, target = direct[begin:end].astype(np.float64), placed[begin:end].astype(np.float64)
            movement = target-old
            length = np.sqrt(np.sum(movement*movement, axis=1))
            fraction = np.zeros(len(old))
            nonzero = length > 0
            fraction[nonzero] = np.minimum(1., 2*radii[begin:end][nonzero]/length[nonzero])
            expected = (old+fraction[:, None]*movement).astype(np.float32)
            np.testing.assert_array_equal(expected, capped[begin:end])
            excess = np.sqrt(np.sum((capped[begin:end].astype(np.float64)-old)**2, axis=1))-2*radii[begin:end]
            allowance = 4*np.finfo(np.float32).eps*np.maximum(1., np.sqrt(np.sum(old*old, axis=1)))
            assert np.all(excess <= allowance)
            maximum_excess = max(maximum_excess, float(excess.max()))
        # Different batch shape, fixed seed chosen before the combination scores.
        anchor_witness = np.random.default_rng(SEED+d).choice(2000000, 32, replace=False)
        net = model(d)
        inputs = normalized(source[anchor_ids[anchor_witness]]).astype(np.float32)
        source._mmap.madvise(mmap.MADV_DONTNEED)
        with torch.inference_mode():
            expected = net(torch.from_numpy(inputs)).numpy()
        np.testing.assert_allclose(anchors[anchor_witness], expected, atol=1e-5, rtol=1e-5)
        geometry_audits[str(d)] = {'scalar_mode_and_exhaustive_radius_rows': selected,
            'all_cap_coordinates_reproduced_exactly': True, 'bandwidth_full_anchor_replay': True,
            'anchor_inference_witness_rows': anchor_witness.tolist(),
            'maximum_float32_movement_excess': maximum_excess}
        for name, score_folder, points in [
            ('original-direct', C/f'native-local-cap-v1/control-{d}d', np.load(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy')),
            ('original-cap2', C/f'native-local-cap-v1/{d}d-cap200', np.load(C/f'native-local-cap-v1/{d}d-cap200/coordinates.f32.npy')),
            ('learned-direct', STUDY/f'{d}d-learned-direct', direct),
            ('learned-cap2', STUDY/f'{d}d-learned-cap2', capped)]:
            key = f'{d}d-{name}'
            values[key], records[key], witnesses[key] = verify_metrics(score_folder, points, metadata, truths, check)
            np.testing.assert_allclose(values[key].mean(axis=0), summary['means'][key], atol=1e-14, rtol=0)
            if name.startswith('learned'):
                completion = read(score_folder/'complete.json')
                for panel, digest in completion['scores'].items():
                    checked(score_folder/panel/'score.json', digest)
                    assert records[key][panel]['binding'] == completion['binding']
                coordinate_path = learned_path(d) if name == 'learned-direct' else score_folder/'coordinates.f32.npy'
                checked(coordinate_path, completion['binding']['coordinate_sha256'])
                checked(STUDY/'contract.json', completion['binding']['contract_sha256'])
    # Build all eight contrasts independently from a four-cell coefficient matrix.
    matrix = np.array([[0, 0, -1, 1], [-1, 0, 0, 1], [0, -1, 0, 1], [1, -1, -1, 1]])
    differences = []
    for d in [2, 3]:
        cells = np.stack([values[f'{d}d-{name}'] for name in
                          ['original-direct', 'original-cap2', 'learned-direct', 'learned-cap2']])
        differences.append(np.einsum('ck,kqm->qcm', matrix, cells).reshape(5000, 36))
    delta = np.concatenate(differences, axis=1)
    np.testing.assert_allclose(delta, np.load(STUDY/'paired-query-differences.f64.npy'), atol=4e-16, rtol=0)
    replay = explicit_bootstrap(delta, DRAWS, SEED, check)
    production = np.load(STUDY/'bootstrap-differences.f64.npy')
    np.testing.assert_allclose(replay, production, atol=5e-14, rtol=0)
    intervals = np.quantile(replay, [.025/FAMILY, 1-.025/FAMILY], axis=0).T
    decisions = []
    for i, row in enumerate(summary['comparisons']):
        mean = delta[:, i*9:(i+1)*9].mean(axis=0); ci = intervals[i*9:(i+1)*9]
        np.testing.assert_allclose(mean, row['difference'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(ci, row['family95_intervals'], atol=5e-14, rtol=0)
        if row['control'] is None:
            continue
        d = row['dimension']; other = records[f"{d}d-{row['control']}"]
        candidate = records[f'{d}d-learned-cap2']
        minimum = min(np.min(np.asarray(candidate[p]['cohort_macro'][f])-np.asarray(other[p]['cohort_macro'][f]))
                      for p in BUDGETS for f in ['field', 'decade', 'type'])
        np.testing.assert_equal(minimum, row['minimum_cohort_macro_difference'])
        retained = all(mean[j] >= -.005 for j in [1, 2, 3, 5, 6, 7, 8]) and minimum >= -.01
        if row['control'] == 'original-cap2':
            improved = min(mean[2], mean[7]) >= .005 and ci[2, 0] > 0 and ci[7, 0] > 0
            improved = improved and mean[0] >= -.005 and mean[4] >= -.005
        else:
            improved = mean[0] >= .01 and mean[4] >= .01 and ci[0, 0] > 0 and ci[4, 0] > 0
        assert row['screen'] == {'passed': bool(retained and improved),
            'retention_passed': bool(retained), 'improvement_passed': bool(improved)}
        decisions.append({'dimension': d, 'control': row['control'], 'passed': bool(retained and improved)})
    assert summary['candidate_passed'] == {str(d): all(r['passed'] for r in decisions if r['dimension'] == d) for d in [2, 3]}
    assert not torch.cuda.is_initialized()
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'worker_sha256': sha256(Path(__file__)),
        'geometry': geometry_audits, 'metric_witnesses': witnesses,
        'all72_contrasts_and_intervals_reproduced': True, 'all_decisions_reproduced': True,
        'explicit_vs_frequency_bootstrap_max_abs': float(np.max(abs(replay-production))),
        'seconds': time.monotonic()-started, 'final_test_queries_used': False})
