"""Independent arithmetic, radius, score and paired-family audit of local caps."""
from datetime import datetime
import math
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C / 'native-local-cap-code-v1'))
from campaign_native_local_cap import (ROOT, STUDY, BUDGETS, read, write_json, sha256, now,
    qualify, exhaustive_witnesses, continuity_witnesses, disk_guard)


def run():
    started = time.monotonic()
    launch = read(STUDY / 'launch.json')
    deadline = min(datetime.fromisoformat(launch['launched_utc']).timestamp()+900, 1792283127)
    def check():
        disk_guard(ROOT, .01*2**30)
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('Audit host limit')
        if time.time() >= deadline or time.monotonic()-started > 300:
            raise TimeoutError('Audit cap or original local-cap window')
    if (STUDY / 'result-audit.json').exists():
        raise FileExistsError('Preserve previous audit')
    plan, metadata, truths = qualify()
    result = read(STUDY / 'summary.json')
    if result['status'] != 'complete' or result['contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Unqualified summary')
    groups = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        groups[field] = [np.flatnonzero(labels == label) for label in sorted(set(labels))
                         if sum(labels == label) >= 20]
    deltas, radius_checks, rows = [], {}, []
    for dimension in [2, 3]:
        check()
        direct_folder = C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000'
        direct = np.load(direct_folder / 'coordinates.f32.npy', mmap_mode='r')
        mode = np.load(C / f'native-anchor-placement-2m-v1/{dimension}d/coordinates.f32.npy', mmap_mode='r')
        radii = np.load(STUDY / f'radius-{dimension}d.f64.npy')
        radius_receipt = read(STUDY / f'radius-{dimension}d.json')
        if sha256(STUDY / f'radius-{dimension}d.f64.npy') != radius_receipt['radii_sha256']:
            raise ValueError('Changed radii')
        anchor_path = C / f'training-generalization-v1/native-{dimension}d-training.f32.npy'
        anchors = np.asarray(np.load(anchor_path), dtype=np.float64)
        if sha256(anchor_path) != radius_receipt['anchor_coordinates_sha256']:
            raise ValueError('Changed radius anchors')
        fixed = [0, 1, 250000, 1999999, 2000000, 2004999]
        chosen = np.unique(np.r_[fixed, np.random.default_rng(2026101732+dimension).choice(len(direct), 1024, replace=False)])
        tree = cKDTree(anchors)
        expected = tree.query(np.asarray(direct[chosen], dtype=np.float64), k=[15], workers=4)[0][:, 0]
        np.testing.assert_allclose(radii[chosen], expected, atol=1e-14, rtol=1e-12)
        for index in fixed:
            distance = np.sqrt(np.sum((anchors-direct[index].astype(np.float64))**2, axis=1))
            np.testing.assert_allclose(radii[index], np.sort(distance)[14], atol=1e-14, rtol=1e-12)
        radius_checks[str(dimension)] = {'sampled_tree_query_rows': chosen.tolist(), 'full_anchor_scalar_rows': fixed}
        del anchors, tree
        controls = STUDY / f'control-{dimension}d'
        control_complete = read(controls / 'complete.json')
        for panel, previous in [('original250k', C / f'dose/constant-{dimension}d/u0300000'),
                                ('density2m', direct_folder)]:
            record = read(controls / panel / 'score.json')
            assert sha256(controls / panel / 'score.json') == control_complete['score_sha256'][panel]
            assert record['binding']['coordinate_sha256'] == sha256(direct_folder / 'coordinates.f32.npy')
            recall = np.load(controls / panel / 'recall.f64.npy')
            cont = np.load(controls / panel / 'continuity.f64.npy')
            np.testing.assert_array_equal(recall, np.load(previous / 'recall.f64.npy'))
            np.testing.assert_allclose(recall.mean(axis=0), record['recall'], atol=1e-14, rtol=0)
            np.testing.assert_allclose(cont.mean(), record['continuity'], atol=1e-14, rtol=0)
            n = 250000 if panel == 'original250k' else 2000000
            continuity_witnesses(direct[:n], direct[2000000:], *truths[panel], cont)
        np.testing.assert_array_equal(np.load(controls / 'original250k/continuity.f64.npy'),
            np.load(C / f'dose-cohorts-v1/{dimension}d/u0300000/continuity.f64.npy'))
        for candidate in [r for r in result['candidates'] if r['dimension'] == dimension]:
            check()
            name, multiplier = candidate['candidate'], candidate['multiplier']
            folder = STUDY / name
            completed = read(folder / 'complete.json')
            for key, value in completed.items():
                if key in candidate and candidate[key] != value:
                    raise ValueError('Summary differs from endpoint receipt')
            path = folder / 'coordinates.f32.npy'
            if sha256(path) != candidate['binding']['coordinate_sha256']:
                raise ValueError('Changed candidate coordinates')
            points = np.load(path, mmap_mode='r')
            fraction = np.empty(len(points))
            max_excess = 0.
            for begin in range(0, len(points), 16384):
                end = min(begin+16384, len(points))
                old = np.asarray(direct[begin:end], dtype=np.float64)
                difference = np.asarray(mode[begin:end], dtype=np.float64)-old
                length = np.sqrt(np.sum(difference*difference, axis=1))
                part = np.zeros(len(old))
                np.divide(multiplier*radii[begin:end], length, out=part, where=length != 0)
                part[part > 1] = 1
                expected = np.asarray(old+difference*part[:, None], dtype=np.float32)
                np.testing.assert_array_equal(points[begin:end], expected)
                fraction[begin:end] = part
                movement = np.sqrt(np.sum((points[begin:end].astype(np.float64)-old)**2, axis=1))
                excess = movement-multiplier*radii[begin:end]
                allowance = 4*np.finfo(np.float32).eps*np.maximum(1., np.sqrt(np.sum(old*old, axis=1)))
                assert np.all(excess <= allowance)
                max_excess = max(max_excess, float(excess.max()))
            np.testing.assert_array_equal(np.quantile(fraction, [0, .1, .5, .9, 1]), candidate['fraction_quantiles'])
            np.testing.assert_array_equal(np.quantile(fraction[2000000:], [0, .1, .5, .9, 1]), candidate['query_fraction_quantiles'])
            np.testing.assert_equal(max_excess, candidate['maximum_float32_movement_excess'])
            difference_parts, minimum_macro, witness_records = [], 1., {}
            for panel, budgets in BUDGETS.items():
                check()
                out = folder / panel
                record = read(out / 'score.json')
                control_folder = STUDY / f'control-{dimension}d' / panel
                control_record = read(control_folder / 'score.json')
                if sha256(out / 'score.json') != candidate['score_sha256'][panel]:
                    raise ValueError('Changed score receipt')
                if record['binding'] != candidate['binding'] or record['final_test_queries_used']:
                    raise ValueError('Changed score binding')
                for source_folder, info in [(out, record), (control_folder, control_record)]:
                    assert sha256(source_folder / 'recall.f64.npy') == info['recall_sha256']
                    assert sha256(source_folder / 'continuity.f64.npy') == info['continuity_sha256']
                values, control = np.load(out / 'recall.f64.npy'), np.load(control_folder / 'recall.f64.npy')
                cont, control_c = np.load(out / 'continuity.f64.npy'), np.load(control_folder / 'continuity.f64.npy')
                np.testing.assert_allclose(values.mean(axis=0), record['recall'], atol=1e-14, rtol=0)
                np.testing.assert_allclose(cont.mean(), record['continuity'], atol=1e-14, rtol=0)
                for field, members in groups.items():
                    macro = np.mean([values[index].mean(axis=0) for index in members], axis=0)
                    control_macro = np.mean([control[index].mean(axis=0) for index in members], axis=0)
                    np.testing.assert_allclose(macro, record['cohort_macro'][field], atol=1e-14, rtol=0)
                    np.testing.assert_allclose(control_macro, control_record['cohort_macro'][field], atol=1e-14, rtol=0)
                    minimum_macro = min(minimum_macro, float((macro-control_macro).min()))
                    cmacro = np.mean([cont[index].mean() for index in members])
                    np.testing.assert_allclose(cmacro, record['continuity_cohort_macro'][field], atol=1e-14, rtol=0)
                n = 250000 if panel == 'original250k' else 2000000
                witness_records[panel] = {
                    'recall': exhaustive_witnesses(points[:n], points[2000000:], *truths[panel], values, budgets),
                    'continuity': continuity_witnesses(points[:n], points[2000000:], *truths[panel], cont)}
                selected = [15, 250, 2000] if panel == 'original250k' else budgets
                difference_parts.extend(values[:, budgets.index(k)]-control[:, budgets.index(k)] for k in selected)
                difference_parts.append(cont-control_c)
            delta = np.stack(difference_parts, axis=1)
            np.testing.assert_allclose(delta.mean(axis=0), candidate['difference'], atol=1e-14, rtol=0)
            np.testing.assert_allclose(minimum_macro, candidate['minimum_cohort_macro_difference'], atol=1e-14, rtol=0)
            deltas.append(delta)
            rows.append({'candidate': name, 'all_coordinate_arithmetic_exact': True,
                         'movement_rounding_allowance': 'passed', 'score_witnesses': witness_records})
    rebuilt = np.concatenate(deltas, axis=1)
    stored = np.load(STUDY / 'paired-query-differences.f64.npy')
    np.testing.assert_array_equal(rebuilt, stored)
    assert sha256(STUDY / 'paired-query-differences.f64.npy') == result['paired_query_differences_sha256']
    boot = np.load(STUDY / 'bootstrap-differences.f64.npy')
    assert sha256(STUDY / 'bootstrap-differences.f64.npy') == result['bootstrap_sha256']
    independent = np.empty_like(boot)
    rng = np.random.default_rng(plan['bootstrap_seed'])
    for begin in range(0, len(boot), 25):
        check()
        indices = rng.integers(0, 5000, size=(25, 5000))
        independent[begin:begin+25] = rebuilt[indices].mean(axis=1)
    np.testing.assert_allclose(independent, boot, atol=2e-14, rtol=0)
    intervals = np.quantile(independent, [.025/54, 1-.025/54], axis=0)
    for i, candidate in enumerate(result['candidates']):
        ci = intervals[:, i*9:(i+1)*9].T
        np.testing.assert_allclose(ci, candidate['family95_intervals'], atol=2e-14, rtol=0)
        delta = rebuilt[:, i*9:(i+1)*9].mean(axis=0)
        decisions = [all(candidate['difference'][j] >= .01 for j in [0, 4]),
                     all(candidate['family95_intervals'][j][0] > 0 for j in [0, 4]),
                     all(candidate['difference'][j] >= -.005 for j in [1, 2, 5, 6, 7]),
                     all(candidate['difference'][j] >= -.005 for j in [3, 8]),
                     candidate['minimum_cohort_macro_difference'] >= -.01]
        assert all(decisions) == candidate['screen_pass']
        assert list(candidate['screen'].values()) == decisions
    check()
    write_json(STUDY / 'result-audit.json', {'status': 'passed', 'created_utc': now(),
        'summary_sha256': sha256(STUDY / 'summary.json'), 'contract_sha256': sha256(STUDY / 'contract.json'),
        'radius_checks': radius_checks, 'candidates': rows,
        'independent_family54_bootstrap_replay': True,
        'max_bootstrap_floating_order_error': float(np.max(np.abs(independent-boot))),
        'screen_pass_count': sum(row['screen_pass'] for row in result['candidates']),
        'seconds': time.monotonic()-started, 'original900second_window_respected': True,
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False})
    print({'status': 'passed', 'screen_pass_count': sum(row['screen_pass'] for row in result['candidates']),
           'seconds': time.monotonic()-started})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
