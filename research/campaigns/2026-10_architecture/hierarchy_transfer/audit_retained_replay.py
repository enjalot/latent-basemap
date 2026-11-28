"""Independent artifact and scalar checks of the retained-engine old-query replay.

This audit never opens reserved query vectors or changes a placement/search rule.
Recorded-input replay and measured rebuilt-input drift remain separate results.
"""
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit, close
from fresh_validation_math import subset_truth
from score_math import audit as distance_audit


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    intent_path = H/'retained-replay-audit-intent-v1.json'; a.bind(intent_path)
    intent = read(intent_path)
    for p, digest in intent['evidence'].items(): a.bind(p, digest)
    stages = {}
    for name in intent['stages']:
        guard(); root, summary = a.stage(name)
        a.bind(root/'bindings.json', summary['bindings_sha256'])
        for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
        for receipt in root.rglob('complete.json'): a.receipt(receipt.parent)
        assert summary['mode'] == 'development_canary'
        stages[name] = (root, summary)

    def summary_array(name, f):
        root, record = stages[name]
        a.bind(root/f, record['files'][f])
        return np.load(root/f, mmap_mode='r')

    prefix = 'fresh-incumbent-'
    native, nr = stages[prefix+'native-canary-v1']
    source, sr = stages[prefix+'source-canary-v1']
    conditional, cr = stages[prefix+'conditional-canary-v1']
    local, lr = stages[prefix+'local-canary-v1']
    evaluation, er = stages[prefix+'evaluation-canary-v1']
    report, rr = stages[prefix+'report-canary-v1']
    a.bind(report/'canary-qualification.json', rr['canary_qualification_sha256'])
    qualified = read(report/'canary-qualification.json')
    assert qualified['status'] == 'passed' and qualified['queries'] == 16
    assert not qualified['fresh_queries_opened'] and not qualified['scientific_comparisons']
    for field in ['native_bitexact', 'conditional_bitexact', 'local_mix_bitexact',
                  'retained_scores_bitexact', 'common_truth_bitexact', 'source_rebuild_qualified']:
        assert qualified[field]
    for p, digest in qualified['implementation_bindings'].items(): a.bind(p, digest)
    original = read(H/'fresh-incumbent-canary-intent-v1.json')
    base = read(H/original['base_intent_name'])
    positions = np.asarray(base['development_query_positions'], dtype=np.int32)
    np.testing.assert_array_equal(positions, summary_array(prefix+'native-canary-v1', 'role-positions.i32.npy'))
    role = H/'incumbent-roles-v2/openalex'; role_record = a.receipt(role)
    assert role_record['references'] == 217782
    truth_files = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']
    truth = [summary_array(prefix+'native-canary-v1', f) for f in truth_files]
    expected = subset_truth(*(a.array(role, f) for f in truth_files), positions)
    for x, y in zip(truth, expected): np.testing.assert_array_equal(x, y)
    assert nr['source_truth_qualification']['exact_source_ID_and_weight_parity']
    assert nr['source_truth_qualification']['maximum_weight_difference'] == 0
    assert not nr['fresh_vectors_opened']
    np.testing.assert_array_equal(summary_array(prefix+'native-canary-v1', 'query-rows.u32.npy'),
                                  a.array(role, 'query-rows.u32.npy')[positions])

    # Independently reproduce the calibration gate from saved weighted truth.
    global_root = source/'production/global'; gr = a.receipt(global_root)
    found = a.array(global_root, 'calibration-found.u32.npy')
    saved = a.array(global_root, 'calibration-recall.f64.npy')
    calculated = np.empty((512, 2))
    quality = {}
    for j, k in enumerate([15, 30]):
        ptr = a.array(global_root, f'calibration-k{k}-indptr.u32.npy')
        ids = a.array(global_root, f'calibration-k{k}-indices.u32.npy')
        weights = a.array(global_root, f'calibration-k{k}-weights.f64.npy')
        for i in range(512):
            begin, end = ptr[i:i+2]
            mass = dict(zip(ids[begin:end].tolist(), weights[begin:end].tolist()))
            close(math.fsum(mass.values()), k)
            calculated[i, j] = math.fsum(mass.get(int(row), 0.) for row in found[i, :k])/k
        close(calculated[:, j], saved[:, j])
        quality[str(k)] = {'mean': float(calculated[:, j].mean()),
                          'p10': float(np.quantile(calculated[:, j], .1)),
                          'minimum': float(calculated[:, j].min())}
        for f, value in quality[str(k)].items(): close(value, gr['attempts'][-1]['quality'][str(k)][f])
    assert quality['30']['mean'] >= .995 and quality['30']['p10'] >= .99 and gr['gate_passed']
    assert len(gr['attempts']) == 1 and gr['CPU_full4M_allscore_witnesses'] == 4
    assert sr['RMM_allocations']['peak_bytes'] <= 28000000000
    source_drift = []
    for folder, nn_file, cos_file in [('global', 'nearest.u32.npy', 'cosine.f32.npy')]+[
            (f'2d-w{i:03d}', 'nearest-local.i32.npy', 'cosine.f64.npy') for i in range(128)]:
        guard(); canonical, production = source/folder, source/'production'/folder
        old_nn, new_nn = a.array(canonical, nn_file), a.array(production, nn_file)
        np.testing.assert_array_equal(old_nn, new_nn)
        old_cos, new_cos = a.array(canonical, cos_file), a.array(production, cos_file)
        record = a.receipt(production)
        assert record['gate_passed']
        if folder != 'global':
            np.testing.assert_array_equal(a.array(canonical, 'query-rows.u32.npy'), a.array(production, 'query-rows.u32.npy'))
            assert record['all_routed_queries_CPU_audited']
            if len(new_nn):
                witness_recall = a.array(production, 'audit-recall.f64.npy')
                np.testing.assert_array_equal(witness_recall, np.ones_like(witness_recall))
        if old_cos.size:
            source_drift.append({'folder': folder, 'rows': len(old_cos), 'NN_ids_exact': True,
                'cosine_exact_fraction': float(np.mean(old_cos == new_cos)),
                'maximum_cosine_difference': float(np.max(abs(old_cos.astype(np.float64)-new_cos.astype(np.float64))))})
    assert sum(r['rows'] for r in source_drift if r['folder'] != 'global') == 16

    # Recorded outputs must equal the original completed control, not merely
    # agree with a current implementation's own summary flags.
    def old_summary_array(root, f):
        a.bind(root/'summary.json'); r = read(root/'summary.json')
        a.bind(root/f, r['files'][f]); return np.load(root/f, mmap_mode='r')

    for d in [2, 3]:
        np.testing.assert_array_equal(summary_array(prefix+'native-canary-v1', f'native-{d}d.f32.npy'),
            old_summary_array(H/'incumbent-native-v2', f'native-{d}d.f32.npy')[217782+positions])
        for label in ['affine4M', 'selected']:
            np.testing.assert_array_equal(summary_array(prefix+'conditional-canary-v1', f'{label}-{d}d.f32.npy'),
                old_summary_array(H/'incumbent-conditional-v2', f'{label}-{d}d.f32.npy')[217782+positions])
    for label in ['local', 'selected085']:
        np.testing.assert_array_equal(summary_array(prefix+'local-canary-v1', f'{label}-2d.f32.npy'),
            old_summary_array(H/'incumbent-local-v3', f'{label}-2d.f32.npy')[217782+positions])
    assert len(er['records']) == 10
    for record in er['records']:
        case, label = record['case'], record['label']; root = evaluation/case/label
        a.bind(root/'complete.json', record['receipt_sha256']); r = a.receipt(root)
        assert r['references'] == 217782 and r['queries'] == 16
        if label != 'mature_fine15':
            old_label = 'retained-incumbent' if label == 'retained_incumbent' else label
            np.testing.assert_array_equal(a.array(root, 'recall.f64.npy'),
                a.array(H/'incumbent-evaluation-v3'/case, old_label+'-recall.f64.npy')[positions])

    sensitivity_name = 'retained-search-sensitivity-report-v1'
    sensitivity, ss = stages[sensitivity_name]
    a.bind(sensitivity/'all-query-score-differences.csv', ss['CSV_sha256'])
    with (sensitivity/'all-query-score-differences.csv').open() as f: rows = list(csv.DictReader(f))
    assert len(rows) == 128
    coordinate_drift, score_checks = [], []
    for d in [2, 3]:
        rebuilt_name = 'retained-search-sensitivity-local-v1' if d == 2 else 'retained-search-sensitivity-conditional-v1'
        recorded_name = prefix+('local-canary-v1' if d == 2 else 'conditional-canary-v1')
        f = 'selected085-2d.f32.npy' if d == 2 else 'selected-3d.f32.npy'
        new, old = summary_array(rebuilt_name, f), summary_array(recorded_name, f)
        delta = new.astype(np.float64)-old.astype(np.float64)
        coordinate_drift.append({'dimension': d, 'exact_row_fraction': float(np.mean(np.all(new == old, axis=1))),
            'maximum_coordinate_difference': float(np.max(abs(delta))),
            'maximum_displacement': float(np.linalg.norm(delta, axis=1).max())})
        values = summary_array(sensitivity_name, f'rebuilt-recall-{d}d.f64.npy')
        previous = a.array(evaluation/f'openalex-{d}d/retained_incumbent', 'recall.f64.npy')
        np.testing.assert_array_equal(values-previous, summary_array(sensitivity_name, f'delta-{d}d.f64.npy'))
        # Observed equality, not an acceptance bound selected from these values.
        np.testing.assert_array_equal(values, previous)
        control_root = H/('incumbent-local-v3' if d == 2 else 'incumbent-conditional-v2')
        references = old_summary_array(control_root, f)[:217782]
        score_checks.append({'dimension': d, **distance_audit(references, new, *truth, values, count=16)})
        for row in [x for x in rows if int(x['dimension']) == d]:
            i = int(np.flatnonzero(positions == int(row['old_query_position']))[0])
            j = [15, 250, 2000, 16000].index(int(row['budget']))
            close(float(row['recorded_recall']), previous[i, j]); close(float(row['rebuilt_recall']), values[i, j])
            close(float(row['difference']), values[i, j]-previous[i, j])
    write(out/'source-drift.json', source_drift)
    write(out/'coordinate-drift.json', coordinate_drift)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'queries': 16, 'common_references': 217782, 'original_common_scoring_cases': 10,
        'source_calibration': quality, 'source_rebuild_qualified': True,
        'recorded_replay_bitexact': True, 'rebuilt_recall_bitexact_on_old16': True,
        'source_distance_drift_measured': True, 'coordinate_drift': coordinate_drift,
        'scalar_distance_witnesses': score_checks, 'score_CSV_rows': len(rows),
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.glob('*drift.json')},
        'fresh_roles_closed': True, 'automatic_recipe_promotion': False,
        'scope': 'Completed old16 implementation replay and rebuilt-input sensitivity only. Global ANN qualification is aggregate on512 old calibration queries, not exact search for every query. No new fitting, search, map selection or inference.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
