"""Independently replay the final normalization family's paired comparisons."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'normalization-v1'
sys.path.insert(0, str(C/'priority-code-v1'))
from common import ROOT, sha256, write_json, disk_guard
import json
sys.path.insert(0, str(C/'native-local-cap-code-v1'))
from local_cap_geometry import paired_bootstrap


def read(path):
    return json.loads(path.read_text())


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError('Changed normalization comparison input: '+str(path))


def metrics(folder, metadata):
    score, cont = read(folder/'score.json'), read(folder/'continuity.json')
    if (score['status'] != 'complete' or cont['status'] != 'complete'
        or score['final_test_queries_used'] or cont['final_test_queries_used']
        or score['budgets'] != [15, 30, 50, 100, 250, 500, 1000, 2000]):
        raise ValueError('Unqualified original normalization instrument')
    checked(ROOT/'validation/source-truth/complete.json', score['truth_sha256'])
    if score['truth_sha256'] != cont['truth_sha256']:
        raise ValueError('Changed continuity instrument')
    checked(folder/'recall.f64.npy', score['recall_sha256'])
    checked(folder/'continuity.f64.npy', cont['values_sha256'])
    recall, continuity = np.load(folder/'recall.f64.npy'), np.load(folder/'continuity.f64.npy')
    assert recall.shape == (5000, 8) and continuity.shape == (5000,)
    assert np.isfinite(recall).all() and np.isfinite(continuity).all()
    np.testing.assert_allclose(recall.mean(axis=0), score['recall'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(continuity.mean(), cont['mean'], atol=1e-14, rtol=0)
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        groups = [np.flatnonzero(labels == label) for label in np.unique(labels) if np.count_nonzero(labels == label) >= 20]
        np.testing.assert_allclose(np.mean([recall[g].mean(axis=0) for g in groups], axis=0), score['cohort_macro'][field], atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.mean([continuity[g].mean() for g in groups]), cont['cohort_macro'][field], atol=1e-14, rtol=0)
    return np.column_stack([recall[:, [0, 4, 7]], continuity]), score, cont


def run():
    start = time.monotonic()
    output = STUDY/'comparison-audit.json'
    if output.exists() or (STUDY/'comparison-audit-error.json').exists():
        raise FileExistsError(output)
    deadline = min(time.time()+120, 1792283127)
    def check():
        disk_guard(ROOT)
        if time.time() >= deadline:
            raise TimeoutError('Normalization comparison audit budget')
    result, plan = read(STUDY/'comparison.json'), read(STUDY/'contract.json')
    if result['status'] != 'complete' or result['family_contrasts'] != 24 or result['final_test_queries_used']:
        raise ValueError('Incomplete normalization comparison')
    checked(STUDY/'contract.json', result['contract_sha256'])
    checked(C/'priority-code-v1/campaign_normalization_score.py', result['code_sha256'])
    checked(C/'native-local-cap-code-v1/manifest.json', '28a10e2a92fc30286a2848f05a92c4fc92b541615aaba6b3047ab17860b16804')
    for name, digest in read(C/'native-local-cap-code-v1/manifest.json').items():
        checked(C/'native-local-cap-code-v1'/name, digest)
    metadata_path = ROOT/'validation/query-metadata.json'
    checked(metadata_path, 'b6ddeafa525fbe8cedd64165d572d11f4ed606dd2de56147383d94d64cf030a4')
    metadata = read(metadata_path)
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    deltas, identities, inputs = [], [], {}
    verified = {}
    for dimension in [2, 3]:
        rows = {}
        for arm in ['plain_bce', 'fixed_logit', 'learned_logit']:
            check()
            folder = STUDY/f'fits/{arm}-{dimension}d/u0300000'
            audit_path = STUDY/f'audits/{arm}-{dimension}d-u0300000.json'
            audit = read(audit_path)
            if (audit['status'] != 'passed' or audit['updates'] != 300000
                or audit['dimension'] != dimension or audit['arm'] != arm or audit['final_test_queries_used']):
                raise ValueError('Final checkpoint audit missing')
            for filename, key in [('complete.json', 'fit_receipt_sha256'), ('score.json', 'score_sha256'),
                                  ('continuity.json', 'continuity_sha256')]:
                checked(folder/filename, audit[key])
            rows[arm] = metrics(folder, metadata)
            inputs[str(audit_path)] = sha256(audit_path)
        folder = STUDY/f'controls/constant-{dimension}d-300k'
        checked(folder/'score.json', read(C/'priority-v1/matched300k-audit.json')['results'][str(dimension)]['score_sha256'])
        rows['original_constant_300k'] = metrics(folder, metadata)
        inputs[str(folder/'score.json')] = sha256(folder/'score.json')
        inputs[str(folder/'continuity.json')] = sha256(folder/'continuity.json')
        candidate, cs, cc = rows['learned_logit']
        np.testing.assert_allclose(result['results'][str(dimension)]['candidate']['recall'], cs['recall'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(result['results'][str(dimension)]['candidate']['continuity'], cc['mean'], atol=1e-14, rtol=0)
        assert result['results'][str(dimension)]['candidate']['budgets'] == cs['budgets']
        assert result['results'][str(dimension)]['candidate']['unique_reference_positions'] == cs['unique_reference_positions']
        checked(STUDY/f'fits/learned_logit-{dimension}d/u0300000/score.json', result['results'][str(dimension)]['candidate']['score_sha256'])
        for name in ['plain_bce', 'fixed_logit', 'original_constant_300k']:
            control, score, cont = rows[name]
            delta = candidate-control
            record = result['results'][str(dimension)]['controls'][name]
            control_path = (STUDY/f'controls/constant-{dimension}d-300k' if name == 'original_constant_300k'
                            else STUDY/f'fits/{name}-{dimension}d/u0300000')
            checked(control_path/'score.json', record['score_sha256'])
            np.testing.assert_allclose(score['recall'], record['recall'], atol=1e-14, rtol=0)
            np.testing.assert_allclose(cont['mean'], record['continuity'], atol=1e-14, rtol=0)
            np.testing.assert_allclose(delta.mean(axis=0), record['difference'], atol=1e-14, rtol=0)
            wide = min(cs['recall'][i]-score['recall'][i] for i in [4, 7]) >= -.005
            cohort = min(float(np.min(np.array(cs['cohort_macro'][f])-score['cohort_macro'][f])) for f in ['field', 'decade', 'type']) >= -.01
            continuity_ok = cc['mean']-cont['mean'] >= -.005
            assert [wide, cohort, continuity_ok] == [record['wider_retained'], record['all8budget_cohort_macros_retained'], record['continuity_retained']]
            deltas.append(delta)
            identities.append((str(dimension), name))
            verified[(str(dimension), name)] = (wide and cohort and continuity_ok)
    joined = np.concatenate(deltas, axis=1)
    # Production uses explicit query indexing; this replay uses frequency counts.
    boot = paired_bootstrap(joined, 10000, plan['selection']['bootstrap_seed'], check)
    intervals = np.quantile(boot, [.025/24, 1-.025/24], axis=0).T
    maximum_error = 0.
    for index, (dimension, name) in enumerate(identities):
        row = result['results'][dimension]['controls'][name]
        ci = intervals[index*4:(index+1)*4]
        maximum_error = max(maximum_error, float(np.max(abs(ci-np.array(row['family95_ci'])))))
        np.testing.assert_allclose(ci, row['family95_ci'], atol=2e-14, rtol=0)
        expected = bool(verified[(dimension, name)] and joined[:, index*4].mean() >= .01 and ci[0, 0] > 0)
        assert expected == row['passes_against_control']
    for dimension in ['2', '3']:
        assert all(r['passes_against_control'] for r in result['results'][dimension]['controls'].values()) == result['results'][dimension]['passes_screen']
    check()
    write_json(output, {'status': 'passed', 'comparison_sha256': sha256(STUDY/'comparison.json'),
        'contract_sha256': sha256(STUDY/'contract.json'), 'checkpoint_audit_bindings': inputs,
        'all_query_means_and_cohort_macros_recomputed': True, 'independent_bootstrap_draws': 10000,
        'family_size': 24, 'maximum_interval_floating_order_error': maximum_error,
        'all_decisions_replayed': True, 'screen_pass_dimensions': [d for d in ['2', '3'] if result['results'][d]['passes_screen']],
        'seconds': time.monotonic()-start, 'worker_sha256': sha256(Path(__file__)),
        'final_test_queries_used': False})
    print(read(output), flush=True)


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'comparison-audit-error.json').exists():
            write_json(STUDY/'comparison-audit-error.json', {'status': 'failed', 'error': repr(exc),
                'worker_sha256': sha256(Path(__file__)), 'time_timestamp': time.time()})
        raise
