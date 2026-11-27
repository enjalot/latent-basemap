"""Audit attraction states, inference, both panels and the final126 contrasts."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import sys
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'affinity-training-code-v1'))
from affinity_study_common import (ROOT, STUDY, read, now, checked, sha256, write_json,
    qualified_code, qualified_inputs, qualified_admission, row_roles, resource_check)
from campaign_density_score import truth_arrays
from train import normalized
import native
sys.path.insert(0, str(C/'native-init-tsne-audit-code-v1'))
from audit_native_init_result import verify_metrics, BUDGETS
from affinity_result_math import independent_contrasts, explicit_bootstrap, independent_screen


def qualify_auditor():
    execution = read(STUDY/'audit-execution.json')
    for directory, expected in execution['dependency_manifests_sha256'].items():
        folder = Path(directory)
        checked(folder/'manifest.json', expected)
        for name, digest in read(folder/'manifest.json').items():
            checked(folder/name, digest)
    checked(STUDY/'contract.json', execution['target_contract_sha256'])
    checked(STUDY/'execution.json', execution['target_execution_sha256'])
    checked(STUDY/'audit-preflight.json', execution['preflight_sha256'])
    return execution


def audit_state(snapshot, receipt, evaluation, source, points):
    saved = torch.load(snapshot/'checkpoint.pt', map_location='cpu', weights_only=False)
    model_file = torch.load(snapshot/'model.pt', map_location='cpu', weights_only=False)
    binding = read(snapshot.parent/'contract.json')
    assert saved['binding'] == model_file['binding'] == binding
    assert saved['completed_total'] == model_file['completed_total'] == receipt['completed_total']
    assert all(receipt[k] == v for k, v in binding.items())
    assert receipt['positive_pair_draws_from_parent'] == (saved['completed_total']-200000)*1638
    assert receipt['noise_pair_draws_from_parent'] == (saved['completed_total']-200000)*14746
    steps = sorted(set(float(v['step']) for v in saved['optimizer']['state'].values()))
    assert steps == [float(saved['completed_total'])], steps
    assert saved['model'].keys() == model_file['model'].keys()
    for key in saved['model']:
        assert torch.equal(saved['model'][key], model_file['model'][key])
    model = native.make_model(receipt['dimension'], device='cpu').eval()
    model.load_state_dict(model_file['model'])
    chosen = np.array([0, 271, 249999, 250000, 1000000, 1999999, 2000000, 2004999])
    inputs = normalized(source[evaluation[chosen]]).astype(np.float16).astype(np.float32)
    with torch.inference_mode():
        expected = model(torch.from_numpy(inputs)).numpy()
    np.testing.assert_allclose(expected, points[chosen], atol=1e-5, rtol=1e-5)
    return {'status': 'passed', 'optimizer_steps': steps, 'checkpoint_model_matches_export': True,
            'CPU_inference_witness_rows': chosen.tolist(),
            'CPU_vs_GPU_max_absolute_error': float(np.max(abs(expected-points[chosen])))}


def run():
    started = time.monotonic()
    execution = qualify_auditor()
    plan = qualified_code()
    window = qualified_admission(plan)
    deadline = min(time.time()+execution['maximum_seconds'], window['deadline_timestamp'], 1792283127)
    if (STUDY/'result-audit.json').exists() or (STUDY/'result-audit-error.json').exists():
        raise FileExistsError('Preserve previous result audit')
    check = lambda: resource_check(deadline, cpu_rss_gib=8)
    qualified_inputs(plan, check)
    result = read(STUDY/'comparison.json')
    terminal = read(STUDY/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['all_children_exited']
    checked(STUDY/'comparison.json', terminal['comparison_sha256'])
    assert result['status'] == 'complete' and not result['final_test_queries_used']
    assert plan['recipe'] == result['recipe'] == 'native'
    assert result['selection_updates'] == 300000 and result['family_size'] == 126
    assert result['bootstrap_resamples'] == plan['bootstrap_resamples'] == 100000
    assert result['bootstrap_seed'] == plan['bootstrap_seed']
    checked(STUDY/'contract.json', result['contract_sha256'])
    checked(C/'affinity-training-code-v1/affinity_study_scoring.py', result['worker_sha256'])
    for name, expected in result['input_receipts_sha256'].items():
        checked(Path(name), expected)
    _, evaluation = row_roles()
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], evaluation[2000000:])
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    values, records, audits = {}, {}, {}
    torch.set_num_threads(4)
    for dimension in [2, 3]:
        for law in ['k15-uniform', 'k15-weighted', 'k300-uniform', 'k300-weighted']:
            name = f'{dimension}d-{law}'
            for dose in [250000, 300000]:
                check()
                snapshot = STUDY/'fits'/name/f'u{dose:07d}'
                receipt = read(snapshot/'complete.json')
                assert receipt['status'] == 'complete' and not receipt['final_test_queries_used']
                assert receipt['completed_total'] == dose and receipt['dimension'] == dimension
                assert receipt['width'] == int(law.split('-')[0][1:])
                assert receipt['weighted'] == law.endswith('-weighted')
                checked(STUDY/'contract.json', receipt['study_contract_sha256'])
                checked(STUDY/'execution.json', receipt['execution_sha256'])
                checked(STUDY/'window.json', receipt['window_sha256'])
                checked(C/'affinity-training-code-v1/train_affinity_study.py', receipt['worker_sha256'])
                checked(C/'density-2m-v1/contract.json', receipt['panel_contract_sha256'])
                for filename, digest in receipt['files'].items():
                    checked(snapshot/filename, digest)
                points = np.load(snapshot/'evaluation-density.f32.npy', mmap_mode='r')
                assert points.shape == (2005000, dimension) and np.isfinite(points).all()
                np.testing.assert_array_equal(np.concatenate([points[:250000], points[2000000:]]),
                                              np.load(snapshot/'evaluation.f32.npy'))
                folder = STUDY/'scores'/f'{name}-u{dose:07d}'
                scored = read(folder/'complete.json')
                assert scored['status'] == 'complete' and not scored['final_test_queries_used']
                checked(snapshot/'complete.json', scored['binding']['fit_receipt_sha256'])
                checked(snapshot/'evaluation-density.f32.npy', scored['binding']['coordinate_sha256'])
                for panel, digest in scored['score_sha256'].items():
                    checked(folder/panel/'score.json', digest)
                    assert read(folder/panel/'score.json')['binding'] == scored['binding']
                check()
                v, record, witnesses = verify_metrics(folder, points, metadata, truths, check)
                checked(folder/'metrics.f64.npy', scored['metrics_sha256'])
                np.testing.assert_array_equal(v, np.load(folder/'metrics.f64.npy'))
                state = audit_state(snapshot, receipt, evaluation, source, points)
                audits[f'{name}-u{dose:07d}'] = {'state': state, 'metrics': witnesses}
                if dose == 300000:
                    values[name], records[name] = v, record
                del points
        check()
        control_name = f'original-{dimension}d'
        path = C/f'density-300k-v1/maps/2m-constant-{dimension}d-300000/coordinates.f32.npy'
        # The pre-existing control score records bind the same dense coordinates.
        folder = C/f'native-local-cap-v1/control-{dimension}d'
        binding = read(folder/'density2m/score.json')['binding']
        checked(path, binding['coordinate_sha256'])
        points = np.load(path, mmap_mode='r')
        values[control_name], records[control_name], audits[control_name] = verify_metrics(folder, points, metadata, truths, check)
        del points
    delta, definitions = independent_contrasts(values)
    checked(STUDY/'paired-query-differences.f64.npy', result['paired_query_sha256'])
    np.testing.assert_allclose(delta, np.load(STUDY/'paired-query-differences.f64.npy'), atol=5e-16, rtol=0)
    independent = explicit_bootstrap(delta, 100000, plan['bootstrap_seed'], check)
    checked(STUDY/'bootstrap-differences.f64.npy', result['bootstrap_sha256'])
    saved = np.load(STUDY/'bootstrap-differences.f64.npy')
    np.testing.assert_allclose(independent, saved, atol=2e-14, rtol=0)
    intervals = np.quantile(independent, [.025/126, 1-.025/126], axis=0).T
    decisions = {}
    check_names = ['both_tight_gains_at_least_one_pp_with_positive_family_lower',
                   'all_wider_budgets_retained_within_half_pp',
                   'both_continuity_values_retained_within_point005',
                   'all12budget_cohort_macros_retained_within_one_pp']
    for index, (candidate, control) in enumerate(definitions):
        selected = slice(index*9, (index+1)*9)
        mean, ci = delta[:, selected].mean(axis=0), intervals[selected]
        if control is None:
            row = result['interactions'][index-12]
            assert row['dimension'] == int(candidate[-2]) and row['kind'] == 'width_by_weight_interaction'
        else:
            row = result['candidate_results'][candidate]['controls'][control]
            minimum = min(float(np.min(np.array(records[candidate][panel]['cohort_macro'][field])-
                                       records[control][panel]['cohort_macro'][field]))
                          for panel in BUDGETS for field in ['field', 'decade', 'type'])
            np.testing.assert_allclose(minimum, row['minimum_cohort_macro_difference'], atol=1e-14, rtol=0)
            passes, checks = independent_screen(mean, ci, minimum)
            assert passes == row['passes_against_control']
            assert all(row[name] == value for name, value in zip(check_names, checks))
            decisions.setdefault(candidate, []).append(passes)
        np.testing.assert_allclose(mean, row['difference'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(ci, row['family95_intervals'], atol=2e-14, rtol=0)
    for name, tests in decisions.items():
        assert all(tests) == result['candidate_results'][name]['passes_development_screen']
    check()
    assert not torch.cuda.is_initialized()
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'comparison_sha256': sha256(STUDY/'comparison.json'), 'contract_sha256': sha256(STUDY/'contract.json'),
        'audit_execution_sha256': sha256(STUDY/'audit-execution.json'), 'endpoint_audits': audits,
        'all16_checkpoints_and_model_exports_match': True, 'all16_CPU_inference_witnesses_pass': True,
        'bootstrap_draws': 100000, 'family_size': 126,
        'maximum_bootstrap_floating_order_error': float(np.max(abs(independent-saved))),
        'all_decisions_replayed': True, 'passing_candidates': [k for k, v in decisions.items() if all(v)],
        'seconds': time.monotonic()-started, 'worker_sha256': sha256(Path(__file__)),
        'scope': 'State/dose and inference witnesses, exhaustive metric witnesses, cohort means and full paired comparison replay; not an independent rerun of all training updates.',
        'final_test_queries_used': False})


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'result-audit-error.json').exists():
            write_json(STUDY/'result-audit-error.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
