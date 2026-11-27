"""Runtime-only successor after passed qualification outgrew the first window."""
import ast
import subprocess
from support_common import *


def run():
    guard(rss_gib=8)
    assert not STUDY.exists() and not CODE.exists()
    prior = C / 'support4m-refinement-v1'
    parent_code = C / 'support4m-refinement-code-v1'
    terminal = read(prior / 'terminal.json')
    assert terminal['status'] == 'incomplete' and terminal['all_started_children_exited']
    for name in ['launch.json', 'fit-launch.json']:
        assert not Path('/proc', str(read(prior / name)['pid'])).exists()
    assert 'AssertionError: measured forecast exceeds fit window' in (prior / 'fit.log').read_text()
    assert not (prior / 'fit-admission.json').exists()
    assert not list((prior / 'fits').glob('*/state.pkl'))
    assert not any((prior / name).exists() for name in ['maps', 'scores', 'summary.json'])
    original = read(prior / 'contract.json')
    inputs = dict(original['input_sha256'])
    additional = [prior / name for name in ['contract.json', 'terminal.json', 'preparation.json',
        'window.json', 'fit.log', 'launch.json', 'fit-launch.json']]
    for d in [2, 3]:
        folder = prior / f'fits/{d}d'
        q = read(folder / 'full-restart-qualification.json')
        assert q['status'] == 'passed' and q['full4M_continuous4_vs2_disk2_arrays_exact']
        additional += [folder / name for name in ['contract.json', 'full-restart-qualification.json', 'qualification-middle.pkl']]
    for p in additional:
        inputs[str(p)] = sha256(p)
    for p, digest in inputs.items():
        guard(rss_gib=8)
        checked(p, digest)
    old_fit = (parent_code / 'fit.py').read_text()
    new_fit = Path(__file__).with_name('fit.py').read_text()
    factory = lambda text: ast.dump(next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'fresh'), include_attributes=False)
    assert factory(old_fit) == factory(new_fit)
    assert old_fit[old_fit.index('    interrupted = False'):] == new_fit[new_fit.index('    interrupted = False'):]
    for name in ['render.py', 'run.py']:
        assert sha256(parent_code / name) == sha256(Path(__file__).with_name(name))
    for p in Path(__file__).parent.glob('*.py'):
        ast.parse(p.read_text())
    STUDY.mkdir()
    CODE.mkdir()
    for p in Path(__file__).parent.iterdir():
        if p.is_file() and p.suffix in ['.py', '.json', '.patch']:
            shutil.copy2(p, CODE / p.name)
    write_json(CODE / 'manifest.json', {p.name: sha256(p) for p in sorted(CODE.iterdir()) if p.is_file()})
    plan = dict(original, status='registered_runtime_recovery', prepared_utc=now(), input_sha256=inputs,
        predecessor_contract_sha256=sha256(prior / 'contract.json'),
        inherited_fit_worker_sha256=sha256(parent_code / 'fit.py'),
        qualification_reuse='Completed full4M checks reused after input, factory, production-loop and fresh optimizer-parameter equality;no repeated optimization canary.',
        fit_window_seconds=14400, program_window_seconds=16200,
        dependencies={**original['dependencies'], str(parent_code): sha256(parent_code / 'manifest.json')},
        additional_storage_plan_gib=0, combined_support4m_reservation_gib=75,
        recovery_scope='Increase runtime allowance only; preserve first refusal and passed tests. No production updates or quality scores existed in v1.')
    science = ['hypothesis', 'training_anchors', 'dimensions', 'start_updates', 'target_updates', 'initialization',
        'affinity_nnz', 'affinity', 'optimization', 'timing_rule', 'transfer', 'controls', 'primary_controls',
        'translation_is_diagnostic_only', 'metrics', 'family_size', 'bootstrap_resamples', 'bootstrap_seed', 'screen',
        'interpretation', 'no_automatic_further_extension', 'final_test_queries_used']
    assert all(plan[k] == original[k] for k in science)
    write_json(STUDY / 'contract.json', plan)
    write_json(STUDY / 'execution.json', {'contract_sha256': sha256(STUDY / 'contract.json'), 'manifest_sha256': sha256(CODE / 'manifest.json')})
    write_json(STUDY / 'scientific-settings-diff.json', {'status': 'unchanged_scientific_settings', 'checked_keys': science,
        'all_original_input_hashes_unchanged': True, 'fresh_factory_AST_identical': True,
        'production_loop_byte_identical': True, 'controller_and_renderer_byte_identical': True,
        'scorer_change': 'Accept the pinned inherited qualification binding;mapping,metrics,all54contrasts and screens unchanged.',
        'predecessor_contract_sha256': sha256(prior / 'contract.json'), 'fit_window_seconds': [10800, 14400],
        'program_window_seconds': [12600, 16200], 'additional_reservation_gib': 0})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='16', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    imports = subprocess.run([str(C / 'tsne-env/bin/python'), '-c', 'import support_common, fit, score, render, run'],
        cwd=CODE, env=env, capture_output=True, text=True, timeout=60)
    assert imports.returncode == 0, imports.stderr
    write_json(STUDY / 'preparation.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'source_preparation_sha256': sha256(prior / 'preparation.json'),
        'zero_motion_and_scalar_checks_reused': read(prior / 'preparation.json')['zero_motion_and_scalar_checks'],
        'full4M_qualifications_passed_and_pinned': True, 'production_timing_admission_pending': True,
        'scientific_settings_diff_sha256': sha256(STUDY / 'scientific-settings-diff.json'),
        'imports_passed': True, 'new_quality_scores_computed': False, 'final_test_queries_used': False})
    print(read(STUDY / 'execution.json'))


if __name__ == '__main__':
    run()
