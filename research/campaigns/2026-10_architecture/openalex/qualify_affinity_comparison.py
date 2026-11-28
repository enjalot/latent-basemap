"""Qualify factorial contrasts and screen boundaries using existing audit fixtures."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import ast
import time
import numpy as np
from threadpoolctl import threadpool_limits
from affinity_study_common import C, checked, read, sha256, write_json, now, resource_check, case_name
from affinity_study_scoring import load_metrics, contrast_arrays, screen, paired_bootstrap

STUDY = C/'affinity-comparison-runtime-v1'


def run():
    began = time.monotonic()
    deadline = time.time()+120
    if (STUDY/'complete.json').exists() or (STUDY/'error.json').exists():
        raise FileExistsError('Existing comparison qualification')
    plan = read(STUDY/'contract.json')
    checked(Path(__file__).with_name('manifest.json'), plan['manifest_sha256'])
    for name, digest in read(Path(__file__).with_name('manifest.json')).items():
        checked(Path(__file__).with_name(name), digest)
        ast.parse(Path(__file__).with_name(name).read_text())
    for name, digest in plan['input_sha256'].items():
        resource_check(deadline, cpu_rss_gib=4)
        checked(Path(name), digest)
    values = {}
    # Map already audited cap outputs to dummy factorial cells only for calculation tests.
    for dimension in [2, 3]:
        control, _ = load_metrics(C/f'native-local-cap-v1/control-{dimension}d')
        values[case_name(dimension, 15, False)] = control
        values[f'original-{dimension}d'] = control.copy()
        for (width, weighted), fixture in zip([(15, True), (300, False), (300, True)], plan['fixture_candidates'][str(dimension)]):
            values[case_name(dimension, width, weighted)], _ = load_metrics(Path(fixture))
    actual, definitions = contrast_arrays(values)
    # Independent coefficient-matrix evaluation of the fourteen linear contrasts.
    keys = sorted(values)
    coefficients = np.zeros((14, len(keys)))
    row = 0
    for dimension in [2, 3]:
        for width, weighted in [(15, True), (300, False), (300, True)]:
            name = case_name(dimension, width, weighted)
            for control in [case_name(dimension, 15, False), f'original-{dimension}d']:
                assert definitions[row] == {'kind': 'candidate_vs_control', 'dimension': dimension,
                                            'candidate': name, 'control': control}
                coefficients[row, keys.index(name)] = 1
                coefficients[row, keys.index(control)] = -1
                row += 1
    for dimension in [2, 3]:
        for width, weighted, weight in [(300, True, 1), (300, False, -1), (15, True, -1), (15, False, 1)]:
            coefficients[row, keys.index(case_name(dimension, width, weighted))] = weight
        assert definitions[row]['kind'] == 'width_by_weight_interaction' and definitions[row]['dimension'] == dimension
        row += 1
    expected = np.einsum('ck,kqm->qcm', coefficients, np.stack([values[k] for k in keys])).reshape(5000, 126)
    np.testing.assert_allclose(actual, expected, atol=5e-16, rtol=0)
    seed = 2026101736
    production = paired_bootstrap(actual, 53, seed, lambda: resource_check(deadline, cpu_rss_gib=4))
    draws = np.random.default_rng(seed).integers(0, 5000, size=(53, 5000))
    independent = np.stack([np.average(expected[indices], axis=0) for indices in draws])
    np.testing.assert_allclose(production, independent, atol=2e-14, rtol=0)
    base = np.full(9, .02)
    ci = np.tile([.01, .03], (9, 1))
    assert screen(base, ci, 0)['passes_against_control']
    checks = []
    for index in [0, 4]:
        delta = base.copy(); delta[index] = np.nextafter(.01, 0)
        assert not screen(delta, ci, 0)['passes_against_control']; checks.append(f'tight_minimum_{index}')
        interval = ci.copy(); interval[index, 0] = 0
        assert not screen(base, interval, 0)['passes_against_control']; checks.append(f'positive_lower_{index}')
    for index in [1, 2, 3, 5, 6, 7, 8]:
        delta = base.copy(); delta[index] = np.nextafter(-.005, -1)
        assert not screen(delta, ci, 0)['passes_against_control']; checks.append(f'retention_{index}')
    assert not screen(base, ci, np.nextafter(-.01, -1))['passes_against_control']
    checks.append('cohort_retention')
    zeros, _ = contrast_arrays({key: np.zeros((5000, 9)) for key in values})
    assert not zeros.any() and not screen(np.zeros(9), np.zeros((9, 2)), 0)['passes_against_control']
    resource_check(deadline, cpu_rss_gib=4)
    write_json(STUDY/'complete.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'columns': 126, 'linear_contrasts': 14,
        'independent_coefficient_matrix_max_error': float(np.max(abs(actual-expected))),
        'bootstrap_draws': 53, 'independent_bootstrap_max_error': float(np.max(abs(production-independent))),
        'screen_boundary_checks': checks, 'zero_contrast_and_no_gain_checks': True,
        'seconds': time.monotonic()-began, 'GPU_used': False, 'production_fit_registered': False,
        'scope': 'Calculation qualification on prior cap outputs assigned to dummy factorial cells; no attraction fit or attraction quality result.',
        'final_test_queries_used': False})
    print(read(STUDY/'complete.json'), flush=True)


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'error.json').exists():
            write_json(STUDY/'error.json', {'status': 'failed', 'error': repr(exc), 'updated_utc': now()})
        raise
