"""Freeze and qualify an independently computed audit before final fit results."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import ast
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'affinity-training-code-v1'))
from affinity_study_common import STUDY, read, now, checked, sha256, write_json, resource_check
from affinity_study_scoring import load_metrics, contrast_arrays, screen, paired_bootstrap
from affinity_result_math import independent_contrasts, explicit_bootstrap, independent_screen


def run():
    started = time.monotonic()
    deadline = time.time()+120
    check = lambda: resource_check(deadline, cpu_rss_gib=4)
    destination = C/'affinity-result-audit-code-v1'
    if destination.exists() or (STUDY/'audit-execution.json').exists():
        raise FileExistsError('Existing audit preparation')
    assert read(STUDY/'admission.json')['status'] == 'passed'
    assert not (STUDY/'comparison.json').exists()
    values = {}
    input_hashes = {}
    for dimension in [2, 3]:
        common = C/f'native-local-cap-v1/control-{dimension}d'
        values[f'{dimension}d-k15-uniform'], _ = load_metrics(common)
        values[f'original-{dimension}d'] = values[f'{dimension}d-k15-uniform'].copy()
        for law, cap in [('k15-weighted', '050'), ('k300-uniform', '100'), ('k300-weighted', '200')]:
            folder = C/f'native-local-cap-v1/{dimension}d-cap{cap}'
            values[f'{dimension}d-{law}'], _ = load_metrics(folder)
            for path in folder.rglob('score.json'):
                input_hashes[str(path)] = sha256(path)
    production, _ = contrast_arrays(values)
    independent, definitions = independent_contrasts(values)
    np.testing.assert_allclose(production, independent, atol=5e-16, rtol=0)
    seed = 2026101738
    direct = explicit_bootstrap(independent, 53, seed, check)
    frequency = paired_bootstrap(production, 53, seed, check)
    np.testing.assert_allclose(direct, frequency, atol=2e-14, rtol=0)
    passing = np.full(9, .02)
    intervals = np.tile([.01, .03], (9, 1))
    boundary_checks = []
    for index in [0, 4]:
        for part in ['mean', 'lower']:
            mean, ci = passing.copy(), intervals.copy()
            if part == 'mean':
                mean[index] = np.nextafter(.01, 0)
            else:
                ci[index, 0] = 0
            expected, _ = independent_screen(mean, ci, 0)
            assert not expected and expected == screen(mean, ci, 0)['passes_against_control']
            boundary_checks.append(f'{index}-{part}')
    for index in [1, 2, 3, 5, 6, 7, 8]:
        mean = passing.copy()
        mean[index] = np.nextafter(-.005, -1)
        expected, _ = independent_screen(mean, intervals, 0)
        assert not expected and expected == screen(mean, intervals, 0)['passes_against_control']
        boundary_checks.append(f'{index}-retention')
    assert independent_screen(passing, intervals, 0)[0]
    assert not independent_screen(passing, intervals, np.nextafter(-.01, -1))[0]
    boundary_checks.append('cohort')
    dependency_manifests = {}
    for folder_name in ['affinity-training-code-v1', 'native-init-tsne-audit-code-v1', 'native-init-tsne-code-v2']:
        folder = C/folder_name
        dependency_manifests[str(folder)] = sha256(folder/'manifest.json')
        for name, digest in read(folder/'manifest.json').items():
            checked(folder/name, digest)
    names = ['affinity_result_math.py', 'audit_affinity_result.py',
             'watch_affinity_audit.py', 'prepare_affinity_result_audit.py']
    for name in names:
        ast.parse(Path(__file__).with_name(name).read_text())
    check()
    destination.mkdir()
    for name in names:
        (destination/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    write_json(destination/'manifest.json', {name: sha256(destination/name) for name in names})
    dependency_manifests[str(destination)] = sha256(destination/'manifest.json')
    write_json(STUDY/'audit-preflight.json', {'status': 'passed', 'created_utc': now(),
        'coefficient_matrix_max_error': float(np.max(abs(production-independent))),
        'explicit_bootstrap_max_error': float(np.max(abs(direct-frequency))),
        'draws': 53, 'scalar_contrasts': 126, 'linear_contrasts': len(definitions),
        'screen_boundary_checks': boundary_checks, 'input_sha256': input_hashes,
        'seconds': time.monotonic()-started,
        'scope': 'Existing cap results assigned to dummy cells; arithmetic qualification, no attraction-quality result.'})
    write_json(STUDY/'audit-execution.json', {'status': 'prepared', 'created_utc': now(),
        'dependency_manifests_sha256': dependency_manifests,
        'target_contract_sha256': sha256(STUDY/'contract.json'),
        'target_execution_sha256': sha256(STUDY/'execution.json'),
        'target_launch_sha256': sha256(STUDY/'launch.json'),
        'preflight_sha256': sha256(STUDY/'audit-preflight.json'),
        'maximum_seconds': 600, 'CPU_RSS_cap_gib': 8, 'additional_storage_plan_gib': 0,
        'window_policy': 'Audit remains inside original attraction6.5hour program window; no fit budget added.',
        'scope': 'All16 snapshots, checkpoint/model equality and optimizer dose, CPU inference witnesses, both panels/cohorts,100K explicit-index paired bootstrap and all126 contrasts/decisions.',
        'final_test_queries_used': False})
    print({'status': 'passed', 'manifest_sha256': sha256(destination/'manifest.json'),
           'seconds': time.monotonic()-started}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
