"""Qualify independent audit routines before initialization-study outcomes exist."""
import ast
import copy
import os
from pathlib import Path
import shutil
import time
import numpy as np
from threadpoolctl import threadpool_limits
from audit_native_init_result import (C, STUDY, BASELINE, PARENT, explicit_bootstrap,
    scalar_placement, screen, read, now, sha256, write_json)


def run():
    started = time.monotonic()
    code = C/'native-init-tsne-audit-code-v1'
    if code.exists() or (STUDY/'audit-execution.json').exists():
        raise FileExistsError('Audit already registered')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert not (STUDY/'fit').exists()
    old = C/'native-local-cap-v1'
    delta = np.load(old/'paired-query-differences.f64.npy')
    saved = np.load(old/'bootstrap-differences.f64.npy', mmap_mode='r')
    rebuilt = explicit_bootstrap(delta, 53, 2026101731)
    np.testing.assert_allclose(rebuilt, saved[:53], atol=2e-14, rtol=0)
    positive = {'difference': [.02]*9, 'family95_intervals': [[.01, .03] for _ in range(9)],
                'minimum_cohort_macro_difference': .02}
    assert screen(positive, positive) == [True]*6
    cases = [('direct', 'difference', 0, .009, 0), ('direct', 'difference', 1, -.006, 1),
             ('direct', 'difference', 3, -.006, 2), ('direct', 'macro', None, -.011, 3),
             ('PCA', 'difference', 0, -.006, 4), ('PCA', 'difference', 2, .009, 5),
             ('direct', 'lower', 4, 0., 0), ('PCA', 'lower', 7, 0., 5)]
    for which, field, index, value, failing in cases:
        direct, pca = copy.deepcopy(positive), copy.deepcopy(positive)
        target = direct if which == 'direct' else pca
        if field == 'difference':
            target['difference'][index] = value
        elif field == 'macro':
            target['minimum_cohort_macro_difference'] = value
        else:
            target['family95_intervals'][index][0] = value
        expected = [True]*6
        expected[failing] = False
        assert screen(direct, pca) == expected
    snapshot = PARENT/'i02250'
    anchors = np.load(snapshot/'anchors.f32.npy')
    points = np.load(snapshot/'placed/evaluation-density.f32.npy', mmap_mode='r')
    placement = read(snapshot/'placed/complete.json')
    nearest = np.load(BASELINE/'placement-search/nearest.u32.npy', mmap_mode='r')
    similarity = np.load(BASELINE/'placement-search/cosine.f32.npy', mmap_mode='r')
    rows = [0, 271, 250000, 1999999, 2000000, 2004999]
    for row in rows:
        np.testing.assert_allclose(scalar_placement(similarity[row], nearest[row], anchors, placement['bandwidth']),
                                   points[row], atol=1e-7, rtol=1e-7)
    names = ['audit_native_init_result.py', 'watch_native_init_audit.py', 'prepare_native_init_audit.py']
    for name in names:
        ast.parse((Path(__file__).parent/name).read_text())
    assert time.monotonic()-started < 60
    write_json(STUDY/'audit-preflight.json', {'status': 'passed', 'created_utc': now(),
        'bootstrap_fixture_rows': 5000, 'bootstrap_fixture_draws': 53, 'bootstrap_fixture_contrasts': 54,
        'independent_bootstrap_max_error': float(np.max(abs(rebuilt-saved[:53]))),
        'all6guards_and_positive_lower_bound_failures_checked': True,
        'independent_scalar_placement_rows': rows, 'seconds': time.monotonic()-started,
        'scope': 'Existing audited fixture outputs only; no new initialization fit/quality result inspected.'})
    code.mkdir()
    for name in names:
        shutil.copyfile(Path(__file__).parent/name, code/name)
    write_json(code/'manifest.json', {name: sha256(code/name) for name in names})
    write_json(STUDY/'audit-execution.json', {'status': 'prepared', 'created_utc': now(),
        'target_contract_sha256': sha256(STUDY/'contract.json'),
        'target_execution_sha256': sha256(STUDY/'execution-v2.json'),
        'target_launch_sha256': sha256(STUDY/'launch-v2.json'),
        'manifest_sha256': sha256(code/'manifest.json'), 'frozen_code': str(code),
        'preflight_sha256': sha256(STUDY/'audit-preflight.json'),
        'audit_elapsed_cap_seconds': 300, 'within_original7200second_window': True,
        'extra_storage_plan_gib': 0, 'gpu_used': False, 'final_test_queries_used': False})
    print({'status': 'prepared', 'seconds': time.monotonic()-started, 'manifest_sha256': sha256(code/'manifest.json')})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
