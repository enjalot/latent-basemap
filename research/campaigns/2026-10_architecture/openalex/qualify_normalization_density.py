"""Independent fixtures for shared-query bootstrap and conservative screen logic."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import time
import numpy as np
from normalization_density_common import STUDY, sha256, write_json, now
from score_normalization_density import bootstrap, gates, macros


def run():
    started = time.monotonic()
    rng = np.random.default_rng(7)
    delta = rng.normal(size=(31, 6, 9))
    delta[:, 1, 0] = -delta[:, 0, 0]
    delta[:, 2, 0] = .125
    actual = bootstrap(delta, 213, 2026101729)
    draws = np.random.default_rng(2026101729).integers(0, 31, size=(213, 31))
    expected = np.array([delta[draw].mean(axis=0) for draw in draws])
    np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(actual[:, 1, 0], -actual[:, 0, 0])
    np.testing.assert_array_equal(actual[:, 2, 0], np.full(213, .125))
    differences = np.zeros(9)
    differences[[0, 4]] = .01
    ci = np.column_stack([np.full(9, .001), np.full(9, .02)])
    assert gates(differences, ci, True, True)['passes_against_control']
    assert not gates(differences, ci, True, False)['passes_against_control']
    assert not gates(differences, ci, False, True)['passes_against_control']
    for column in [1, 2, 3, 5, 6, 7, 8]:
        bad = differences.copy(); bad[column] = -.005001
        assert not gates(bad, ci, True, True)['passes_against_control']
    for column in [0, 4]:
        bad = differences.copy(); bad[column] = .009999
        assert not gates(bad, ci, True, True)['passes_against_control']
        bad_ci = ci.copy(); bad_ci[column, 0] = 0
        assert not gates(differences, bad_ci, True, True)['passes_against_control']
    rows = [{key: label for key in ['field', 'decade', 'type']}
            for label, count in [('a', 20), ('b', 40), ('excluded', 19)] for _ in range(count)]
    values = np.concatenate([np.zeros((20, 4)), np.ones((40, 4)), np.full((19, 4), 100)])
    result = macros(values, rows)
    for value in result.values():
        np.testing.assert_array_equal(value, [.5]*4)
    receipt = {'status': 'passed', 'completed_utc': now(), 'seconds': time.monotonic()-started,
        'shared_resamples_match_explicit_query_mean': True, 'paired_anticorrelation_preserved': True,
        'constant_contrast_exact': True, 'all_guard_failures_rejected': True,
        'equal_weight_cohorts_and_min20_threshold': True, 'CUDA_used': False,
        'score_worker_sha256': sha256(Path(__file__).with_name('score_normalization_density.py')),
        'qualification_sha256': sha256(Path(__file__))}
    if (STUDY / 'cpu-qualification.json').exists():
        raise FileExistsError('Qualification receipt already exists')
    write_json(STUDY / 'cpu-qualification.json', receipt)
    print(receipt)


if __name__ == '__main__':
    run()
