"""Audit the four newly completed original density endpoints."""
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from deferred_density_common import (STUDY, ROOT, PANEL, read, now, guard, qualify, sha256, write_json)
from campaign_density_score import truth_arrays, exhaustive_witnesses, old_state
from score_validation import query_metadata


def run():
    started = time.monotonic()
    deadline = min(time.time()+300, read(STUDY/'window.json')['deadline_timestamp'])
    if (STUDY/'result-audit.json').exists():
        raise FileExistsError('Existing audit')
    plan = qualify()
    truth = truth_arrays(PANEL/'source-truth', nested=True)
    metadata = query_metadata(ROOT)
    results = {}
    for endpoint, info in plan['endpoints'].items():
        guard(deadline)
        folder = PANEL/'maps'/endpoint
        receipt, result = read(folder/'complete.json'), read(folder/'score.json')
        assert receipt['status'] == result['status'] == 'complete'
        assert not receipt['final_test_queries_used'] and not result['final_test_queries_used']
        assert sha256(folder/'complete.json') == result['map_receipt_sha256']
        assert sha256(folder/'coordinates.f32.npy') == receipt['coordinate_sha256']
        assert sha256(folder/'recall.f64.npy') == result['recall_sha256']
        assert receipt['model_sha256'] == info['model_sha256']
        points = np.load(folder/'coordinates.f32.npy', mmap_mode='r')
        old, old_values, old_budgets, old_receipt = old_state(endpoint)
        np.testing.assert_array_equal(points[:250000], old[:250000])
        np.testing.assert_array_equal(points[2000000:], old[250000:])
        values = np.load(folder/'recall.f64.npy')
        np.testing.assert_allclose(values.mean(axis=0), result['recall'], atol=1e-14, rtol=0)
        for field in ['field', 'decade', 'type']:
            labels = np.array([r[field] or 'unknown' for r in metadata])
            means = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                     if np.count_nonzero(labels == label) >= 20]
            np.testing.assert_allclose(np.mean(means, axis=0), result['cohort_macro'][field], atol=1e-14, rtol=0)
        witness = exhaustive_witnesses(points[:2000000], points[2000000:], *truth, values, result['budgets'])
        results[endpoint] = {'recall': result['recall'], 'cohort_macro': result['cohort_macro'],
            'score_sha256': sha256(folder/'score.json'), 'witnesses': witness,
            'old_coordinates_preserved_exactly': True}
    write_json(STUDY/'result-audit.json', {'status': 'passed', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'results': results,
        'seconds': time.monotonic()-started, 'worker_sha256': sha256(Path(__file__)),
        'final_test_queries_used': False, 'interpretation': 'Original training doses differ across support sizes; descriptive development comparison.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
