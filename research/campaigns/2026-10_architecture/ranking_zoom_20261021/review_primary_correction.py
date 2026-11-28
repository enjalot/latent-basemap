"""Review the first fixed-reference result while remaining public panels score."""
import contextlib
import io
import json
from pathlib import Path
import sys
import numpy as np
from .bootstrap import ROOT, OLD, sha, write
from .review_scores import arithmetic_audit, coordinate_identity, witness
from .compare_ranking import bound_array, effect
from .evidence import old_arrays


def run(key):
    plan_path = ROOT/'reports'/f'{key}-score-plan.json'
    plan = json.loads(plan_path.read_text())
    matches = []
    for p in plan['jobs']:
        job = json.loads(Path(p).read_text())
        summary_path = Path(job['expected_outputs'][0])
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        ci = summary['comparison_identity']
        if ci['query_role'] == 'dev_queries' and ci['reference_count'] == 1000000:
            matches.append((job, summary_path, summary))
    assert len(matches) == 1
    job, summary_path, summary = matches[0]
    job_path = ROOT/'jobs'/job['id']/'receipt.json'
    execution = json.loads(job_path.read_text())
    assert execution['status'] == 'complete' and execution['returncode'] == 0
    folder = ROOT/'reports'/f'{key}-primary-review-v1'
    assert not folder.exists()
    folder.mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        arithmetic_audit(summary_path, folder/'arithmetic.json')
    identity = coordinate_identity(summary_path, job)
    ranks = witness(summary_path, job)
    ci = summary['comparison_identity']
    inventory_path = OLD/'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    inventory = json.loads(inventory_path.read_text())
    previous = []
    for p in inventory['panels']:
        if (p['panel_kind'] != 'public' or p['dataset'] != 'openalex-denseon'
                or p['method'] != f"N{ci['map_dimensions']}" or p['training_rows'] != ci['training_rows']):
            continue
        path = Path(p['summary']['path'])
        assert sha(path) == p['summary']['sha256']
        old = json.loads(path.read_text())
        old_ci = old['comparison_identity']
        if old_ci['query_role'] == 'dev_queries' and old_ci['reference_count'] == 1000000:
            previous.append((p, path, old))
    assert len(previous) == 1
    p, old_path, old = previous[0]
    for field in ('query_ids_sha256', 'reference_ids_set_sha256', 'truth_identity_sha256', 'map_dimensions'):
        assert ci[field] == old['comparison_identity'][field]
    prior = old_arrays(p, old_path)
    records = {name: dict(path=str(summary_path.parent/summary['arrays'][name]),
                         sha256=sha(summary_path.parent/summary['arrays'][name]))
               for name in ('recall', 'budget_labels', 'rank_tie_count', 'truth_weights')}
    new = {name: bound_array(record) for name, record in records.items()}
    np.testing.assert_array_equal(new['budget_labels'], prior['budget_labels'])
    registry = ROOT/'reports/research-cohort-registry-v1.json'
    cohort = next(x for x in json.loads(registry.read_text()) if x['dataset'] == 'openalex-denseon')
    groups = bound_array(cohort['query_roles']['dev_queries']['groups'])
    write(folder/'review.json', dict(status='passed', schema='corrected-primary-panel-early-review-v1',
        scope='Fixed 1M development reference panel only; remaining panels and common baseline closure remain required.',
        training_rows=ci['training_rows'], map_dimensions=ci['map_dimensions'],
        summary=dict(path=str(summary_path), sha256=sha(summary_path)), historical_summary=p['summary'],
        job_receipt=dict(path=str(job_path), sha256=sha(job_path)),
        arithmetic_review=dict(path=str(folder/'arithmetic.json'), sha256=sha(folder/'arithmetic.json')),
        coordinate_identity=identity, rank_witness=ranks, score_array_files=records,
        budgets={label: effect(new['recall'][:,j], prior['recall'][:,j], groups)
                 for j, label in enumerate(new['budget_labels'].tolist())},
        true_neighbor_mass_in_map_distance_ties={label: float(arr['truth_weights'][arr['rank_tie_count']>1].sum()/arr['truth_weights'].sum())
                                               for label, arr in [('historical', prior), ('corrected', new)]},
        interpretation='Combined recipe and inference correction; does not isolate a single changed component.',
        bootstrap='2000 paired whole-family draws, seed20261019; conditional pointwise 95% intervals',
        inventory_sha256=sha(inventory_path), cohort_registry_sha256=sha(registry), sealed_test_opened=False))
    print(json.dumps(dict(status='passed', scope='one fixed-reference development panel', output=str(folder/'review.json'))))


if __name__ == '__main__':
    run(sys.argv[1])
