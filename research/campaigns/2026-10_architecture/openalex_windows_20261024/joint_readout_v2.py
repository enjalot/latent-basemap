"""Independently replay large-panel arithmetic and paired development intervals."""
from .common import *
import csv
import sys
import time
import numpy as np
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.review_development_reports import bootstrap
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.tile_zoom_round2_20261022.score import load_ids, select_truth


def array(binding):
    assert bind(binding['path']) == binding
    return np.load(binding['path'], allow_pickle=False)


def load(path):
    s = read(path)
    assert s['status'] == 'complete' and s['scalar_ranks_and_top15_passed']
    assert s['global_eligibility'] and s['coverage_equals_one'] and not s['sealed_test_opened']
    a = {key: array(value) for key, value in s['arrays'].items()}
    tp = Path(s['identity']['truth']['path']).parent
    assert bind(tp/'truth.json') == s['identity']['truth']
    metadata, raw = _load_truth_panel(tp)
    ids = load_ids('openalex-denseon', 'dev_queries')
    truth = select_truth(metadata, raw, np.arange(4096), ids)
    for key in ('ids', 'offsets', 'weights'):
        np.testing.assert_array_equal(a['truth_'+key], truth[key])
    rows = np.repeat(np.arange(4096), np.diff(truth['offsets']))
    strict, ties = a['rank_strictly_closer'], a['rank_tie_count']
    assert (strict >= 0).all() and (ties >= 1).all()
    # These benchmark query identities are disjoint from every reference role.
    assert (a['full_reference_count_after_self_exclusion'] == s['reference_count']).all()
    requested = np.array([15, 250, 2000] + [int(np.floor(s['reference_count']*float(f)+.5))
                                          for f in a['scaled_fractions']])
    np.testing.assert_array_equal(a['requested_budget'], np.broadcast_to(requested, a['requested_budget'].shape))
    np.testing.assert_array_equal(a['actual_budget'], np.minimum(a['requested_budget'], s['reference_count']))
    expected = np.empty_like(a['recall'])
    for j in range(expected.shape[1]):
        credit = truth['weights']*np.clip((a['actual_budget'][rows, j]-strict)/ties, 0, 1)
        expected[:, j] = np.bincount(rows, weights=credit, minlength=4096)/15
    np.testing.assert_allclose(a['recall'], expected, rtol=0, atol=2e-15)
    np.testing.assert_allclose(expected.mean(axis=0), s['global_recall'], rtol=0, atol=1e-14)
    return s, a


def run(tag):
    start = time.monotonic()
    rp = ROOT/'registrations'/f'{tag}-scale-comparison-v1.json'
    reg = read(rp)
    c = catalog()['openalex-denseon']
    groups = array(c['query_roles']['dev_queries']['groups'])
    assert len(groups) == 4096
    cohorts = {field: array(rec['labels']).astype(str) for field, rec in c['cohorts'].items()
               if field != 'year_raw'}
    controls = {name: (path, *load(path)) for name, path in reg['controls'].items()}
    records = []
    for name, path in reg['candidates'].items():
        s, a = load(path)
        labels = a['budget_labels'].tolist()
        assert labels[:3] == ['B15', 'B250', 'B2000']
        comparisons = {}
        for control, (cp, cs, ca) in controls.items():
            for key in ('truth', 'query_ids_sha256', 'reference_ids_set_sha256'):
                assert s['identity'][key] == cs['identity'][key]
            np.testing.assert_array_equal(a['budget_labels'], ca['budget_labels'])
            delta = a['recall'][:, :3]-ca['recall'][:, :3]
            ci = [bootstrap(delta[:, j], groups).tolist() for j in range(3)]
            cohort_rows = []
            for field, values in cohorts.items():
                for value in np.unique(values):
                    mask = values == value
                    nfamily = len(np.unique(groups[mask]))
                    row = dict(field=field, label=str(value), queries=int(mask.sum()), families=nfamily,
                               supported=nfamily >= 30, B250_difference=float(delta[mask, 1].mean()))
                    if nfamily >= 30:
                        row['ci95'] = bootstrap(delta[mask, 1], groups[mask]).tolist()
                    cohort_rows.append(row)
            zero = (a['recall'][:, 1] == 0).astype(float)-(ca['recall'][:, 1] == 0).astype(float)
            zci = bootstrap(zero, groups).tolist()
            comparisons[control] = dict(control=bind(cp), control_mode=cs['mode'], control_identity=cs['identity'], difference=delta.mean(axis=0).tolist(), ci95=ci,
                zero_B250_difference=float(zero.mean()), zero_B250_difference_ci95=zci, cohorts=cohort_rows,
                guards=dict(B15_positive_lower=ci[0][0] > 0, B250_lower_at_least_minus_2pp=ci[1][0] >= -.02,
                    B2000_lower_at_least_minus_3pp=ci[2][0] >= -.03,
                    zero_B250_upper_at_most_2pp=zci[1] <= .02,
                    supported_cohort_B250_lower_at_least_minus_3pp=all(r['ci95'][0] >= -.03 for r in cohort_rows if r['supported'])))
        records.append(dict(name=name, score=bind(path), identity=s['identity'], candidate_mode=s['mode'], budget_labels=labels,
            global_recall=a['recall'].mean(axis=0).tolist(),
            primary_absolute_ci95=[bootstrap(a['recall'][:, j], groups).tolist() for j in range(3)],
            zero_recall_fraction=(a['recall'][:, :3] == 0).mean(axis=0).tolist(), comparisons=comparisons))
    out = ROOT/'reports'/f'{tag}-scale-comparison-v1.json'
    assert not out.exists()
    write(out, dict(status='complete', records=records, registration=bind(rp), source=bind(Path(__file__)),
        arithmetic_recomputed_from_bound_truth_and_rank_intervals=True,
        families=int(len(np.unique(groups))), bootstrap='2000 identity-family draws, seed20261019; exploratory pointwise, not selection-adjusted',
        mode=reg.get('condition', 'Joint transductive candidate fitting; inspect each bound control condition. No unseen-transfer claim.'),
        sealed_test_opened=False, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    with (ROOT/'delivery'/f'{tag}-scale-comparison.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['case', 'B15_percent', 'B250_percent', 'B2000_percent', 'zero_B15_percent', 'zero_B250_percent'])
        for r in records:
            w.writerow([r['name'], *[100*v for v in r['global_recall'][:3]], *[100*v for v in r['zero_recall_fraction'][:2]]])
    print('SCALE COMPARISONS', tag, len(records), time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
