"""Review primary paired effects and apply uncertainty-based retention rules."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

from .bootstrap import ROOT, sha, write
from .compare_ranking import reviewed_panels, parent_panels, bound_array
from experiments.benchmark_20261019.metrics import paired_query_bootstrap


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def verify_effect(left, right, groups, reported, right_mean='control_mean'):
    """Use expanded family draws, independently of report cluster-sum arithmetic."""
    fresh = paired_query_bootstrap(left, right, n_boot=2000, seed=20261019, groups=groups)
    np.testing.assert_allclose(reported['candidate_mean'], left.mean(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(reported[right_mean], right.mean(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(reported['difference_pp'], 100*fresh['mean_difference'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(reported['ci95_pp'], 100*np.asarray(fresh['ci95_percentile']), atol=1e-12, rtol=0)
    assert reported['queries'] == fresh['n_queries'] and reported['families'] == fresh['n_resampling_units']
    return fresh


def run(key):
    cp = ROOT/'reports'/f'{key}-ranking-comparison-v1.json'
    report = json.loads(cp.read_text())
    assert report['status'] == 'complete' and report['sealed_test_opened'] is False
    rp = ROOT/'reports/flat-ranking-registration-v1.json'
    ip = ROOT/'reports/retention-interpretation-registration-v1.json'
    registry = ROOT/'reports/research-cohort-registry-v1.json'
    registration, interpretation = [json.loads(p.read_text()) for p in (rp, ip)]
    assert report['registration_sha256'] == sha(rp)
    assert interpretation['original_registration'] == bind(rp)
    assert report['cohort_registry_sha256'] == sha(registry)
    if report['training_rows'] == 2000000:
        assert datetime.fromisoformat(interpretation['registered_utc']) < datetime.fromisoformat(report['measured_costs']['pair_reviewed_utc'])
    candidate, candidate_review = reviewed_panels(report['candidate'])
    control, control_review = reviewed_panels(report['control'])
    assert report['score_reviews'] == [candidate_review, control_review]
    parent, parent_review = parent_panels(report['dataset'], report['training_rows'], report['frozen_parent']['fit_receipt'])
    assert report['frozen_parent']['evidence'] == parent_review
    assert sha(report['frozen_parent']['fit_receipt']) == report['frozen_parent']['fit_sha256']
    panel = ('dev_queries', 'ref_heldout_1000000')
    sa, aa, _ = candidate[panel]; sb, ab, _ = control[panel]; sp, ap, _ = parent[panel]
    for field in ('query_ids_sha256', 'reference_ids_set_sha256', 'truth_identity_sha256', 'reference_count'):
        assert sa['comparison_identity'][field] == sb['comparison_identity'][field] == sp['comparison_identity'][field]
    primary = next(p for p in report['panels'] if (p['query_role'], p['reference_panel']) == panel)
    cohort = next(c for c in json.loads(registry.read_text()) if c['dataset'] == report['dataset'])
    groups = bound_array(cohort['query_roles']['dev_queries']['groups'])
    labels = aa['budget_labels'].tolist()
    np.testing.assert_array_equal(aa['budget_labels'], ab['budget_labels'])
    np.testing.assert_array_equal(aa['budget_labels'], ap['budget_labels'])
    for j, label in enumerate(labels):
        verify_effect(aa['recall'][:, j], ab['recall'][:, j], groups, primary['budgets'][label])
        verify_effect(aa['recall'][:, j], ap['recall'][:, j], groups,
                      primary['candidate_vs_frozen_parent'][label], 'frozen_parent_mean')
    cutoff = Path(sa['truth_dir'])/'source-cutoff.f32.npy'
    assert sha(cutoff) == sa['identity']['truth_artifact_sha256'][str(cutoff)]
    radii = np.load(cutoff, allow_pickle=False)
    density = np.empty(len(radii), dtype='<U16')
    for q, positions in enumerate(np.array_split(np.argsort(radii, kind='stable'), 5)):
        density[positions] = f'quintile_{q+1}'
    axes = {axis: bound_array(info['labels']) for axis, info in cohort['cohorts'].items()}
    axes['source_radius_quintile'] = density
    known = {(c['axis'], c['value']): c for c in primary['cohorts']}
    assert len(known) == len(primary['cohorts'])
    seen = set(); retained = []; j250 = labels.index('B250')
    gates = registration['decision']
    for axis, values in axes.items():
        for value in np.unique(values):
            pair = axis, str(value); seen.add(pair)
            item = known[pair]; mask = values == value; count = int(mask.sum())
            unknown = str(value).strip().lower() in ('', 'unknown', '__unknown__', 'none', 'null', 'n/a', 'na')
            assert item['queries'] == count
            assert item['status'] == ('unsupported' if unknown or count < 30 else 'scored')
            if item['status'] != 'scored':
                continue
            fresh = verify_effect(aa['recall'][mask, j250], ab['recall'][mask, j250], groups[mask], item['B250'])
            retained.append(dict(axis=axis, value=str(value), queries=count,
                lower_ci_pp=100*fresh['ci95_percentile'][0],
                passes=100*fresh['ci95_percentile'][0] >= -gates['maximum_supported_cohort_B250_loss_pp']))
    assert seen == set(known) and retained
    tail = paired_query_bootstrap((aa['recall'][:, j250] == 0).astype(float),
        (ab['recall'][:, j250] == 0).astype(float), n_boot=2000, seed=20261019, groups=groups)
    np.testing.assert_allclose(tail['mean_difference'], primary['zero_B250_query_fraction_change'], atol=1e-12, rtol=0)
    original = dict(B250_gain=primary['budgets']['B250']['difference_pp'] >= gates['minimum_B250_gain_pp'],
        B15_gain=primary['budgets']['B15']['difference_pp'] >= gates['minimum_B15_gain_pp'],
        B250_positive_interval=primary['budgets']['B250']['ci95_pp'][0] > 0,
        B2000_retention=primary['budgets']['B2000']['difference_pp'] >= -gates['maximum_B2000_loss_pp'],
        supported_cohort_retention=all(c['B250']['difference_pp'] >= -gates['maximum_supported_cohort_B250_loss_pp']
            for c in primary['cohorts'] if c['status'] == 'scored'),
        zero_recovery_tail=tail['mean_difference'] <= gates['maximum_zero_B250_query_fraction_increase'],
        inference_cost=report['inference_latency_ratio'] <= gates['maximum_inference_latency_ratio'])
    assert report['primary_panel_checks'] == original and report['all_primary_checks_passed'] == all(original.values())
    retention = dict(B2000=primary['budgets']['B2000']['ci95_pp'][0] >= -gates['maximum_B2000_loss_pp'],
        supported_cohort_B250=all(c['passes'] for c in retained),
        zero_B250_tail=tail['ci95_percentile'][1] <= gates['maximum_zero_B250_query_fraction_increase'])
    qualifies = all(original.values()) and all(retention.values())
    output = ROOT/'reports'/f'{key}-decision-review-v1.json'
    assert not output.exists()
    write(output, dict(schema='flat-ranking-primary-decision-review-v1', status='passed',
        reviewed_utc=datetime.now(timezone.utc).isoformat(), comparison=bind(cp),
        interpretation_registration=bind(ip), score_reviews=[candidate_review, control_review],
        primary_all_six_budget_effects_and_intervals_independently_reproduced=True,
        candidate_vs_frozen_parent_primary_effects_independently_reproduced=True,
        original_point_estimate_checks=original, uncertainty_retention_checks=retention,
        supported_cohorts=retained, zero_B250_tail_difference=tail,
        primary_passes_benefit_and_retention=qualifies,
        advancement_eligible=qualifies and report['training_rows'] >= 2000000,
        decision_scope=report['decision_scope'],
        result_status_note='Review passed means calculations and stated checks are valid; it does not mean the candidate passed its scientific criteria.',
        remaining_interpretation='Inspect all six reference/query panels and frozen-parent effects; no fresh test or seed replication.',
        sealed_test_opened=False))
    print(json.dumps(dict(status='passed', key=key, primary_passes=qualifies,
                          retention_checks=retention, output=str(output))))


if __name__ == '__main__':
    run(sys.argv[1])
