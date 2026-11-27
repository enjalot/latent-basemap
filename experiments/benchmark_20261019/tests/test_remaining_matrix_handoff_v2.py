from experiments.benchmark_20261019.stage_remaining_matrix_handoff_v2 import (
    comparison_registered,
    has_accepted_completion,
    missing_steps,
)
import json
import hashlib


def _row(**overrides):
    row = {
        'fit_review': 'fit', 'accepted_public_panels': 6, 'accepted_test_panels': 3,
        'diagnostics_review': 'diag', 'development_report_review': 'dev',
        'test_cohort_report_review': 'cohort', 'test_report_execution_review': 'test',
        'cost_ledger_review': 'cost', 'completion_scope': None,
    }
    row.update(overrides)
    return row


def _registration(cohort_fields=None):
    return {'cohorts': {'fields': cohort_fields or {}}}


def _reporting():
    return {
        'comparative_claim_min_training_rows': 2_000_000,
        'comparisons': [
            {'candidate': 'N2', 'control': 'U2-d', 'dimensions': 2},
            {'candidate': 'U2-n60', 'control': 'U2-d', 'dimensions': 2},
            {'candidate': 'N3', 'control': 'U3-d', 'dimensions': 3,
             'training_rows': [2_000_000]},
        ],
    }


def _steps(dataset, method, size, row=None, cohorts=None):
    return missing_steps(
        {'dataset': dataset, 'method': method, 'training_size': size},
        row or _row(), _registration(cohorts),
        {'growth_stability': {'training_sizes': [2_000_000, 4_000_000]}},
        _reporting(),
    )


def test_non_openalex_does_not_require_year_bin_report():
    steps = _steps('monet-clip', 'U2-d', 2_000_000)
    assert not any('year-bin' in step for step in steps)


def test_year_bin_requirement_follows_registered_cohort_fields():
    fields = {'openalex-denseon': ['raw field', 'year bin', 'work type']}
    steps = _steps('openalex-denseon', 'U2-d', 2_000_000, cohorts=fields)
    assert 'OpenAlex development year-bin report' in steps
    assert not any('year-bin' in step for step in _steps('monet-clip', 'U2-d', 2_000_000,
                                                         cohorts=fields))


def test_comparison_membership_respects_minimum_size_and_declared_pairs():
    assert not comparison_registered(
        {'method': 'N2', 'training_size': 524_288}, _reporting())
    assert comparison_registered(
        {'method': 'N2', 'training_size': 2_000_000}, _reporting())
    assert comparison_registered(
        {'method': 'U2-d', 'training_size': 4_000_000}, _reporting())
    assert comparison_registered(
        {'method': 'N3', 'training_size': 2_000_000}, _reporting())
    assert not comparison_registered(
        {'method': 'N3', 'training_size': 4_000_000}, _reporting())


def test_six_budget_requirement_only_when_registered_for_method_and_size():
    row = _row()
    assert not any('six-budget' in step for step in
                   _steps('monet-clip', 'N2', 524_288, row=row))
    assert 'completion audit pending: registered paired-comparison closure is not confirmed' in \
        _steps('monet-clip', 'N2', 2_000_000, row=row)
    assert 'completion audit pending: registered paired-comparison closure is not confirmed' not in \
        _steps('monet-clip', 'N3', 4_000_000, row=row)


def test_passed_public_and_test_closures_confirm_comparison_without_legacy_alias(tmp_path):
    dev_path = tmp_path / 'dev.json'
    test_path = tmp_path / 'test.json'
    dev_path.write_text(json.dumps({
        'schema': 'manager-method-comparison-execution-closure-v1',
        'status': 'passed', 'dataset': 'monet-clip', 'training_rows': 2_000_000,
        'methods': ['N2', 'U2-d', 'U2-n60'], 'paired_budget_effects_checked': 36,
    }))
    test_path.write_text(json.dumps({
        'schema': 'manager-test-report-execution-closure-v4',
        'status': 'passed', 'dataset': 'monet-clip', 'training_rows': 2_000_000,
    }))
    row = _row(development_report_execution_review=str(dev_path),
               test_report_execution_review=str(test_path))
    steps = _steps('monet-clip', 'N2', 2_000_000, row=row)
    assert not any('comparison closure' in step for step in steps)


def test_growth_and_density_extensions_are_not_general_cell_requirements():
    for dataset, method, size in (
        ('openalex-denseon', 'N2', 2_000_000),
        ('openalex-denseon', 'N2', 4_000_000),
        ('monet-clip', 'N2', 2_000_000),
        ('openalex-denseon', 'N3', 2_000_000),
    ):
        steps = _steps(dataset, method, size, row=_row())
        assert not any('growth' in step or 'density' in step for step in steps)


def test_exact_passed_completion_review_clears_required_milestones(tmp_path):
    review_path = tmp_path / 'completion.json'
    review_path.write_text(json.dumps({
        'schema': 'manager-scientific-cell-completion-review-v1', 'status': 'passed',
        'cells': [{'dataset': 'openalex-denseon', 'method': 'N2', 'size': 524_288,
                   'scientific_cell_complete': True}],
    }))
    digest = hashlib.sha256(review_path.read_bytes()).hexdigest()
    row = {'completion_review': str(review_path), 'completion_review_sha256': digest}
    assert has_accepted_completion(row, ('openalex-denseon', 'N2', 524_288))
    assert not has_accepted_completion(row, ('openalex-denseon', 'N2', 2_000_000))
    assert not has_accepted_completion(row, ('monet-clip', 'N2', 524_288))
    steps = _steps('openalex-denseon', 'N2', 524_288, row=row)
    assert steps == []


def test_pilot_completion_requires_exact_counts_and_receipt_matched_cost(tmp_path):
    review_path = tmp_path / 'pilot.json'
    review_path.write_text(json.dumps({
        'schema': 'manager-pilot-completion-review-v1', 'status': 'passed',
        'cells': [{'dataset': 'openalex-denseon', 'method': 'N2',
                   'training_rows': 524_288, 'public_panels': 6, 'test_panels': 3,
                   'cost_ledger_receipt_matched': True}],
    }))
    digest = hashlib.sha256(review_path.read_bytes()).hexdigest()
    assert has_accepted_completion({'completion_review': str(review_path),
                                    'completion_review_sha256': digest},
                                   ('openalex-denseon', 'N2', 524_288))
    altered = json.loads(review_path.read_text())
    altered['cells'][0]['cost_ledger_receipt_matched'] = False
    review_path.write_text(json.dumps(altered))
    assert not has_accepted_completion({'completion_review': str(review_path)},
                                       ('openalex-denseon', 'N2', 524_288))
