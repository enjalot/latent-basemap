from __future__ import annotations

import json
from pathlib import Path

from experiments.benchmark_20261019 import audit_remaining_2m_3d_completion_v1 as audit

DATA = Path('/data2/latent-basemap-research/benchmark-20261019')


def test_frozen_registrations_have_exact_n3_u3d_pair_and_all_16_cells():
    reporting = json.loads((DATA / 'registrations/reporting-v1.json').read_text())
    evaluation = json.loads((DATA / 'registrations/evaluation-freeze-v1.json').read_text())
    result = audit.registered_3d_contract(reporting, evaluation)
    assert result['passed']
    assert result['registered_target_count'] == 16
    assert result['reference_panels_exact']
    assert result['cohort_axes_match_frozen_registration']


def test_rejects_an_unregistered_extra_three_dimensional_pair():
    reporting = json.loads((DATA / 'registrations/reporting-v1.json').read_text())
    evaluation = json.loads((DATA / 'registrations/evaluation-freeze-v1.json').read_text())
    reporting['comparisons'].append({'candidate': 'U3-n60', 'control': 'U3-d', 'dimensions': 3})
    assert not audit.registered_3d_contract(reporting, evaluation)['passed']


def test_real_openalex_n3_and_u3d_fit_reviews_bind_3d_receipts_and_specs():
    n3 = DATA / 'reports/openalex-rowwise2m-N3-manager-fit-review-v1.json'
    u3 = DATA / 'reports/openalex-rowwise2m-U3-d-manager-fit-review-v1.json'
    assert audit.fit_review_contract(str(n3), 'N3', 'openalex-denseon')['passed']
    assert audit.fit_review_contract(str(u3), 'U3-d', 'openalex-denseon')['passed']


def test_native_fit_coordinate_headers_reject_two_dimensions():
    review = {'status': 'passed', 'coordinates': {'dev_queries': {'shape': [4096, 2]}}}
    result = audit.fit_dimension_check(review, 'N3', 'openalex-denseon')
    assert not result['passed']
    assert not result['dimension_passed']


def test_umap_fit_review_requires_registered_dimension_and_identity():
    review = {'status': 'passed', 'dataset': 'openalex-denseon', 'method': 'U3-d',
              'training_size': 2_000_000, 'dimension': 3}
    assert audit.fit_dimension_check(review, 'U3-d', 'openalex-denseon')['passed']
    review['dimension'] = 2
    assert not audit.fit_dimension_check(review, 'U3-d', 'openalex-denseon')['passed']
    review['dimension'] = 3
    review['method'] = 'N3'
    assert not audit.fit_dimension_check(review, 'U3-d', 'openalex-denseon')['passed']


def test_geometry_output_must_match_registered_3d_grid():
    registration = json.loads((DATA / 'registrations/diagnostics-v1.json').read_text())
    output = {'status': 'complete', 'dataset_id': 'openalex-denseon', 'method': 'N3',
              'training_rows': 2_000_000, 'query_count': 4096, 'query_role': 'dev_queries',
              'geometry': {'map_dimensions': 3, 'k_values': audit.DIAGNOSTIC_K}, 'collapse': {}}
    assert audit.diagnostic_output_identity(output, 'openalex-denseon', 'N3', registration)
    output['geometry']['map_dimensions'] = 2
    assert not audit.diagnostic_output_identity(output, 'openalex-denseon', 'N3', registration)


def test_jina_requires_two_frozen_axes_and_allows_valid_optional_source_register():
    base = [
        {'dimension': 'language', 'status': 'passed', 'method_panels': 6},
        {'dimension': 'original_corpus', 'status': 'passed', 'method_panels': 6},
    ]
    assert audit.cohort_records_valid(base, 'jina-multilingual')
    assert audit.cohort_records_valid(base + [
        {'dimension': 'source_register', 'status': 'passed', 'method_panels': 6}], 'jina-multilingual')
    assert not audit.cohort_records_valid(base[:1], 'jina-multilingual')


def test_cohort_axes_reject_duplicate_unknown_or_failed_records():
    base = [
        {'dimension': 'language', 'status': 'passed', 'method_panels': 6},
        {'dimension': 'original_corpus', 'status': 'passed', 'method_panels': 6},
    ]
    assert not audit.cohort_records_valid(base + [base[0]], 'jina-multilingual')
    assert not audit.cohort_records_valid(base + [
        {'dimension': 'source_register_extra', 'status': 'passed', 'method_panels': 6}], 'jina-multilingual')
    failed = [dict(r) for r in base]
    failed[1]['status'] = 'failed'
    assert not audit.cohort_records_valid(failed, 'jina-multilingual')


def test_3d_cohort_report_count_is_six_not_nine():
    six = [{'dimension': 'source_collection', 'status': 'passed', 'method_panels': 6}]
    nine = [{'dimension': 'source_collection', 'status': 'passed', 'method_panels': 9}]
    assert audit.cohort_records_valid(six, 'monet-dino-full')
    assert not audit.cohort_records_valid(nine, 'monet-dino-full')
