import copy
import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.audit_remaining_2m_2d_completion_v3 import cohort_axis_check

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
    return {'path': str(path), 'sha256': digest(path)}


def jina_fixture(tmp_path, dimensions=('language', 'original_corpus', 'source_register'), *,
                 audit_status='passed', audit_failures=None, completion_status='complete',
                 completion_dataset='jina-multilingual', bad_completion_hash=False):
    source_audit_path = ROOT / 'reports/source-cohort-manager-audit-v1.json'
    source_audit = json.loads(source_audit_path.read_text())
    audit = copy.deepcopy(source_audit)
    audit['status'] = audit_status
    if audit_failures is not None:
        audit['failures'] = audit_failures
    audit_binding = write_json(tmp_path / 'source-audit.json', audit)

    cohort_receipt_path = ROOT / 'datasets/jina-multilingual/cohorts-rowwise-v3-axes-v1/cohort-receipt.json'
    cohort_receipt = json.loads(cohort_receipt_path.read_text())
    role_manifest = cohort_receipt['role_manifest']
    completion_template = json.loads((ROOT / 'reports/test-reports/minilm-wikipedia-en-2m-pooled-v1/cohorts-v2/source-register/output-v2/completion-manifest.json').read_text())
    completion_records = []
    for i, dimension in enumerate(dimensions):
        completion = copy.deepcopy(completion_template)
        completion['dataset_id'] = completion_dataset
        completion['status'] = completion_status
        completion['cohort_dimension'] = dimension
        completion['training_rows'] = 2_000_000
        completion['query_count'] = 4096
        completion['base_comparison_count'] = 18
        completion['role_manifest'] = role_manifest
        completion['source_metadata_binding']['source_cohort_receipt'] = {
            'path': str(cohort_receipt_path), 'sha256': digest(cohort_receipt_path)}
        completion['reports'] = {f'method-{j}': {'path': f'/fake/{j}', 'sha256': 'f' * 64} for j in range(9)}
        completion_path = tmp_path / f'completion-{i}.json'
        completion_ref = write_json(completion_path, completion)
        if bad_completion_hash:
            completion_ref['sha256'] = '0' * 64
        completion_records.append({
            'dataset': 'jina-multilingual', 'status': 'passed', 'dimension': dimension,
            'method_panels': 9, 'completion': completion_ref,
        })
    review_path = tmp_path / 'cohort-review.json'
    review = {
        'schema': 'manager-test-cohort-report-review-v2', 'status': 'passed', 'failures': [],
        'reports': completion_records,
        'source_cohort_manager_audit': audit_binding,
    }
    write_json(review_path, review)
    return review_path


def test_accepts_two_registered_jina_axes_with_real_audit_and_completion_shapes(tmp_path):
    review = jina_fixture(tmp_path, dimensions=('language', 'original_corpus'))
    result = cohort_axis_check(str(review), 'jina-multilingual')
    assert result['passed']
    assert result['actual_dimensions'] == ['language', 'original_corpus']


def test_accepts_optional_valid_jina_source_register(tmp_path):
    review = jina_fixture(tmp_path)
    result = cohort_axis_check(str(review), 'jina-multilingual')
    assert result['passed']
    assert result['actual_dimensions'] == ['language', 'original_corpus', 'source_register']


def test_rejects_missing_jina_language_axis(tmp_path):
    review = jina_fixture(tmp_path, dimensions=('original_corpus',))
    result = cohort_axis_check(str(review), 'jina-multilingual')
    assert not result['passed']
    assert result['actual_dimensions'] == ['original_corpus']


def test_rejects_missing_jina_original_corpus_axis(tmp_path):
    review = jina_fixture(tmp_path, dimensions=('language',))
    result = cohort_axis_check(str(review), 'jina-multilingual')
    assert not result['passed']
    assert result['actual_dimensions'] == ['language']


def test_rejects_duplicate_jina_axis(tmp_path):
    review = jina_fixture(tmp_path, dimensions=('language', 'language', 'source_register'))
    result = cohort_axis_check(str(review), 'jina-multilingual')
    assert not result['passed']


def test_rejects_unknown_jina_axis(tmp_path):
    review = jina_fixture(tmp_path, dimensions=('language', 'original_corpus', 'source_register', 'source_family'))
    assert not cohort_axis_check(str(review), 'jina-multilingual')['passed']


def test_rejects_wrong_completion_dataset(tmp_path):
    review = jina_fixture(tmp_path, completion_dataset='jina-fineweb-en')
    assert not cohort_axis_check(str(review), 'jina-multilingual')['passed']


def test_rejects_wrong_completion_hash(tmp_path):
    review = jina_fixture(tmp_path, bad_completion_hash=True)
    assert not cohort_axis_check(str(review), 'jina-multilingual')['passed']


def test_rejects_failed_bound_source_audit(tmp_path):
    review = jina_fixture(tmp_path, audit_status='failed', audit_failures=['source mismatch'])
    result = cohort_axis_check(str(review), 'jina-multilingual')
    assert not result['passed']
    assert not result['source_cohort_manager_audit']['status_passed']


def test_rejects_failed_bound_completion(tmp_path):
    review = jina_fixture(tmp_path, completion_status='failed')
    result = cohort_axis_check(str(review), 'jina-multilingual')
    assert not result['passed']
    assert not result['completion_checks'][0]['completion_status_passed']


def test_accepts_actual_minilm_v5_manager_audit_schema(tmp_path):
    # This exercises the dedicated MiniLM audit's direct receipt/manifest
    # bindings alongside the real cohort-receipt/completion schema.
    dataset = 'minilm-mix'
    audit_path = ROOT / 'reports/minilm-v5-source-cohort-manager-audit-v1.json'
    receipt_path = ROOT / 'datasets/minilm-mix/cohorts-rowwise-v5/cohort-receipt.json'
    receipt = json.loads(receipt_path.read_text())
    completion_template = json.loads((ROOT / 'reports/test-reports/minilm-wikipedia-en-2m-pooled-v1/cohorts-v2/source-register/output-v2/completion-manifest.json').read_text())
    completion = copy.deepcopy(completion_template)
    completion['dataset_id'] = dataset
    completion['status'] = 'complete'
    completion['cohort_dimension'] = 'corpus'
    completion['role_manifest'] = receipt['role_manifest']
    completion['source_metadata_binding']['source_cohort_receipt'] = {'path': str(receipt_path), 'sha256': digest(receipt_path)}
    completion_path = tmp_path / 'minilm-completion.json'
    completion_ref = write_json(completion_path, completion)
    review = {
        'schema': 'manager-test-cohort-report-review-v2', 'status': 'passed', 'failures': [],
        'source_cohort_manager_audit': {'path': str(audit_path), 'sha256': digest(audit_path)},
        'reports': [{'dataset': dataset, 'status': 'passed', 'dimension': 'corpus',
                     'method_panels': 9, 'completion': completion_ref}],
    }
    review_path = tmp_path / 'minilm-review.json'
    write_json(review_path, review)
    assert cohort_axis_check(str(review_path), dataset)['passed']
