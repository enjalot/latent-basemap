from __future__ import annotations

import json
from pathlib import Path

from experiments.benchmark_20261019 import audit_remaining_2m_3d_completion_v3 as audit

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


def test_real_openalex_n3_diagnostic_output_has_registered_3d_identity():
    registration = json.loads((DATA / 'registrations/diagnostics-v1.json').read_text())
    output = json.loads((DATA / 'diagnostics-v3/openalex-denseon/2m/N3/dev-geometry-collapse-v1.json').read_text())
    assert audit.diagnostic_output_identity(output, 'openalex-denseon', 'N3', registration)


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


def _write_json(path: Path, obj: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True) + '\n')
    return {'path': str(path), 'sha256': audit.sha256(path)}


def _valid_cohort_review(tmp_path: Path) -> Path:
    dataset = 'jina-multilingual'
    manifest_id = 'm' * 64
    manifest = _write_json(tmp_path / 'manifest.json', {'dataset_id': dataset, 'manifest_id': manifest_id})
    cohort_receipt = _write_json(tmp_path / 'cohort-receipt.json', {
        'status': 'complete', 'dataset_id': dataset,
        'role_manifest': {'manifest_id': manifest_id, **manifest},
    })
    audit_path = tmp_path / 'source-audit.json'
    audit_obj = {
        'schema': 'source-cohort-audit-test', 'status': 'passed', 'failures': [],
        'embedding_values_or_model_outputs_or_scores_opened': False,
        'receipts': [{'dataset': dataset, 'receipt': cohort_receipt}],
    }
    audit_ref = _write_json(audit_path, audit_obj)
    report_names = {f'{method}-{panel}.json': {'path': str(tmp_path / f'{method}-{panel}.json'), 'sha256': 'a' * 64}
                    for method in ('N3', 'U3-d')
                    for panel in ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')}
    records = []
    for axis in ('language', 'original_corpus'):
        completion = {
            'status': 'complete', 'failures': [], 'dataset_id': dataset,
            'training_rows': 2_000_000, 'cohort_dimension': axis,
            'reports': report_names,
            'role_manifest': manifest,
            'source_metadata_binding': {'source_cohort_receipt': cohort_receipt},
        }
        completion_ref = _write_json(tmp_path / f'{axis}-completion.json', completion)
        records.append({'dataset': dataset, 'dimension': axis, 'status': 'passed', 'method_panels': 6,
                        'completion': completion_ref})
    review = {'schema': 'test-cohort-report-review', 'status': 'passed', 'failures': [],
              'source_cohort_manager_audit': audit_ref, 'reports': records}
    review_path = tmp_path / 'cohort-review.json'
    review_path.write_text(json.dumps(review, sort_keys=True) + '\n')
    return review_path


def test_cohort_axis_check_accepts_full_accepted_manifest_and_audit_binding(tmp_path):
    review = _valid_cohort_review(tmp_path)
    result = audit.cohort_axis_check(str(review), 'jina-multilingual')
    assert result['passed']
    assert len(result['completion_checks']) == 2
    assert all(item['passed'] for item in result['completion_checks'])


def test_cohort_axis_check_rejects_failed_bound_completion(tmp_path):
    review_path = _valid_cohort_review(tmp_path)
    review = json.loads(review_path.read_text())
    completion_path = Path(review['reports'][0]['completion']['path'])
    completion = json.loads(completion_path.read_text())
    completion['status'] = 'failed'
    completion_path.write_text(json.dumps(completion, sort_keys=True) + '\n')
    # Deliberately leave the review's old completion SHA: both binding and
    # terminal-status protections must fail closed.
    review_path.write_text(json.dumps(review, sort_keys=True) + '\n')
    assert not audit.cohort_axis_check(str(review_path), 'jina-multilingual')['passed']


def test_parametric_n3_review_checks_registered_dimension_and_full_graph_horizon(tmp_path):
    dataset = 'monet-dino-pca768'
    actual_review = json.loads((DATA / 'reports/monet-dino-pca768-rowwise2m-N2-manager-fit-review-v1.json').read_text())
    actual_fit_path = Path(actual_review['fit_receipt']['path'])
    actual_job_path = Path(actual_review['job_receipt']['path'])
    actual_receipt = json.loads(actual_fit_path.read_text())
    actual_job = json.loads(actual_job_path.read_text())
    actual_spec_path = DATA / 'jobs' / actual_job['id'] / 'spec.json'
    actual_spec = json.loads(actual_spec_path.read_text())
    actual_manifest_path = Path(actual_receipt['binding']['role_manifest_path'])
    manifest = json.loads(actual_manifest_path.read_text())
    manifest_ref = _write_json(tmp_path / 'role-manifest.json', manifest)
    manifest_id = manifest['manifest_id']
    edge_count = actual_receipt['binding']['recipe']['edge_count']
    updates = int(round(4 * 0.6782 * edge_count / round(8192 * 0.05)))
    epochs = int(__import__('math').ceil(updates * 1638 / edge_count))
    recipe = actual_receipt['binding']['recipe']
    recipe['dimension'] = 3
    recipe['horizon_updates'] = updates
    recipe['n_epochs'] = epochs
    recipe['kwargs']['n_components'] = 3
    recipe['kwargs']['n_epochs'] = epochs
    recipe['kwargs']['total_steps_estimate'] = updates
    constructor = actual_receipt['binding']['constructor']
    constructor['n_components'] = 3
    constructor['n_epochs'] = epochs
    constructor['total_steps_estimate'] = updates
    job_id = 'synthetic-parametric-n3-job'
    fit_path = tmp_path / 'outputs' / 'fit_receipt.json'
    scheduler_dir = tmp_path / 'jobs' / job_id
    scheduler_dir.mkdir(parents=True)
    scheduler_spec = dict(actual_spec)
    scheduler_spec.update(id=job_id, expected_outputs=[str(fit_path)])
    spec_path = scheduler_dir / 'spec.json'
    spec_path.write_text(json.dumps(scheduler_spec, sort_keys=True) + '\n')
    spec_sha = __import__('hashlib').sha256(json.dumps(scheduler_spec, sort_keys=True).encode()).hexdigest()
    scheduler_receipt = dict(actual_job)
    scheduler_receipt.update(id=job_id, status='complete', returncode=0,
                              expected_outputs=[str(fit_path)], spec_sha256=spec_sha, failures=[])
    job_ref = _write_json(scheduler_dir / 'receipt.json', scheduler_receipt)
    receipt = dict(actual_receipt)
    receipt['binding'] = dict(actual_receipt['binding'])
    receipt['binding'].update(dimension=3, role_manifest_path=manifest_ref['path'],
                              role_manifest_sha256=manifest_ref['sha256'], role_manifest_id=manifest_id,
                              recipe=recipe, constructor=constructor)
    receipt.update(status='complete', target_updates=updates,
                   realized_positive_lr_updates=updates,
                   gpu_lease_controller_id=f'benchmark-{job_id}')
    # Model-coordinate artifacts in the real N2 review are 2D; the synthetic
    # N3 adaptation changes only the declared coordinate headers.
    coordinates = {k: dict(v) for k, v in actual_review['coordinates'].items()}
    for value in coordinates.values():
        value['shape'] = [value['shape'][0], 3]
    fit_ref = _write_json(fit_path, receipt)
    role_audit = json.loads((DATA / actual_review['role_audit']['path'].removeprefix(str(DATA) + '/')).read_text())
    role_audit.update(manifest_path=manifest_ref['path'], manifest_sha256=manifest_ref['sha256'],
                      manifest_id=manifest_id)
    role_audit_ref = _write_json(tmp_path / 'role-audit.json', role_audit)
    review = {
        **actual_review,
        'status': 'passed', 'failures': [], 'coordinates': coordinates,
        'fit_receipt': fit_ref, 'job_receipt': job_ref,
        'role_audit': role_audit_ref,
        'expected_updates': updates, 'expected_epochs': epochs,
    }
    review_ref = _write_json(tmp_path / 'fit-review.json', review)
    assert audit.fit_review_contract(review_ref['path'], 'N3', dataset)['passed']

    # Scheduler output identity is independently checked even when all receipt
    # and review hashes are freshly rebound.
    wrong_output = str(tmp_path / 'outputs' / 'other.json')
    scheduler_spec['expected_outputs'] = [wrong_output]
    spec_path.write_text(json.dumps(scheduler_spec, sort_keys=True) + '\n')
    scheduler_receipt['spec_sha256'] = __import__('hashlib').sha256(
        json.dumps(scheduler_spec, sort_keys=True).encode()).hexdigest()
    scheduler_receipt['expected_outputs'] = [wrong_output]
    job_ref = _write_json(scheduler_dir / 'receipt.json', scheduler_receipt)
    review['job_receipt'] = job_ref
    review_ref = _write_json(tmp_path / 'fit-review-wrong-output.json', review)
    assert not audit.fit_review_contract(review_ref['path'], 'N3', dataset)['passed']

    # Restore scheduler output and rebind before checking the registered horizon.
    scheduler_spec['expected_outputs'] = [str(fit_path)]
    spec_path.write_text(json.dumps(scheduler_spec, sort_keys=True) + '\n')
    scheduler_receipt['spec_sha256'] = __import__('hashlib').sha256(
        json.dumps(scheduler_spec, sort_keys=True).encode()).hexdigest()
    scheduler_receipt['expected_outputs'] = [str(fit_path)]
    job_ref = _write_json(scheduler_dir / 'receipt.json', scheduler_receipt)
    review['job_receipt'] = job_ref
    receipt['target_updates'] -= 1
    _write_json(fit_path, receipt)
    review['fit_receipt'] = _write_json(fit_path, receipt)
    review_ref = _write_json(tmp_path / 'fit-review-stale-horizon.json', review)
    # Receipt digest is now stale in both evidence links, so the contract must reject.
    assert not audit.fit_review_contract(review_ref['path'], 'N3', dataset)['passed']
