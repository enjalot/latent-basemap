"""Stage the frozen PCA768 2M held-out source-collection cohort request."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
DATASET = 'monet-dino-pca768'
MANIFEST = ROOT / 'datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json'
AUDIT = ROOT / 'reports/monet-dino-pca768-paired-role-derivative-manager-audit-v1.json'
COHORT = ROOT / 'datasets/monet-dino-pca768/cohorts-paired-v3/cohort-receipt.json'
FREEZE = ROOT / 'registrations/evaluation-freeze-v1.json'
COMPLETION = ROOT / 'reports/test-reports/monet-dino-pca768-2m-pooled-v1/output-v1/completion-manifest.json'
BASE_REVIEW = ROOT / 'reports/test-reports/monet-dino-pca768-2m-pooled-v1/independent-review-v1.json'
DIMENSION = 'source_collection'
AXIS = 'source collection'
OUT = ROOT / 'reports/test-reports/monet-dino-pca768-2m-pooled-v1/cohorts-v1/source-collection'
CODE = [Path(__file__).with_name(n) for n in ('test_cohort_report_v2.py', 'test_report_v2.py', 'report.py', 'metrics.py')]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rec(path: Path) -> dict:
    path = path.resolve()
    return {'path': str(path), 'sha256': sha(path)}


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def main() -> None:
    for p in (MANIFEST, AUDIT, COHORT, FREEZE, COMPLETION, BASE_REVIEW, *CODE):
        if not p.is_file():
            raise FileNotFoundError(p)
    manifest, audit, cohort, freeze = [json.loads(p.read_text()) for p in (MANIFEST, AUDIT, COHORT, FREEZE)]
    completion = json.loads(COMPLETION.read_text())
    base_review = json.loads(BASE_REVIEW.read_text())
    manifest_sha = sha(MANIFEST)
    if (manifest['dataset_id'] != DATASET or audit.get('status') != 'passed' or audit.get('failures')
            or audit.get('manifest_sha256') != manifest_sha or audit.get('manifest_path') != str(MANIFEST)):
        raise ValueError('PCA role audit does not bind the accepted manifest')
    if (cohort.get('status') != 'complete' or cohort.get('dataset_id') != DATASET
            or cohort.get('role_manifest', {}).get('manifest_id') != manifest['manifest_id']
            or cohort.get('role_manifest', {}).get('sha256') != manifest_sha
            or sha(COHORT) != '48706053d09ac9c7c28af60d5fa6994bed6741a75c0c9451b60759886f0bf9a3'):
        raise ValueError('PCA source-collection cohort receipt mismatch')
    checks = cohort.get('checks', {})
    if (checks.get('dev_and_test_query_roles_only') is not True
            or checks.get('query_order_matches_role_manifest') is not True
            or any(checks.get(k) is not False for k in ('embedding_values_opened', 'model_outputs_opened', 'scores_or_outcomes_opened'))):
        raise ValueError('cohort extraction is not bound as metadata-only')
    if (completion.get('status') != 'complete' or completion.get('dataset_id') != DATASET
            or completion.get('training_rows') != 2_000_000 or completion.get('role_manifest_sha256') != manifest_sha
            or completion.get('role_audit_sha256') != sha(AUDIT)
            or completion.get('cohort_axes') != {AXIS: 'pending_metadata_labels'}):
        raise ValueError('base pooled report does not bind this role lineage and exact registered axis')
    if base_review.get('status') != 'passed' or base_review.get('failures'):
        raise ValueError('pooled numerical report review is not passed')
    if freeze.get('cohorts', {}).get('fields', {}).get(DATASET) != [AXIS]:
        raise ValueError('source-collection axis differs from evaluation freeze')
    role = cohort['roles']['test_queries']
    axis = role['dimensions'][DIMENSION]
    labels = Path(axis['labels']['path']).resolve()
    rows = Path(manifest['role_arrays']['test_queries'])
    ids = Path(manifest['role_id_arrays']['test_queries'])
    if not rows.is_absolute(): rows = MANIFEST.parent / rows
    if not ids.is_absolute(): ids = MANIFEST.parent / ids
    rows, ids = rows.resolve(), ids.resolve()
    group = audit['query_identity_groups']['test_queries']
    groups = Path(group['path']).resolve()
    for path, expected in ((labels, axis['labels']['sha256']), (rows, manifest['role_array_sha256']['test_queries']),
                           (ids, manifest['role_id_sha256']['test_queries']), (groups, group['sha256'])):
        if sha(path) != expected:
            raise ValueError(f'PCA test role file SHA mismatch: {path}')
    binding_path = OUT / 'source-collection.test-binding-v1.json'
    binding = {
        'schema': 'benchmark-report-cohort-label-binding-v1', 'status': 'complete', 'dataset_id': DATASET,
        'role_manifest_id': manifest['manifest_id'], 'role_manifest_sha256': manifest_sha, 'role': 'test_queries',
        'dimension': DIMENSION, 'cohort_axis': AXIS, 'source_cohort_receipt': rec(COHORT), 'role_audit': rec(AUDIT),
        'dev_role_path': str(rows), 'dev_role_sha256': sha(rows), 'ordered_ids_path': str(ids), 'ordered_ids_sha256': sha(ids),
        'source_candidate_pool_complete_sha256': None, 'source_vector_receipt_sha256': None,
        'outputs': {labels.name: {'sha256': sha(labels)}},
        'labels': {'path': str(labels), 'sha256': sha(labels), 'dtype': axis['labels']['dtype'], 'shape': axis['labels']['shape']},
        'raw_counts': axis['raw_counts'], 'minimum_queries': axis['minimum_queries'],
        'missing_label': axis.get('missing_label'), 'unsupported_cohorts_are_missing': axis.get('unsupported_cohorts_are_missing'),
        'checks': checks, 'test_metadata_labels_accessed': True, 'outcomes_opened': False,
        'policy': {'membership': cohort.get('membership_policy'), 'dimension': DIMENSION},
        'extractor_code_sha256': cohort.get('extractor_code_sha256'),
    }
    write(binding_path, binding)
    outdir = OUT / 'output-v1'
    spec_path = OUT / 'source-collection-v1.spec.json'
    job_id = f'{DATASET}-2m-test-cohort-source-collection-v1'
    code_hashes = {str(p.resolve()): sha(p) for p in CODE}
    spec = {
        'schema': 'benchmark-test-cohort-report-spec-v1', 'dataset_id': DATASET, 'training_rows': 2_000_000,
        'cohort_axis': AXIS, 'cohort_dimension': DIMENSION,
        'test_report_completion_path': str(COMPLETION.resolve()), 'test_report_completion_sha256': sha(COMPLETION),
        'evaluation_freeze_path': str(FREEZE.resolve()), 'evaluation_freeze_sha256': sha(FREEZE),
        'role_manifest_path': str(MANIFEST.resolve()), 'role_manifest_sha256': manifest_sha, 'role_manifest_id': manifest['manifest_id'],
        'role_audit_path': str(AUDIT.resolve()), 'role_audit_sha256': sha(AUDIT),
        'cohort_binding_path': str(binding_path.resolve()), 'cohort_binding_sha256': sha(binding_path),
        'identity_group_ids_path': str(groups), 'identity_group_ids_sha256': sha(groups), 'output_dir': str(outdir.resolve()),
        'reporter_code_sha256': code_hashes,
    }
    write(spec_path, spec)
    scheduler_spec = ROOT / f'jobs/specs/{job_id}.job.json'
    job = {'schema': 'benchmark-scheduled-job-v1', 'id': job_id,
           'argv': ['/home/enjalot/code/latent-basemap/.venv/bin/python', '-m', 'experiments.benchmark_20261019.test_cohort_report_v2', '--spec', str(spec_path.resolve())],
           'threads': 1, 'memory_gib': 2, 'seconds': 1200, 'disk_gib': 0.25, 'gpu': False, 'is_fit': False,
           'expected_outputs': [str((outdir / 'completion-manifest.json').resolve())]}
    write(scheduler_spec, job)
    request = OUT / 'source-collection-v1.request.json'
    write(request, {'schema': 'benchmark-test-cohort-report-admission-request-v2', 'status': 'draft_for_manager_admission',
                    'dataset_id': DATASET, 'training_rows': 2_000_000, 'cohort_axis': AXIS, 'cohort_dimension': DIMENSION,
                    'base_test_report_completion': rec(COMPLETION), 'base_test_report_review': rec(BASE_REVIEW),
                    'cohort_binding': rec(binding_path), 'report_spec': rec(spec_path), 'scheduler_spec': rec(scheduler_spec),
                    'expected_output': str((outdir / 'completion-manifest.json').resolve()),
                    'claim_scope': 'registered held-out test source-collection cohorts; groups below the 30-query minimum remain unsupported',
                    'supported_cohort_count': sum(n >= 30 for n in axis['raw_counts'].values()),
                    'unsupported_cohorts': {k: n for k, n in axis['raw_counts'].items() if n < 30},
                    'numerical_cohort_report_run': False})
    index = OUT / 'staging-index.json'
    write(index, {'schema': 'pca768-2m-test-source-collection-cohort-request-v1', 'status': 'draft_for_manager_admission',
                  'dataset_id': DATASET, 'training_rows': 2_000_000, 'base_test_report_completion': rec(COMPLETION),
                  'cohort_axis': AXIS, 'dimension': DIMENSION, 'supported_cohort_count': 8,
                  'unsupported_cohorts': {'diffusion-aesthetic-4k': 1}, 'request': rec(request),
                  'test_report_arithmetic_run': False})
    print(json.dumps({'index': rec(index), 'request': rec(request), 'spec': rec(spec_path),
                      'scheduler_spec': rec(scheduler_spec), 'output': str((outdir / 'completion-manifest.json'))}, indent=2))


if __name__ == '__main__':
    main()
