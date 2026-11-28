"""Stage versioned MiniLM Mix 2M N2 diagnostic inputs with explicit runner binding."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
MANIFEST = R / 'datasets/minilm-mix/roles-v5/manifest.json'
AUDIT = R / 'reports/minilm-mix-role-independent-audit-v5d.json'
FIT = R / 'matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/N2/fit_receipt.json'
FIT_REVIEW = R / 'reports/minilm-mix-rowwise2m-N2-manager-fit-review-v1.json'
COORDINATE_REVIEW = R / 'reports/score-reviews/minilm-mix-rowwise2m-N2-public-review-packets-v2/coordinate-review.json'
REGISTRATION = R / 'registrations/diagnostics-v1.json'
IMPLEMENTATION = REPO / 'experiments/benchmark_20261019/registered_diagnostics_v3.py'
INPUT = R / 'jobs/specs/minilm-mix-rowwise2m-N2-registered-diagnostics-v2.input.json'
JOB = R / 'jobs/specs/minilm-mix-rowwise2m-N2-registered-diagnostics-v2.job.json'
REQUEST = R / 'reports/diagnostics-minilm-mix-N2-2m-v2/admission-request-v1.json'
ADMISSION_JOB = R / 'jobs/specs/manager-minilm-mix-rowwise2m-N2-diagnostics-admission-v2.job.json'
ADMISSION_OUTPUT = R / 'reports/diagnostics-minilm-mix-N2-2m-v2/manager-admission-v1.json'
OUTPUT = R / 'diagnostics-v3/minilm-mix/2m/N2/dev-geometry-collapse-v2.json'
SOURCE_ARTIFACT = R / 'diagnostics-v3/minilm-mix/2m/N2/dev_queries.source-v2.npy'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict[str, str]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {'path': str(path), 'sha256': sha(path)}


def resolve(value: str, parent: Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else parent / path).resolve()


def main() -> None:
    required = (MANIFEST, AUDIT, FIT, FIT_REVIEW, COORDINATE_REVIEW, REGISTRATION, IMPLEMENTATION)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    destinations = (INPUT, JOB, REQUEST, ADMISSION_JOB, ADMISSION_OUTPUT, OUTPUT, SOURCE_ARTIFACT)
    if any(path.exists() for path in destinations):
        raise FileExistsError('Mini N2 diagnostics destinations must be absent before staging')
    manifest = json.loads(MANIFEST.read_text())
    fit = json.loads(FIT.read_text())
    fit_review = json.loads(FIT_REVIEW.read_text())
    coordinate = json.loads(COORDINATE_REVIEW.read_text())
    audit = json.loads(AUDIT.read_text())
    manifest_binding = bind(MANIFEST)
    fit_binding = bind(FIT)
    if (manifest.get('dataset_id') != 'minilm-mix' or manifest.get('identity_status') != 'verified'
            or audit.get('status') != 'passed' or audit.get('failures')
            or audit.get('manifest_id') != manifest.get('manifest_id')
            or audit.get('manifest_sha256') != manifest_binding['sha256']):
        raise ValueError('Mini role audit and manifest do not bind')
    if (fit.get('status') != 'complete' or fit_review.get('status') != 'passed'
            or fit_review.get('failures') or coordinate.get('status') != 'passed'
            or coordinate.get('failures') or coordinate.get('source_vectors_read') is not False):
        raise ValueError('fit, fit review, or coordinate review is not accepted')
    reviewed_fit = fit_review.get('fit_receipt', {})
    if (Path(reviewed_fit.get('path', '')).resolve() != FIT.resolve()
            or reviewed_fit.get('sha256') != fit_binding['sha256']):
        raise ValueError('fit review does not bind exact N2 fit receipt')
    if (coordinate.get('training_rows') not in (None, 2_000_000)
            or coordinate.get('method') not in (None, 'N2')):
        raise ValueError('coordinate review is for another cell')

    train_role = 'train_2m'
    projection_role = 'proj_4m'
    coords = {}
    for role, fit_role in (('dev_queries', 'dev_queries'), (train_role, 'train'),
                           ('ref_heldout', 'ref_heldout'), (projection_role, 'projection')):
        record = fit.get('inference_roles', {}).get(fit_role, {}).get('coordinates')
        if not record or not record.get('path') or not record.get('sha256'):
            raise ValueError(f'fit receipt lacks exact saved coordinates for {fit_role}')
        ids_path = resolve(manifest['role_id_arrays'][role], MANIFEST.parent)
        selector_path = resolve(manifest['role_arrays'][role], MANIFEST.parent)
        if sha(Path(record['path'])) != record['sha256']:
            raise ValueError(f'fit coordinate digest mismatch for {fit_role}')
        if sha(ids_path) != manifest['role_id_sha256'][role] or sha(selector_path) != manifest['role_array_sha256'][role]:
            raise ValueError(f'role ID/selector digest mismatch for {role}')
        coords[role] = {'path': str(Path(record['path']).resolve()), 'sha256': record['sha256'],
                        'receipt': 'fit', 'receipt_role': fit_role,
                        'ids_path': str(ids_path), 'ids_sha256': manifest['role_id_sha256'][role],
                        'selector_path': str(selector_path), 'selector_sha256': manifest['role_array_sha256'][role]}

    input_spec = {
        'schema': 'benchmark-registered-diagnostics-input-v3',
        'dataset_id': 'minilm-mix', 'method': 'N2', 'training_rows': 2_000_000,
        'map_dimensions': 2,
        'claim_scope': 'registered 2M development geometry and coordinate-collapse diagnostics; descriptive only',
        'source_metric': 'cosine', 'role_manifest_id': manifest['manifest_id'],
        'role_manifest': manifest_binding, 'role_audit': bind(AUDIT),
        'fit_receipt': fit_binding, 'fit_review': bind(FIT_REVIEW),
        'coordinate_review': bind(COORDINATE_REVIEW),
        'diagnostics_registration': bind(REGISTRATION), 'implementation': bind(IMPLEMENTATION),
        'projection_receipt': None, 'coordinates': coords,
        'geometry': {'query_role': 'dev_queries', 'reference_role': 'dev_queries'},
        'collapse_panels': [
            {'name': 'ref-train-2m', 'roles': [train_role]},
            {'name': 'ref_heldout_1000000', 'roles': ['ref_heldout']},
            {'name': 'train_union_proj_3x', 'roles': [train_role, projection_role]},
        ],
        'source_artifact_path': str(SOURCE_ARTIFACT), 'output': str(OUTPUT),
    }
    INPUT.write_text(json.dumps(input_spec, indent=2, sort_keys=True) + '\n')
    producer_job = {
        'schema': 'benchmark-scheduled-job-v1',
        'id': 'minilm-mix-rowwise2m-N2-registered-diagnostics-v2',
        'argv': [str(REPO / '.venv/bin/python'), '-m',
                 'experiments.benchmark_20261019.registered_diagnostics_v3', '--spec', str(INPUT)],
        'threads': 2, 'memory_gib': 8, 'disk_gib': 1, 'seconds': 900, 'gpu': False, 'is_fit': False,
        'env': {'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
        'expected_outputs': [str(OUTPUT), str(SOURCE_ARTIFACT)],
    }
    JOB.write_text(json.dumps(producer_job, indent=2, sort_keys=True) + '\n')
    admission_entry = {'dataset_id': 'minilm-mix', 'method': 'N2', 'training_rows': 2_000_000,
                       'input_spec': bind(INPUT), 'scheduler_spec': bind(JOB),
                       'coordinate_review': bind(COORDINATE_REVIEW),
                       'expected_outputs': producer_job['expected_outputs']}
    request = {'schema': 'benchmark-registered-diagnostics-admission-request-v1',
               'status': 'staged_pending_metadata_admission', 'runner': bind(IMPLEMENTATION),
               'entries': [admission_entry]}
    REQUEST.parent.mkdir(parents=True, exist_ok=True)
    REQUEST.write_text(json.dumps(request, indent=2, sort_keys=True) + '\n')
    admission_spec = {
        'schema': 'benchmark-scheduled-job-v1',
        'id': 'manager-minilm-mix-rowwise2m-N2-diagnostics-admission-v2',
        'argv': [str(REPO / '.venv/bin/python'), '-m',
                 'experiments.benchmark_20261019.review_diagnostic_admission_v2',
                 '--request', str(REQUEST), '--output', str(ADMISSION_OUTPUT)],
        'threads': 1, 'memory_gib': 2, 'disk_gib': 0.01, 'seconds': 180, 'gpu': False, 'is_fit': False,
        'expected_outputs': [str(ADMISSION_OUTPUT)],
    }
    ADMISSION_JOB.write_text(json.dumps(admission_spec, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'input_spec': bind(INPUT), 'producer_spec': bind(JOB),
                      'admission_request': bind(REQUEST), 'admission_job': bind(ADMISSION_JOB)}, sort_keys=True))


if __name__ == '__main__':
    main()
