"""Stage Full-DINO 2M retry44g N2 diagnostic metadata after score coordinates review.

This file only writes an input JSON, producer/admission/reviewer job specs and an
admission request.  It does not read source vectors or run diagnostics.  The
diagnostic producer is pinned to the registered v3 implementation and its
4-GiB Full-DINO envelope.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
DATASET = 'monet-dino-full'
METHOD = 'N2'
ROWS = 2_000_000
MANIFEST = R / 'datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json'
AUDIT = R / 'reports/dino-paired-rowwise-role-independent-audit-v1.json'
FIT = R / 'matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m/N2-ready-retry44g/fit_receipt.json'
FIT_REVIEW = R / 'reports/full-dino-rowwise2m-N2-manager-fit-review-v1.json'
COORDINATE_REVIEW = R / 'reports/score-reviews/monet-dino-full-rowwise2m-N2-retry44g-public-review-packets-v1/coordinate-review.json'
REGISTRATION = R / 'registrations/diagnostics-v1.json'
IMPLEMENTATION = REPO / 'experiments/benchmark_20261019/registered_diagnostics_v3.py'
REVIEWER = REPO / 'experiments/benchmark_20261019/review_registered_diagnostics.py'

TAG = 'monet-dino-full-rowwise2m-N2-retry44g-diagnostics-v1'
INPUT = R / f'jobs/specs/{TAG}.input.json'
PRODUCER_JOB = R / f'jobs/specs/{TAG}.job.json'
REQUEST = R / f'reports/diagnostics-monet-dino-full-N2-2m-v1/admission-request-v1.json'
ADMISSION_JOB = R / f'jobs/specs/manager-{TAG}-admission-v1.job.json'
REVIEW_JOB = R / f'jobs/specs/manager-{TAG}-independent-review-v1.job.json'
OUTPUT = R / 'diagnostics-v3/monet-dino-full/2m/N2-retry44g/dev-geometry-collapse-v1.json'
SOURCE_ARTIFACT = R / 'diagnostics-v3/monet-dino-full/2m/N2-retry44g/dev_queries.source-v1.npy'
ADMISSION_OUTPUT = R / 'reports/diagnostics-monet-dino-full-N2-2m-v1/manager-admission-v1.json'
INDEPENDENT_REVIEW = R / 'reports/diagnostics-monet-dino-full-N2-2m-v1/independent-review-v1.json'
PRODUCER_ID = 'monet-dino-full-rowwise2m-N2-retry44g-registered-diagnostics-v1'


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind(path: Path) -> dict[str, str]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {'path': str(path), 'sha256': sha(path)}


def resolve(value: str, parent: Path) -> Path:
    p = Path(value)
    return (p if p.is_absolute() else parent / p).resolve()


def expected_outputs() -> list[Path]:
    return [INPUT, PRODUCER_JOB, REQUEST, ADMISSION_JOB, REVIEW_JOB]


def write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    for p in (MANIFEST, AUDIT, FIT, FIT_REVIEW, COORDINATE_REVIEW, REGISTRATION,
              IMPLEMENTATION, REVIEWER):
        if not p.is_file():
            raise FileNotFoundError(p)
    destinations = (*expected_outputs(), OUTPUT, SOURCE_ARTIFACT, ADMISSION_OUTPUT,
                    INDEPENDENT_REVIEW)
    if any(p.exists() for p in destinations):
        raise FileExistsError('Full-DINO N2 diagnostic destination already exists')

    manifest = json.loads(MANIFEST.read_text())
    audit = json.loads(AUDIT.read_text())
    fit = json.loads(FIT.read_text())
    fit_review = json.loads(FIT_REVIEW.read_text())
    coordinate = json.loads(COORDINATE_REVIEW.read_text())
    manifest_binding, fit_binding = bind(MANIFEST), bind(FIT)
    if (manifest.get('dataset_id') != DATASET or manifest.get('identity_status') != 'verified'
            or manifest.get('manifest_id') != '11dfa12c08d4177c5c75600c45af7eb9b2774c024cae91e35373d0449fc390ca'):
        raise ValueError('Full-DINO role manifest identity mismatch')
    if (audit.get('status') != 'passed' or audit.get('failures')
            or audit.get('manifest_id') != manifest.get('manifest_id')
            or audit.get('manifest_sha256') != manifest_binding['sha256']
            or bind(AUDIT)['sha256'] != '6917ae57fe853b3fc839e4fa8a41b2faaad6a48e4b3804651c9c6fe04c33cd5d'):
        raise ValueError('Full-DINO role audit is not bound to the accepted manifest')
    if (fit.get('status') != 'complete' or fit.get('binding', {}).get('role_manifest_id') != manifest.get('manifest_id')
            or fit.get('binding', {}).get('role_manifest_sha256') != manifest_binding['sha256']
            or fit.get('binding', {}).get('train_rows') != ROWS
            or fit.get('binding', {}).get('dimension') != 2):
        raise ValueError('Full-DINO retry44g N2 fit is not complete or mismatched')
    if (fit_review.get('status') != 'passed' or fit_review.get('failures')
            or fit_review.get('fit_receipt') != fit_binding):
        raise ValueError('fit review does not accept the exact retry44g receipt')
    if (coordinate.get('status') != 'passed' or coordinate.get('failures')
            or coordinate.get('source_vectors_read') is not False
            or coordinate.get('method') not in (None, METHOD)
            or coordinate.get('training_rows') not in (None, ROWS)):
        raise ValueError('public coordinate review is not accepted for Full N2 2M')

    coords = {}
    for role, fit_role in (('dev_queries', 'dev_queries'), ('train_2m', 'train'),
                           ('ref_heldout', 'ref_heldout'), ('proj_4m', 'projection')):
        record = fit.get('inference_roles', {}).get(fit_role, {}).get('coordinates')
        if not record or not record.get('path') or not record.get('sha256'):
            raise ValueError(f'fit receipt lacks saved coordinates for {fit_role}')
        ids_path = resolve(manifest['role_id_arrays'][role], MANIFEST.parent)
        selector_path = resolve(manifest['role_arrays'][role], MANIFEST.parent)
        if sha(Path(record['path'])) != record['sha256']:
            raise ValueError(f'coordinate digest mismatch for {fit_role}')
        if (sha(ids_path) != manifest['role_id_sha256'][role]
                or sha(selector_path) != manifest['role_array_sha256'][role]):
            raise ValueError(f'role arrays mismatch for {role}')
        coords[role] = {'path': str(Path(record['path']).resolve()), 'sha256': record['sha256'],
                        'receipt': 'fit', 'receipt_role': fit_role,
                        'ids_path': str(ids_path), 'ids_sha256': manifest['role_id_sha256'][role],
                        'selector_path': str(selector_path),
                        'selector_sha256': manifest['role_array_sha256'][role]}

    input_spec = {
        'schema': 'benchmark-registered-diagnostics-input-v3', 'dataset_id': DATASET,
        'method': METHOD, 'training_rows': ROWS, 'map_dimensions': 2,
        'claim_scope': 'registered 2M development geometry and coordinate-collapse diagnostics; descriptive only',
        'source_metric': 'cosine', 'role_manifest_id': manifest['manifest_id'],
        'role_manifest': manifest_binding, 'role_audit': bind(AUDIT),
        'fit_receipt': fit_binding, 'fit_review': bind(FIT_REVIEW),
        'coordinate_review': bind(COORDINATE_REVIEW),
        'diagnostics_registration': bind(REGISTRATION), 'implementation': bind(IMPLEMENTATION),
        'projection_receipt': None, 'coordinates': coords,
        'geometry': {'query_role': 'dev_queries', 'reference_role': 'dev_queries'},
        'collapse_panels': [
            {'name': 'ref-train-2m', 'roles': ['train_2m']},
            {'name': 'ref_heldout_1000000', 'roles': ['ref_heldout']},
            {'name': 'train_union_proj_3x', 'roles': ['train_2m', 'proj_4m']}],
        'source_artifact_path': str(SOURCE_ARTIFACT), 'output': str(OUTPUT)}
    producer = {'schema': 'benchmark-scheduled-job-v1', 'id': PRODUCER_ID,
        'argv': [str(REPO / '.venv/bin/python'), '-m',
                 'experiments.benchmark_20261019.registered_diagnostics_v3', '--spec', str(INPUT)],
        'threads': 2, 'memory_gib': 4, 'disk_gib': 1, 'seconds': 900,
        'gpu': False, 'is_fit': False,
        'env': {'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
        'expected_outputs': [str(OUTPUT), str(SOURCE_ARTIFACT)]}
    admission_request = {'schema': 'benchmark-registered-diagnostics-admission-request-v1',
        'status': 'staged_pending_metadata_admission', 'runner': bind(IMPLEMENTATION),
        'entries': [{'dataset_id': DATASET, 'method': METHOD, 'training_rows': ROWS,
            'input_spec': {'path': str(INPUT), 'sha256': None},
            'scheduler_spec': {'path': str(PRODUCER_JOB), 'sha256': None},
            'coordinate_review': bind(COORDINATE_REVIEW),
            'expected_outputs': producer['expected_outputs']}]}
    # Fill self-bindings from the exact serialized bytes written below.
    write_new(INPUT, input_spec)
    write_new(PRODUCER_JOB, producer)
    admission_request['entries'][0]['input_spec'] = bind(INPUT)
    admission_request['entries'][0]['scheduler_spec'] = bind(PRODUCER_JOB)
    write_new(REQUEST, admission_request)
    admission = {'schema': 'benchmark-scheduled-job-v1',
        'id': f'manager-{TAG}-admission-v1',
        'argv': [str(REPO / '.venv/bin/python'), '-m',
            'experiments.benchmark_20261019.review_diagnostic_admission_v2',
            '--request', str(REQUEST), '--output', str(ADMISSION_OUTPUT)],
        'threads': 1, 'memory_gib': 2, 'disk_gib': 0.01, 'seconds': 180,
        'gpu': False, 'is_fit': False, 'expected_outputs': [str(ADMISSION_OUTPUT)]}
    write_new(ADMISSION_JOB, admission)
    independent = {'schema': 'benchmark-scheduled-job-v1',
        'id': f'manager-{TAG}-independent-review-v1',
        'argv': [str(REPO / '.venv/bin/python'), '-m',
            'experiments.benchmark_20261019.review_registered_diagnostics',
            '--input', str(OUTPUT), '--output', str(INDEPENDENT_REVIEW),
            '--execution-job', str(R / 'jobs' / PRODUCER_ID / 'receipt.json')],
        'threads': 2, 'memory_gib': 8, 'disk_gib': 0.01, 'seconds': 900,
        'gpu': False, 'is_fit': False,
        'env': {'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
        'expected_outputs': [str(INDEPENDENT_REVIEW)]}
    write_new(REVIEW_JOB, independent)


if __name__ == '__main__':
    main()
