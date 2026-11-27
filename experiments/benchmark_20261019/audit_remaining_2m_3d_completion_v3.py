#!/usr/bin/env python3
"""Read-only evidence audit for registered three-dimensional 2M cells.

This checks accepted evidence bindings, not numerical outputs. It deliberately
keeps per-cell science completion separate from campaign-wide matrix completion
and from the later all-attempt cost ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA = Path('/data2/latent-basemap-research/benchmark-20261019')
METHODS = ('N3', 'U3-d')
DATASETS = ('openalex-denseon', 'minilm-wikipedia-en', 'jina-fineweb-en',
            'monet-clip', 'monet-dino-full', 'monet-dino-pca768',
            'jina-multilingual', 'minilm-mix')
REQUIRED_COHORT_AXES = {
    'openalex-denseon': {'field', 'year_bin5', 'work_type'},
    'minilm-wikipedia-en': {'source_register'},
    'jina-fineweb-en': {'source_register'},
    'monet-clip': {'source_collection'},
    'monet-dino-full': {'source_collection'},
    'monet-dino-pca768': {'source_collection'},
    'jina-multilingual': {'language', 'original_corpus'},
    'minilm-mix': {'corpus'},
}
OPTIONAL_COHORT_AXES = {'jina-multilingual': {'source_register'}}
DIAGNOSTIC_K = [5, 15, 50, 100, 250, 500, 1000]
FROZEN_COHORT_AXIS_NAMES = {
    'openalex-denseon': {'raw field': 'field', 'year bin': 'year_bin5', 'work type': 'work_type'},
    'minilm-wikipedia-en': {'English Wikipedia source': 'source_register'},
    'jina-fineweb-en': {'English FineWeb source': 'source_register'},
    'monet-clip': {'source collection': 'source_collection'},
    'monet-dino-full': {'source collection': 'source_collection'},
    'monet-dino-pca768': {'source collection': 'source_collection'},
    'jina-multilingual': {'language': 'language', 'original corpus source': 'original_corpus'},
    'minilm-mix': {'original corpus source': 'corpus'},
}


def cohort_axes_match_freeze(evaluation: dict[str, Any]) -> bool:
    fields = evaluation.get('cohorts', {}).get('fields', {})
    return all(isinstance(fields.get(dataset), list) and
               set(fields[dataset]) == set(FROZEN_COHORT_AXIS_NAMES[dataset]) and
               {FROZEN_COHORT_AXIS_NAMES[dataset][x] for x in fields[dataset]} == REQUIRED_COHORT_AXES[dataset]
               for dataset in DATASETS)


def fit_dimension_check(review: dict[str, Any], method: str, dataset: str) -> dict[str, Any]:
    """Validate the accepted fit-review schema for native N3 or U3-d."""
    if method == 'N3':
        coordinates = review.get('coordinates')
        shapes = [v.get('shape') for v in coordinates.values() if isinstance(v, dict)] if isinstance(coordinates, dict) else []
        dimensions_ok = bool(shapes) and all(isinstance(s, list) and len(s) == 2 and s[1] == 3 for s in shapes)
        # The accepted native-fit review schema omits top-level dataset/method;
        # those are checked against its bound fit receipt and fit spec below.
        dataset_ok = method_ok = training_ok = True
    elif method == 'U3-d':
        dimensions_ok = review.get('dimension') == 3
        dataset_ok = review.get('dataset') == dataset
        method_ok = review.get('method') == 'U3-d'
        training_ok = review.get('training_size') == 2_000_000
    else:
        return {'passed': False, 'reason': 'unregistered_3d_method'}
    status_ok = review.get('status') == 'passed' and not review.get('failures')
    return {'passed': bool(status_ok and dimensions_ok and dataset_ok and method_ok and training_ok),
            'status_passed': status_ok, 'dataset_passed': dataset_ok, 'method_passed': method_ok,
            'training_rows_passed': training_ok, 'dimension_passed': dimensions_ok}


def registered_3d_contract(reporting: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    all_3d_pairs = [x for x in reporting.get('comparisons', []) if isinstance(x, dict) and x.get('dimensions') == 3]
    pairs = [x for x in reporting.get('comparisons', []) if isinstance(x, dict) and
             x.get('candidate') == 'N3' and x.get('control') == 'U3-d']
    expected_panels = {'ref_train', 'ref_heldout_1000000', 'train_union_proj_2x'}
    registration_cells = {(c.get('dataset'), int(c.get('training_size', -1)), c.get('method'))
                          for c in evaluation.get('cells', []) if isinstance(c, dict)}
    expected_cells = {(d, 2_000_000, m) for d in DATASETS for m in METHODS}
    valid = (len(pairs) == 1 and pairs[0].get('dimensions') == 3 and
             pairs[0].get('training_rows') == [2_000_000] and len(all_3d_pairs) == 1 and
             set(reporting.get('reference_panels', [])) == expected_panels and
             cohort_axes_match_freeze(evaluation) and
             expected_cells <= registration_cells)
    return {'passed': bool(valid), 'comparison': pairs[0] if len(pairs) == 1 else None,
            'registered_target_count': len(expected_cells), 'registered_targets_present': expected_cells <= registration_cells,
            'reference_panels_exact': set(reporting.get('reference_panels', [])) == expected_panels,
            'cohort_axes_match_frozen_registration': cohort_axes_match_freeze(evaluation)}


def cohort_records_valid(records: list[dict[str, Any]], dataset: str) -> bool:
    required = REQUIRED_COHORT_AXES[dataset]
    allowed = required | OPTIONAL_COHORT_AXES.get(dataset, set())
    axes = [r.get('dimension') for r in records]
    return (len(axes) == len(set(axes)) and required <= set(axes) and set(axes) <= allowed and
            all(r.get('status') == 'passed' and r.get('method_panels') == 6 for r in records))


def source_cohort_audit_receipt(audit: dict[str, Any], dataset: str) -> tuple[dict[str, Any], bool]:
    records = audit.get('receipts')
    if isinstance(records, list):
        matches = [r for r in records if isinstance(r, dict) and r.get('dataset') == dataset]
        return (matches[0].get('receipt', {}), True) if len(matches) == 1 else ({}, False)
    if dataset == 'minilm-mix' and isinstance(audit.get('receipt'), dict):
        manifest = audit.get('manifest')
        if isinstance(manifest, dict) and manifest.get('path') and manifest.get('sha256'):
            return audit['receipt'], True
    return {}, False


def diagnostic_output_identity(output: dict[str, Any], dataset: str, method: str,
                               diagnostic_registration: dict[str, Any]) -> bool:
    geometry_policy = diagnostic_registration.get('bounded_geometry', {})
    fitted_policy = diagnostic_registration.get('fitted_query_panel', {})
    return bool(output.get('status') == 'complete' and output.get('dataset_id') == dataset and
                output.get('method') == method and output.get('training_rows') == 2_000_000 and
                output.get('query_count') == 4096 and
                output.get('geometry', {}).get('map_dimensions') == 3 and
                output.get('geometry', {}).get('k_values') == geometry_policy.get('k_values') == DIAGNOSTIC_K and
                output.get('query_role') == 'dev_queries' and fitted_policy.get('query_count') == 4096 and
                set(fitted_policy.get('panels', [])) == {'ref_train', 'ref_heldout_1000000', 'train_union_proj_2x'} and
                output.get('collapse') is not None)


def fit_review_contract(path: str | None, method: str, dataset: str) -> dict[str, Any]:
    if not path or not Path(path).is_file():
        return {'passed': False, 'reason': 'fit_review_missing'}
    review_path = Path(path).resolve()
    review = load(review_path)
    fit_ref = review.get('fit_receipt')
    fit_bound = binding(fit_ref.get('path') if isinstance(fit_ref, dict) else None,
                        expected_sha=fit_ref.get('sha256') if isinstance(fit_ref, dict) else None,
                        expected_status=('complete',))
    spec_ref = review.get('fit_spec')
    spec_bound = (binding(spec_ref.get('path'), expected_sha=spec_ref.get('sha256'), expected_status=None)
                  if isinstance(spec_ref, dict) else {'passed': False, 'reason': 'fit_spec_absent'})
    receipt = load(Path(fit_bound['path'])) if fit_bound.get('passed') else {}
    spec = load(Path(spec_bound['path'])) if spec_bound.get('passed') else {}
    review_dim = fit_dimension_check(review, method, dataset)
    native_openalex = (method == 'N3' and dataset == 'openalex-denseon' and
                       receipt.get('schema') == 'openalex-native-fit-v1')
    receipt_binding = receipt.get('binding', {}) if isinstance(receipt, dict) else {}
    if native_openalex:
        manifest_path = receipt.get('role_manifest_path')
        manifest_sha = receipt.get('role_manifest_sha256')
    else:
        manifest_path = receipt_binding.get('role_manifest_path') or receipt.get('role_manifest_path') or spec.get('role_manifest_path')
        manifest_sha = receipt_binding.get('role_manifest_sha256') or receipt.get('role_manifest_sha256') or spec.get('role_manifest_sha256')
    manifest_binding = binding(manifest_path, expected_sha=manifest_sha, expected_status=None)
    manifest = load(Path(manifest_binding['path'])) if manifest_binding.get('passed') else {}
    if native_openalex:
        recipe_ok = (receipt.get('dataset') == spec.get('dataset') and receipt.get('dimension') == 3 and
                     receipt.get('rows') == 2_000_000 and receipt.get('successful_updates') == 15_000 and
                     spec.get('dimension') == 3 and spec.get('updates') == 15_000)
        spec_ok = (spec_bound.get('passed') and spec.get('role_manifest_path') == manifest_path and
                   spec.get('role_manifest_sha256') == manifest_sha)
    elif method == 'N3':
        # Other-condition N3 is the registered parametric neural recipe. Its
        # complete dose is graph-derived, unlike OpenAlex's fixed native dose.
        recipe = receipt_binding.get('recipe', {})
        constructor = receipt_binding.get('constructor', {})
        edge_count = recipe.get('edge_count')
        expected_updates = int(round(4 * 0.6782 * edge_count / round(8192 * 0.05))) if isinstance(edge_count, int) else None
        expected_epochs = int(math.ceil(expected_updates * 1638 / edge_count)) if expected_updates and edge_count else None
        frozen = review.get('frozen_evaluation', {})
        frozen_ok = (frozen.get('path') == str(DATA / 'registrations/evaluation-freeze-v1.json') and
                     frozen.get('sha256') == sha256(DATA / 'registrations/evaluation-freeze-v1.json'))
        job_ref = review.get('job_receipt', {})
        job_binding = binding(job_ref.get('path'), expected_sha=job_ref.get('sha256'),
                              expected_status=('complete',)) if isinstance(job_ref, dict) else {'passed': False}
        job_receipt = load(Path(job_binding['path'])) if job_binding.get('passed') else {}
        fit_path = str(Path(fit_bound['path']).resolve()) if fit_bound.get('passed') else None
        # Scheduler receipt and model fit receipt are separate artifacts. The
        # retained scheduler spec must name the fit receipt as an expected
        # output; the scheduler's canonical spec digest is over sorted JSON.
        scheduler_spec_path = (Path(job_binding['path']).parent / 'spec.json'
                               if job_binding.get('passed') else None)
        scheduler_spec = load(scheduler_spec_path) if scheduler_spec_path and scheduler_spec_path.is_file() else {}
        scheduler_spec_sha = hashlib.sha256(
            json.dumps(scheduler_spec, sort_keys=True).encode('utf-8')).hexdigest() if scheduler_spec else None
        scheduler_output_ok = bool(
            fit_path and fit_path in job_receipt.get('expected_outputs', []) and
            fit_path in scheduler_spec.get('expected_outputs', []))
        scheduler_identity_ok = bool(
            job_receipt.get('status') == 'complete' and job_receipt.get('returncode') == 0 and
            job_receipt.get('id') == scheduler_spec.get('id') and
            scheduler_spec_sha == job_receipt.get('spec_sha256'))
        lease_id = receipt.get('gpu_lease_controller_id')
        lease_matches_job = (lease_id is None or
                             lease_id in {job_receipt.get('id'), f"benchmark-{job_receipt.get('id')}",
                                          f"benchmark-{job_receipt.get('id')}-fit"})
        audit_ref = review.get('role_audit', {})
        audit_binding = binding(audit_ref.get('path'), expected_sha=audit_ref.get('sha256')) if isinstance(audit_ref, dict) else {'passed': False}
        audit_obj = load(Path(audit_binding['path'])) if audit_binding.get('passed') else {}
        audit_manifest_ok = bool(
            audit_obj.get('manifest_path') and
            Path(audit_obj['manifest_path']).resolve() == Path(manifest_binding['path']).resolve() and
            audit_obj.get('manifest_sha256') == manifest_binding.get('sha256') and
            audit_obj.get('manifest_id') == manifest.get('manifest_id'))
        recipe_ok = (review.get('schema') == 'benchmark-parametric-fit-manager-review-v1' and
                     recipe.get('dataset_rows') == 2_000_000 and recipe.get('dimension') == 3 and
                     recipe.get('dose_multiplier') == 4 and recipe.get('edge_count') == edge_count and
                     recipe.get('horizon_updates') == expected_updates and
                     recipe.get('n_epochs') == expected_epochs and
                     recipe.get('horizon_law') == 'round(dose*0.6782*directed_edges/round(8192*0.05))' and
                     constructor.get('n_components') == 3 and
                     review.get('expected_updates') == expected_updates and
                     review.get('expected_epochs') == expected_epochs and
                     receipt.get('target_updates') == expected_updates and
                     receipt.get('realized_positive_lr_updates') == expected_updates and
                     receipt.get('status') == 'complete')
        spec_ok = bool(job_binding.get('passed') and scheduler_output_ok and scheduler_identity_ok and
                       lease_matches_job and audit_binding.get('passed') and
                       audit_obj.get('status') == 'passed' and not audit_obj.get('failures') and
                       audit_manifest_ok and frozen_ok)
        spec_bound = {'passed': spec_ok, 'path': job_binding.get('path'),
                      'sha256': job_binding.get('sha256'),
                      'scheduler_spec_path': str(scheduler_spec_path) if scheduler_spec_path else None,
                      'scheduler_spec_sha256': scheduler_spec_sha,
                      'scheduler_output_passed': scheduler_output_ok,
                      'scheduler_identity_passed': scheduler_identity_ok,
                      'lease_matches_job': lease_matches_job,
                      'role_audit_manifest_passed': audit_manifest_ok,
                      'reason': None if spec_ok else 'parametric_recipe_binding_failed'}
    else:
        recipe_ok = (receipt.get('dataset') == spec.get('dataset') and receipt.get('method') == 'U3-d' and
                     receipt.get('training_size') == 2_000_000 and spec.get('dimension') == 3 and
                     spec.get('method') == 'U3-d')
        spec_ok = (spec_bound.get('passed') and spec.get('role_manifest_path') == manifest_path and
                   spec.get('role_manifest_sha256') == manifest_sha)
    receipt_ok = (manifest_binding.get('passed') and manifest.get('dataset_id') == dataset and
                  receipt.get('status') == 'complete' and recipe_ok and
                  ((receipt_binding.get('role_manifest_id') or receipt.get('role_manifest_id')) == manifest.get('manifest_id')))
    passed = bool(review_dim.get('passed') and fit_bound.get('passed') and spec_ok and receipt_ok)
    return {'passed': passed, 'review': {'path': str(review_path), 'sha256': sha256(review_path)},
            'fit_receipt': fit_bound, 'fit_spec': spec_bound, 'fit_review_identity': review_dim,
            'fit_receipt_identity_passed': receipt_ok, 'fit_spec_identity_passed': spec_ok,
            'recipe_horizon_passed': recipe_ok, 'native_openalex_schema': native_openalex}


def cohort_axis_check(review_path: str | None, dataset: str) -> dict[str, Any]:
    required = REQUIRED_COHORT_AXES[dataset]
    allowed = required | OPTIONAL_COHORT_AXES.get(dataset, set())
    if not review_path or not Path(review_path).is_file():
        return {'passed': False, 'required_dimensions': sorted(required), 'actual_dimensions': [],
                'failures': ['cohort_review_missing']}
    path = Path(review_path).resolve()
    obj = load(path)
    records = [r for r in obj.get('reports', []) if isinstance(r, dict) and r.get('dataset') == dataset]
    axes = [r.get('dimension') for r in records]
    audit_ref = obj.get('source_cohort_manager_audit', {})
    audit_binding = binding(audit_ref.get('path') if isinstance(audit_ref, dict) else None,
                            expected_sha=audit_ref.get('sha256') if isinstance(audit_ref, dict) else None)
    audit = load(Path(audit_binding['path'])) if audit_binding.get('passed') else {}
    audit_ok = (audit.get('status') == 'passed' and not audit.get('failures') and
                audit.get('embedding_values_or_model_outputs_or_scores_opened') is False)
    audit_receipt, audit_receipt_shape_ok = source_cohort_audit_receipt(audit, dataset) if audit_ok else ({}, False)
    audit_ok = audit_ok and audit_receipt_shape_ok
    audit_receipt_binding = binding(audit_receipt.get('path'), expected_sha=audit_receipt.get('sha256')) if audit_ok else {}
    completion_checks = []
    for record in records:
        completion_ref = record.get('completion', {})
        completion_binding = binding(completion_ref.get('path'), expected_sha=completion_ref.get('sha256'))
        completion = load(Path(completion_binding['path'])) if completion_binding.get('passed') else {}
        source_binding = completion.get('source_metadata_binding', {})
        cohort_ref = source_binding.get('source_cohort_receipt', {}) if isinstance(source_binding, dict) else {}
        cohort_binding = binding(cohort_ref.get('path'), expected_sha=cohort_ref.get('sha256')) if isinstance(cohort_ref, dict) else {}
        cohort_receipt = load(Path(cohort_binding['path'])) if cohort_binding.get('passed') else {}
        manifest_ref = completion.get('role_manifest', {})
        receipt_manifest = cohort_receipt.get('role_manifest', {})
        manifest_binding = binding(manifest_ref.get('path'), expected_sha=manifest_ref.get('sha256'),
                                   expected_status=None) if isinstance(manifest_ref, dict) else {}
        manifest_obj = load(Path(manifest_binding['path'])) if manifest_binding.get('passed') else {}
        manifest_ok = (manifest_binding.get('passed') and
                       manifest_ref.get('path') == receipt_manifest.get('path') and
                       manifest_ref.get('sha256') == receipt_manifest.get('sha256') and
                       manifest_obj.get('dataset_id') == dataset and
                       manifest_obj.get('manifest_id') == receipt_manifest.get('manifest_id'))
        audit_receipt_match = (audit_receipt_binding.get('passed') and cohort_binding.get('passed') and
                               Path(audit_receipt_binding['path']).resolve() == Path(cohort_binding['path']).resolve() and
                               audit_receipt.get('sha256') == cohort_ref.get('sha256'))
        report_names = set(completion.get('reports', {})) if isinstance(completion.get('reports'), dict) else set()
        expected_report_names = {f'{m}-{panel}.json' for m in METHODS for panel in
                                 ('ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m')}
        checks = {
            'completion_hash': completion_binding.get('passed'),
            'completion_status': completion.get('status') == 'complete' and not completion.get('failures'),
            'dataset': completion.get('dataset_id') == dataset,
            'training_rows': completion.get('training_rows') == 2_000_000,
            'dimension': completion.get('cohort_dimension') == record.get('dimension'),
            'six_method_reference_panels': report_names == expected_report_names and record.get('method_panels') == 6,
            'cohort_receipt': cohort_binding.get('passed') and cohort_receipt.get('dataset_id') == dataset,
            'same_audited_cohort_receipt': audit_receipt_match,
            'manifest_matches_receipt': manifest_ok,
        }
        completion_checks.append({'dimension': record.get('dimension'), 'checks': checks,
                                  'passed': all(checks.values())})
    axes_ok = cohort_records_valid(records, dataset)
    passed = bool(obj.get('status') == 'passed' and not obj.get('failures') and audit_binding.get('passed') and
                  audit_ok and audit_receipt_binding.get('passed') and axes_ok and
                  all(c['passed'] for c in completion_checks))
    return {'passed': passed, 'path': str(path), 'sha256': sha256(path),
            'required_dimensions': sorted(required), 'allowed_dimensions': sorted(allowed),
            'actual_dimensions': sorted(str(x) for x in axes), 'axes_passed': axes_ok,
            'source_cohort_audit_passed': audit_binding.get('passed') and audit_ok,
            'completion_checks': completion_checks,
            'failures': [] if passed else ['cohort_axis_or_completion_binding_mismatch']}
BASE_REQUIRED = {
    'fit_review', 'public_review', 'coordinate_review', 'public_execution_review',
    'test_review', 'test_execution_review', 'diagnostics_review',
    'diagnostics_execution_review', 'development_report_review',
    'development_report_execution_review', 'test_pooled_report_review',
    'test_cohort_report_review', 'test_report_execution_review',
}
REFERENCE_COUNTS = {
    'ref_train_2m': 2_000_000,
    'ref_heldout_1000000': 1_000_000,
    'train_union_proj_3x_2m': 6_000_000,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def binding(path_value: Any, *, expected_sha: str | None = None,
            expected_status: tuple[str, ...] | None = ('passed', 'complete')) -> dict[str, Any]:
    if not isinstance(path_value, str) or not path_value:
        return {'path': path_value, 'present': False, 'passed': False, 'reason': 'missing_path'}
    path = Path(path_value).resolve()
    if not path.is_file():
        return {'path': str(path), 'present': False, 'passed': False, 'reason': 'missing_file'}
    digest = sha256(path)
    result: dict[str, Any] = {'path': str(path), 'sha256': digest, 'present': True}
    if expected_sha is not None and digest != expected_sha:
        result.update(passed=False, reason='sha256_mismatch', expected_sha256=expected_sha)
        return result
    try:
        obj = load(path)
    except Exception as exc:
        result.update(passed=False, reason='invalid_json', error=repr(exc))
        return result
    status = obj.get('status') if isinstance(obj, dict) else None
    failures = obj.get('failures') if isinstance(obj, dict) else None
    passed = (expected_status is None or status in expected_status) and not failures
    result.update(status=status, schema=obj.get('schema') if isinstance(obj, dict) else None,
                  passed=passed, reason=None if passed else 'status_or_failures')
    if isinstance(obj, dict):
        for key in ('dataset_id', 'dataset', 'method', 'methods', 'training_rows',
                    'panels', 'claim_scope'):
            if key in obj:
                result[key] = obj[key]
    return result


def report_binding(path_value: Any, dataset: str) -> dict[str, Any]:
    result = binding(path_value)
    if not result.get('passed'):
        return result
    obj = load(Path(result['path']))
    reports = obj.get('reports')
    if isinstance(reports, list):
        records = [r for r in reports if isinstance(r, dict) and
                   (r.get('dataset') == dataset or r.get('dataset_id') == dataset) and
                   r.get('status', 'passed') == 'passed']
        result['dataset_records'] = len(records)
        result['passed_for_dataset'] = bool(records)
    else:
        identity = obj.get('dataset_id', obj.get('dataset'))
        result['dataset_records'] = int(identity == dataset)
        result['passed_for_dataset'] = identity == dataset
    return result


def reviewed_panel_identities(path_value: str, expected_sha: str, *, method: str,
                              panel_kind: str, expected_dataset: str,
                              expected_manifest: dict[str, str],
                              expected_fit_receipt: dict[str, str]) -> dict[str, Any]:
    """Read only summary JSONs bound by a passed review; never score arrays."""
    review_ref = binding(path_value, expected_sha=expected_sha)
    if not review_ref.get('passed'):
        return {'passed': False, 'review': review_ref, 'identities': []}
    review = load(Path(review_ref['path']))
    panels = review.get('panels')
    if not isinstance(panels, list):
        return {'passed': False, 'review': review_ref, 'identities': [], 'reason': 'panels_missing'}
    identities = []
    failures = []
    expected_roles = ({'dev_queries', 'fitted_train_prefix4096'} if panel_kind == 'public'
                      else {'test_queries'})
    for item in panels:
        summary_ref = item.get('summary') if isinstance(item, dict) else None
        if not isinstance(summary_ref, dict):
            failures.append('summary_binding_missing')
            continue
        sr = binding(summary_ref.get('path'), expected_sha=summary_ref.get('sha256'), expected_status=None)
        if not sr.get('passed'):
            failures.append('summary_hash_or_file_invalid')
            continue
        summary = load(Path(sr['path']))
        identity = summary.get('comparison_identity')
        if not isinstance(identity, dict):
            failures.append('comparison_identity_missing')
            continue
        # Dataset identity must agree across the score config, the manifest
        # named by the score's source-role binding, and the independently
        # accepted coordinate review. Never infer a missing identity.
        config_identity = summary.get('identity', {}).get('config', {}).get('user', {})
        source_role = summary.get('source_role_identity', {})
        manifest_path = source_role.get('manifest_path')
        manifest_sha = source_role.get('manifest_sha256')
        manifest_check = binding(manifest_path, expected_sha=manifest_sha, expected_status=None)
        manifest = load(Path(manifest_check['path'])) if manifest_check.get('passed') else {}
        dataset_identity = config_identity.get('dataset_id')
        manifest_identity_ok = bool(
            manifest_check.get('passed') and
            manifest_check.get('path') == str(Path(expected_manifest.get('path', '')).resolve()) and
            manifest_check.get('sha256') == expected_manifest.get('sha256') and
            manifest.get('dataset_id') == expected_dataset and
            source_role.get('manifest_id') == manifest.get('manifest_id') and
            config_identity.get('role_manifest_id') == manifest.get('manifest_id') and
            (config_identity.get('role_manifest_sha256') is None or
             config_identity.get('role_manifest_sha256') == manifest_check.get('sha256'))) 
        fit_path = config_identity.get('fit_receipt')
        fit_sha = config_identity.get('fit_receipt_sha256')
        fit_model_ok = bool(
            fit_path and fit_sha and
            Path(fit_path).resolve() == Path(expected_fit_receipt.get('path', '')).resolve() and
            fit_sha == expected_fit_receipt.get('sha256') and
            Path(fit_path).is_file() and sha256(Path(fit_path)) == fit_sha)
        role = identity.get('query_role')
        panel = identity.get('reference_panel')
        expected_dim = 3
        expected_identity = (
                             dataset_identity == expected_dataset and
                             manifest_identity_ok and fit_model_ok and
                             config_identity.get('method') == method and
                             config_identity.get('training_rows') == 2_000_000 and
                             identity.get('method') == method and
                             identity.get('training_rows') == 2_000_000 and
                             identity.get('map_dimensions') == expected_dim and
                             role in expected_roles and
                             panel in REFERENCE_COUNTS and
                             identity.get('reference_count') == REFERENCE_COUNTS.get(panel))
        if not expected_identity:
            failures.append('comparison_identity_mismatch')
        identities.append({'query_role': role, 'reference_panel': panel,
                           'summary': {'path': sr['path'], 'sha256': sr['sha256']},
                           'comparison_identity': identity,
                           'source_manifest': manifest_check,
                           'manifest_identity_passed': manifest_identity_ok,
                           'accepted_fit_receipt_passed': fit_model_ok,
                           'identity_passed': expected_identity})
    expected_pairs = {(role, panel) for role in expected_roles for panel in REFERENCE_COUNTS}
    observed_pairs = [(x.get('query_role'), x.get('reference_panel')) for x in identities]
    exact_set = len(observed_pairs) == len(set(observed_pairs)) and set(observed_pairs) == expected_pairs
    if not exact_set:
        failures.append('panel_identity_set_mismatch')
    return {'passed': not failures and len(panels) == len(expected_pairs),
            'review': review_ref, 'identities': identities,
            'expected_panel_count': len(expected_pairs), 'actual_panel_count': len(panels),
            'unique_identity_set_exact': exact_set, 'failures': failures}


def diagnostics_binding(cell: dict[str, Any], method: str, dataset: str,
                        diagnostic_registration: dict[str, Any]) -> dict[str, Any]:
    review_ref = binding(cell.get('diagnostics_review'))
    closure_ref = binding(cell.get('diagnostics_execution_review'))
    if not review_ref.get('passed') or not closure_ref.get('passed'):
        return {'passed': False, 'review': review_ref, 'closure': closure_ref,
                'failures': ['review_or_closure_not_passed']}
    review = load(Path(review_ref['path']))
    closure = load(Path(closure_ref['path']))
    records = [r for r in review.get('reviews', []) if isinstance(r, dict) and
               r.get('dataset_id') == dataset and r.get('method') == method and
               r.get('training_rows') == 2_000_000]
    failures = []
    if len(records) != 1:
        failures.append('diagnostic_record_count_not_one')
    if len(records) == 1:
        rec = records[0]
        output_ref = rec.get('input', {})
        output_check = binding(output_ref.get('path'), expected_sha=output_ref.get('sha256'), expected_status=None)
        output_obj = load(Path(output_check['path'])) if output_check.get('passed') else {}
        output_identity_ok = diagnostic_output_identity(output_obj, dataset, method,
                                                        diagnostic_registration)
        nested = rec.get('execution_review', {})
        producer_receipt = nested.get('job', {})
        producer_spec = nested.get('job_spec', {})
        producer_job_check = binding(producer_receipt.get('path'), expected_sha=producer_receipt.get('sha256'), expected_status=('complete',))
        producer_spec_check = binding(producer_spec.get('path'), expected_sha=producer_spec.get('sha256'), expected_status=None)
        if not output_check.get('passed'):
            failures.append('diagnostic_output_hash_mismatch')
        if not output_identity_ok:
            failures.append('diagnostic_output_identity_mismatch')
        if not producer_job_check.get('passed') or not producer_spec_check.get('passed'):
            failures.append('nested_producer_receipt_or_spec_invalid')
        top_level_review = closure.get('independent_review', {})
        top_level_review_matches = (top_level_review.get('path') == review_ref.get('path') and
                                    top_level_review.get('sha256') == review_ref.get('sha256'))
        matched = False
        independent_review_matches = top_level_review_matches
        for closure_cell in closure.get('cells', []):
            cell_review = closure_cell.get('independent_review', {})
            cell_review_matches = (cell_review.get('path') == review_ref.get('path') and
                                   cell_review.get('sha256') == review_ref.get('sha256'))
            if (closure_cell.get('dataset_id') == dataset and
                closure_cell.get('method') == method and
                closure_cell.get('diagnostic_output') == output_ref and
                closure_cell.get('producer_execution_receipt') == producer_receipt and
                (cell_review_matches or top_level_review_matches)):
                matched = True
                independent_review_matches = True
        if not independent_review_matches:
            failures.append('closure_does_not_bind_independent_review')
        if not matched:
            for execution in closure.get('executions', []):
                expected = execution.get('expected_outputs', [])
                receipt = execution.get('receipt', {})
                if (output_ref.get('path') in expected and
                    receipt.get('path') == producer_receipt.get('path') and
                    receipt.get('sha256') == producer_receipt.get('sha256')):
                    matched = True
        if not matched:
            failures.append('producer_output_not_linked_by_execution_closure')
        return {'passed': not failures, 'review': review_ref, 'closure': closure_ref,
                'matched_diagnostic_record': {'dataset_id': rec.get('dataset_id'), 'method': rec.get('method'),
                                              'training_rows': rec.get('training_rows'),
                                              'diagnostic_output': output_check,
                                              'output_identity_passed': output_identity_ok,
                                              'producer_receipt': producer_job_check,
                                              'producer_spec': producer_spec_check},
                'failures': failures}
    return {'passed': False, 'review': review_ref, 'closure': closure_ref, 'failures': failures}


def audit_cell(cell: dict[str, Any], cost_rows: list[dict[str, Any]],
               cost_review: dict[str, Any], dataset: str,
               diagnostic_registration: dict[str, Any]) -> dict[str, Any]:
    method = cell['method']
    checks: dict[str, Any] = {}
    for key in sorted(BASE_REQUIRED):
        actual_key = {'public_review': 'public_review' if cell.get('public_review') else 'dev_arithmetic_review',
                      'coordinate_review': 'coordinate_review' if cell.get('coordinate_review') else 'dev_coordinate_review'}.get(key, key)
        checks[key] = (report_binding(cell.get(actual_key), dataset)
                       if key in {'test_pooled_report_review', 'test_cohort_report_review'}
                       else binding(cell.get(actual_key)))
    if method.startswith('U'):
        checks['runtime_execution_review'] = binding(cell.get('runtime_execution_review'))
    

    for key, ref in checks.items():
        if key in {'test_pooled_report_review', 'test_cohort_report_review'}:
            ref['passed'] = bool(ref.get('passed') and ref.get('passed_for_dataset'))
        if not ref.get('passed'):
            continue
        obj = load(Path(ref['path']))
        # Any identity carried explicitly must agree with the registered cell.
        dataset_value = obj.get('dataset_id', obj.get('dataset'))
        if dataset_value is not None and dataset_value != dataset:
            ref['passed'] = False
            ref['reason'] = 'dataset_identity_mismatch'
        method_value = obj.get('method')
        if method_value is not None and method_value != method:
            ref['passed'] = False
            ref['reason'] = 'method_identity_mismatch'
        methods = obj.get('methods')
        if isinstance(methods, list) and method not in methods:
            ref['passed'] = False
            ref['reason'] = 'method_not_in_report'
        rows = obj.get('training_rows')
        if rows is not None and rows != 2_000_000:
            ref['passed'] = False
            ref['reason'] = 'training_rows_mismatch'

    # Do not trust board counters as proof of the requested panel population.
    # Reconstruct identities from each passed review's summary path+SHA and the
    # summary's comparison_identity, then require exact set equality across
    # arithmetic, coordinate and execution reviews.
    def get_ref(field: str, fallback: str | None = None) -> dict[str, Any]:
        path = cell.get(field) or (cell.get(fallback) if fallback else None)
        return {'path': path, 'sha256': sha256(Path(path)) if path and Path(path).is_file() else None}

    public_review_field = 'public_review' if cell.get('public_review') else 'dev_arithmetic_review'
    coord_review_field = 'coordinate_review' if cell.get('coordinate_review') else 'dev_coordinate_review'
    public_sources = {
        'bundle': get_ref(public_review_field),
        'coordinate': get_ref(coord_review_field),
        'execution': get_ref('public_execution_review'),
    }
    accepted_fit_review = load(Path(checks['fit_review']['path'])) if checks['fit_review'].get('passed') else {}
    expected_fit_receipt = accepted_fit_review.get('fit_receipt', {})
    coord_review_obj = load(Path(public_sources['coordinate']['path'])) if public_sources['coordinate'].get('path') else {}
    coord_panels = coord_review_obj.get('panels', [])
    expected_manifest = (coord_panels[0].get('role_manifest', {}) if coord_panels else {})
    public_records = {name: reviewed_panel_identities(ref['path'], ref['sha256'],
                                                       method=method, panel_kind='public',
                                                       expected_dataset=dataset,
                                                       expected_manifest=expected_manifest,
                                                       expected_fit_receipt=expected_fit_receipt)
                      for name, ref in public_sources.items()}
    public_sets = [tuple(sorted((x['query_role'], x['reference_panel'],
                                 x['summary']['path'], x['summary']['sha256'])
                                for x in result.get('identities', [])))
                   for result in public_records.values()]
    public_count_ok = (all(r.get('passed') for r in public_records.values()) and
                       len(public_sets) == 3 and len(set(public_sets)) == 1 and
                       len(public_sets[0]) == 6)

    test_sources = {
        'bundle': get_ref('test_review'),
        'execution': get_ref('test_execution_review'),
    }
    test_records = {name: reviewed_panel_identities(ref['path'], ref['sha256'],
                                                     method=method, panel_kind='test',
                                                     expected_dataset=dataset,
                                                     expected_manifest=expected_manifest,
                                                     expected_fit_receipt=expected_fit_receipt)
                    for name, ref in test_sources.items()}
    test_sets = [tuple(sorted((x['query_role'], x['reference_panel'],
                               x['summary']['path'], x['summary']['sha256'])
                              for x in result.get('identities', [])))
                 for result in test_records.values()]
    board_test_summaries = cell.get('test_summary_paths')
    test_summary_set = set()
    test_summary_hashes_ok = True
    if isinstance(board_test_summaries, list):
        for value in board_test_summaries:
            b = binding(value, expected_status=None)
            test_summary_hashes_ok &= bool(b.get('passed'))
            test_summary_set.add(b.get('path'))
    review_test_summary_set = {r[2] for r in (test_sets[0] if test_sets else ())}
    board_test_paths_available = isinstance(board_test_summaries, list)
    test_paths_match = (test_summary_set == review_test_summary_set) if board_test_paths_available else None
    test_count_ok = (all(r.get('passed') for r in test_records.values()) and
                     len(test_sets) == 2 and len(set(test_sets)) == 1 and
                     len(test_sets[0]) == 3 and test_summary_hashes_ok and
                     (test_paths_match is not False))
    checks['panel_identity_bindings'] = {
        'public': public_records, 'test': test_records,
        'public_count_from_review_bound_summaries': len(public_sets[0]) if public_sets else 0,
        'test_count_from_review_bound_summaries': len(test_sets[0]) if test_sets else 0,
        'board_counters': {'public': cell.get('accepted_public_panels'),
                           'test': cell.get('accepted_test_panels')},
        'test_summary_paths_match_board': test_paths_match,
        'board_test_summary_paths_present': board_test_paths_available,
        'passed': public_count_ok and test_count_ok,
    }
    checks['diagnostic_identity_and_closure'] = diagnostics_binding(cell, method, dataset,
                                                                     diagnostic_registration)
    checks['fit_model_and_dimension'] = fit_review_contract(cell.get('fit_review'), method, dataset)

    rows = [r for r in cost_rows if r.get('dataset') == dataset and
            r.get('training_rows') == 2_000_000 and r.get('method') == method]
    cost: dict[str, Any] = {'row_count': len(rows), 'passed': False}
    if len(rows) == 1:
        row = rows[0]
        fit_review_sha = sha256(Path(cell['fit_review']))
        fit_receipt_binding = binding(row.get('fit_job_receipt_path'),
                                      expected_sha=row.get('fit_job_receipt_sha256'),
                                      expected_status=('complete',))
        row_fit_review_ok = (row.get('fit_review_path') == str(Path(cell['fit_review']).resolve()) and
                             row.get('fit_review_sha256') == fit_review_sha and
                             row.get('fit_review_status') == 'passed')
        fit_receipt_path = Path(row['fit_receipt_path']) if row.get('fit_receipt_path') else None
        fit_payload_binding = binding(str(fit_receipt_path) if fit_receipt_path else None,
                                      expected_sha=row.get('fit_receipt_sha256'),
                                      expected_status=('complete',))
        fit_payload_ok = bool(fit_payload_binding.get('passed'))
        projections_ok = (row.get('projection_rows') == 5_004_096 and
                          isinstance(row.get('projection_seconds'), (int, float)) and
                          row['projection_seconds'] > 0 and
                          isinstance(row.get('projection_rows_per_second'), (int, float)) and
                          math.isclose(row['projection_rows_per_second'],
                                       row['projection_rows'] / row['projection_seconds'],
                                       rel_tol=1e-5) and
                          isinstance(row.get('projection_output_bytes'), int) and
                          row['projection_output_bytes'] > 0)
        if method == 'N3':
            projection_source = 'combined native fit receipt; separate projection receipt/RSS intentionally unavailable'
            projections_ok = projections_ok and row.get('projection_receipt_path') is None
        else:
            projection_source = 'separate accepted projection-only receipt'
            pr = binding(row.get('projection_receipt_path'),
                         expected_sha=row.get('projection_receipt_sha256'),
                         expected_status=('complete',))
            cost['projection_receipt'] = pr
            projections_ok = projections_ok and pr.get('passed') and row.get('projection_peak_rss_bytes') is not None
        cost.update({
            'fit_job_receipt': fit_receipt_binding,
            'fit_payload_receipt': fit_payload_binding,
            'fit_payload_receipt_sha_matches': fit_payload_ok,
            'fit_review_matches_board': row_fit_review_ok,
            'fit_scheduler_wall_seconds': row.get('fit_scheduler_wall_seconds'),
            'fit_scheduler_cpu_seconds': row.get('fit_scheduler_cpu_seconds'),
            'fit_peak_rss_bytes': row.get('fit_peak_rss_bytes'),
            'fit_scheduler_peak_sampled_vram_bytes': row.get('fit_scheduler_peak_sampled_vram_bytes'),
            'projection_rows': row.get('projection_rows'),
            'projection_seconds': row.get('projection_seconds'),
            'projection_rows_per_second': row.get('projection_rows_per_second'),
            'projection_peak_rss_bytes': row.get('projection_peak_rss_bytes'),
            'projection_output_bytes': row.get('projection_output_bytes'),
            'projection_measurement_source': projection_source,
        })
        cost['passed'] = bool(fit_receipt_binding.get('passed') and fit_payload_ok and
                              row_fit_review_ok and projections_ok and
                              all(isinstance(row.get(k), (int, float)) and row[k] > 0
                                  for k in ('fit_scheduler_wall_seconds', 'fit_scheduler_cpu_seconds',
                                            'fit_peak_rss_bytes')))
    cost['cost_table_review_passed'] = bool(cost_review.get('status') == 'passed' and
                                            not cost_review.get('failures'))
    cost['passed'] = bool(cost['passed'] and cost['cost_table_review_passed'])

    failed = [k for k, v in checks.items() if isinstance(v, dict) and not v.get('passed')]
    if not cost.get('passed'):
        failed.append('cost_bindings')
    return {
        'dataset': dataset, 'training_rows': 2_000_000, 'method': method,
        'board_status': cell.get('status'),
        'registered_comparisons': ['N3 vs U3-d'],
        'cross_size_growth_required': False,
        'cross_size_growth_scope': 'not applicable: reporting-v1 registers the N3 vs U3-d comparison at 2M only; no 3D cross-size comparison is registered',
        'checks': checks, 'cost': cost,
        'missing_requirements': failed,
        'scientific_cell_complete': not failed,
        'campaign_matrix_complete': False,
        'campaign_matrix_scope': 'The 88-cell registration is tracked separately; this audit covers only the registered 2M N3 and U3-d cells listed above.',
    }


def run(reviews_path: Path, registration_path: Path, cost_path: Path,
        cost_review_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    board = load(reviews_path)
    registration = load(registration_path)
    reporting_path = DATA / 'registrations/reporting-v1.json'
    reporting = load(reporting_path)
    diagnostic_registration_path = DATA / 'registrations/diagnostics-v1.json'
    diagnostic_registration = load(diagnostic_registration_path)
    registration_contract = registered_3d_contract(reporting, registration)
    if not registration_contract['passed']:
        raise ValueError('frozen registrations do not contain the exact N3 vs U3-d 2M contract')
    costs = load(cost_path)
    cost_review = load(cost_review_path)
    if cost_review.get('status') != 'passed' or cost_review.get('candidate', {}).get('sha256') != sha256(cost_path):
        raise ValueError('cost-table manager review does not bind the supplied candidate')
    registered = {(c['dataset'], int(c['training_size']), c['method']) for c in registration['cells']}
    target_ids = [(dataset, 2_000_000, m) for dataset in DATASETS for m in METHODS]
    if any(x not in registered for x in target_ids):
        raise ValueError('target cell missing from frozen registration')
    board_index = {}
    for c in board['cells']:
        key = (c.get('dataset'), int(c.get('size', -1)), c.get('method'))
        if key in board_index:
            raise ValueError(f'duplicate board cell: {key}')
        board_index[key] = c
    cells = []
    for key in target_ids:
        if key not in board_index:
            raise ValueError(f'missing board cell: {key}')
        cell_result = audit_cell(board_index[key], costs.get('cell_rows', []), cost_review,
                                 key[0], diagnostic_registration)
        axis_check = cohort_axis_check(board_index[key].get('test_cohort_report_review'), key[0])
        cell_result['checks']['registered_test_cohort_axes'] = axis_check
        if not axis_check['passed']:
            cell_result['missing_requirements'].append('registered_test_cohort_axes')
            cell_result['scientific_cell_complete'] = False
        cell_result['expected_test_cohort_axes'] = sorted(REQUIRED_COHORT_AXES[key[0]])
        cell_result['registered_comparisons'] = ['N3 vs U3-d']
        cells.append(cell_result)
    output = {
        'schema': 'registered-three-dimensional-2m-cell-completion-audit-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'authority': {
            'reviews_snapshot': {'path': str(reviews_path.resolve()), 'sha256': sha256(reviews_path),
                                 'updated_utc': board.get('updated_utc')},
            'evaluation_registration': {'path': str(registration_path.resolve()), 'sha256': sha256(registration_path)},
            'reporting_registration': {'path': str(reporting_path.resolve()), 'sha256': sha256(reporting_path),
                                       'contract': registration_contract},
            'diagnostics_registration': {'path': str(diagnostic_registration_path.resolve()),
                                         'sha256': sha256(diagnostic_registration_path),
                                         'query_count': diagnostic_registration.get('bounded_geometry', {}).get('query_count'),
                                         'k_values': diagnostic_registration.get('bounded_geometry', {}).get('k_values')},
            'cost_candidate': {'path': str(cost_path.resolve()), 'sha256': sha256(cost_path)},
            'cost_manager_review': {'path': str(cost_review_path.resolve()), 'sha256': sha256(cost_review_path)},
        },
        'scope': 'metadata-only; does not read score arrays, coordinates, embeddings, truth tensors or source vectors; does not mutate reviews.json',
        'registered_matrix_cells': registration.get('cell_count'),
        'board_cells': len(board.get('cells', [])),
        'campaign_matrix_complete': False,
        'campaign_matrix_note': 'These sixteen registered 2M 3D method cells are audited independently; remaining registered campaign cells are outside scope.',
        'cells': cells,
        'all_target_cells_scientifically_complete': all(c['scientific_cell_complete'] for c in cells),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return output


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--reviews', type=Path, required=True)
    ap.add_argument('--registration', type=Path, required=True)
    ap.add_argument('--cost-table', type=Path, required=True)
    ap.add_argument('--cost-review', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    result = run(a.reviews, a.registration, a.cost_table, a.cost_review, a.output)
    print(json.dumps({'output': str(a.output), 'all_target_cells_scientifically_complete': result['all_target_cells_scientifically_complete'],
                      'missing_by_method': {c['method']: c['missing_requirements'] for c in result['cells']}}, sort_keys=True))


if __name__ == '__main__':
    main()
