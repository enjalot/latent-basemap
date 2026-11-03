"""Verify an immutable manager-issued permission for a sealed-test operation.

This is an audit contract, not an authentication or filesystem security layer.
Hash-bound grants distinguish blind fixed PCA materialization from evaluation
and bind the actual split, frozen policy, model inputs and executing code.
Ordinary fit runners do not use this module to train on test rows.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = 'benchmark-sealed-test-gate-v1'
PURPOSES = {'pca_materialization', 'inference', 'source_search', 'truth', 'score'}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(entry, label):
    if not isinstance(entry, dict) or not {'path', 'sha256'}.issubset(entry):
        raise ValueError(f'test gate lacks {label} path/hash binding')
    path = Path(entry['path']).resolve()
    if not path.is_file() or _sha(path) != entry['sha256']:
        raise ValueError(f'test gate {label} binding mismatch: {path}')
    return path


def require_test_gate(spec, *, purpose, dataset, role_manifest_path,
                      context=None, artifacts=None):
    """Fail closed unless a grant binds this exact operation and its inputs.

    ``artifacts`` maps names to files the caller will actually consume, such as
    a saved model or truth manifest. Its keys must match the grant exactly;
    callers must not merely pass back the grant's declared input dictionary.
    """
    if purpose not in PURPOSES:
        raise ValueError(f'unregistered sealed-test purpose: {purpose}')
    required = {'test_gate_path', 'test_gate_sha256', 'test_gate_grant'}
    if not required.issubset(spec):
        raise ValueError('sealed test operation requires a hash-bound manager grant')
    gate_path = _binding({'path': spec['test_gate_path'],
                          'sha256': spec['test_gate_sha256']}, 'gate')
    gate = json.loads(gate_path.read_text())
    if gate.get('schema') != SCHEMA or gate.get('status') != 'authorized' or gate.get('issued_by') != '/root':
        raise ValueError('test gate is not an authorized manager record')
    issued = datetime.fromisoformat(gate['issued_utc'])
    if issued.tzinfo is None or issued > datetime.now(timezone.utc):
        raise ValueError('test gate issuance time is invalid')
    expected_stage = 'blind_fixed_preprocessing' if purpose == 'pca_materialization' else 'frozen_evaluation'
    if gate.get('stage') != expected_stage:
        raise ValueError('test gate stage does not permit this purpose')
    policy = gate.get('policy', {})
    if policy.get('prior_sealed_roles_remain_excluded') is not True:
        raise ValueError('test gate must preserve prior sealed exclusions')
    if purpose == 'pca_materialization':
        if (policy.get('model_inference_or_scoring_permitted') is not False
                or policy.get('fixed_transform_only') is not True):
            raise ValueError('blind preprocessing grant cannot authorize evaluation')
    elif (policy.get('no_recipe_selection_from_test') is not True
          or policy.get('report_all_registered_completed') is not True):
        raise ValueError('evaluation requires frozen recipes and complete reporting')
    freeze_path = _binding(gate.get('freeze'), 'freeze record')
    freeze = json.loads(freeze_path.read_text())
    if freeze.get('status') != 'frozen':
        raise ValueError('test gate freeze record is not frozen')
    matches = [grant for grant in gate.get('grants', [])
               if grant.get('id') == spec['test_gate_grant']]
    if len(matches) != 1:
        raise ValueError('test gate must contain one uniquely named requested grant')
    grant = matches[0]
    if grant.get('purpose') != purpose or grant.get('dataset') != dataset:
        raise ValueError('test gate purpose/dataset mismatch')
    if grant.get('context', {}) != (context or {}):
        raise ValueError('test gate operation context mismatch')
    manifest_path = _binding(grant.get('role_manifest'), 'role manifest')
    if manifest_path != Path(role_manifest_path).resolve():
        raise ValueError('test gate role manifest path mismatch')
    manifest = json.loads(manifest_path.read_text())
    audit_path = _binding(grant.get('role_audit'), 'independent role audit')
    role_audit = json.loads(audit_path.read_text())
    if (role_audit.get('status') != 'passed'
            or role_audit.get('manifest_sha256') != grant['role_manifest']['sha256']):
        raise ValueError('test gate role audit does not pass for this manifest')
    for name in ('query_selector', 'query_ids'):
        bound_path = _binding(grant.get(name), name)
        array_key, digest_key = ({'query_selector': ('role_arrays', 'role_array_sha256'),
                                  'query_ids': ('role_id_arrays', 'role_id_sha256')}[name])
        try:
            selected = Path(manifest[array_key]['test_queries'])
            if not selected.is_absolute():
                selected = manifest_path.parent / selected
            expected = manifest[digest_key]['test_queries']
        except (KeyError, TypeError) as exc:
            raise ValueError('test gate requires explicit test selector and ID bindings in the role assignment') from exc
        if selected.resolve() != bound_path or expected != grant[name]['sha256']:
            raise ValueError(f'test gate {name} differs from the audited role assignment')
    code = grant.get('code', [])
    if not code:
        raise ValueError('test gate must bind executing code')
    for entry in code:
        _binding(entry, 'code')
    declared = grant.get('artifacts', {})
    actual = artifacts or {}
    if set(actual) != set(declared):
        raise ValueError('test gate consumed artifact names mismatch')
    for name, path in actual.items():
        if _binding(declared[name], f'artifact {name}') != Path(path).resolve():
            raise ValueError(f'test gate consumed artifact path mismatch: {name}')
    return {'path': str(gate_path), 'sha256': spec['test_gate_sha256'],
            'grant_id': grant['id'], 'purpose': purpose, 'dataset': dataset,
            'stage': gate['stage'], 'context': context or {},
            'role_manifest_sha256': grant['role_manifest']['sha256'],
            'freeze_sha256': gate['freeze']['sha256'],
            'test_query_selector_sha256': grant['query_selector']['sha256'],
            'test_query_ids_sha256': grant['query_ids']['sha256'],
            'verified_utc': datetime.now(timezone.utc).isoformat()}
