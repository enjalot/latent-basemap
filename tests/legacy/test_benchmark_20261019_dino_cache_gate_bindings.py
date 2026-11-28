import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.materialize_dino_pca_selected_cache import (
    claim_output_directory,
    derive_gate_bindings,
)
from experiments.benchmark_20261019.test_gate import require_test_gate


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))
    return path


def _binding(path):
    return {'path': str(path), 'sha256': _sha(path)}


def _inputs(tmp_path):
    root = tmp_path
    source_manifest = _write(root / 'vectors.json', {'rows': 10})
    source_receipt = _write(root / 'vector-receipt.json', {'status': 'complete'})
    model = _write(root / 'pca.npz', 'synthetic model bytes')
    model_manifest = _write(root / 'pca-manifest.json', {'model': 'synthetic'})
    digest_sidecar = _write(root / 'digests.v16', 'synthetic digest bytes')
    pca_receipt_obj = {
        'status': 'complete', 'dataset_id': 'monet-dino-pca768',
        'digests': {'path': str(digest_sidecar), 'sha256': _sha(digest_sidecar)},
        'pca_transform': {
            'model_path': str(model), 'model_sha256': _sha(model),
            'manifest_path': str(model_manifest), 'manifest_sha256': _sha(model_manifest),
        },
    }
    pca_receipt_path = _write(root / 'pca-receipt.json', pca_receipt_obj)
    assignment = {
        'source': {
            'vector_manifest_path': str(source_manifest), 'vector_manifest_sha256': _sha(source_manifest),
            'vector_receipt_path': str(source_receipt), 'vector_receipt_sha256': _sha(source_receipt),
        },
    }
    context, artifacts = derive_gate_bindings(
        assignment, root / 'assignment.json', pca_receipt_path, pca_receipt_obj)
    return assignment, pca_receipt_obj, pca_receipt_path, context, artifacts


def _gate(tmp_path, assignment_path, context, artifacts):
    selector = _write(tmp_path / 'test-selector.npy', 'selector bytes')
    ids = _write(tmp_path / 'test-ids.npy', 'id bytes')
    role_manifest_obj = {
        'role_arrays': {'test_queries': str(selector)},
        'role_array_sha256': {'test_queries': _sha(selector)},
        'role_id_arrays': {'test_queries': str(ids)},
        'role_id_sha256': {'test_queries': _sha(ids)},
    }
    role_manifest = _write(assignment_path, json.dumps(role_manifest_obj))
    audit = _write(tmp_path / 'role-audit.json', json.dumps({
        'status': 'passed', 'manifest_sha256': _sha(role_manifest)}))
    artifact_bindings = {name: _binding(path) for name, path in artifacts.items()}
    freeze = _write(tmp_path / 'freeze.json', json.dumps({'status': 'frozen'}))
    code = Path(__import__(
        'experiments.benchmark_20261019.materialize_dino_pca_selected_cache',
        fromlist=['__file__']).__file__).resolve()
    grant = {
        'id': 'synthetic-cache-grant', 'purpose': 'pca_materialization',
        'dataset': 'monet-dino-pca768', 'context': context,
        'role_manifest': _binding(role_manifest), 'role_audit': _binding(audit),
        'query_selector': _binding(selector), 'query_ids': _binding(ids),
        'code': [_binding(code)], 'artifacts': artifact_bindings,
    }
    gate = {
        'schema': 'benchmark-sealed-test-gate-v1', 'status': 'authorized',
        'issued_by': '/root', 'issued_utc': '2026-01-01T00:00:00+00:00',
        'stage': 'blind_fixed_preprocessing',
        'policy': {'prior_sealed_roles_remain_excluded': True,
                   'model_inference_or_scoring_permitted': False,
                   'fixed_transform_only': True},
        'freeze': _binding(freeze), 'grants': [grant],
    }
    gate_path = _write(tmp_path / 'gate.json', json.dumps(gate))
    return {'test_gate_path': str(gate_path), 'test_gate_sha256': _sha(gate_path),
            'test_gate_grant': grant['id']}


def test_gate_uses_actual_cache_inputs_and_fixed_transform_context(tmp_path):
    assignment, receipt, receipt_path, context, artifacts = _inputs(tmp_path)
    assert context == {
        'cache_schema': 'monet-dino-pca768-selected-source-cache-v1',
        'transform': 'frozen-monet-dino-pca768-fp32-project-renormalize-fp16-v1',
        'physical_block_rows': 20_000, 'blas_threads': 4,
        'pca_digest_receipt_sha256': _sha(receipt_path),
    }
    assert artifacts['pca_model'] == receipt['pca_transform']['model_path']
    gate = _gate(tmp_path, tmp_path / 'assignment.json', context, artifacts)
    receipt_out = require_test_gate(
        gate, purpose='pca_materialization', dataset='monet-dino-pca768',
        role_manifest_path=tmp_path / 'assignment.json', context=context,
        artifacts=artifacts)
    assert receipt_out['purpose'] == 'pca_materialization'


def test_substituted_source_receipt_is_rejected_by_unchanged_grant(tmp_path):
    assignment, receipt, receipt_path, context, artifacts = _inputs(tmp_path)
    gate = _gate(tmp_path, tmp_path / 'assignment.json', context, artifacts)
    alternative = _write(tmp_path / 'different-vector-receipt.json', {'status': 'complete'})
    substituted = dict(assignment)
    substituted['source'] = dict(assignment['source'])
    substituted['source']['vector_receipt_path'] = str(alternative)
    substituted['source']['vector_receipt_sha256'] = _sha(alternative)
    _, changed_artifacts = derive_gate_bindings(
        substituted, tmp_path / 'assignment.json', receipt_path, receipt)
    with pytest.raises(ValueError, match='artifact path mismatch: source_vector_receipt'):
        require_test_gate(
            gate, purpose='pca_materialization', dataset='monet-dino-pca768',
            role_manifest_path=tmp_path / 'assignment.json', context=context,
            artifacts=changed_artifacts)


def test_substituted_pca_model_requires_a_new_gate_context_and_artifact(tmp_path):
    assignment, receipt, receipt_path, context, artifacts = _inputs(tmp_path)
    gate = _gate(tmp_path, tmp_path / 'assignment.json', context, artifacts)
    replacement = _write(tmp_path / 'replacement-model.npz', 'other model bytes')
    changed_receipt = json.loads(json.dumps(receipt))
    changed_receipt['pca_transform']['model_path'] = str(replacement)
    changed_receipt['pca_transform']['model_sha256'] = _sha(replacement)
    changed_path = _write(tmp_path / 'replacement-pca-receipt.json', json.dumps(changed_receipt))
    changed_context, changed_artifacts = derive_gate_bindings(
        assignment, tmp_path / 'assignment.json', changed_path, changed_receipt)
    with pytest.raises(ValueError, match='context mismatch'):
        require_test_gate(
            gate, purpose='pca_materialization', dataset='monet-dino-pca768',
            role_manifest_path=tmp_path / 'assignment.json', context=changed_context,
            artifacts=changed_artifacts)


def test_cache_output_directory_must_be_new(tmp_path):
    existing = tmp_path / 'cache'
    existing.mkdir()
    (existing / 'keep.txt').write_text('preserve')
    with pytest.raises(FileExistsError, match='already exists'):
        claim_output_directory(existing)
    assert (existing / 'keep.txt').read_text() == 'preserve'

    fresh = claim_output_directory(tmp_path / 'new-cache')
    assert fresh.is_dir()
