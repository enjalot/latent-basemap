import hashlib
import json

import pytest

from experiments.benchmark_20261019.test_gate import require_test_gate


def fixture(tmp_path, purpose='inference'):
    def bind(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    selector, ids = bind('selector.json', [1, 3]), bind('ids.json', [10, 30])
    manifest = bind('roles.json', {
        'role_arrays': {'test_queries': selector['path']},
        'role_array_sha256': {'test_queries': selector['sha256']},
        'role_id_arrays': {'test_queries': ids['path']},
        'role_id_sha256': {'test_queries': ids['sha256']},
    })
    grant = {
        'id': 'synthetic-grant', 'dataset': 'fixture', 'purpose': purpose,
        'role_manifest': manifest,
        'role_audit': bind('audit.json', {'status': 'passed', 'manifest_sha256': manifest['sha256']}),
        'query_selector': selector,
        'query_ids': ids,
        'code': [bind('code.py', 'qualified fixture')],
        'context': {'method': 'N2', 'training_size': 2},
        'artifacts': {'model': bind('model.bin', 'fixed weights')},
    }
    gate = {
        'schema': 'benchmark-sealed-test-gate-v1', 'status': 'authorized',
        'issued_by': '/root', 'issued_utc': '2026-01-01T00:00:00+00:00',
        'stage': 'blind_fixed_preprocessing' if purpose == 'pca_materialization' else 'frozen_evaluation',
        'policy': {'prior_sealed_roles_remain_excluded': True,
                   'no_recipe_selection_from_test': True, 'report_all_registered_completed': True,
                   'model_inference_or_scoring_permitted': False, 'fixed_transform_only': True},
        'freeze': bind('freeze.json', {'status': 'frozen'}), 'grants': [grant],
    }
    binding = bind('gate.json', gate)
    spec = {'test_gate_path': binding['path'], 'test_gate_sha256': binding['sha256'],
            'test_gate_grant': grant['id']}
    kwargs = dict(purpose=purpose, dataset='fixture', role_manifest_path=manifest['path'],
                  context=grant['context'], artifacts={'model': grant['artifacts']['model']['path']})
    return spec, kwargs, grant


def test_gate_binds_actual_model_and_operation(tmp_path):
    spec, kwargs, _ = fixture(tmp_path)
    receipt = require_test_gate(spec, **kwargs)
    assert receipt['stage'] == 'frozen_evaluation'
    with pytest.raises(ValueError, match='context mismatch'):
        require_test_gate(spec, **{**kwargs, 'context': {'method': 'N3', 'training_size': 2}})
    with pytest.raises(ValueError, match='purpose/dataset mismatch'):
        require_test_gate(spec, **{**kwargs, 'dataset': 'different'})
    with pytest.raises(ValueError, match='artifact names mismatch'):
        require_test_gate(spec, **{**kwargs, 'artifacts': {}})


def test_changed_code_and_missing_gate_fail_before_test_access(tmp_path):
    spec, kwargs, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match='manager grant'):
        require_test_gate({}, **kwargs)
    (tmp_path / 'code.py').write_text('changed after freezing')
    with pytest.raises(ValueError, match='code binding mismatch'):
        require_test_gate(spec, **kwargs)


def test_pca_materialization_gate_cannot_enable_inference(tmp_path):
    spec, kwargs, _ = fixture(tmp_path, 'pca_materialization')
    assert require_test_gate(spec, **kwargs)['stage'] == 'blind_fixed_preprocessing'
    with pytest.raises(ValueError, match='stage does not permit'):
        require_test_gate(spec, **{**kwargs, 'purpose': 'inference'})


def test_gate_file_tampering_is_detected(tmp_path):
    spec, kwargs, _ = fixture(tmp_path)
    (tmp_path / 'gate.json').write_text('{}')
    with pytest.raises(ValueError, match='gate binding mismatch'):
        require_test_gate(spec, **kwargs)
