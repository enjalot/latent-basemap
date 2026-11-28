"""Independently bind scored public coordinates to the reviewed fitted model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import _registered_reference_roles
from .publish_first_test_gate import binding, read, write


def review(spec_path):
    spec = read(spec_path)
    output = Path(spec['output'])
    if output.exists():
        raise FileExistsError(output)
    checked = []
    for item in spec['panels']:
        assert binding(item['summary']['path']) == item['summary']
        assert binding(item['witness']['path']) == item['witness']
        summary, witness = read(item['summary']['path']), read(item['witness']['path'])
        user = summary['identity']['config']['user']
        assert user['query_role'] in {'dev_queries', 'fitted_train_prefix4096'}
        fit_key = 'fit_receipt' if 'fit_receipt' in user else 'fit_complete_receipt'
        fit_binding = binding(user[fit_key])
        assert fit_binding['sha256'] == user[fit_key+'_sha256']
        fit_review = read(user['fit_review_receipt'])
        assert binding(user['fit_review_receipt'])['sha256'] == user['fit_review_sha256']
        assert fit_review['status'] == 'passed' and not fit_review['failures']
        assert fit_review['fit_receipt']['sha256'] == fit_binding['sha256']
        fit = read(fit_binding['path'])
        if fit_review['schema'] == 'benchmark-parametric-fit-manager-review-v1':
            assert fit_review['binding_sha256'] == fit['binding_sha256']
            assert user['method'] in {'N2', 'N3'}
            assert fit['binding']['dimension'] == (2 if user['method'] == 'N2' else 3)
            assert fit['binding']['train_rows'] == user['training_rows']
        elif fit_review['schema'] == 'benchmark-native-fit-manager-review-v1':
            assert user['dataset_id'] == 'openalex-denseon' and user['method'] in {'N2', 'N3'}
            native_binding = read(Path(fit_binding['path']).parent / 'fit_binding.json')
            digest = hashlib.sha256(json.dumps(native_binding, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            assert digest == fit['binding_sha256'] == fit_review['binding_sha256']
            assert native_binding['rows'] == fit['rows'] == user['training_rows']
            assert native_binding['dimension'] == fit['dimension'] == (2 if user['method'] == 'N2' else 3)
            assert fit['model_state_sha256'] == fit_review['saved_model_state_sha256']
        else:
            assert user['method'].startswith('U')
            assert fit_review['dataset'] == user['dataset_id']
            assert fit_review['method'] == user['method']
            assert fit_review['training_size'] == user['training_rows']
        source = summary['source_role_identity']
        manifest_path = Path(source['manifest_path'])
        assert binding(manifest_path)['sha256'] == source['manifest_sha256']
        assert summary['identity']['input_sha256'][str(manifest_path)] == source['manifest_sha256']
        manifest = read(manifest_path)
        assert manifest['dataset_id'] == user['dataset_id']
        assert manifest['manifest_id'] == source['manifest_id'] == user['role_manifest_id']
        if fit_review['schema'] == 'benchmark-parametric-fit-manager-review-v1':
            assert fit['binding']['role_manifest_id'] == manifest['manifest_id']
            assert fit['binding']['role_manifest_sha256'] == source['manifest_sha256']
        elif fit_review['schema'] == 'benchmark-native-fit-manager-review-v1':
            assert native_binding['role_manifest_id'] == fit['role_manifest_id'] == manifest['manifest_id']
            assert native_binding['role_manifest_sha256'] == fit['role_manifest_sha256'] == source['manifest_sha256']
        audit_binding = fit_review['role_audit']
        assert binding(audit_binding['path']) == audit_binding
        role_audit = read(audit_binding['path'])
        assert role_audit['status'] == 'passed' and not role_audit['failures']
        assert role_audit['manifest_sha256'] == source['manifest_sha256']
        projection = None
        if user['method'].startswith('U'):
            projection_binding = binding(user['projection_receipt'])
            assert projection_binding['sha256'] == user['projection_receipt_sha256']
            projection = read(projection_binding['path'])
            assert projection['status'] == 'complete' and projection['projection_only'] is True
            assert projection['fit_receipt_sha256'] == fit_binding['sha256']
            assert projection['role_manifest_id'] == manifest['manifest_id']
            assert projection['saved_train_coordinates']['unchanged_after_insertion'] is True
            assert projection['insertion_batch_permutation_qualification']['passed'] is True

        def recorded_coordinates(role):
            if user['method'].startswith('N'):
                record = fit['inference_roles'][role]['coordinates']
            else:
                record = fit['coordinates']['train'] if role == 'train' else projection['projection_roles'][role]
            assert binding(record['path'])['sha256'] == record['sha256']
            return np.load(record['path'], mmap_mode='r', allow_pickle=False)

        def role_ids(role):
            path = Path(manifest['role_id_arrays'][role])
            if not path.is_absolute():
                path = manifest_path.parent/path
            assert binding(path)['sha256'] == manifest['role_id_sha256'][role]
            return np.load(path, mmap_mode='r', allow_pickle=False).astype(np.int64)

        if 'inputs' in witness:
            inputs = witness['inputs']
        else:
            # Early scalar witnesses stored file digests directly. Recover
            # their paths only from the exact bound score's input inventory.
            assert witness['schema'] == 'benchmark-independent-map-rank-scalar-witness-v1'
            assert witness['status'] == 'passed'
            assert witness['score_summary_path'] == item['summary']['path']
            assert witness['score_summary_sha256'] == item['summary']['sha256']
            assert witness['comparison_identity'] == summary['comparison_identity']
            inputs = {}
            for name in ('query_ids', 'reference_ids', 'query_map', 'reference_map'):
                digest = witness[name + '_sha256']
                matches = [path for path, value in summary['identity']['input_sha256'].items()
                           if value == digest]
                assert len(matches) == 1, (name, matches)
                inputs[name] = {'path': matches[0], 'sha256': digest}
        arrays = {}
        for name in ('query_ids', 'reference_ids', 'query_map', 'reference_map'):
            assert binding(inputs[name]['path']) == inputs[name]
            assert summary['identity']['input_sha256'][inputs[name]['path']] == inputs[name]['sha256']
            arrays[name] = np.load(inputs[name]['path'], mmap_mode='r', allow_pickle=False)
        assert arrays['query_map'].shape[0] == len(arrays['query_ids']) == 4096
        qrole = user['query_role']
        qids = role_ids('dev_queries' if qrole == 'dev_queries' else 'train_512k')[:4096]
        qmap = recorded_coordinates('dev_queries' if qrole == 'dev_queries' else 'train')[:4096]
        assert np.array_equal(arrays['query_ids'], qids)
        assert arrays['query_map'].dtype == qmap.dtype
        assert arrays['query_map'].shape == qmap.shape
        assert arrays['query_map'].tobytes() == qmap.tobytes()
        roles = _registered_reference_roles(user['reference_panel'])
        ids = np.concatenate([role_ids(role) for role in roles])
        assert np.array_equal(arrays['reference_ids'], ids)
        assert len(np.unique(ids)) == len(ids)
        offset = 0
        for role in roles:
            fit_role = 'train' if role.startswith('train_') else 'projection' if role.startswith('proj_') else role
            coordinates = recorded_coordinates(fit_role)
            part = arrays['reference_map'][offset:offset+len(coordinates)]
            assert part.dtype == coordinates.dtype and part.shape == coordinates.shape
            assert part.tobytes() == coordinates.tobytes()
            offset += len(coordinates)
        assert offset == len(arrays['reference_map']) == len(ids)
        checked.append({'summary': item['summary'], 'fit': fit_binding,
                        'fit_review': binding(user['fit_review_receipt']),
                        'projection': binding(user['projection_receipt']) if projection else None,
                        'role_manifest': binding(manifest_path),
                        'exact_registered_query_order': True,
                        'exact_registered_reference_order': True,
                        'query_and_reference_coordinates_bitwise_equal_reviewed_model': True,
                        'references': len(ids), 'queries': 4096})
    result = {'status': 'passed', 'failures': [],
              'schema': 'benchmark-manager-public-score-coordinate-review-v1',
              'panels': checked, 'spec': binding(spec_path), 'reviewer': binding(__file__),
              'source_vectors_read': False}
    write(output, result)
    return {'status': 'passed', 'panels': len(checked), 'output': binding(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.spec)))
