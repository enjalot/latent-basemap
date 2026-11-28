"""Check public score inputs against reviewed model coordinates and exact truth."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import _registered_reference_roles, _validate_truth, array_sha256
from .publish_first_test_gate import binding, read, sha, write
from .review_public_preparation import options
from .score_job_specs import validate_source_selectors


def bound(path, digest):
    assert sha(path) == digest, path
    return read(path)


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


def review(inventory_path):
    inventory = read(inventory_path)
    checked = []
    identities = set()
    output_directories = set()
    for entry in inventory['entries']:
        path = Path(entry['spec_path'])
        job = bound(path, entry['spec_sha256'])
        assert job['id'] == entry['id']
        assert job['argv'][:3] == [str(Path(__file__).resolve().parents[2]/'.venv/bin/python'),
                                  '-m', 'experiments.benchmark_20261019.metrics']
        assert job['threads'] == 1 and job['memory_gib'] == 2
        assert not job['gpu'] and not job['is_fit'] and not job.get('env')
        opts = options(job['argv'])
        output_directory = Path(opts['--out'][0]).resolve()
        assert output_directory not in output_directories, 'score output directory is reused'
        assert not output_directory.exists(), f'score output already exists: {output_directory}'
        assert job['expected_outputs'] == [str(output_directory / 'summary.json')]
        output_directories.add(output_directory)
        assert opts['--map-device'] == ['tree'] and opts['--source-metric'] == ['cosine']
        assert not any('test' in key or key in ('--budgets', '--fraction-budgets', '--k')
                       for key in opts)
        user = json.loads(opts['--config'][0])
        role, panel, method = (user[k] for k in ('query_role', 'reference_panel', 'method'))
        assert role in ('dev_queries', 'fitted_train_prefix4096')
        assert (role, panel) == (entry['query_role'], entry['reference_panel'])
        key = (user['dataset_id'], user['training_rows'], method, role, panel)
        assert key not in identities
        identities.add(key)
        validate_source_selectors(job['argv'], panel=panel, query_role=role,
                                  query_prefix_rows=4096 if role.startswith('fitted') else None)
        fit = bound(user['fit_receipt'], user['fit_receipt_sha256'])
        accepted = bound(user['fit_review_receipt'], user['fit_review_sha256'])
        assert accepted['status'] == 'passed' and not accepted['failures']
        assert accepted['fit_receipt']['sha256'] == user['fit_receipt_sha256']
        mp = Path(opts['--role-manifest'][0])
        manifest = bound(mp, user['role_manifest_sha256'])
        assert manifest['dataset_id'] == user['dataset_id']
        assert manifest['manifest_id'] == user['role_manifest_id']
        audit = bound(**{'path': accepted['role_audit']['path'], 'digest': accepted['role_audit']['sha256']})
        assert audit['status'] == 'passed' and not audit['failures']
        assert audit['manifest_sha256'] == user['role_manifest_sha256']
        projection = None
        if method.startswith('U'):
            assert (accepted['dataset'], accepted['method'], accepted['training_size']) == (user['dataset_id'], method, user['training_rows'])
            projection = bound(user['projection_receipt'], user['projection_receipt_sha256'])
            assert projection['status'] == 'complete' and projection['projection_only'] is True
            assert projection['fit_receipt_sha256'] == user['fit_receipt_sha256']
            assert projection['role_manifest_id'] == manifest['manifest_id']
            assert projection['saved_train_coordinates']['unchanged_after_insertion'] is True
            assert projection['insertion_batch_permutation_qualification']['passed'] is True
        elif accepted.get('schema')=='benchmark-native-fit-manager-review-v1':
            assert user['dataset_id']=='openalex-denseon' and method in ('N2','N3')
            native_binding=read(Path(user['fit_receipt']).parent/'fit_binding.json')
            digest=hashlib.sha256(json.dumps(native_binding,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()).hexdigest()
            assert digest==accepted['binding_sha256']==fit['binding_sha256']
            assert native_binding['rows']==fit['rows']==user['training_rows']
            assert native_binding['dimension']==fit['dimension']==int(method[1:])
            assert native_binding['role_manifest_sha256']==fit['role_manifest_sha256']==user['role_manifest_sha256']
        else:
            assert accepted['binding_sha256'] == fit['binding_sha256']
            assert fit['binding']['train_rows'] == user['training_rows']
            assert fit['binding']['dimension'] == int(method[1:])
            assert fit['binding']['role_manifest_sha256'] == user['role_manifest_sha256']

        def ids(source_role):
            p = Path(manifest['role_id_arrays'][source_role])
            if not p.is_absolute(): p = mp.parent/p
            assert sha(p) == manifest['role_id_sha256'][source_role]
            return np.asarray(np.load(p, mmap_mode='r', allow_pickle=False), dtype=np.int64)

        def coordinates(alias):
            rec = (fit['inference_roles'][alias]['coordinates'] if projection is None
                   else fit['coordinates']['train'] if alias == 'train'
                   else projection['projection_roles'][alias])
            assert sha(rec['path']) == rec['sha256']
            return np.load(rec['path'], mmap_mode='r', allow_pickle=False)

        qi = np.asarray(np.load(opts['--query-ids'][0], allow_pickle=False), dtype=np.int64)
        ri = np.asarray(np.load(opts['--reference-ids'][0], allow_pickle=False), dtype=np.int64)
        qm = np.load(opts['--query-map'][0], mmap_mode='r', allow_pickle=False)
        rm = np.load(opts['--reference-map'][0], mmap_mode='r', allow_pickle=False)
        assert sha(opts['--query-map'][0]) == user['coordinate_sha256']['query']
        assert sha(opts['--reference-map'][0]) == user['coordinate_sha256']['reference']
        source_query = 'dev_queries' if role == 'dev_queries' else 'train_512k'
        assert len(qi) == 4096 and np.array_equal(qi, ids(source_query)[:4096])
        same(qm, coordinates('dev_queries' if role == 'dev_queries' else 'train')[:4096])
        references = _registered_reference_roles(panel)
        assert np.array_equal(ri, np.concatenate([ids(r) for r in references]))
        assert len(np.unique(ri)) == len(ri)
        offset = 0
        for r in references:
            coords = coordinates('train' if r.startswith('train_') else 'projection' if r.startswith('proj_') else r)
            same(rm[offset:offset+len(coords)], coords)
            offset += len(coords)
        assert offset == len(rm) == len(ri)
        td = Path(opts['--truth-dir'][0]); truth = read(td/'truth.json')
        if 'truth_manifest_sha256' in entry:
            assert sha(td/'truth.json') == entry['truth_manifest_sha256']
        assert truth['manifest_file_sha256'] == user['role_manifest_sha256']
        assert truth['dataset_id'] == user['dataset_id'] and truth['metric'] == 'cosine'
        assert truth['query_role'] == source_query
        assert truth['reference_component_roles'] == references
        assert truth['query_selection']['rows'] == 4096
        assert truth['reference_count'] == len(ri)
        assert truth['query_role_rows_sha256'] == manifest['role_array_sha256'][source_query]
        assert truth['query_role_ids_sha256'] == manifest['role_id_sha256'][source_query]
        assert truth['cuda_receipt']['tf32'] is False
        assert truth['cuda_receipt']['global_scalar_witnesses']['passed'] is True
        for filename, digest in truth['files_sha256'].items(): assert sha(td/filename) == digest
        for name, filename in [('offsets', 'offsets.i64.npy'), ('ids', 'ids.i64.npy'), ('weights', 'weights.f64.npy')]:
            truth[name] = np.load(td/filename, allow_pickle=False)
        _validate_truth(truth, qi, ri)
        assert opts['--query-identity'] == [array_sha256(qi.astype(np.int64))]
        assert opts['--reference-identity'] == [array_sha256(ri.astype(np.int64))]
        assert job['expected_outputs'] == [str(Path(opts['--out'][0])/'summary.json')]
        checked.append({'job': binding(path), 'fit_review': binding(user['fit_review_receipt']),
                        'truth': binding(td/'truth.json'), 'identity': list(key),
                        'coordinates_match_reviewed_model_byte_exact': True,
                        'query_and_reference_ids_match_registered_order': True})
    return {'inventory': binding(inventory_path), 'panels': checked}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    result = {'schema': 'benchmark-public-score-manager-input-review-v1', 'status': 'passed',
              'failures': [], 'reviewed_utc': datetime.now(timezone.utc).isoformat(),
              'inventories': [review(path) for path in a.inventory], 'reviewer': binding(__file__),
              'source_vectors_or_test_coordinates_read': False}
    write(a.output, result)
    print(json.dumps({'status': 'passed', 'output': binding(a.output)}))
