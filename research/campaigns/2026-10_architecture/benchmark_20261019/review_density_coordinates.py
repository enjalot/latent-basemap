"""Bind public density inputs to accepted, immutable model coordinates."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import density_curve_score_v3 as scorer
from .density_native_fit_binding_v3 import derive_native_fit_binding
from .publish_first_test_gate import binding, read, sha, write


def review(request_path):
    request = read(request_path)
    for name in ('manifest', 'role_audit', 'fit_receipt', 'fit_review',
                 'qualification_job', 'qualification_spec', 'qualification_xml'):
        assert binding(request[name]['path']) == request[name], name
    mp = Path(request['manifest']['path'])
    manifest = read(mp)
    audit = read(request['role_audit']['path'])
    fit = read(request['fit_receipt']['path'])
    accepted = read(request['fit_review']['path'])
    assert audit['status'] == accepted['status'] == 'passed'
    assert audit['failures'] == accepted['failures'] == []
    assert audit['manifest_id'] == manifest['manifest_id']
    assert audit['manifest_sha256'] == request['manifest']['sha256']
    assert accepted['fit_receipt'] == request['fit_receipt']
    assert accepted['role_audit'] == request['role_audit']
    assert manifest['dataset_id'] == 'openalex-denseon'
    assert request['query_role'] == 'dev_queries'
    method = request['method_id']
    dimension = scorer.METHOD_DIMENSIONS[method]
    assert method in ('N2', 'N3')
    native = derive_native_fit_binding(
        fit_receipt_path=request['fit_receipt']['path'],
        fit_receipt_sha256=request['fit_receipt']['sha256'],
        fit_review_path=request['fit_review']['path'],
        fit_review_sha256=request['fit_review']['sha256'],
        role_manifest_path=str(mp), role_manifest_sha256=request['manifest']['sha256'],
        role_audit_path=request['role_audit']['path'],
        role_audit_sha256=request['role_audit']['sha256'],
        expected_method=method, expected_training_rows=2_000_000,
        expected_dimension=dimension)
    spec = read(native['fit_spec']['path'])
    checked = {item['path']: item['sha256'] for item in accepted['checked_files']}
    coordinates, id_records, shapes = {}, {}, {}
    for role, label in [('dev_queries', 'query_ids'), ('proj_4m', 'projection_ids')]:
        alias = scorer._role_alias(spec, mp, manifest, role)
        inference = fit['inference_roles'][alias]
        coordinate = scorer._receipt_coordinate(fit, None, kind='fit', role=alias)
        assert binding(coordinate['path']) == coordinate
        assert checked[coordinate['path']] == coordinate['sha256']
        ids_path = Path(manifest['role_id_arrays'][role])
        if not ids_path.is_absolute():
            ids_path = mp.parent / ids_path
        ids_path = ids_path.resolve()
        id_record = binding(ids_path)
        assert id_record['sha256'] == manifest['role_id_sha256'][role]
        assert Path(inference['ids_path']).resolve() == ids_path
        assert inference['ids_sha256'] == id_record['sha256']
        rows = manifest['role_sizes'][role]
        assert rows == (4096 if role == 'dev_queries' else 4_000_000)
        ids = np.load(ids_path, mmap_mode='r', allow_pickle=False)
        array = np.load(coordinate['path'], mmap_mode='r', allow_pickle=False)
        assert ids.shape == (rows,) and ids.dtype.kind in 'iu'
        assert array.shape == (rows, dimension) and array.dtype == np.float32
        for lo in range(0, rows, 65536):
            assert np.isfinite(array[lo:lo + 65536]).all()
        coordinates[role] = coordinate
        id_records[label] = id_record
        shapes[role] = {'shape': list(array.shape), 'dtype': str(array.dtype)}
    here = Path(__file__).resolve().parent
    pins = {'density_curve_score.py': 'b8c940bfeb49b5c5db84be2373ef0c86b9a6826b1463c4d6ae3ca8183930ae85',
            'density_curve_score_v3.py': '9706cbd429ffc366c26ecd0de24746facccd0973a7752079818746f96cd83e6c',
            'density_native_fit_binding_v3.py': '4136496c3c1774f04d33663e9652e0a9a233641312c016f24794047c4f995d1b'}
    for name, digest in pins.items():
        assert sha(here / name) == digest, name
    trees = [ast.parse((here / name).read_text()) for name in
             ('density_curve_score.py', 'density_curve_score_v3.py')]
    for tree in trees:
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.FunctionDef)
            and node.name in ('_fit_metadata', '_validate_review_bundle'))]
    assert ast.dump(trees[0], include_attributes=False) == ast.dump(trees[1], include_attributes=False)
    job = read(request['qualification_job']['path'])
    job_spec = read(request['qualification_spec']['path'])
    assert job['status'] == 'complete' and job['returncode'] == 0
    assert job['id'] == job_spec['id']
    assert read(Path(request['qualification_job']['path']).parent / 'spec.json') == job_spec
    tests = ET.parse(request['qualification_xml']['path']).getroot()
    suites = [tests] if tests.tag == 'testsuite' else list(tests.iter('testsuite'))
    assert sum(int(x.get('tests', 0)) for x in suites) == 10
    assert all(int(x.get(k, 0)) == 0 for x in suites for k in ('failures', 'errors', 'skipped'))
    tested = ['density_curve_score_v3.py', 'density_native_fit_binding_v3.py',
              'tests/test_density_native_fit_binding_v3.py',
              'tests/test_density_curve_score_adapter_v3.py']
    for snapshot_key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(job[snapshot_key]['path'])
        for name in tested:
            digest = sha(here / name)
            assert snapshot['files']['experiments/benchmark_20261019/' + name] == digest
            assert sha(Path(snapshot['object_directory']) / digest) == digest
    common = {'status': 'passed', 'failures': [], 'dataset_id': manifest['dataset_id'],
              'method_id': method, 'training_rows': 2_000_000, 'dimension': dimension,
              'manifest': request['manifest'], 'role_audit': request['role_audit'],
              'fit_receipt': request['fit_receipt'], 'query_role': 'dev_queries', **id_records}
    coordinate_review = {**common, 'schema': 'benchmark-manager-density-coordinate-review-v1',
                         'source_vectors_read': False, 'coordinates': coordinates,
                         'coordinate_shapes': shapes, 'fit_review': request['fit_review'],
                         'reviewer': binding(__file__), 'reviewed_utc': datetime.now(timezone.utc).isoformat()}
    cp, bp, op = [Path(request[k]) for k in ('coordinate_output', 'bundle_output', 'output')]
    assert not any(p.exists() for p in (cp, bp, op))
    write(cp, coordinate_review)
    bundle = {**common, 'schema': 'benchmark-density-score-input-bundle-v1',
              'manifest_id': manifest['manifest_id'], 'fit_review': request['fit_review'],
              'coordinate_review': binding(cp)}
    write(bp, bundle)
    preflight = scorer._validate_review_bundle(
        bp, manifest_path=mp, manifest=manifest, audit_path=Path(request['role_audit']['path']),
        audit=audit, training_rows=2_000_000, method_id=method,
        query_role='dev_queries', dimension=dimension)
    output = {'schema': 'benchmark-density-coordinate-manager-admission-v1',
              'status': 'passed', 'failures': [], 'request': binding(request_path),
              'coordinate_review': binding(cp), 'input_bundle': binding(bp),
              'actual_scorer_metadata_preflight': preflight, 'native_binding': native,
              'scorer_sources': pins, 'qualification_job': request['qualification_job'],
              'qualification_xml': request['qualification_xml'],
              'all_nonmetadata_scorer_ast_unchanged': True,
              'source_vectors_or_test_values_read': False,
              'reviewer': binding(__file__), 'reviewed_utc': datetime.now(timezone.utc).isoformat()}
    write(op, output)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.request)
    print(json.dumps({'status': result['status'], 'input_bundle': result['input_bundle']}))
