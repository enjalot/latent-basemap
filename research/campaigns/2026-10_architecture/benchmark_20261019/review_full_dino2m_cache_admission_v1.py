"""Admit the Full DINO 2M packet through the frozen cache consumer.

Reuses accepted Full DINO all-row/normalization evidence and the unchanged
dataset-neutral wrapper's six retained integration tests. No search is run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .publish_first_test_gate import binding, read, sha, write


def review(root, request_path, output):
    from . import projection_search, verified_read_cache_v2 as wrapper
    assert not output.exists()
    request = read(request_path)

    def bound(record):
        assert binding(record['path']) == record, record['path']
        return read(record['path'])

    packet = bound(request['wrapper'])
    job = bound(request['job'])
    base_admission = bound(request['base_admission'])
    cache_admission = bound(request['cache_admission'])
    previous = bound(request['accepted_v2_wrapper_review'])
    full_pilot = bound(request['accepted_full_pilot_facade_review'])
    for value in (base_admission, previous, full_pilot):
        assert value['status'] == 'admitted' and not value.get('failures')
    assert cache_admission['status'] == 'passed' and not cache_admission['failures']
    assert cache_admission['rows_independently_rehashed'] == 5_004_096
    assert cache_admission['normalization_qualification']['all_gathered_rows']['passed']
    assert base_admission['config'] == {
        'path': packet['producer_spec']['derived_from_path'],
        'sha256': packet['producer_spec']['derived_from_sha256']}
    assert packet['cache']['manager_review_path'] == request['cache_admission']['path']
    assert packet['cache']['manager_review_sha256'] == request['cache_admission']['sha256']
    assert packet['role_manifest'] == base_admission['manifest']
    assert packet['role_audit'] == base_admission['role_audit']
    assert packet['producer']['sha256'] == previous['producer']['sha256'] == full_pilot['frozen_producer']['sha256']
    old_packet = bound(previous['wrapper_spec'])
    for key in ('implementation', 'cache_facade', 'cache_verifier', 'source_store_implementation',
                'producer', 'projection_search_implementation'):
        assert packet[key] == old_packet[key]

    # Retained tests exercised actual producer interception and failure cleanup.
    test = bound(previous['integration_test_job'])
    correction = bound(previous['correction_attestation'])
    assert correction['status'] == 'passed'
    assert test['status'] == 'complete' and test['returncode'] == 0
    test_spec = read(Path(previous['integration_test_job']['path']).with_name('spec.json'))
    assert test['spec_sha256'] == hashlib.sha256(json.dumps(test_spec, sort_keys=True).encode()).hexdigest()
    suite = ET.parse(test['expected_outputs'][0]).getroot().find('testsuite')
    assert int(suite.attrib['tests']) == 6
    assert all(int(suite.attrib.get(k, 0)) == 0 for k in ('errors', 'failures', 'skipped'))
    repo = Path(__file__).resolve().parents[2]
    deps = {
        'experiments/benchmark_20261019/tests/test_verified_read_cache_v2.py':
            '363189eb7ddd6cd8db38afc05eded671c4593b03533c9d1ec27cf950dfd2d8be',
        'experiments/benchmark_20261019/native_fit.py':
            '3c6f66ce30f4954e8eac3f1e08fb7024a537e76bd59550491e1149e219d8c99a'}
    for key in ('implementation', 'producer'):
        record = packet[key]
        deps[str(Path(record['path']).relative_to(repo))] = record['sha256']
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(test[key]['path'])
        assert hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest() == test[key]['identity_sha256']
        for relative, digest in deps.items():
            assert snapshot['files'][relative] == sha(repo / relative) == sha(root / 'code/objects' / digest) == digest

    # Execute the real consumer validation, including exact role/source IDs.
    producer, _, spec, source_store, source, verified, _ = wrapper.verify_packet(request['wrapper']['path'], packet)
    assert producer is projection_search
    assert verified['manifest']['dataset_id'] == 'monet-dino-full'
    assert spec['roles']['train']['rows'] == 2_000_000
    assert source['shape'] == [103816750, 1536] and source['dtype'] == '<f2'
    assert Path(source_store.__file__).resolve() == Path(packet['source_store_implementation']['path']).resolve()
    assert packet['cache_roles'] == ['dev_queries', 'ref_heldout', 'proj_4m']
    assert spec['query_roles'] == ['dev_queries', 'ref_heldout', 'projection']
    for alias, role, count in [('dev_queries', 'dev_queries', 4096),
                               ('ref_heldout', 'ref_heldout', 1_000_000),
                               ('projection', 'proj_4m', 4_000_000)]:
        assert spec['roles'][alias]['manifest_role'] == role
        assert spec['roles'][alias]['rows'] == verified['role_bindings'][role]['requested_rows'] == count
    assert job['argv'] == ['/data/latent-basemap/cuml-env/bin/python', '-m',
                           'experiments.benchmark_20261019.verified_read_cache_v2', request['wrapper']['path']]
    assert tuple(job[k] for k in ('threads', 'memory_gib', 'disk_gib', 'seconds', 'gpu', 'is_fit')) == (4, 16, 4, 1800, True, False)
    assert not job.get('env') and job['environment_role'] == 'graph'
    output_dir = Path(spec['output_dir'])
    assert packet['receipt_path'] == str(output_dir / 'wrapper_receipt.json')
    assert job['expected_outputs'] == [str(output_dir / 'search_receipt.json'), packet['receipt_path']]
    assert not output_dir.exists()
    result = {'schema': 'manager-full-dino2m-cache-consumer-admission-v1',
              'status': 'admitted', 'failures': [], 'request': binding(request_path),
              'reviewer': binding(__file__), 'wrapper': request['wrapper'], 'job': request['job'],
              'base_admission': request['base_admission'], 'cache_admission': request['cache_admission'],
              'accepted_v2_wrapper_review': request['accepted_v2_wrapper_review'],
              'accepted_full_pilot_facade_review': request['accepted_full_pilot_facade_review'],
              'retained_integration_tests': previous['integration_test_job'],
              'integration_test_count': 6, 'public_cache_rows': 5_004_096,
              'actual_consumer_verifier_passed': True, 'source_search_launched': False,
              'test_role_values_read': False,
              'scope': 'Public cache consumer admission only. Completed source search needs its frozen exact quality gate and execution review.'}
    write(output, result)
    return {'status': result['status'], 'output': binding(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'request', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.root, args.request, args.output)))
