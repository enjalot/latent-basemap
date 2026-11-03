"""Admit an exact public read-cache wrapper using retained integration evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .publish_first_test_gate import binding, read, sha, write


def review(root, job_path, test_job_path, correction_path, output):
    from . import projection_search, source_store, verified_read_cache_v2 as wrapper
    assert not output.exists()
    repo = Path(__file__).resolve().parents[2]
    job = read(job_path)
    packet_path = Path(job['argv'][-1]); packet = read(packet_path)
    assert job['argv'] == ['/data/latent-basemap/cuml-env/bin/python', '-m',
                           'experiments.benchmark_20261019.verified_read_cache_v2', str(packet_path)]
    assert (job['threads'], job['memory_gib'], job['disk_gib'], job['seconds'], job['gpu'], job['is_fit']) == (4, 12, 2, 900, True, False)
    assert not job.get('env')
    for item in job['inputs'].values():
        assert binding(item['path']) == item
    expected = {
        'implementation': '8c43cf8101363e2a3c6f6d2f360d14b471ec8ceb1175c2216396be9b1f4e06fd',
        'cache_facade': '17b8b77b77b574ac68a00cc6903e8daa41fdc97ed24314faa39b426b85844cac',
        'cache_verifier': '8ca35ce7ffcc9d9824991aac9abd1707ce0d80b9d3a8c6a8788c614709cd446a',
        'producer': 'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa',
        'source_store_implementation': '798c49eee512340a25e81c23676a60be2cff1c1eaf2ff2994552a4a17068a295',
    }
    codes = {}
    for key, digest in expected.items():
        assert sha(packet[key]['path']) == packet[key]['sha256'] == digest
        codes[packet[key]['path']] = digest
    test_source = repo/'experiments/benchmark_20261019/tests/test_verified_read_cache_v2.py'
    assert sha(test_source) == '363189eb7ddd6cd8db38afc05eded671c4593b03533c9d1ec27cf950dfd2d8be'
    codes[str(test_source)] = sha(test_source)
    codes[str(repo/'experiments/benchmark_20261019/native_fit.py')] = '3c6f66ce30f4954e8eac3f1e08fb7024a537e76bd59550491e1149e219d8c99a'
    tests = read(test_job_path); test_spec = read(test_job_path.parent/'spec.json')
    assert tests['status'] == 'complete' and tests['returncode'] == 0 and test_spec['gpu'] is False
    assert tests['spec_sha256'] == hashlib.sha256(json.dumps(test_spec, sort_keys=True).encode()).hexdigest()
    assert test_spec['env'] == {'LATENT_MINILM_PUBLIC_CACHE_REVIEW': packet['cache']['manager_review_path']}
    assert test_spec['argv'][3] == str(test_source.relative_to(repo))
    suite = ET.parse(tests['expected_outputs'][0]).getroot().find('testsuite')
    assert int(suite.attrib['tests']) == 6
    assert all(int(suite.attrib.get(k, 0)) == 0 for k in ('errors', 'failures', 'skipped'))
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(tests[key]['path'])
        assert hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest() == tests[key]['identity_sha256']
        for path, digest in codes.items():
            assert snapshot['files'][str(Path(path).relative_to(repo))] == sha(path) == digest
            assert sha(root/'code/objects'/digest) == digest
    # A message reported an older test hash. The executed spec and immutable
    # snapshots agree on the actual test bytes, independently checked above.
    mismatches = {key: {'declared': value, 'actual': binding(value['path'])}
                  for key, value in test_spec['inputs'].items() if binding(value['path']) != value}
    assert not mismatches
    correction = read(correction_path)
    assert correction['status'] == 'passed'
    producer, producer_path, spec, _, source_spec, verified, _ = wrapper.verify_packet(packet_path, packet)
    assert producer is projection_search
    assert verified['manifest']['dataset_id'] == 'minilm-mix'
    assert spec['roles']['train']['rows'] == 524288
    assert verified['role_bindings']['proj_1m']['cache_role'] == 'proj_4m'
    assert verified['role_bindings']['proj_1m']['requested_rows'] == 1048576
    base = packet['producer_spec']
    admission_path = root/'reports/minilm-mix-v5-512k-public-source-search-manager-admission-v1.json'
    admission = read(admission_path)
    assert admission['status'] == 'admitted' and not admission['failures']
    assert admission['config'] == {'path': base['derived_from_path'], 'sha256': base['derived_from_sha256']}
    out = Path(spec['output_dir'])
    assert out.is_relative_to(root) and not out.exists()
    assert Path(packet['receipt_path']) == out/'wrapper_receipt.json'
    outputs = {out/'search_receipt.json', out/'wrapper_receipt.json', out/'reference_read_order.npy'}
    for role in ('dev_queries', 'ref_heldout', 'projection'):
        outputs.update(out/(role+'.'+suffix+'.npy') for suffix in
                       ('nearest_indices', 'cosine_similarities', 'audit_query_rows', 'read_order'))
    assert {Path(p) for p in job['expected_outputs']} == outputs
    manifest_path = Path(packet['role_manifest']['path']); manifest = verified['manifest']
    witness = []
    raw = source_store.open_verified_store(source_spec)
    cache = wrapper._cache_facade.VerifiedRoleReadCache(shape=raw.shape, dtype=raw.dtype,
        identity=raw.identity, role_bindings=verified['role_bindings'])
    rng = np.random.default_rng(20261020)
    try:
        for role in ('dev_queries', 'ref_heldout', 'proj_1m'):
            rows = np.load(manifest_path.parent/manifest['role_arrays'][role], mmap_mode='r', allow_pickle=False)
            positions = np.unique(np.r_[0, len(rows)-1, rng.choice(len(rows), 64, replace=False)])
            requested = np.r_[rows[positions][::-1], rows[positions[:5]]]
            a, b = raw.read_rows(requested), cache.read_rows(requested)
            assert a.dtype == b.dtype == np.dtype('<f4') and a.tobytes() == b.tobytes()
            order = np.argsort(requested, kind='stable')
            an = projection_search._read_block(raw, requested, 0, len(requested), order=order)
            bn = projection_search._read_block(cache, requested, 0, len(requested), order=order)
            assert an.dtype == bn.dtype == np.float32 and an.tobytes() == bn.tobytes()
            witness.append({'role': role, 'rows': len(requested),
                            'selectors_sha256': hashlib.sha256(requested.tobytes()).hexdigest(),
                            'raw_sha256': hashlib.sha256(a.tobytes()).hexdigest(),
                            'normalized_sha256': hashlib.sha256(an.tobytes()).hexdigest()})
            rows._mmap.close(); raw.release(); cache.release()
    finally:
        raw.close(); cache.close()
    result = {'schema': 'benchmark-manager-verified-read-cache-admission-v2',
              'status': 'admitted', 'failures': [], 'job': binding(job_path),
              'packet': binding(packet_path), 'producer_spec': binding(producer_path),
              'original_search_admission': binding(admission_path),
              'integration_test_job': binding(test_job_path), 'integration_test_count': 6,
              'retained_test_dependencies': codes, 'test_spec_declared_input_correction': mismatches,
              'correction_attestation': binding(correction_path),
              'raw_and_normalized_byte_witnesses': witness,
              'cache_review': binding(packet['cache']['manager_review_path']),
              'reviewer': binding(__file__), 'test_role_values_read': False,
              'scope': 'Exact original FP32 row reads and verified prefix alias. Frozen producer owns all numerical operations. Six retained tests include actual producer audit/interception and 12 public row witnesses; root adds independent byte/normalization witnesses. No ANN determinism claim.'}
    write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'job', 'test-job', 'correction', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    result = review(a.root, a.job, a.test_job, a.correction, a.output)
    print(json.dumps({'status': result['status'], 'witnesses': len(result['raw_and_normalized_byte_witnesses'])}))
