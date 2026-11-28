"""Independently rehash every MiniLM cache row against original V16 identities."""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write


def review(root, receipt_path, job_path, admission_path, output):
    assert not output.exists()
    receipt, job, admission = map(read, (receipt_path, job_path, admission_path))
    assert receipt['schema'] == 'benchmark-minilm-public-source-role-stage-v1'
    assert receipt['status'] == job['status'] == 'complete' and job['returncode'] == 0
    assert admission['status'] == 'admitted' and not admission['failures']
    assert binding(admission['job']['path']) == admission['job']
    assert binding(admission['stage_spec']['path']) == admission['stage_spec']
    js, spec = read(admission['job']['path']), read(admission['stage_spec']['path'])
    assert receipt['spec'] == admission['stage_spec']
    assert read(root / 'jobs' / job['id'] / 'spec.json') == js
    assert job['spec_sha256'] == hashlib.sha256(json.dumps(js, sort_keys=True).encode()).hexdigest()
    assert str(receipt_path) in job['expected_outputs'] == js['expected_outputs']
    assert js['gpu'] is False and js['threads'] == 4 and js['memory_gib'] == 8
    assert job['wall_seconds'] <= js['seconds'] and job['peak_sampled_rss_bytes'] <= 8 * 1024**3
    manifest_path = Path(receipt['role_manifest']['path'])
    manifest = read(manifest_path)
    audit = read(receipt['role_audit']['path'])
    for key, expected in [('role_manifest', admission['actual_metadata_preflight']['role_manifest']),
                          ('role_audit', admission['actual_metadata_preflight']['role_audit']),
                          ('implementation', admission['actual_metadata_preflight']['implementation'])]:
        value = receipt[key]
        assert sha(value['path']) == value['sha256'] == expected['sha256']
        assert Path(value['path']).resolve() == Path(expected['path']).resolve()
    assert manifest['dataset_id'] == receipt['dataset_id'] == 'minilm-mix'
    assert audit['status'] == 'passed' and not audit['failures']
    assert audit['manifest_sha256'] == sha(manifest_path)
    assert receipt['role_manifest']['manifest_id'] == manifest['manifest_id']
    assert receipt['test_role_values_read'] is False
    assert receipt['selection']['test_role_values_read'] is False
    assert set(receipt['roles']) == set(spec['roles']) == {'dev_queries', 'ref_heldout', 'proj_4m'}
    repo = Path(__file__).resolve().parents[2]
    codes = {receipt['implementation']['path']: receipt['implementation']['sha256']}
    assert receipt['numerical_dependencies'] == spec['numerical_dependencies'] == admission['frozen_numerical_dependencies']
    codes.update({v['path']: v['sha256'] for v in receipt['numerical_dependencies'].values()})
    for snapshot_key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(job[snapshot_key]['path'])
        identity = hashlib.sha256(json.dumps(snapshot['files'], sort_keys=True).encode()).hexdigest()
        assert identity == snapshot['identity_sha256'] == job[snapshot_key]['identity_sha256']
        for name, digest in codes.items():
            assert sha(name) == digest == snapshot['files'][str(Path(name).relative_to(repo))]
            assert sha(root / 'code/objects' / digest) == digest
    source = manifest['source']
    assert source['shape'] == [405547778, 384] and np.dtype(source['dtype']) == np.dtype('<f4')
    for key in ('shape', 'dtype', 'vector_manifest_path', 'vector_manifest_sha256', 'vector_receipt_path', 'vector_receipt_sha256'):
        assert receipt['source'][key] == source[key]
    assert sha(source['vector_manifest_path']) == source['vector_manifest_sha256']
    assert sha(source['vector_receipt_path']) == source['vector_receipt_sha256']
    original_receipt = read(source['vector_receipt_path'])
    for shard in original_receipt['sources']:
        stat = Path(shard['path']).stat()
        assert stat.st_size == shard['bytes'] and stat.st_mtime_ns == shard['mtime_ns']
    digest_identity = receipt['source_row_digest_identity']
    identity = manifest['identity_audit']
    expected_path = Path(identity['exact_vector_digests']).resolve()
    expected = next(v for v in identity['sidecars'] if v['name'] == 'exact stored-vector digests')
    assert Path(expected['path']).resolve() == expected_path == Path(digest_identity['path']).resolve()
    assert sha(expected_path) == digest_identity['sha256'] == expected['sha256'] == original_receipt['digests']['sha256']
    assert Path(original_receipt['digests']['path']).resolve() == expected_path
    assert digest_identity['receipt_path'] == source['vector_receipt_path']
    assert digest_identity['receipt_sha256'] == source['vector_receipt_sha256']
    assert digest_identity['identity_audit_receipt_path'] == identity['evidence_path']
    assert sha(identity['evidence_path']) == digest_identity['identity_audit_receipt_sha256'] == identity['evidence_sha256']
    digests = np.load(expected_path, mmap_mode='r', allow_pickle=False)
    assert digests.dtype == np.dtype('V16') and digests.shape == (source['shape'][0],)
    checked, all_rows = [], []
    for role, value in receipt['roles'].items():
        count = manifest['role_sizes'][role]
        assert value['rows'] == count and value['shape'] == [count, 384]
        for prefix, key, hashes in [('role_selector', 'role_arrays', 'role_array_sha256'),
                                    ('stable_ids', 'role_id_arrays', 'role_id_sha256')]:
            path = (manifest_path.parent / manifest[key][role]).resolve()
            assert Path(value[prefix+'_path']).resolve() == path
            assert sha(path) == value[prefix+'_sha256'] == manifest[hashes][role]
        for prefix in ('vectors', 'row_digests'):
            path = Path(value[prefix+'_path'])
            assert path.stat().st_size == value[prefix+'_bytes']
            assert sha(path) == value[prefix+'_sha256']
        rows = np.load(value['role_selector_path'], allow_pickle=False)
        ids = np.load(value['stable_ids_path'], mmap_mode='r', allow_pickle=False)
        vectors = np.load(value['vectors_path'], mmap_mode='r', allow_pickle=False)
        saved = np.load(value['row_digests_path'], mmap_mode='r', allow_pickle=False)
        assert rows.shape == ids.shape == saved.shape == (count,)
        assert saved.dtype == np.dtype('V16') and vectors.dtype == np.dtype('<f4')
        assert vectors.shape == (count, 384)
        assert hashlib.sha256(saved.tobytes()).hexdigest() == value['source_row_digest_content_sha256']
        for lo in range(0, count, 4096):
            hi = min(count, lo + 4096)
            original = digests[rows[lo:hi]]
            assert original.tobytes() == saved[lo:hi].tobytes()
            for i, row in enumerate(vectors[lo:hi]):
                observed = hashlib.blake2b(memoryview(row).cast('B'), digest_size=16).digest()
                assert observed == bytes(original[i]), (role, lo + i)
            vectors._mmap.madvise(mmap.MADV_DONTNEED)
            digests._mmap.madvise(mmap.MADV_DONTNEED)
        all_rows.append(rows)
        checked.append({'role': role, 'rows': count, 'cached_vectors': binding(value['vectors_path']),
                        'all_raw_row_blake2b_digests_equal_original_source': True,
                        'stored_role_digests_equal_original_selected_rows': True})
        for array in (ids, vectors, saved):
            array._mmap.close()
    digests._mmap.close()
    ordered = np.sort(np.concatenate(all_rows), kind='stable')
    assert len(ordered) == 5004096 and not np.any(ordered[1:] == ordered[:-1])
    assert len(ordered) == receipt['selection']['selected_rows'] == receipt['selection']['row_digest_matches']
    assert receipt['output_bytes'] == sum(v['vectors_bytes'] + v['row_digests_bytes'] for v in receipt['roles'].values())
    assert receipt['output_bytes'] <= spec['max_output_bytes']
    q = receipt['normalization_qualification']
    assert q['status'] == 'passed' and q['batch_rows'] == 128
    for key, count in [('all_gathered_rows', len(ordered)), ('public_dev_queries', 4096)]:
        assert q[key]['passed'] is True and q[key]['rows'] == count
        assert q[key]['source_normalized_sha256'] == q[key]['staged_normalized_sha256']
    assert sha(q['source_code_path']) == q['source_code_sha256'] == codes[q['source_code_path']]
    result = {'schema': 'benchmark-manager-public-source-cache-review-v1',
              'status': 'passed', 'failures': [], 'stage_receipt': binding(receipt_path),
              'job': binding(job_path), 'admission': binding(admission_path), 'roles': checked,
              'rows_independently_rehashed': len(ordered), 'unchanged_execution_code': codes,
              'normalization_qualification': q, 'reviewer': binding(__file__),
              'test_role_values_read': False,
              'scope': 'Every original FP32 cached row independently matches its original full-source digest and audited role position. Consumer/search admission is separate.'}
    write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'receipt', 'job', 'admission', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    result = review(a.root, a.receipt, a.job, a.admission, a.output)
    print(json.dumps({'status': result['status'], 'rows': result['rows_independently_rehashed']}))
