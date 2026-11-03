"""Independently rehash every cached raw row against original source identities."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'receipt', 'job', 'admission', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    receipt, job, admission = map(read, (a.receipt, a.job, a.admission))
    assert receipt['status'] == job['status'] == 'complete' and job['returncode'] == 0
    assert admission['status'] == 'admitted'
    js = read(admission['job']['path'])
    assert binding(admission['job']['path']) == admission['job']
    assert read(a.root/'jobs'/job['id']/'spec.json') == js
    assert job['spec_sha256'] == hashlib.sha256(json.dumps(js, sort_keys=True).encode()).hexdigest()
    assert str(a.receipt) in job['expected_outputs']
    manifest = read(receipt['role_manifest']['path'])
    audit = read(receipt['role_audit']['path'])
    for key in ('role_manifest', 'role_audit', 'implementation'):
        v = receipt[key]
        assert sha(v['path']) == v['sha256'] == admission['input_bindings'][key]['sha256']
    assert audit['status'] == 'passed' and audit['manifest_sha256'] == sha(receipt['role_manifest']['path'])
    assert receipt['test_role_values_read'] is False
    before = read(job['source_snapshot_before']['path'])['files']
    after = read(job['source_snapshot_after']['path'])['files']
    repo = Path(__file__).resolve().parents[2]
    code = {}
    for name in ('stage_public_source_roles', 'projection_search', 'source_store', 'schema'):
        path = repo/'experiments/benchmark_20261019'/(name+'.py')
        rel = str(path.relative_to(repo))
        assert before[rel] == after[rel] == sha(path)
        code[str(path)] = sha(path)
    digest_identity = receipt['source_row_digest_identity']
    expected = manifest['identity_audit']['exact_vector_digests']
    assert digest_identity['path'] == expected['path']
    assert sha(expected['path']) == digest_identity['sha256'] == expected['sha256']
    digests = np.load(expected['path'], mmap_mode='r', allow_pickle=False)
    assert digests.dtype == np.dtype('V16') and digests.shape == (manifest['source']['shape'][0],)
    assert set(receipt['roles']) == set(admission['input_bindings']['roles'])
    checked = []
    all_rows = []
    for role, value in receipt['roles'].items():
        count = manifest['role_sizes'][role]
        assert value['rows'] == count and value['shape'] == [count, 1536]
        for prefix, key, hashes in [('role_selector', 'role_arrays', 'role_array_sha256'),
                                    ('stable_ids', 'role_id_arrays', 'role_id_sha256')]:
            path = Path(manifest[key][role])
            if not path.is_absolute():
                path = Path(receipt['role_manifest']['path']).parent/path
            assert Path(value[prefix+'_path']).resolve() == path.resolve()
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
        assert saved.dtype == np.dtype('V16') and vectors.dtype == np.dtype('<f2')
        assert vectors.shape == (count, 1536)
        assert hashlib.sha256(saved.tobytes()).hexdigest() == value['source_row_digest_content_sha256']
        for lo in range(0, count, 4096):
            hi = min(count, lo+4096)
            block = vectors[lo:hi]
            original = digests[rows[lo:hi]]
            assert original.tobytes() == saved[lo:hi].tobytes()
            for i, row in enumerate(block):
                observed = hashlib.blake2b(memoryview(row).cast('B'), digest_size=16).digest()
                assert observed == bytes(original[i]), (role, lo+i)
            del block
            vectors._mmap.madvise(mmap.MADV_DONTNEED)
        all_rows.append(rows)
        checked.append({'role': role, 'rows': count, 'cached_vectors': binding(value['vectors_path']),
                        'all_raw_row_blake2b_digests_equal_original_source': True,
                        'stored_role_digests_equal_original_selected_rows': True})
    ordered = np.sort(np.concatenate(all_rows), kind='stable')
    assert not np.any(ordered[1:] == ordered[:-1])
    assert hashlib.sha256(ordered.tobytes()).hexdigest() == receipt['joint_read']['global_source_rows_sha256']
    assert len(ordered) == receipt['joint_read']['row_digest_matches'] == admission['selected_rows']
    q = receipt['normalization_qualification']
    assert q['status'] == 'passed' and q['batch_rows'] == 128
    for key, count in [('all_gathered_rows', len(ordered)), ('public_dev_queries', 4096)]:
        assert q[key]['passed'] and q[key]['rows'] == count
        assert q[key]['source_normalized_sha256'] == q[key]['staged_normalized_sha256']
    assert sha(q['source_code_path']) == q['source_code_sha256']
    write(a.output, {'schema': 'benchmark-manager-public-source-cache-review-v1',
                     'status': 'passed', 'failures': [], 'stage_receipt': binding(a.receipt),
                     'job': binding(a.job), 'admission': binding(a.admission), 'roles': checked,
                     'rows_independently_rehashed': len(ordered), 'unchanged_execution_code': code,
                     'normalization_qualification': q, 'reviewer': binding(__file__),
                     'test_role_values_read': False,
                     'scope': 'Every raw cached row independently matches its original source digest and role position; search requires separate same-index qualification.'})
    print(binding(a.output))


if __name__ == '__main__':
    main()
