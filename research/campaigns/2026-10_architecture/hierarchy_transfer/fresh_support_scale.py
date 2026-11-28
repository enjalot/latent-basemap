"""Rebuild qualified 1M support in RAM for query-only validation search.

This module never opens reserved query vectors. Its standalone qualification
uses fixed old queries, and the validation workflow supplies queries only after
its own opening gate. No normalized support copy is written to disk.
"""
import argparse
import gc
import mmap
import os
from pathlib import Path
import time
import numpy as np

from common import H, guard, now, read, write, sha

N, PREFIX = 1048576, 262144


def stream_memory(spec, rows, progress=None, batch=8192):
    from evaluation_panels import digests
    rows = np.asarray(rows)
    assert rows.ndim == 1 and len(rows) and batch > 0
    shards = spec['shards']
    ends = np.cumsum([s['shape'][0] for s in shards])
    starts = ends-np.asarray([s['shape'][0] for s in shards])
    assert rows.min() >= 0 and rows.max() < ends[-1]
    width = shards[0]['shape'][1]
    assert all(s['shape'][1] == width for s in shards)
    group = np.searchsorted(ends, rows, side='right')
    target = np.empty((len(rows), width), np.float32)
    lengths, hashes = np.empty(len(rows), np.float32), np.empty(len(rows), 'V16')
    done, peak_block = 0, 0
    for k in np.unique(group):
        guard()
        header = shards[k]; path = Path(header['path']); st = path.stat()
        assert (st.st_size, st.st_ino, st.st_mtime_ns) == (header['bytes'], header['inode'], header['mtime_ns'])
        raw = np.memmap(path, mode='r', offset=header['offset'], shape=tuple(header['shape']),
                        dtype=header['dtype'], order='F' if header['fortran'] else 'C')
        positions = np.flatnonzero(group == k)
        for begin in range(0, len(positions), batch):
            guard(); selected = positions[begin:begin+batch]
            block = np.array(raw[rows[selected]-starts[k]], dtype=np.float32, order='C', copy=True)
            raw._mmap.madvise(mmap.MADV_DONTNEED)
            norm = np.linalg.norm(block, axis=1, keepdims=True)
            assert np.isfinite(block).all() and np.all(norm > 0)
            lengths[selected] = norm[:, 0]
            block /= norm
            hashes[selected] = digests(block)
            target[selected] = block
            peak_block = max(peak_block, int(block.nbytes+norm.nbytes))
            done += len(selected)
            if progress: progress(done, len(rows))
        del raw
    assert done == len(rows)
    return target, group.astype(np.uint16), hashes, np.quantile(lengths, [0, .01, .5, .99, 1]).tolist(), {
        'rows': done, 'batch_rows': batch, 'support_RAM_bytes': target.nbytes,
        'largest_normalization_block_bytes': peak_block,
        'input_mapped_pages_evicted_each_batch': True, 'support_vector_disk_bytes': 0,
        'normalization': 'Source castFP32, contiguous row normFP32, row division; same bounded_gather.stream arithmetic.'}


def fixture(folder):
    from bounded_gather import fixture as disk_fixture
    from training_panels import gather
    from evaluation_panels import digests
    folder = Path(folder)
    original = disk_fixture(folder)
    shards = []
    for path in sorted(folder.glob('source-*.npy')):
        with path.open('rb') as f:
            assert np.lib.format.read_magic(f) == (1, 0)
            shape, order, dtype = np.lib.format.read_array_header_1_0(f); offset = f.tell()
        st = path.stat()
        shards.append({'path': str(path), 'shape': list(shape), 'dtype': str(dtype), 'fortran': order,
            'offset': offset, 'bytes': st.st_size, 'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns})
    rows = np.random.default_rng(202610190100).integers(0, sum(s['shape'][0] for s in shards), 217, dtype=np.uint32)
    expected, labels, norms = gather({'shards': shards}, rows)
    checks = []
    for batch in [1, 17, 8192]:
        actual, observed, hashes, observed_norms, record = stream_memory({'shards': shards}, rows, batch=batch)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(observed, labels)
        np.testing.assert_array_equal(hashes, digests(expected))
        np.testing.assert_array_equal(observed_norms, norms)
        checks.append(record)
    return {'status': 'passed', 'original_disk_stream_fixture': original,
            'RAM_vector_shard_digest_and_norm_parity_bit_exact': True, 'batch_checks': checks}


def array(w, root, filename):
    root = Path(root); receipt = read(root/'complete.json')
    assert receipt['status'] == 'complete'
    w.bind(root/'complete.json')
    w.bind(root/filename, receipt['files'][filename])
    return np.load(root/filename, mmap_mode='r')


def rehydrate(w, name, folder):
    from million_support_pipeline_math import exclusion_check
    role = H/'million-support-roles-v1'/name
    source = H/'million-support-source-v2'/name
    receipt = read(role/'complete.json'); source_receipt = read(source/'complete.json')
    assert receipt['rows'] == N and receipt['nested_prefix_rows'] == PREFIX
    assert receipt['normalized_vectors_retained'] is False
    assert source_receipt['role_receipt_sha256'] == w.bind(role/'complete.json')
    w.bind(source/'complete.json')
    for path, digest in receipt['bindings'].items(): w.bind(path, digest)
    exclusions = exclusion_check(name)
    for path, digest in exclusions['bindings'].items(): w.bind(path, digest)
    rows = array(w, role, 'source-rows.u32.npy')
    expected = array(w, role, 'vector-digest.v16.npy')
    expected_shard = array(w, role, 'source-shard.u16.npy')
    def progress(done, total):
        write(folder/'rehydration-progress.json', {'status': 'rehydrating_support_in_RAM', 'utc': now(),
            'name': name, 'rows': done, 'total': total})
    vectors, shards, hashes, norms, streaming = stream_memory(receipt['source'], rows, progress)
    assert vectors.shape == (N, receipt['dimension'])
    np.testing.assert_array_equal(hashes, expected)
    np.testing.assert_array_equal(shards, expected_shard)
    # The source receipt describes the final1M support, unlike the role-draw
    # receipt's larger rejection-buffer norm distribution.
    np.testing.assert_array_equal(norms, source_receipt['raw_norm_quantiles'])
    old = array(w, H/'training-panels-v1'/name, 'vectors.f32.npy')
    for begin in range(0, PREFIX, 8192):
        guard(); np.testing.assert_array_equal(vectors[begin:begin+8192], old[begin:begin+8192])
        old._mmap.madvise(mmap.MADV_DONTNEED)
    result = {'status': 'passed', 'utc': now(), 'training_rows': N,
        'all_vector_digests_bit_exact': True, 'all_source_shards_bit_exact': True,
        'all_original262K_vectors_bit_exact': True, 'all_final_support_raw_norm_quantiles_bit_exact': True,
        'role_receipt_sha256': w.bind(role/'complete.json'),
        'source_receipt_sha256': w.bind(source/'complete.json'),
        'exclusion_check': exclusions, 'streaming': streaming,
        'reserved_query_vectors_or_quality_opened': False}
    write(folder/'rehydration.json', result)
    return vectors, result


def neighbors(w, name, queries, positions, mode, folder, lease):
    from million_support_math import CandidateSearch
    folder = Path(folder); tick = time.monotonic()
    assert mode in ['development_canary', 'fresh']
    vectors, reconstruction = rehydrate(w, name, folder)
    search = CandidateSearch(vectors, lease)
    del vectors; gc.collect()
    try:
        nearest, cosine, qualification = search.search([queries], 30, folder, 'validation_million_NN30')
    finally:
        search.close()
    if mode == 'development_canary':
        source = H/'million-support-source-v2'/name
        np.testing.assert_array_equal(nearest, array(w, source, 'nearest-support.i32.npy')[N+positions])
        np.testing.assert_array_equal(cosine, array(w, source, 'support-cosine.f64.npy')[N+positions])
    return nearest, cosine, {**qualification, 'support_rehydration_sha256': sha(folder/'rehydration.json'),
        'support_vector_disk_bytes': 0, 'whole_query_offset_in_original_search': N,
        'all_training_digests_and_original_prefix_replayed': True,
        'development_NN30_and_cosine_bit_exact': mode == 'development_canary',
        'rehydration_and_search_seconds': time.monotonic()-tick}


def run(intent_name):
    import torch
    from threadpoolctl import threadpool_limits
    from fresh_validation_catalog import Catalog
    from fresh_validation_math import REGISTRY_SHA
    from gpu import Lease
    out = Path(os.environ['TRANSFER_OUT']); tick = time.monotonic(); w = Catalog()
    intent = read(H/intent_name); w.bind(H/intent_name); write(out/'intent.json', intent)
    assert intent['mode'] == 'development_canary'
    assert intent['panels'] == ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']
    w.bind(H/'validation-reserved-role-registry-v1.json', REGISTRY_SHA)
    assert w.completed('million-support-source-v2')
    positions = np.asarray(intent['development_query_positions'], np.int32)
    assert len(positions) >= 16 and len(np.unique(positions)) == len(positions)
    assert np.all((positions >= 0) & (positions < 2048))
    fixture_result = fixture(out/'fixtures'); write(out/'fixtures.json', fixture_result)
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with threadpool_limits(limits=2), Lease('hierarchy-transfer-validation-scale-search-canary') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in intent['panels']:
            guard(); folder = out/name; folder.mkdir()
            queries = np.array(array(w, H/'evaluation-panels-v1'/name, 'query-vectors.f32.npy')[positions])
            nn, cos, check = neighbors(w, name, queries, positions, 'development_canary', folder, lease)
            np.save(folder/'nearest.i32.npy', nn); np.save(folder/'cosine.f64.npy', cos)
            result = {'status': 'complete', 'utc': now(), 'name': name, 'queries': len(positions),
                'qualification': check, 'seconds': check['rehydration_and_search_seconds'],
                'files': {p.name: sha(p) for p in folder.iterdir() if p.suffix in ['.npy', '.json']}}
            write(folder/'complete.json', result)
            records.append({'name': name, 'receipt_sha256': sha(folder/'complete.json'), 'seconds': result['seconds']})
            if len(records) == 1:
                from scaled_math import timing_gate
                gate = timing_gate(result['seconds'], 6, 1, 6*3600)
                write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
            write(out/'progress.json', {'status': 'old_query_source_replay', 'utc': now(), 'complete': len(records), 'total': 4})
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': 'development_canary',
        'panels': records, 'intent_sha256': w.bind(H/intent_name), 'bindings_sha256': sha(out/'bindings.json'),
        'seconds': time.monotonic()-tick, 'qualified_source_queries': len(records)*len(positions),
        'fresh_vectors_source_truth_or_quality_opened': False, 'new_map_quality_computed': False,
        'support_vector_disk_bytes': 0, 'scope': 'Source-only qualification; eventual recipe coordinates and both reference-population scores still require separate replay.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--intent-name', required=True)
    run(parser.parse_args().intent_name)
