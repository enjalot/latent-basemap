"""Shared training-disjoint reference intersection for the strong comparison."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, C, OA, guard, read, write, sha, now
from gpu import Lease
from source_search import source_truth


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'openalex-incumbent-intent-v2.json')
    write(out/'intent.json', intent)
    folder = out/'openalex'
    folder.mkdir()
    original = H/'evaluation-panels-v1/openalex'
    receipt = read(original/'complete.json')
    for filename, digest in receipt['files'].items():
        guard()
        assert sha(original/filename) == digest
    anchor_path = C/'support4m-graph-v1/anchor_store_rows.u32.npy'
    assert sha(anchor_path) == intent['anchor_rows_sha256']
    anchors = np.load(anchor_path)
    qualified = np.load(OA/'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')
    np.testing.assert_array_equal(anchors, qualified[:4000000])
    rows = np.load(original/'reference-rows.u32.npy')
    overlap = np.isin(rows, anchors)
    positions = np.flatnonzero(~overlap).astype(np.int32)
    assert int(overlap.sum()) == 44362 and len(positions) == 217782
    queryrows = np.load(original/'query-rows.u32.npy')
    trainrows = np.load(H/'training-panels-v1/openalex/source-rows.u32.npy')
    assert not np.intersect1d(np.r_[rows[positions], queryrows], np.r_[anchors, trainrows]).size
    assert not np.any((queryrows >= 255000) & (queryrows < 260000))
    for filename in receipt['files']:
        if not filename.endswith('.npy'):
            continue
        if filename.startswith('reference-'):
            np.save(folder/filename, np.load(original/filename, mmap_mode='r')[positions])
        elif filename.startswith('query-'):
            os.link(original/filename, folder/filename)
    np.save(folder/'original-reference-positions.i32.npy', positions)
    np.save(folder/'excluded-original-reference-positions.i32.npy', np.flatnonzero(overlap).astype(np.int32))
    reference = np.load(folder/'reference-vectors.f32.npy')
    query = np.load(folder/'query-vectors.f32.npy')
    assert not np.intersect1d(np.load(folder/'reference-vector-digest.v16.npy'), np.load(folder/'query-vector-digest.v16.npy')).size
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with Lease('hierarchy-transfer-openalex-common-disjoint-truth') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        ids, weights, indptr, qualification = source_truth(reference, query, lease)
    for filename, value in [('truth-indices.i32.npy', ids), ('truth-weights.f64.npy', weights), ('truth-indptr.i64.npy', indptr)]:
        np.save(folder/filename, value)
    record = {'status': 'complete', 'utc': now(), 'name': 'openalex', 'references': len(reference), 'queries': len(query),
              'removed_training_support_references': int(overlap.sum()), 'original_role_receipt_sha256': sha(original/'complete.json'),
              'anchor_rows_sha256': sha(anchor_path), 'anchors_equal_qualified4Mprefix': True,
              'current_and_retained_training_disjoint': True, 'query_clone_disjoint': True,
              'truth_qualification': qualification, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'scope': 'Current2048developmentqueries unchanged; common217782referenceintersection excludes retained4M/native2M andcurrent262Ktraining. '
                       'Originalsource15truth recomputed, not sliced from262Ktruth. No newmapquality opened.'}
    write(folder/'complete.json', record)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'role_receipt_sha256': sha(folder/'complete.json'), 'references': len(reference), 'queries': len(query)})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
