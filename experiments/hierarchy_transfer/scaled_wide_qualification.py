"""Replay actual larger-hierarchy routes before additional-reference admission."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from scaled_math import ALLOCATIONS, route_majority, fixture
from wide_context_math import bound, OLD, NREF, NQ


def run():
    start = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'scaled-wide-evaluation-intent-v1.json')
    write(out/'intent.json', intent)
    pure = fixture()
    records = []
    for name in intent['panels']:
        global_source, narrow = H/'wide-source-v2'/name, H/'large-source-search-v1'/name
        gr, nr = read(global_source/'complete.json'), read(narrow/'complete.json')
        assert gr['support_qualification']['large']['original_support_neighbors_receipt_sha256'] == sha(narrow/'complete.json')
        nn = bound(global_source, 'large-nearest.i32.npy', gr, mmap=True)
        cosine = bound(global_source, 'large-cosine.f64.npy', gr, mmap=True)
        oldnn = bound(narrow, 'nearest-support.i32.npy', nr, mmap=True)
        oldcos = bound(narrow, 'support-cosine.f64.npy', nr, mmap=True)
        assert nn.shape == cosine.shape == (NREF+NQ, 30)
        np.testing.assert_array_equal(nn[:OLD], oldnn[:OLD])
        np.testing.assert_array_equal(nn[NREF:], oldnn[OLD:])
        np.testing.assert_array_equal(cosine[:OLD], oldcos[:OLD])
        np.testing.assert_array_equal(cosine[NREF:], oldcos[OLD:])
        roles, training = H/'wide-roles-v2'/name, H/'training-panels-v1'/name
        rr, tr = read(roles/'complete.json'), read(training/'complete.json')
        assert gr['extra_role_receipt_sha256'] == sha(roles/'complete.json')
        assert gr['training_receipt_sha256'] == rr['training_receipt_sha256'] == sha(training/'complete.json')
        assert gr['original_role_receipt_sha256'] == rr['original_role_receipt_sha256'] == nr['role_receipt_sha256']
        assert tr['rows'] == OLD and tr['dim'] > 0
        extra = bound(roles, 'extra-vectors.f32.npy', rr, mmap=True)
        assert extra.shape == (NREF-OLD, tr['dim']) and extra.dtype == np.float32
        for d in intent['dimensions']:
            guard()
            key = f'{name}-{d}d'
            parent, old = H/'scaled-parents-v1'/key, H/'scaled-local-source-v1'/key
            pr, oldr = read(parent/'complete.json'), read(old/'complete.json')
            assert oldr['parent_receipt_sha256'] == sha(parent/'complete.json')
            assert oldr['source_receipt_sha256'] == sha(narrow/'complete.json')
            assert oldr['training_receipt_sha256'] == gr['training_receipt_sha256']
            assert oldr['role_receipt_sha256'] == gr['original_role_receipt_sha256']
            allocations = []
            for allocation in ALLOCATIONS:
                windows, source = parent/allocation, old/allocation
                wr, sr = read(windows/'complete.json'), read(source/'complete.json')
                assert pr['window_receipts'][allocation] == sr['window_receipt_sha256'] == sha(windows/'complete.json')
                assert oldr['allocation_receipts'][allocation] == sha(source/'complete.json')
                owner = bound(windows, 'owner.i16.npy', wr)
                route, majority = route_majority(owner, nn)
                oldroute = bound(source, 'route.u8.npy', sr)
                oldmajority = bound(source, 'majority-fraction.f64.npy', sr)
                for full, prefix in [(route, oldroute), (majority, oldmajority)]:
                    np.testing.assert_array_equal(full[:OLD], prefix[:OLD])
                    np.testing.assert_array_equal(full[NREF:], prefix[OLD:])
                checked = []
                for w in range(16):
                    ids = bound(windows, f'window{w:02d}-ids.i32.npy', wr)
                    assert ids.shape == (24576,) and len(np.unique(ids)) == 24576
                    root = source/f'w{w:02d}'
                    r = read(root/'complete.json')
                    assert r == sr['windows'][w]
                    assert r['window_ids_sha256'] == sha(windows/f'window{w:02d}-ids.i32.npy')
                    positions = bound(root, 'assigned-positions.i32.npy', r)
                    np.testing.assert_array_equal(positions, np.flatnonzero(oldroute == w))
                    neighbors = bound(root, 'nearest.i32.npy', r, mmap=True)
                    scores = bound(root, 'support-cosine.f64.npy', r, mmap=True)
                    assert neighbors.shape == scores.shape == (len(positions), 30)
                    assert neighbors.min() >= 0 and neighbors.max() < 24576 and np.isfinite(scores).all()
                    checked.append({'window': w, 'old_assigned_rows': len(positions),
                                    'new_assigned_references': int(np.sum(route[OLD:NREF] == w)),
                                    'window_and_old_neighbor_lineage_valid': True})
                assert sum(x['new_assigned_references'] for x in checked) == NREF-OLD
                allocations.append({'allocation': allocation, 'windows': checked,
                                    'prefix_and_query_routes_and_majority_bitexact': True})
            records.append({'name': name, 'dimension': d, 'allocations': allocations,
                            'old_global_NN30_and_cosines_bitexact': True})
            write(out/'progress.json', {'status': 'scaled_wide_input_qualification', 'utc': now(),
                                       'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'pure_fixtures': pure, 'actual_cases': records, 'actual_allocations': 16, 'actual_windows': 256,
          'new_map_quality_scored': False,
          'runtime_gates_remaining': 'New neighbor exhaustive CPU witnesses, original placement and score replay, actual new placement serial/batch/public parity, first-case timing, RSS and artifact caps.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
