"""Additional reference neighbors for the two fixed 262K hierarchy allocations."""
import mmap
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from gpu import Lease
from wide_source import qualify_normalization
import source_search as kernels
from scaled_math import ALLOCATIONS, timing_gate, route_majority
from wide_context_math import bound, artifact_bytes, OLD, NREF, NQ


def one(name, d, out, lease, parent_stage='scaled-parents-v1',
        original_stage='scaled-local-source-v1', allocation_names=None):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    parent, original = H/parent_stage/key, H/original_stage/key
    pr, oldr = read(parent/'complete.json'), read(original/'complete.json')
    assert oldr['parent_receipt_sha256'] == sha(parent/'complete.json')
    global_source = H/'wide-source-v2'/name
    gr = read(global_source/'complete.json')
    narrow_source = H/'large-source-search-v1'/name
    assert oldr['source_receipt_sha256'] == sha(narrow_source/'complete.json')
    assert gr['support_qualification']['large']['original_support_neighbors_receipt_sha256'] == sha(narrow_source/'complete.json')
    nn = bound(global_source, 'large-nearest.i32.npy', gr, mmap=True)
    oldnn = bound(narrow_source, 'nearest-support.i32.npy', mmap=True)
    np.testing.assert_array_equal(nn[:OLD], oldnn[:OLD])
    np.testing.assert_array_equal(nn[NREF:], oldnn[OLD:])
    roles, training_root = H/'wide-roles-v2'/name, H/'training-panels-v1'/name
    rr = read(roles/'complete.json')
    assert gr['extra_role_receipt_sha256'] == sha(roles/'complete.json')
    assert gr['training_receipt_sha256'] == rr['training_receipt_sha256'] == oldr['training_receipt_sha256'] == sha(training_root/'complete.json')
    assert rr['original_role_receipt_sha256'] == oldr['role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
    vectors = bound(roles, 'extra-vectors.f32.npy', rr, mmap=True)
    training = bound(training_root, 'vectors.f32.npy', mmap=True)
    names = ALLOCATIONS if allocation_names is None else allocation_names
    assert len(names) > 0 and len(names) == len(set(names))
    allocations = {}
    for allocation in names:
        part = folder/allocation
        part.mkdir()
        windows, oldpart = parent/allocation, original/allocation
        wr, opr = read(windows/'complete.json'), read(oldpart/'complete.json')
        assert pr['window_receipts'][allocation] == opr['window_receipt_sha256'] == sha(windows/'complete.json')
        assert oldr['allocation_receipts'][allocation] == sha(oldpart/'complete.json')
        owner = bound(windows, 'owner.i16.npy', wr)
        route, majority = route_majority(owner, nn)
        oldroute = bound(oldpart, 'route.u8.npy', opr)
        np.testing.assert_array_equal(route[:OLD], oldroute[:OLD])
        np.testing.assert_array_equal(route[NREF:], oldroute[OLD:])
        np.save(part/'route.u8.npy', route)
        np.save(part/'majority-fraction.f64.npy', majority)
        records = []
        for w in range(16):
            lease.check()
            start = time.monotonic()
            root = part/f'w{w:02d}'
            root.mkdir()
            ids = bound(windows, f'window{w:02d}-ids.i32.npy', wr)
            assert len(ids) == 24576
            oldwindow = oldpart/f'w{w:02d}'
            oldwr = read(oldwindow/'complete.json')
            assert oldwr == opr['windows'][w]
            assert oldwr['window_ids_sha256'] == sha(windows/f'window{w:02d}-ids.i32.npy')
            np.testing.assert_array_equal(bound(oldwindow, 'assigned-positions.i32.npy', oldwr), np.flatnonzero(oldroute == w))
            positions = np.flatnonzero(route[OLD:NREF] == w).astype(np.int32)+OLD
            if len(positions):
                padded = positions if len(positions) >= 16 else np.resize(positions, 16)
                queries = vectors[padded-OLD]
                vectors._mmap.madvise(mmap.MADV_DONTNEED)
                local = training[ids]
                training._mmap.madvise(mmap.MADV_DONTNEED)
                nearest, cosine, checked = kernels.support_neighbors(local, queries, lease, root)
                assert checked['max_score_error'] <= 1e-12
                nearest, cosine = nearest[:len(positions)], cosine[:len(positions)]
                checked['repeated_real_inputs_for_small_batch'] = len(padded)-len(positions)
                del queries, local
            else:
                nearest, cosine = np.empty((0, 30), np.int32), np.empty((0, 30), np.float64)
                checked = {'no_new_assigned_references': True}
            for filename, array in [('extra-positions.i32.npy', positions), ('nearest.i32.npy', nearest), ('cosine.f64.npy', cosine)]:
                np.save(root/filename, array)
            result = {'status': 'complete', 'utc': now(), 'window': w, 'extra_references': len(positions),
                      'qualification': checked, 'window_ids_sha256': sha(windows/f'window{w:02d}-ids.i32.npy'),
                      'original_window_receipt_sha256': sha(oldwindow/'complete.json'),
                      'files': {p.name: sha(p) for p in root.glob('*.npy')}, 'seconds': time.monotonic()-start}
            write(root/'complete.json', result)
            records.append(result)
            write(out/'progress.json', {'status': 'scaled_wide_neighbors', 'utc': now(), 'case': key,
                                       'allocation': allocation, 'windows_complete': w+1, 'total': 16})
        assert sum(v['extra_references'] for v in records) == NREF-OLD
        write(part/'complete.json', {'status': 'complete', 'utc': now(), 'allocation': allocation,
              'windows': records, 'parent_window_receipt_sha256': sha(windows/'complete.json'),
              'old_source_allocation_receipt_sha256': sha(oldpart/'complete.json'),
              'old_reference_and_query_routes_bitexact': True,
              'files': {p.name: sha(p) for p in part.glob('*.npy')}})
        allocations[allocation] = sha(part/'complete.json')
    assert set(allocations) == set(names)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
              'allocation_receipts': allocations, 'parent_receipt_sha256': sha(parent/'complete.json'),
              'original_source_receipt_sha256': sha(original/'complete.json'),
              'global_source_receipt_sha256': sha(global_source/'complete.json'),
              'wide_role_receipt_sha256': sha(roles/'complete.json'), 'training_receipt_sha256': sha(training_root/'complete.json'),
              'seconds': time.monotonic()-tick, 'no_refits_or_new_roles': True, 'map_quality_scored': False}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'scaled-wide-evaluation-intent-v1.json')
    write(out/'intent.json', intent)
    normalization = qualify_normalization()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jobs = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = []
    with Lease('hierarchy-transfer-scaled-wide-source') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for i, (name, d) in enumerate(jobs):
            records.append(one(name, d, out, lease))
            assert artifact_bytes([out]) <= intent['resources']['extra_artifact_cap_gib']*2**30
            if i == 0:
                dimensions = {n: read(H/'training-panels-v1'/n/'complete.json')['dim'] for n in intent['panels']}
                remaining = sum(dimensions[n] for n, _ in jobs[1:])/dimensions[name]
                write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(),
                    **timing_gate(records[0]['seconds'], remaining, 1, 7200)})
            write(out/'progress.json', {'status': 'scaled_wide_source_cases', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'normalization_qualification': normalization, 'cases': records})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
