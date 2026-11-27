"""Qualified 262K hierarchy window graphs and fixed-role insertion neighbors."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import H, guard, read, write, sha, now
from gpu import Lease
from profiles import nearest
from source_search import support_neighbors
from scaled_math import ALLOCATIONS, bound, timing_gate, route_majority


def one(name, d, out, parent_stage='scaled-parents-v1', allocations=ALLOCATIONS):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    parent = H/parent_stage/key
    parent_receipt = read(parent/'complete.json')
    training = H/'training-panels-v1'/name
    roles = H/'evaluation-panels-v1'/name
    search = H/'large-source-search-v1'/name
    sr = read(search/'complete.json')
    assert sr['role_receipt_sha256'] == sha(roles/'complete.json')
    assert sr['training_receipt_sha256'] == sha(training/'complete.json')
    support = bound(training, 'vectors.f32.npy')
    assert len(support) == 262144
    vectors = np.concatenate([bound(roles, 'reference-vectors.f32.npy'), bound(roles, 'query-vectors.f32.npy')])
    assert len(vectors) == 264192
    global_nn = bound(search, 'nearest-support.i32.npy', sr)
    allocation_receipts = {}
    for allocation in allocations:
        part = folder/allocation
        part.mkdir()
        windows = parent/allocation
        wr = read(windows/'complete.json')
        assert sha(windows/'complete.json') == parent_receipt['window_receipts'][allocation]
        owner = bound(windows, 'owner.i16.npy', wr)
        route, majority = route_majority(owner, global_nn)
        np.save(part/'route.u8.npy', route)
        np.save(part/'majority-fraction.f64.npy', majority)
        records = []
        with Lease('hierarchy-transfer-scaled-local-source') as lease:
            torch.cuda.set_per_process_memory_fraction(.8)
            for w in range(16):
                lease.check()
                start = time.monotonic()
                root = part/f'w{w:02d}'
                root.mkdir()
                ids = bound(windows, f'window{w:02d}-ids.i32.npy', wr)
                assert len(ids) == 24576
                local = support[ids]
                nn, cos, graph_check = nearest(local, 30, lease, root)
                np.save(root/'neighbors.i32.npy', nn)
                np.save(root/'cosine.f64.npy', cos)
                positions = np.flatnonzero(route == w).astype(np.int32)
                if len(positions):
                    # The inherited witness sampler expects at least16 rows.
                    # Padding only repeats real inputs; retained outputs still use the same rule.
                    padded = positions if len(positions) >= 16 else np.resize(positions, 16)
                    pn, pc, placement_check = support_neighbors(local, vectors[padded], lease, root)
                    pn, pc = pn[:len(positions)], pc[:len(positions)]
                    placement_check['repeated_inputs_for_small_batch'] = len(padded)-len(positions)
                else:
                    pn, pc = np.empty((0, 30), np.int32), np.empty((0, 30), np.float64)
                    placement_check = {'no_assigned_inputs': True}
                for filename, array in [('assigned-positions.i32.npy', positions), ('nearest.i32.npy', pn), ('support-cosine.f64.npy', pc)]:
                    np.save(root/filename, array)
                r = {'status': 'complete', 'utc': now(), 'window': w, 'training_rows': len(ids),
                     'assigned_references': int(np.sum(positions < 262144)), 'assigned_queries': int(np.sum(positions >= 262144)),
                     'graph_qualification': graph_check, 'placement_neighbor_qualification': placement_check,
                     'window_ids_sha256': sha(windows/f'window{w:02d}-ids.i32.npy'),
                     'files': {p.name: sha(p) for p in root.glob('*.npy')}, 'seconds': time.monotonic()-start}
                write(root/'complete.json', r)
                records.append(r)
                write(out/'progress.json', {'status': 'scaled_window_source', 'utc': now(), 'case': key,
                                           'allocation': allocation, 'windows_complete': w+1, 'total': 16})
        r = {'status': 'complete', 'utc': now(), 'allocation': allocation, 'windows': records,
             'owner_sha256': sha(windows/'owner.i16.npy'), 'window_receipt_sha256': sha(windows/'complete.json'),
             'files': {p.name: sha(p) for p in part.glob('*.npy')}}
        write(part/'complete.json', r)
        allocation_receipts[allocation] = sha(part/'complete.json')
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
              'embedding_dimension': support.shape[1], 'allocation_receipts': allocation_receipts,
              'training_receipt_sha256': sha(training/'complete.json'), 'role_receipt_sha256': sha(roles/'complete.json'),
              'parent_receipt_sha256': sha(parent/'complete.json'), 'source_receipt_sha256': sha(search/'complete.json'),
              'seconds': time.monotonic()-tick, 'map_quality_scored': False}
    write(folder/'complete.json', result)
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'scaled-hierarchy-allocation-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    first = one(*cases[0], out)
    dimensions = {n: read(H/'scale-profiles-v1'/n/'complete.json')['dimension'] for n in intent['panels']}
    gate = timing_gate(first['seconds'], sum(dimensions[n]/first['embedding_dimension'] for n, _ in cases[1:]), 1, 7200)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    records = [first]
    for n, d in cases[1:]:
        guard()
        records.append(one(n, d, out))
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
                              'first_case_timing_gate': gate, 'seconds': time.monotonic()-tick})


if __name__ == '__main__':
    run()
