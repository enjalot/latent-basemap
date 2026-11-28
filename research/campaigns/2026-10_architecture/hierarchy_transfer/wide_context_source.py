"""Extend the fixed second-view context rule to existing 1M reference roles."""
import mmap
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from gpu import Lease
from context_source import memberships, exact_local_neighbors, coverage
from scaled_math import timing_gate
from wide_context_math import bound, artifact_bytes, OLD, NREF, NQ


def one(name, d, out, lease):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source, parent, original, wideroute = (H/stage/p for stage, p in
        [('wide-source-v2', name), ('parent-maps-v2', key), ('context-source-v1', key), ('wide-zoom-neighbors-v2', key)])
    sr, pr, oldr, wr = [read(p/'complete.json') for p in [source, parent, original, wideroute]]
    assert wr['source_receipt_sha256'] == sha(source/'complete.json')
    assert sha(wideroute/'route.u8.npy') == wr['route_sha256']
    route = np.load(wideroute/'route.u8.npy')
    owner = bound(parent, 'owner.i16.npy', pr)
    nn = bound(source, 'small-nearest.i32.npy', sr, mmap=True)
    prefix_primary, prefix_target, prefix_random = memberships(owner, nn[:OLD], 202610181710)
    np.testing.assert_array_equal(prefix_primary, route[:OLD])
    np.testing.assert_array_equal(prefix_target, bound(original, 'target-route.i16.npy', oldr))
    np.testing.assert_array_equal(prefix_random, bound(original, 'random-route.i16.npy', oldr))
    new_primary, new_target, new_random = memberships(owner, nn[OLD:NREF], 202610182400)
    np.testing.assert_array_equal(new_primary, route[OLD:NREF])
    target = np.r_[prefix_target, new_target]
    random = np.r_[prefix_random, new_random]
    assert len(target) == len(random) == NREF
    assert np.array_equal(target >= 0, random >= 0)
    for filename, value in [('route.u8.npy', route), ('target-route.i16.npy', target), ('random-route.i16.npy', random)]:
        np.save(folder/filename, value)
    roles = H/'wide-roles-v2'/name
    rr = read(roles/'complete.json')
    assert sr['extra_role_receipt_sha256'] == sha(roles/'complete.json')
    assert rr['original_role_receipt_sha256'] == sr['original_role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
    vectors = bound(roles, 'extra-vectors.f32.npy', rr, mmap=True)
    training_root = H/'training-panels-v1'/name
    assert sr['training_receipt_sha256'] == rr['training_receipt_sha256'] == sha(training_root/'complete.json')
    training = bound(training_root, 'vectors.f32.npy', mmap=True)
    windows = []
    for w in range(16):
        lease.check()
        part = folder/f'w{w:02d}'
        part.mkdir()
        positions = np.flatnonzero((new_target == w) | (new_random == w)).astype(np.int32)+OLD
        ids = bound(parent, f'window{w:02d}-ids.i32.npy', pr)
        oldpart = original/f'w{w:02d}'
        assert read(oldpart/'complete.json')['training_window_ids_sha256'] == sha(parent/f'window{w:02d}-ids.i32.npy')
        old_positions = bound(oldpart, 'extra-positions.i32.npy')
        expected_old = np.flatnonzero((prefix_target == w) | (prefix_random == w))
        np.testing.assert_array_equal(old_positions, expected_old)
        assert len(ids) == 6144
        if len(positions):
            # Retain the original context study's exhaustive FP64 local backend.
            # Evict mapped source pages once the bounded window copy is materialized.
            query_vectors = vectors[positions-OLD]
            vectors._mmap.madvise(mmap.MADV_DONTNEED)
            local = training[ids]
            training._mmap.madvise(mmap.MADV_DONTNEED)
            nearest, cosine, qualification = exact_local_neighbors(local, query_vectors, lease, part)
            assert qualification['max_score_error'] <= 1e-12
            del query_vectors, local
        else:
            nearest, cosine = np.empty((0, 30), np.int32), np.empty((0, 30), np.float64)
            qualification = {'empty': True}
        for filename, value in [('new-extra-positions.i32.npy', positions), ('nearest.i32.npy', nearest), ('cosine.f64.npy', cosine)]:
            np.save(part/filename, value)
        r = {'status': 'complete', 'utc': now(), 'window': w, 'new_reference_union': len(positions),
             'old_reference_union': len(old_positions), 'qualification': qualification,
             'window_ids_sha256': sha(parent/f'window{w:02d}-ids.i32.npy'),
             'old_context_window_receipt_sha256': sha(oldpart/'complete.json'),
             'files': {p.name: sha(p) for p in part.glob('*.npy')}}
        write(part/'complete.json', r)
        windows.append(r)
        write(out/'progress.json', {'status': 'wide_context_neighbors', 'utc': now(), 'case': key,
                                   'windows_complete': w+1, 'total': 16})
    truth = [bound(source, f, sr) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    means = {}
    for label, assignment in [('exclusive', np.full(NREF, -1, np.int16)), ('target', target), ('random', random)]:
        values = coverage(route[:NREF], assignment, route[NREF:], *truth)
        np.save(folder/f'{label}-coverage.f64.npy', values)
        means[label] = float(values.mean())
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'windows': windows,
              'old_prefix_memberships_replayed_bitexact': True, 'random_extra_seed': 202610182400,
              'reference_copies_per_arm': int(NREF+np.sum(target >= 0)),
              'new_extra_copies_per_arm': int(np.sum(new_target >= 0)), 'mean_coverage': means,
              'source_receipt_sha256': sha(source/'complete.json'), 'wide_role_receipt_sha256': sha(roles/'complete.json'),
              'wide_route_receipt_sha256': sha(wideroute/'complete.json'), 'old_context_source_receipt_sha256': sha(original/'complete.json'),
              'parent_receipt_sha256': sha(parent/'complete.json'), 'seconds': time.monotonic()-tick,
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'map_quality_scored': False,
              'search_backend': 'Original context exhaustive GPU FP64 local search; independent CPU FP64 witnesses. Stronger than candidate/rerank qualification; no change to recipe.'}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'wide-context-budget-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jobs = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = []
    with Lease('hierarchy-transfer-wide-context') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for i, (name, d) in enumerate(jobs):
            records.append(one(name, d, out, lease))
            assert artifact_bytes([out]) <= intent['resources']['extra_artifact_cap_gib']*2**30
            if i == 0:
                dimensions = {n: read(H/'training-panels-v1'/n/'complete.json')['dim'] for n in intent['panels']}
                remaining = sum(dimensions[n] for n, _ in jobs[1:])/dimensions[name]
                write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(),
                    **timing_gate(records[0]['seconds'], remaining, 1, 7200)})
            write(out/'progress.json', {'status': 'wide_context_source_cases', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
