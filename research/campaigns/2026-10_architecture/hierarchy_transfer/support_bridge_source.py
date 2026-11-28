"""Fixed source-space descriptors for true-neighbor pairs at two support sizes."""
import mmap
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from wide_context_math import bound, artifact_bytes
from scaled_math import timing_gate
from support_bridge_math import categories, radius_bins, grouped, fixture

NREF, NQ = 262144, 2048


def normalized(x):
    x = np.array(x, np.float64)
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def one(name, out):
    start = time.monotonic()
    folder = out/name
    folder.mkdir()
    roles, original, large, training = (H/s/name for s in ['evaluation-panels-v1', 'source-search-v1', 'large-source-search-v1', 'training-panels-v1'])
    rr, sr, lr, tr = [read(p/'complete.json') for p in [roles, original, large, training]]
    assert sr['role_receipt_sha256'] == lr['role_receipt_sha256'] == sha(roles/'complete.json')
    assert lr['unchanged_truth_receipt_sha256'] == sha(original/'complete.json')
    assert rr['training_receipt_sha256'] == sha(training/'complete.json')
    files = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']
    for f in files:
        assert lr['files'][f] == sr['files'][f]
    ip, ids, mass = [bound(original, f, sr) for f in files]
    ref, query = bound(roles, 'reference-vectors.f32.npy', rr, mmap=True), normalized(bound(roles, 'query-vectors.f32.npy', rr))
    train = bound(training, 'vectors.f32.npy', tr, mmap=True)
    assert ref.shape == (NREF, tr['dim']) and query.shape == (NQ, tr['dim'])
    edge_distance = np.empty(len(ids), np.float64)
    edge_squared_distance_error = 0.
    for q in range(NQ):
        if q % 128 == 0:
            guard()
        lo, hi = ip[q:q+2]
        points = normalized(ref[ids[lo:hi]])
        edge_distance[lo:hi] = np.sqrt(np.maximum(0, 2-2*(points @ query[q])))
        direct_squared = np.sum((points-query[q])**2, axis=1)
        edge_squared_distance_error = max(edge_squared_distance_error, float(np.max(abs(direct_squared-edge_distance[lo:hi]**2))))
        assert abs(mass[lo:hi].sum()-15) < 1e-12
    ref._mmap.madvise(mmap.MADV_DONTNEED)
    assert edge_squared_distance_error < 2e-12
    np.save(folder/'source-edge-distance.f64.npy', edge_distance)
    records, labels, bins, first_cosine = {}, {}, {}, None
    for size, root, profile in [(65536, original, H/'profiles-v1'/name), (262144, large, H/'scale-profiles-v1'/name)]:
        record, pr = read(root/'complete.json'), read(profile/'complete.json')
        assert pr['training_receipt_sha256'] == sha(training/'complete.json')
        nn = bound(root, 'nearest-support.i32.npy', record, mmap=True)
        cos = bound(root, 'support-cosine.f64.npy', record, mmap=True)
        graph = bound(profile, 'neighbors.i32.npy', pr, mmap=True)
        assert nn.shape == cos.shape == (NREF+NQ, 30) and graph.shape == (size, 50)
        assert nn.min() >= 0 and nn.max() < size
        chosen = np.unique(np.r_[np.linspace(0, NREF-1, 32).astype(int), NREF+np.linspace(0, NQ-1, 32).astype(int)])
        actual = np.concatenate([normalized(ref[chosen[chosen < NREF]]), query[chosen[chosen >= NREF]-NREF]])
        support = normalized(train[nn[chosen, 0]])
        err = float(np.max(abs(np.einsum('ij,ij->i', actual, support)-cos[chosen, 0])))
        assert err < 1e-12
        ref._mmap.madvise(mmap.MADV_DONTNEED)
        train._mmap.madvise(mmap.MADV_DONTNEED)
        if first_cosine is None:
            first_cosine = cos[:, 0].copy()
            monotonicity = None
        else:
            monotonicity = float(np.max(first_cosine-cos[:, 0]))
            assert monotonicity <= 1e-12
        category, shared = categories(nn, graph, ip, ids, NREF)
        nearest_distance = np.sqrt(np.maximum(0, 2-2*cos[:, 0]))
        ratio = np.full(len(ids), np.nan)
        for q in range(NQ):
            lo, hi = ip[q:q+2]
            radius = np.maximum(nearest_distance[NREF+q], nearest_distance[ids[lo:hi]])
            np.divide(radius, edge_distance[lo:hi], out=ratio[lo:hi], where=edge_distance[lo:hi] > 1e-7)
        radius_bin = radius_bins(ratio)
        cm = grouped(np.ones(len(ids)), ip, mass, category, 4)[:, 0]
        rm = grouped(np.ones(len(ids)), ip, mass, radius_bin, 5)[:, 0]
        np.testing.assert_allclose(cm.sum(1), 1, atol=2e-13, rtol=0)
        np.testing.assert_allclose(rm.sum(1), 1, atol=2e-13, rtol=0)
        part = folder/str(size)
        part.mkdir()
        for f, a in [('category.u8.npy', category), ('shared15.u8.npy', shared), ('radius-ratio.f64.npy', ratio),
                     ('radius-bin.u8.npy', radius_bin), ('category-mass.f64.npy', cm), ('radius-mass.f64.npy', rm)]:
            np.save(part/f, a)
        r = {'status': 'complete', 'utc': now(), 'training_rows': size, 'category_means': cm.mean(0).tolist(),
             'radius_bin_means': rm.mean(0).tolist(), 'actual_nearest_cosine_witness_rows': chosen.tolist(),
             'actual_nearest_cosine_max_error': err, 'larger_support_max_cosine_deficit': monotonicity,
             'source_receipt_sha256': sha(root/'complete.json'), 'profile_receipt_sha256': sha(profile/'complete.json'),
             'files': {p.name: sha(p) for p in part.glob('*.npy')}}
        write(part/'complete.json', r)
        records[str(size)] = sha(part/'complete.json')
        labels[size], bins[size] = category, radius_bin
    for label, values, count in [('anchor', labels, 4), ('radius', bins, 5)]:
        transition = values[65536]*count+values[262144]
        weights = grouped(np.ones(len(ids)), ip, mass, transition, count*count)[:, 0]
        np.save(folder/f'{label}-transition-mass.f64.npy', weights)
        np.testing.assert_allclose(weights.sum(1), 1, atol=2e-13, rtol=0)
    r = {'status': 'complete', 'utc': now(), 'name': name, 'support_receipts': records,
         'truth_receipt_sha256': sha(original/'complete.json'), 'role_receipt_sha256': sha(roles/'complete.json'),
         'training_receipt_sha256': sha(training/'complete.json'), 'seconds': time.monotonic()-start,
         'all_source_edge_direct_squared_distance_max_error': edge_squared_distance_error,
         'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'map_quality_scored': False}
    write(folder/'complete.json', r)
    return {'name': name, 'receipt_sha256': sha(folder/'complete.json'), 'seconds': r['seconds']}


def run():
    start = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'support-bridge-intent-v1.json')
    write(out/'intent.json', intent)
    write(out/'math-qualification.json', fixture())
    records = []
    for name in intent['panels']:
        records.append(one(name, out))
        if len(records) == 1:
            dims = {n: read(H/'training-panels-v1'/n/'complete.json')['dim'] for n in intent['panels']}
            remaining = sum(dims[n] for n in intent['panels'][1:])/dims[name]
            write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **timing_gate(records[0]['seconds'], remaining, 1, 7200)})
        assert artifact_bytes([out]) < intent['resources']['extra_artifact_cap_gib']*2**30
        write(out/'progress.json', {'status': 'support_bridge_source', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, 'cases': records, 'map_quality_scored': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
