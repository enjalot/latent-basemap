"""Additional reference memberships and exhaustive local source neighbors."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from gpu import Lease
from source_search import normalized


def memberships(owner, neighbors, seed):
    labels = owner[neighbors[:, :15]]
    count = np.column_stack([(labels == w).sum(1) for w in range(16)])
    order = np.argsort(-count, axis=1, kind='stable')
    primary = order[:, 0]
    second = order[:, 1]
    extra = count[np.arange(len(count)), second] >= 3
    target = np.full(len(count), -1, np.int16)
    target[extra] = second[extra]
    random = np.full(len(count), -1, np.int16)
    draw = np.random.default_rng(seed).integers(0, 15, size=int(extra.sum()))
    random[extra] = draw+(draw >= primary[extra])
    assert np.array_equal(target >= 0, random >= 0)
    assert np.all(target[extra] != primary[extra]) and np.all(random[extra] != primary[extra])
    for row in np.unique(np.linspace(0, len(count)-1, 64).astype(int)):
        values = [int(np.sum(labels[row] == w)) for w in range(16)]
        ranked = sorted(range(16), key=lambda w: (-values[w], w))
        assert primary[row] == ranked[0]
        assert target[row] == (ranked[1] if values[ranked[1]] >= 3 else -1)
    return primary.astype(np.uint8), target, random


def exact_local_neighbors(reference, queries, lease, folder):
    r, q = normalized(reference), normalized(queries)
    k = 30
    index = np.empty((len(q), k), np.int32)
    cosine = np.empty((len(q), k), np.float64)
    rg = torch.as_tensor(r, device='cuda')
    for begin in range(0, len(q), 128):
        lease.check()
        qg = torch.as_tensor(q[begin:begin+128], device='cuda')
        score = (qg @ rg.T).cpu().numpy()
        for offset, row in enumerate(score):
            chosen = np.argpartition(-row, k-1)[:k]
            cut = float(row[chosen].min())
            strict = np.flatnonzero(row > cut)
            border = np.flatnonzero(row == cut)[:k-len(strict)]
            ids = np.r_[strict, border]
            assert len(ids) == k
            ids = ids[np.lexsort((ids, -row[ids]))]
            index[begin+offset] = ids
            cosine[begin+offset] = row[ids]
        if begin % 4096 == 0:
            write(folder/'progress.json', {'status': 'exhaustive_local_FP64_neighbors', 'utc': now(), 'rows': min(begin+128, len(q)), 'total': len(q)})
    del rg, qg
    torch.cuda.empty_cache()
    witness = np.unique(np.r_[np.linspace(0, len(q)-1, min(48, len(q))).astype(int), np.arange(max(0, len(q)-16), len(q))])
    credits, error = [], 0.
    for begin in range(0, len(witness), 8):
        lease.check()
        selected = witness[begin:begin+8]
        oracle = q[selected] @ r.T
        for row, qi in zip(oracle, selected):
            cutoff = np.partition(row, -k)[-k]
            strict = np.flatnonzero(row > cutoff+1e-12)
            ids = index[qi]
            credit = np.isin(ids, strict).sum()+min(np.sum(abs(row[ids]-cutoff) <= 1e-12), k-len(strict))
            credits.append(float(credit/k))
            error = max(error, float(np.max(abs(row[ids]-cosine[qi]))))
    assert min(credits) >= .98 and np.mean(credits) >= .995
    return index, cosine, {'witnesses': witness.tolist(), 'minimum_recall': min(credits),
        'mean_recall': float(np.mean(credits)), 'max_score_error': error,
        'main': 'GPU FP64 exhaustive across every local training point; exact cutoff ties break by local ID',
        'oracle': 'Independent CPU FP64 exhaustive, strict and cutoff tie-capacity credit'}


def coverage(primary, extra, query_route, ip, ids, mass):
    result = np.empty(len(query_route))
    for q, w in enumerate(query_route):
        lo, hi = ip[q:q+2]
        rows = ids[lo:hi]
        included = (primary[rows] == w) | (extra[rows] == w)
        result[q] = mass[lo:hi][included].sum()/15
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'context-zoom-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with threadpool_limits(limits=2):
        for name in intent['panels']:
            roles = H/'evaluation-panels-v1'/name
            rr = read(roles/'complete.json')
            assert sha(roles/'reference-vectors.f32.npy') == rr['files']['reference-vectors.f32.npy']
            reference = np.load(roles/'reference-vectors.f32.npy')
            training = H/'training-panels-v1'/name
            tr = read(training/'complete.json')
            assert sha(training/'vectors.f32.npy') == tr['files']['vectors.f32.npy']
            support = np.load(training/'vectors.f32.npy', mmap_mode='r')[:65536]
            source = H/'source-search-v1'/name
            sr = read(source/'complete.json')
            assert sr['role_receipt_sha256'] == sha(roles/'complete.json')
            for filename in ['nearest-support.i32.npy', 'truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
                assert sha(source/filename) == sr['files'][filename]
            nn_global = np.load(source/'nearest-support.i32.npy')
            ip = np.load(source/'truth-indptr.i64.npy')
            ids = np.load(source/'truth-indices.i32.npy')
            mass = np.load(source/'truth-weights.f64.npy')
            for d in [2, 3]:
                start = time.monotonic()
                key = f'{name}-{d}d'
                folder = out/key
                folder.mkdir()
                parent = H/'parent-maps-v2'/key
                pr = read(parent/'complete.json')
                assert sha(parent/'owner.i16.npy') == pr['files']['owner.i16.npy']
                owner = np.load(parent/'owner.i16.npy')
                primary, target, random = memberships(owner, nn_global[:262144], 202610181710)
                old = H/'zoom-neighbors-v1'/key
                oldr = read(old/'complete.json')
                assert sha(old/'route.u8.npy') == oldr['route_sha256']
                old_route = np.load(old/'route.u8.npy')
                np.testing.assert_array_equal(primary, old_route[:262144])
                np.save(folder/'target-route.i16.npy', target)
                np.save(folder/'random-route.i16.npy', random)
                local = []
                with Lease('hierarchy-transfer-context-neighbors') as lease:
                    torch.cuda.set_per_process_memory_fraction(.8)
                    for w in range(16):
                        part = folder/f'w{w:02d}'
                        part.mkdir()
                        positions = np.flatnonzero((target == w) | (random == w)).astype(np.int32)
                        window = parent/f'window{w:02d}-ids.i32.npy'
                        assert sha(window) == pr['files'][window.name]
                        if len(positions):
                            nn, cos, check = exact_local_neighbors(support[np.load(window)], reference[positions], lease, part)
                        else:
                            nn, cos, check = np.empty((0, 30), np.int32), np.empty((0, 30)), {'empty': True}
                        for filename, value in [('extra-positions.i32.npy', positions), ('nearest.i32.npy', nn), ('cosine.f64.npy', cos)]:
                            np.save(part/filename, value)
                        record = {'status': 'complete', 'utc': now(), 'window': w, 'extra_reference_union': len(positions),
                                  'qualification': check, 'training_window_ids_sha256': sha(window),
                                  'files': {p.name: sha(p) for p in part.glob('*.npy')}}
                        write(part/'complete.json', record)
                        local.append(record)
                cov = {}
                for label, extra in [('exclusive', np.full(262144, -1)), ('target', target), ('random', random)]:
                    values = coverage(primary, extra, old_route[262144:], ip, ids, mass)
                    np.save(folder/f'{label}-coverage.f64.npy', values)
                    cov[label] = values
                assert np.all(cov['target'] >= cov['exclusive']-1e-13)
                assert np.all(cov['random'] >= cov['exclusive']-1e-13)
                r = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                     'extra_copies_per_arm': int((target >= 0).sum()),
                     'mean_reference_copies_per_arm': float(1+np.mean(target >= 0)),
                     'mean_coverage': {k: float(v.mean()) for k, v in cov.items()},
                     'windows': local, 'original_neighbor_receipt_sha256': sha(old/'complete.json'),
                     'source_receipt_sha256': sha(source/'complete.json'), 'role_receipt_sha256': sha(roles/'complete.json'),
                     'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-start,
                     'map_quality_scored': False,
                     'scope': 'Only reference context grows; query routing unchanged. Target and random have equal copy count. '
                              'Additional copies share an exhaustive FP64 local-search backend; primary placements will be reused exactly.'}
                write(folder/'complete.json', r)
                records.append(r)
                write(out/'progress.json', {'status': 'context_neighbors', 'utc': now(), 'complete': len(records), 'total': 16})
                print({'complete': key, 'extra_copies': r['extra_copies_per_arm']}, flush=True)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
