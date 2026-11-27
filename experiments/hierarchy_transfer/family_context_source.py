"""Qualified frozen-map insertion inputs and source truth for both populations."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from gpu import Lease
from million_support_math import CandidateSearch
from source_search import source_truth
from scaled_math import route_majority, timing_gate
from family_context_math import POPULATIONS, bound, bytes_guard


def search(reference, query, lease, folder, label):
    if len(query) == 0:
        return np.empty((0, 30), np.int32), np.empty((0, 30), np.float64), {'no_inputs': True}
    engine = CandidateSearch(reference, lease)
    try:
        return engine.search([query], 30, folder, label)
    finally:
        engine.close()


def one(name, out, lease):
    tick = time.monotonic()
    folder = out/name
    folder.mkdir()
    roles = H/'family-context-roles-v1'/name
    rr = read(roles/'complete.json')
    original = H/'evaluation-panels-v1'/name
    assert rr['current_role_receipt_sha256'] == sha(original/'complete.json')
    for p, digest in rr['bindings'].items():
        assert sha(p) == digest
    n = rr['added_rows_each']
    vectors, families, arm_receipts = [], [], {}
    for pop in POPULATIONS:
        root = roles/pop
        assert sha(root/'complete.json') == rr['arms'][pop]
        vectors.append(bound(root, 'vectors.f32.npy'))
        families.append(bound(root, 'family.npy'))
    extra = np.concatenate(vectors)
    assert len(extra) == 2*n
    support = H/'training-panels-v1'/name
    tr = read(support/'complete.json')
    assert sha(support/'vectors.f32.npy') == tr['files']['vectors.f32.npy']
    train = np.load(support/'vectors.f32.npy', mmap_mode='r')
    source_checks = {}
    for label, count in [('small', 65536), ('large', 262144)]:
        nn, cosine, check = search(train[:count], extra, lease, folder, label+'_extra_neighbors')
        np.save(folder/(label+'-nearest.i32.npy'), nn)
        np.save(folder/(label+'-cosine.f64.npy'), cosine)
        source_checks[label] = check
    reference, query = bound(original, 'reference-vectors.f32.npy'), bound(original, 'query-vectors.f32.npy')
    reference_family, query_family = bound(original, 'reference-family.npy'), bound(original, 'query-family.npy')
    for j, pop in enumerate(POPULATIONS):
        guard()
        part = folder/pop
        part.mkdir()
        start = time.monotonic()
        if n:
            ids, weights, ip, qualified = source_truth(np.concatenate([reference, vectors[j]]), query, lease)
        else:
            old = H/'source-search-v1'/name
            ids, weights, ip = [bound(old, f) for f in ['truth-indices.i32.npy', 'truth-weights.f64.npy', 'truth-indptr.i64.npy']]
            qualified = {'identity_to_original_source_truth': True, 'original_receipt_sha256': sha(old/'complete.json')}
        all_family = np.r_[reference_family, families[j]]
        within = np.empty_like(weights)
        for q in range(len(query)):
            lo, hi = ip[q:q+2]
            np.testing.assert_allclose(weights[lo:hi].sum(), 15, rtol=0, atol=1e-10)
            within[lo:hi] = weights[lo:hi]*(all_family[ids[lo:hi]] == query_family[q])
        within_mass = np.array([within[ip[q]:ip[q+1]].sum()/15 for q in range(len(query))])
        if pop == 'random' or n == 0:
            np.testing.assert_array_equal(within, np.zeros_like(within))
        arrays = {'truth-indices.i32.npy': ids, 'truth-weights.f64.npy': weights, 'truth-indptr.i64.npy': ip,
                  'truth-within-family-weights.f64.npy': within, 'query-within-family-source-mass.f64.npy': within_mass}
        for f, a in arrays.items():
            np.save(part/f, a)
        write(part/'complete.json', {'status': 'complete', 'utc': now(), 'population': pop, 'references': 262144+n,
            'source_qualification': qualified, 'mean_source15_within_family_fraction': float(within_mass.mean()),
            'within_family_fraction_quantiles': np.quantile(within_mass, [0, .1, .5, .9, 1]).tolist(),
            'source_truth_seconds': time.monotonic()-start, 'files': {p.name: sha(p) for p in part.glob('*.npy')}})
        arm_receipts[pop] = sha(part/'complete.json')
    del reference, query
    small_nn = np.load(folder/'small-nearest.i32.npy')
    dimensions = {}
    for d in [2, 3]:
        key = f'{name}-{d}d'
        part = folder/f'{d}d'
        part.mkdir()
        parent = H/'parent-maps-v2'/key
        owner = bound(parent, 'owner.i16.npy')
        route, _ = route_majority(owner, small_nn) if n else (np.empty(0, np.uint8), None)
        np.save(part/'route.u8.npy', route)
        windows = []
        for w in range(16):
            guard()
            window = part/f'w{w:02d}'
            window.mkdir()
            positions = np.flatnonzero(route == w).astype(np.int32)
            ids = bound(parent, f'window{w:02d}-ids.i32.npy')
            nn, cosine, check = search(np.asarray(train[ids]), extra[positions], lease, window, 'extra_local_neighbors')
            for f, a in [('assigned-positions.i32.npy', positions), ('nearest.i32.npy', nn), ('cosine.f64.npy', cosine)]:
                np.save(window/f, a)
            receipt = {'status': 'complete', 'utc': now(), 'window': w, 'qualification': check,
                       'training_window_ids_sha256': sha(parent/f'window{w:02d}-ids.i32.npy'),
                       'files': {p.name: sha(p) for p in window.glob('*.npy')}}
            write(window/'complete.json', receipt)
            windows.append({'window': w, 'receipt_sha256': sha(window/'complete.json')})
        old = H/'zoom-neighbors-v1'/key
        oldr = read(old/'complete.json')
        assert oldr['owner_sha256'] == sha(parent/'owner.i16.npy')
        write(part/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'windows': windows,
            'old_zoom_source_receipt_sha256': sha(old/'complete.json'), 'parent_receipt_sha256': sha(parent/'complete.json'),
            'files': {'route.u8.npy': sha(part/'route.u8.npy')}})
        dimensions[str(d)] = sha(part/'complete.json')
    result = {'status': 'complete', 'utc': now(), 'name': name, 'added_rows_each': n,
        'role_receipt_sha256': sha(roles/'complete.json'), 'original_role_receipt_sha256': sha(original/'complete.json'),
        'training_receipt_sha256': sha(support/'complete.json'), 'global_search_checks': source_checks,
        'population_receipts': arm_receipts, 'dimension_receipts': dimensions,
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
        'map_quality_scored': False, 'fresh_validation_quality_opened': False}
    write(folder/'complete.json', result)
    bytes_guard()
    return {'name': name, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'family-context-intent-v1.json')
    write(out/'intent.json', intent)
    names = ['jina-pile']+[n for n in intent['panels'] if n != 'jina-pile']
    role_records = {n: read(H/'family-context-roles-v1'/n/'complete.json') for n in names}
    assert role_records[names[0]]['added_rows_each'] > 0, 'registered firstnonidentity timingcase unavailable'
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = []
    with Lease('hierarchy-transfer-family-context') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in names:
            results.append(one(name, out, lease))
            if len(results) == 1:
                first = role_records[name]
                units = sum(v['source'].get('dimensions', [v['source']['shards'][0]['shape'][1]])[0]/first['source']['dimensions'][0]
                            *max(1, v['added_rows_each']/first['added_rows_each']) for n, v in role_records.items() if n != name)
                gate = timing_gate(results[0]['seconds'], units, 1, 10800)
                write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), 'first': name,
                    'weight_rule': 'embeddingwidth ratio timesmax(1,addedrowratio), covering both fixedreference truth and extra placement work', **gate})
            write(out/'progress.json', {'status': 'family_context_source', 'utc': now(), 'complete': len(results), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'panels': results,
        'seconds': time.monotonic()-tick, 'map_quality_scored': False, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
