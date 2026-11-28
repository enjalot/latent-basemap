"""Matched-identity source-neighborhood changes across representation bundles."""
import os
from pathlib import Path
import time
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha


def canonical_rows(name, role):
    source = read(H/'training-panels-v1'/name/'complete.json')['source']
    root = H/'training-panels-v1'/name if role == 'training' else H/'evaluation-panels-v1'/name
    filename = 'source-rows.u32.npy' if role == 'training' else f'{role}-rows.u32.npy'
    rows = np.load(root/filename)
    if name.startswith('monet'):
        return rows
    ends = np.cumsum([s['shape'][0] for s in source['shards']])
    starts = np.r_[0, ends[:-1]]
    part = np.searchsorted(ends, rows, side='right')
    names = [Path(s['path']).stem for s in source['shards']]
    dtype = np.dtype([('shard', 'U80'), ('row', '<u8')])
    joined = np.empty(len(rows), dtype)
    joined['shard'] = np.asarray(names)[part]
    joined['row'] = rows-starts[part]
    return joined


def overlap(a, b):
    result = np.empty(len(a))
    for begin in range(0, len(a), 8192):
        guard()
        aa, bb = a[begin:begin+8192], b[begin:begin+8192]
        result[begin:begin+len(aa)] = np.any(aa[:, :, None] == bb[:, None, :], axis=2).sum(1)/a.shape[1]
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'paired-spaces-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with threadpool_limits(limits=int(os.environ['TRANSFER_THREADS'])):
        for a, b in intent['pairs']:
            folder = out/(a+'__'+b)
            folder.mkdir()
            bindings = {}
            for role in ['training', 'query', 'reference']:
                np.testing.assert_array_equal(canonical_rows(a, role), canonical_rows(b, role))
            result = {'status': 'complete', 'utc': now(), 'representations': [a, b],
                      'matched_identity_roles': ['training', 'query', 'reference'], 'graphs': {}}
            for stage in ['profiles-v1', 'scale-profiles-v1']:
                ar, br = H/stage/a, H/stage/b
                for root in [ar, br]:
                    r = read(root/'complete.json')
                    assert sha(root/'neighbors.i32.npy') == r['files']['neighbors.i32.npy']
                    bindings[str(root/'complete.json')] = sha(root/'complete.json')
                an = np.load(ar/'neighbors.i32.npy', mmap_mode='r')[:, :15]
                bn = np.load(br/'neighbors.i32.npy', mmap_mode='r')[:, :15]
                shared = overlap(an, bn)
                incoming_a = np.bincount(an.ravel(), minlength=len(an))
                incoming_b = np.bincount(bn.ravel(), minlength=len(bn))
                np.save(folder/f'{stage}-neighbor-overlap.f64.npy', shared)
                result['graphs'][stage] = {'rows': len(an), 'mean_identity_overlap_at15': float(shared.mean()),
                    'overlap_quantiles': np.quantile(shared, [0, .01, .1, .5, .9, .99, 1]).tolist(),
                    'hub_indegree_spearman': float(spearmanr(incoming_a, incoming_b).statistic),
                    'tie_scope': 'Deterministic top15 graph IDs; complete source-cutoff ties are used only in query-truth overlap.'}
            roots = [H/'source-search-v1'/name for name in [a, b]]
            truth = []
            for root in roots:
                r = read(root/'complete.json')
                values = []
                for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
                    assert sha(root/filename) == r['files'][filename]
                    values.append(np.load(root/filename))
                truth.append(values)
                bindings[str(root/'complete.json')] = sha(root/'complete.json')
            shared = np.zeros(len(truth[0][0])-1)
            for q in range(len(shared)):
                first, second = truth
                alo, ahi = first[0][q:q+2]
                blo, bhi = second[0][q:q+2]
                _, ai, bi = np.intersect1d(first[1][alo:ahi], second[1][blo:bhi], return_indices=True)
                shared[q] = np.minimum(first[2][alo:ahi][ai], second[2][blo:bhi][bi]).sum()/15
            np.save(folder/'query-source-truth-overlap.f64.npy', shared)
            result['query_truth'] = {'queries': len(shared), 'references': 262144,
                'mean_shared_weighted_mass': float(shared.mean()),
                'quantiles': np.quantile(shared, [0, .01, .1, .5, .9, .99, 1]).tolist(),
                'definition': 'sum(min(modelA mass, modelB mass)) / 15 on common reference identities; all cutoff ties retained'}
            result['bindings'] = bindings
            result['files'] = {p.name: sha(p) for p in folder.glob('*.npy')}
            result['interpretation'] = ('Different representations define different source-neighbor recovery tasks. '
                'Map fidelity is not semantic embedding quality. Model, prompt and numerical differences are bundled; '
                'paired representations are not independent datasets.')
            write(folder/'complete.json', result)
            records.append(result)
            print({'complete': [a, b], 'source_truth_overlap': result['query_truth']['mean_shared_weighted_mass']}, flush=True)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'pairs': records})


if __name__ == '__main__':
    run()
