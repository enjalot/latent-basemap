"""Audited anchor-to-anchor cosine neighbors for the independent t-SNE fit."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from common import ROOT, disk_guard, sha256, write_json
from gpu import GpuLease
from local_placement_probe import normalize

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    out = CAMPAIGN / 'tsne-graph'
    out.mkdir(exist_ok=False)
    prior = ROOT / 'research/local-fidelity-v1/placement'
    receipt = json.loads((prior / 'search-complete.json').read_text())
    for name, digest in receipt['files'].items():
        if sha256(prior / name) != digest:
            raise ValueError('Changed shared anchor/search inputs')
    ids = np.load(prior / 'anchor_store_rows.u32.npy')
    if len(ids) != 291556 or np.any(ids < 260000) or len(np.unique(ids)) != len(ids):
        raise ValueError('Invalid or evaluation-overlapping anchors')
    source = np.load(ROOT / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    source_receipt = json.loads((ROOT / 'candidate-pool/complete.json').read_text())
    if sha256(ROOT / 'candidate-pool/embeddings.f16.npy') != source_receipt['files']['embeddings.f16.npy']['sha256']:
        raise ValueError('Source vectors changed')
    x = normalize(source[ids])
    witnesses = np.sort(np.random.default_rng(2026101702).choice(len(ids), 512, replace=False))
    config = {'status': 'registered', 'anchors': len(ids), 'stored_k': 300,
        'primary_tsne_k': 90, 'metric': 'cosine;1-dot of fp32-renormalized original fp16',
        'search_gate': {'mean_strict_recall90': .995, 'p10_recall90': .98,
                        'mean_strict_recall300': .995, 'p10_recall300': .98},
        'witness_rows': witnesses.tolist(), 'anchor_ids_sha256': receipt['anchor_ids_sha256'],
        'shared_search_receipt_sha256': sha256(prior / 'search-complete.json'),
        'source_vectors_sha256': source_receipt['files']['embeddings.f16.npy']['sha256'],
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False}
    write_json(out / 'contract.json', config)
    disk_guard(ROOT, 2 * 2**30)
    np.save(out / 'anchor-vectors.f32.npy', x)
    started = time.monotonic()
    with GpuLease('openalex-tsne-anchor-graph', ROOT) as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra, brute_force
        limit = rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(), 8000000000)
        rmm.mr.set_current_device_resource(limit)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        data = cp.asarray(x)
        index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
            graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
        exact = brute_force.build(data, metric='inner_product')
        _, truth_raw = brute_force.search(exact, data[cp.asarray(witnesses)], 301)
        truth = cp.asnumpy(cp.asarray(truth_raw))
        truth = np.stack([row[row != self_id][:300] for row, self_id in zip(truth, witnesses)])
        for i in range(4):
            dots = np.einsum('nd,d->n', x, x[witnesses[i]], dtype=np.float64)
            dots[witnesses[i]] = -np.inf
            for k in [90, 300]:
                if dots[truth[i, :k]].min() < np.partition(dots, -k)[-k] - 2e-6:
                    raise ValueError('Brute-force truth failed independent CPU witness')
        def lookup(rows, params):
            found, distances = [], []
            for begin in range(0, len(rows), 128):
                own = cp.asarray(rows[begin:begin + 128])
                batch = data[own]
                _, raw = cagra.search(params, index, batch, 512)
                candidate = cp.asarray(raw).astype(cp.int64)
                candidate.sort(axis=1)
                if bool(cp.any(candidate >= len(ids))):
                    raise ValueError('Invalid anchor candidate')
                cosine = cp.einsum('qkd,qd->qk', data[candidate], batch)
                duplicate = cp.zeros(candidate.shape, dtype=bool)
                duplicate[:, 1:] = candidate[:, 1:] == candidate[:, :-1]
                cosine[duplicate | (candidate == own[:, None])] = -cp.inf
                order = cp.argsort(-cosine, axis=1, kind='stable')[:, :300]
                selected = cp.take_along_axis(candidate, order, axis=1)
                scores = cp.take_along_axis(cosine, order, axis=1)
                if not bool(cp.isfinite(scores).all()):
                    raise ValueError('Insufficient unique non-self candidates')
                found.append(cp.asnumpy(selected).astype(np.uint32))
                distances.append(cp.asnumpy(cp.maximum(0, 1 - scores)).astype(np.float32))
                lease.check()
            return np.concatenate(found), np.concatenate(distances)
        attempts = []
        for itopk, width in [(1024, 8), (2048, 16), (4096, 32)]:
            params = cagra.SearchParams(itopk_size=itopk, search_width=width, max_queries=128)
            found, _ = lookup(witnesses, params)
            quality = {}
            for k in [90, 300]:
                recall = np.array([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(found, truth)])
                quality[str(k)] = {'mean': float(recall.mean()), 'p10': float(np.quantile(recall, .1)),
                                   'minimum': float(recall.min())}
            attempts.append({'itopk': itopk, 'width': width, 'quality': quality})
            write_json(out / 'search-audits.json', attempts)
            if all(v['mean'] >= .995 and v['p10'] >= .98 for v in quality.values()):
                break
        else:
            raise ValueError('Anchor graph failed quality gate')
        neighbors = np.lib.format.open_memmap(out / 'neighbors.u32.npy', mode='w+', dtype='<u4', shape=(len(ids), 300))
        distances = np.lib.format.open_memmap(out / 'cosine-distance.f32.npy', mode='w+', dtype='<f4', shape=(len(ids), 300))
        for begin in range(0, len(ids), 8192):
            end = min(begin + 8192, len(ids))
            neighbors[begin:end], distances[begin:end] = lookup(np.arange(begin, end), params)
            write_json(out / 'progress.json', {'status': 'building', 'rows': end, 'total': len(ids),
                'seconds': time.monotonic() - started})
        neighbors.flush(); distances.flush()
        lease.check(force=True)
    # Check every persisted row, including self/duplicates/order, before release.
    for begin in range(0, len(ids), 8192):
        end = min(begin + 8192, len(ids))
        batch = np.array(neighbors[begin:end])
        ordered = np.sort(batch, axis=1)
        if np.any(batch >= len(ids)) or np.any(batch == np.arange(begin, end)[:, None]) or np.any(np.diff(ordered, axis=1) == 0):
            raise ValueError('Invalid graph edges')
        if not np.isfinite(distances[begin:end]).all() or np.any(np.diff(distances[begin:end], axis=1) < 0):
            raise ValueError('Invalid or unordered cosine distances')
    write_json(out / 'complete.json', {**config, 'status': 'complete', 'audits': attempts,
        'seconds': time.monotonic() - started, 'peak_device_bytes': lease.peak_bytes,
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'files': {name: sha256(out / name) for name in ['anchor-vectors.f32.npy', 'neighbors.u32.npy', 'cosine-distance.f32.npy']}})


if __name__ == '__main__':
    run()
