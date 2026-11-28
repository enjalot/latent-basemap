"""Bounded CAGRA candidates, source-cosine reranking and exhaustive k15 audit."""
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import time

os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import numpy as np

from common import ROOT, GIB, disk_guard, sha256, write_json
from gpu import GpuLease
from qualify_selection import load_qualified


def run(root, rows, arm='uniform'):
    if rows not in (500_000, 2_000_000, 4_000_000):
        raise ValueError('This resident graph builder is qualified only up to 4M; use clustered construction for 12M')
    qualified, keep = load_qualified(root, verify_vectors=True)
    selection_binding = {}
    if arm == 'cluster':
        sampled = root / 'cluster-sampling-100000-1024'
        receipt = json.loads((sampled / 'complete.json').read_text())
        if (receipt['status'] != 'candidates_ready_not_quality_selected'
                or receipt['qualified_selection_sha256'] != sha256(root / 'qualified-selection/complete.json')):
            raise ValueError('Unqualified cluster selection')
        for name in ['cluster_aware_store_rows.u32.npy', 'cluster_aware_pool_rows.u32.npy']:
            if sha256(sampled / name) != receipt['files'][name]['sha256']:
                raise ValueError('Changed cluster selection')
        positions = np.load(sampled / 'cluster_aware_pool_rows.u32.npy', mmap_mode='r')[:rows]
        selected = np.load(sampled / 'cluster_aware_store_rows.u32.npy', mmap_mode='r')[:rows]
        if (len(selected) != rows or len(np.unique(positions)) != rows
                or np.any(positions >= len(keep)) or not np.array_equal(selected, keep[positions])):
            raise ValueError('Cluster selection does not join to the family-disjoint pool')
        keep = selected
        selection_binding['cluster_selection_sha256'] = sha256(sampled / 'complete.json')
    elif arm != 'uniform':
        raise ValueError('Unknown training selection arm')
    out = root / 'training' / f'{arm}-{rows}' / 'graph'
    out.mkdir(parents=True, exist_ok=False)
    indices = np.array(keep[:rows], copy=True)
    np.save(out / 'store_rows.u32.npy', indices)
    config = {'schema': 'openalex-source-graph-v1', 'rows': rows, 'arm': arm, **selection_binding,
              'qualified_selection_sha256': sha256(root / 'qualified-selection/complete.json'),
              'vector_gather_sha256': sha256(root / 'candidate-pool/complete.json'),
              'store_rows_sha256': sha256(out / 'store_rows.u32.npy'),
              'code_sha256': sha256(Path(__file__)), 'k': 15, 'candidates': 64,
              'normalization': 'original fp16 -> CPU fp32 L2 normalization; cosine rerank in fp32',
              'builder': 'cuVS 25.02 CAGRA nn_descent, intermediate128 degree64, iterations20',
              'audit': '512 fixed uniform training witnesses, exhaustive inner product against all training nodes, exclude self',
              'gate': {'mean_strict_recall_at_15_min': .95, 'p10_strict_recall_at_15_min': .80},
              'allocation_limit_bytes': 27_500_000_000 if rows == 4_000_000 else 26_000_000_000,
              'full_device_limit_bytes': 30_000_000_000,
              'test_queries_used': False, 'started_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out / 'contract.json', config)
    started = time.monotonic()
    vectors = np.load(root / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    disk_guard(root, GIB)
    x = np.empty((rows, 768), dtype=np.float32)
    for start in range(0, rows, 32768):
        block = np.array(vectors[indices[start:start + 32768]], dtype=np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        if not np.isfinite(block).all():
            raise ValueError('Nonfinite source vectors')
        x[start:start + len(block)] = block
    print(f'Normalized {rows:,} source vectors', flush=True)
    with GpuLease(f'openalex-graph-{arm}-{rows}', root) as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra, brute_force
        upstream = rmm.mr.CudaMemoryResource()
        limiter = rmm.mr.LimitingResourceAdaptor(upstream, config['allocation_limit_bytes'])
        statistics = rmm.mr.StatisticsResourceAdaptor(limiter)
        rmm.mr.set_current_device_resource(statistics)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        data = cp.asarray(x)
        def progress(stage, **kw):
            lease.check(force=True)
            value = {'stage': stage, 'wall_seconds': time.monotonic() - started,
                     'rmm_peak_bytes': int(statistics.allocation_counts.peak_bytes),
                     'observed_device_peak_bytes': lease.peak_bytes, **kw}
            write_json(out / 'progress.json', value)
            print(json.dumps(value), flush=True)
        progress('building_cagra')
        index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
                                             graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
        progress('auditing')
        rng = np.random.default_rng(2026101402)
        witnesses = rng.choice(rows, 512, replace=False).astype('<u4')
        query = data[cp.asarray(witnesses)]
        exact_index = brute_force.build(data, metric='inner_product')
        distances, raw_truth = brute_force.search(exact_index, query, 16)
        raw_truth = cp.asnumpy(cp.asarray(raw_truth)).astype(np.int64)
        truth = np.stack([row[row != own][:15] for row, own in zip(raw_truth, witnesses)])
        if truth.shape != (512, 15):
            raise ValueError('Invalid exhaustive truth')
        # Verify the exact library's metric direction against direct fp64 dot
        # products and a small CPU exhaustive witness panel.
        cpu_witnesses = []
        for i in range(4):
            scores = np.einsum('ij,j->i', x, x[witnesses[i]], dtype=np.float64)
            scores[witnesses[i]] = -np.inf
            cpu = np.argpartition(scores, -15)[-15:]
            boundary = scores[cpu].min()
            if np.any(scores[truth[i]] < boundary - 2e-6):
                raise ValueError('Exact GPU cosine truth disagrees with CPU fp64 boundary')
            cpu_witnesses.append({'witness': int(witnesses[i]), 'min_gpu_selected_cosine': float(scores[truth[i]].min()), 'cpu_boundary': float(boundary)})
        def rerank(batch, self_ids, params):
            _, raw = cagra.search(params, index, batch, config['candidates'])
            cand = cp.asarray(raw).astype(cp.int64)
            if bool(cp.any(cand >= rows)):
                raise ValueError('Invalid candidate ID')
            # Sort by ID first so stable cosine ties resolve by ID.
            cand.sort(axis=1)
            scores = cp.einsum('bkd,bd->bk', data[cand], batch)
            bad = cand == self_ids[:, None]
            bad[:, 1:] |= cand[:, 1:] == cand[:, :-1]
            scores[bad] = -cp.inf
            order = cp.argsort(-scores, axis=1, kind='stable')[:, :15]
            selected = cp.take_along_axis(cand, order, axis=1)
            selected_scores = cp.take_along_axis(scores, order, axis=1)
            if not bool(cp.isfinite(selected_scores).all()):
                raise ValueError('Insufficient distinct nonself candidates')
            return cp.asnumpy(selected).astype('<u4'), cp.asnumpy(selected_scores)
        attempts = []
        for itopk, width in [(128, 2), (256, 4), (512, 8)]:
            params = cagra.SearchParams(itopk_size=itopk, search_width=width, max_queries=1024)
            got, scores = rerank(query, cp.asarray(witnesses), params)
            recall = np.array([len(set(a) & set(b)) / 15 for a, b in zip(got, truth)])
            boundary = np.einsum('bkd,bd->bk', x[truth], x[witnesses]).min(axis=1)
            tied = (scores >= boundary[:, None] - 2e-6).mean(axis=1)
            audit = {'itopk_size': itopk, 'search_width': width, 'mean_strict_recall_at_15': float(recall.mean()),
                     'p10_strict_recall_at_15': float(np.quantile(recall, .1)), 'minimum_strict_recall_at_15': float(recall.min()),
                     'mean_boundary_tolerant_recall_at_15': float(tied.mean()), 'boundary_tolerance': 2e-6}
            attempts.append(audit)
            write_json(out / 'audit-attempts.json', attempts)
            progress('graph_audit', **audit)
            if audit['mean_strict_recall_at_15'] >= .95 and audit['p10_strict_recall_at_15'] >= .8:
                break
        else:
            raise ValueError('Graph accuracy gate failed; do not train')
        np.save(out / 'audit_rows.u32.npy', witnesses)
        np.save(out / 'audit_truth.u32.npy', truth.astype('<u4'))
        np.save(out / 'audit_candidates.u32.npy', got)
        del exact_index, query
        gc.collect()
        graph = np.lib.format.open_memmap(out / 'neighbors.u32.npy', mode='w+', dtype='<u4', shape=(rows, 15))
        for start in range(0, rows, 1024):
            end = min(start + 1024, rows)
            got, _ = rerank(data[start:end], cp.arange(start, end), params)
            graph[start:end] = got
            lease.check()
            if start % (1024 * 128) == 0:
                graph.flush()
                progress('searching_graph', completed_rows=end, total_rows=rows)
        graph.flush()
        # Every edge, not just the audit witnesses, must have a valid local ID,
        # no self edge and no duplicate neighbor.
        for start in range(0, rows, 100_000):
            block = np.asarray(graph[start:start + 100_000])
            ordered = np.sort(block, axis=1)
            if np.any(block >= rows) or np.any(block == np.arange(start, start + len(block))[:, None]) or np.any(np.diff(ordered, axis=1) == 0):
                raise ValueError('Full graph structural check failed')
        progress('complete', completed_rows=rows, total_rows=rows)
        rmm_peak = int(statistics.allocation_counts.peak_bytes)
    result = {**config, 'status': 'passed', 'audit_attempts': attempts, 'cpu_fp64_witnesses': cpu_witnesses,
              'wall_seconds': time.monotonic() - started, 'rmm_peak_bytes': rmm_peak,
              'observed_device_peak_bytes': lease.peak_bytes,
              'files': {name: {'sha256': sha256(out / name), 'bytes': (out / name).stat().st_size} for name in ['store_rows.u32.npy', 'neighbors.u32.npy', 'audit_rows.u32.npy', 'audit_truth.u32.npy', 'audit_candidates.u32.npy']}}
    write_json(out / 'complete.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--rows', type=int, default=2_000_000)
    parser.add_argument('--arm', choices=['uniform', 'cluster'], default='uniform')
    args = parser.parse_args()
    run(args.root, args.rows, args.arm)
