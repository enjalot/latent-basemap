"""Bounded overlapping source partitions for the 12M directed k15 graph.

Adapted from the qualified R0226 cluster-spill design. Local nn-descent uses
host memmaps; no global managed-memory nn-descent graph or full fp32 copy.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import time

os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ.setdefault('OMP_NUM_THREADS', '8')
import numpy as np

from common import ROOT, GIB, disk_guard, sha256, write_json
from gpu import GpuLease
from qualify_selection import load_qualified


def row_lexsort(primary, secondary, xp):
    """Stable indirect row sorting, including CuPy versions without lexsort(axis)."""
    order = xp.argsort(secondary, axis=1, kind='stable')
    primary_order = xp.argsort(xp.take_along_axis(primary, order, axis=1),
                              axis=1, kind='stable')
    return xp.take_along_axis(order, primary_order, axis=1)


def merge_topk(old_ids, old_scores, candidate_ids, candidate_scores, rows, total, xp=np):
    ids = xp.concatenate([old_ids, candidate_ids], axis=1).astype(xp.int64)
    scores = xp.concatenate([old_scores, candidate_scores], axis=1)
    valid = (ids >= 0) & (ids < total) & (ids != rows[:, None]) & xp.isfinite(scores)
    ids = xp.where(valid, ids, total)
    scores = xp.where(valid, scores, -xp.inf)
    order = row_lexsort(ids, -scores, xp)
    ids = xp.take_along_axis(ids, order, axis=1)
    scores = xp.take_along_axis(scores, order, axis=1)
    fresh = xp.ones(ids.shape, dtype=bool)
    fresh[:, 1:] = ids[:, 1:] != ids[:, :-1]
    scores = xp.where(fresh, scores, -xp.inf)
    ids = xp.where(fresh, ids, total)
    order = row_lexsort(-scores, ids, xp)[:, :old_ids.shape[1]]
    return xp.take_along_axis(ids, order, axis=1).astype(xp.uint32), xp.take_along_axis(scores, order, axis=1)


def normalized(source, indices):
    block = np.array(source[indices], dtype=np.float32)
    block /= np.linalg.norm(block, axis=1, keepdims=True)
    if not np.isfinite(block).all():
        raise ValueError('Invalid source vectors')
    return block


def training_rows(root, arm, rows):
    _, keep = load_qualified(root, verify_vectors=True)
    if arm == 'uniform':
        return np.array(keep[:rows], copy=True)
    sampled = root / 'cluster-sampling-100000-1024'
    receipt = json.loads((sampled / 'complete.json').read_text())
    if receipt['qualified_selection_sha256'] != sha256(root / 'qualified-selection/complete.json'):
        raise ValueError('Cluster selection parent changed')
    for name in ['cluster_aware_pool_rows.u32.npy', 'cluster_aware_store_rows.u32.npy']:
        if sha256(sampled / name) != receipt['files'][name]['sha256']:
            raise ValueError('Changed cluster selection')
    positions = np.load(sampled / 'cluster_aware_pool_rows.u32.npy', mmap_mode='r')[:rows]
    selected = np.load(sampled / 'cluster_aware_store_rows.u32.npy', mmap_mode='r')[:rows]
    if len(selected) != rows or len(np.unique(positions)) != rows or not np.array_equal(selected, keep[positions]):
        raise ValueError('Cluster selection no longer joins the qualified pool')
    return np.array(selected, copy=True)


def run(root, rows, arm, probe=False, probe_name='graph-spill-probe'):
    if rows not in [2_000_000, 12_000_000]:
        raise ValueError('Spill graph supports 2M qualification or 12M scale-up')
    if not probe_name.startswith('graph-spill-probe') or Path(probe_name).name != probe_name:
        raise ValueError('Probe name must be a single graph-spill-probe directory name')
    out = root / 'training' / f'{arm}-{rows}' / (probe_name if probe else 'graph')
    indices = training_rows(root, arm, rows)
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / 'store_rows.u32.npy', indices)
    config = {'schema': 'openalex-source-graph-v2', 'rows': rows, 'arm': arm,
              'qualified_selection_sha256': sha256(root / 'qualified-selection/complete.json'),
              'vector_gather_sha256': sha256(root / 'candidate-pool/complete.json'),
              'store_rows_sha256': sha256(out / 'store_rows.u32.npy'), 'code_sha256': sha256(Path(__file__)),
              'k': 15, 'coarse_clusters': 64, 'discovery_rows': 100000, 'lloyd_iterations': 20,
              'spill_options': [2, 4, 8], 'partition_gate_mean_reachability': .995,
              'candidate_graph_degree': 128, 'intermediate_graph_degree': 256, 'local_iterations': 20,
              'max_cluster_rows': 4000000, 'rmm_allocation_limit_bytes': 20000000000,
              'whole_device_limit_bytes': 30000000000, 'maximum_scratch_gib': 12,
              'gate': {'mean_strict_recall_at_15_min': .99, 'p10_strict_recall_at_15_min': 14/15},
              'builder': 'seeded spherical coarse centroids; smallest qualified spill; per-cluster host-memmap cuVS nn_descent; fp32 cosine rerank and exact ID-deduplicating merge',
              'reference_implementation': '/data/latent-basemap/release/round-0262/basemap/round0226_cluster_spill_build.py',
              'local_nn_descent_api_source': 'https://raw.githubusercontent.com/rapidsai/cuvs/branch-25.02/cpp/src/neighbors/nn_descent.cuh',
              'test_queries_used': False, 'sampling_clusters': 'independent graph partitions, not a change to the selected training sampler'}
    write_json(out / 'contract.json', config)
    disk_guard(root, 14 * GIB)
    source = np.load(root / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    started = time.monotonic()
    with GpuLease(f'openalex-spill-{arm}-{rows}', root) as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import nn_descent, brute_force
        upstream = rmm.mr.CudaMemoryResource()
        limiter = rmm.mr.LimitingResourceAdaptor(upstream, config['rmm_allocation_limit_bytes'])
        statistics = rmm.mr.StatisticsResourceAdaptor(limiter)
        rmm.mr.set_current_device_resource(statistics)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        def progress(stage, **kw):
            lease.check(force=True)
            value = {'stage': stage, 'wall_seconds': time.monotonic() - started,
                     'rmm_peak_bytes': int(statistics.allocation_counts.peak_bytes), **kw}
            write_json(out / 'progress.json', value)
            print(json.dumps(value), flush=True)
        rng = np.random.default_rng(2026101503)
        discovery = cp.asarray(normalized(source, indices[:100000]))
        centers = discovery[cp.asarray(rng.choice(len(discovery), 64, replace=False))].copy()
        for iteration in range(20):
            sums = cp.zeros_like(centers)
            for begin in range(0, len(discovery), 4096):
                block = discovery[begin:begin + 4096]
                label = cp.argmax(block @ centers.T, axis=1)
                cp.add.at(sums, label, block)
            norm = cp.linalg.norm(sums, axis=1)
            empty = cp.asnumpy(cp.flatnonzero(norm == 0))
            for j, cell in enumerate(empty):
                sums[cell] = discovery[(iteration * 64 + j) % len(discovery)]
            centers = sums / cp.linalg.norm(sums, axis=1)[:, None]
            lease.check()
        del discovery, sums, block, label
        np.save(out / 'graph_centroids.f32.npy', cp.asnumpy(centers))
        assignment = np.lib.format.open_memmap(out / 'nearest_centroids.u16.npy', mode='w+', dtype='<u2', shape=(rows, 8))
        witnesses = rng.choice(rows, 512, replace=False).astype('<u4')
        query_cpu = normalized(source, indices[witnesses])
        query = cp.asarray(query_cpu)
        truth_ids = np.full((512, 15), rows, dtype='<u4')
        truth_scores = np.full((512, 15), -np.inf, dtype=np.float32)
        cpu_truth_ids = np.full((4, 15), rows, dtype='<u4')
        cpu_truth_scores = np.full((4, 15), -np.inf, dtype=np.float64)
        progress('source_partitions_and_exhaustive_truth')
        for begin in range(0, rows, 250000):
            end = min(begin + 250000, rows)
            host = normalized(source, indices[begin:end])
            data = cp.asarray(host)
            assigned = cp.argsort(-(data @ centers.T), axis=1, kind='stable')[:, :8]
            assignment[begin:end] = cp.asnumpy(assigned).astype('<u2')
            exact = brute_force.build(data, metric='inner_product')
            scores, found = brute_force.search(exact, query, 16)
            found = cp.asnumpy(cp.asarray(found)).astype('<u4') + begin
            scores = cp.asnumpy(cp.asarray(scores))
            truth_ids, truth_scores = merge_topk(truth_ids, truth_scores, found, scores, witnesses, rows)
            for j in range(4):
                cpu_scores = np.einsum('ij,j->i', host, query_cpu[j], dtype=np.float64)
                if begin <= witnesses[j] < end:
                    cpu_scores[int(witnesses[j]) - begin] = -np.inf
                chosen = np.argpartition(cpu_scores, -16)[-16:]
                cid, cscore = merge_topk(cpu_truth_ids[j:j+1], cpu_truth_scores[j:j+1],
                    (chosen + begin)[None], cpu_scores[chosen][None], witnesses[j:j+1], rows)
                cpu_truth_ids[j], cpu_truth_scores[j] = cid[0], cscore[0]
            del data, exact, scores, assigned, host
            lease.check()
        assignment.flush()
        for j in range(4):
            selected_values = normalized(source, indices[truth_ids[j]])
            selected_cos = np.einsum('ij,j->i', selected_values, query_cpu[j], dtype=np.float64)
            if selected_cos.min() < cpu_truth_scores[j].min() - 2e-6:
                raise ValueError('Streamed source truth disagrees with exhaustive CPU witness')
        np.save(out / 'audit_rows.u32.npy', witnesses)
        np.save(out / 'audit_truth.u32.npy', truth_ids)
        del centers, query
        reachability = []
        for spill in [2, 4, 8]:
            own = np.array(assignment[witnesses, :spill])
            other = np.array(assignment[truth_ids, :spill])
            reachable = np.any(own[:, None, :, None] == other[:, :, None, :], axis=(2, 3)).mean(axis=1)
            stat = {'spill': spill, 'mean_reachability': float(reachable.mean()), 'p10_reachability': float(np.quantile(reachable, .1))}
            reachability.append(stat)
            if stat['mean_reachability'] >= .995 and stat['p10_reachability'] >= 1:
                break
        else:
            write_json(out / 'partition-audit.json', {'status': 'failed', 'attempts': reachability})
            raise ValueError('Partition reachability gate failed; no graph fit')
        sizes = np.bincount(np.asarray(assignment[:, :spill]).ravel(), minlength=64)
        if sizes.max() > config['max_cluster_rows']:
            raise ValueError('Cluster capacity exceeded; refusing local graph allocation')
        write_json(out / 'partition-audit.json', {'status': 'passed', 'attempts': reachability, 'selected_spill': spill, 'cluster_sizes': sizes.tolist()})
        top_ids = np.lib.format.open_memmap(out / 'neighbors.u32.npy', mode='w+', dtype='<u4', shape=(rows, 15))
        top_cos = np.lib.format.open_memmap(out / 'neighbor_cosine.f32.npy', mode='w+', dtype='<f4', shape=(rows, 15))
        top_ids[:] = rows
        top_cos[:] = -np.inf
        scratch_path = out / 'cluster-scratch.f32.npy'
        cluster_receipts = []
        for cluster in range(64):
            # O(N*C*S) small integer scans avoid keeping a large duplicated
            # membership CSR. Vector bytes are read only for this partition.
            members = np.flatnonzero(np.any(assignment[:, :spill] == cluster, axis=1)).astype('<u4')
            if len(members) == 0:
                continue
            disk_guard(root, len(members) * 768 * 4 + GIB)
            scratch = np.lib.format.open_memmap(scratch_path, mode='w+', dtype='<f4', shape=(len(members), 768))
            for begin in range(0, len(members), 32768):
                take = members[begin:begin + 32768]
                scratch[begin:begin + len(take)] = normalized(source, indices[take])
            scratch.flush()
            del scratch
            scratch = np.load(scratch_path, mmap_mode='r')
            progress('local_graph', cluster=cluster, cluster_rows=len(members), spill=spill)
            t = time.monotonic()
            if len(members) <= 512:
                local = cp.asarray(scratch)
                _, raw = brute_force.search(brute_force.build(local, metric='inner_product'), local, min(128, len(local)))
                candidates = cp.asnumpy(cp.asarray(raw)).astype('<u4')
            else:
                index = nn_descent.build(nn_descent.IndexParams(metric='sqeuclidean', graph_degree=128,
                    intermediate_graph_degree=256, max_iterations=20, n_clusters=1), scratch)
                candidates = np.array(index.graph, dtype='<u4', copy=True)
                del index
                gc.collect()
                local = cp.asarray(scratch)
            if np.any(candidates >= len(members)):
                raise ValueError('Local graph returned invalid IDs')
            member_gpu = cp.asarray(members)
            for begin in range(0, len(members), 512):
                end = min(begin + 512, len(members))
                cand = cp.asarray(candidates[begin:end])
                scores = cp.einsum('bkd,bd->bk', local[cand], local[begin:end])
                global_rows = member_gpu[begin:end]
                old_ids = cp.asarray(top_ids[members[begin:end]])
                old_cos = cp.asarray(top_cos[members[begin:end]])
                new_ids, new_cos = merge_topk(old_ids, old_cos, member_gpu[cand], scores, global_rows, rows, cp)
                top_ids[members[begin:end]] = cp.asnumpy(new_ids)
                top_cos[members[begin:end]] = cp.asnumpy(new_cos)
                lease.check()
            top_ids.flush()
            top_cos.flush()
            cluster_receipts.append({'cluster': cluster, 'rows': len(members), 'graph_and_merge_seconds': time.monotonic() - t})
            del candidates, local, member_gpu, scratch, cand, scores, global_rows, old_ids, old_cos, new_ids, new_cos
            gc.collect()
            # Task-owned scratch only; the persisted graph and receipts remain.
            scratch_path.unlink()
            write_json(out / 'cluster-receipts.json', cluster_receipts)
        for begin in range(0, rows, 100000):
            block = np.array(top_ids[begin:begin + 100000])
            if (np.any(block >= rows) or np.any(block == np.arange(begin, begin + len(block))[:, None])
                    or np.any(np.diff(np.sort(block, axis=1), axis=1) == 0)):
                raise ValueError('Full graph structure check failed')
        got = np.array(top_ids[witnesses])
        recall = np.array([len(set(a) & set(b))/15 for a,b in zip(got, truth_ids)])
        audit = {'mean_strict_recall_at_15': float(recall.mean()), 'p10_strict_recall_at_15': float(np.quantile(recall,.1)),
                 'minimum_strict_recall_at_15': float(recall.min()), 'witnesses': 512}
        write_json(out / 'graph-audit.json', audit)
        if audit['mean_strict_recall_at_15'] < .99 or audit['p10_strict_recall_at_15'] < 14/15:
            raise ValueError('Large graph failed accuracy gate; do not train')
        progress('complete', **audit)
        rmm_peak = int(statistics.allocation_counts.peak_bytes)
    result = {**config, 'status': 'passed', 'selected_spill': spill, 'partition_audits': reachability,
              'audit_attempts': [audit], 'wall_seconds': time.monotonic() - started, 'rmm_peak_bytes': rmm_peak,
              'observed_device_peak_bytes': lease.peak_bytes, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'files': {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in sorted(out.glob('*.npy'))}}
    write_json(out / 'complete.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--rows', type=int, default=12000000)
    p.add_argument('--arm', choices=['uniform', 'cluster'], required=True)
    p.add_argument('--probe', action='store_true')
    p.add_argument('--probe-name', default='graph-spill-probe')
    a = p.parse_args()
    run(a.root, a.rows, a.arm, a.probe, a.probe_name)
