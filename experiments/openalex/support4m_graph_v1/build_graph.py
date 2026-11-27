"""Build qualified4M-anchor affinities and shared development placement neighbors."""
from datetime import datetime, timezone
from dataclasses import asdict
import json
import os
from pathlib import Path
import resource
import signal
import time
import traceback
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import numpy as np
from common import ROOT, disk_guard, sha256, write_json
from safe_gpu_lease import WaitingGpuLease
from local_placement_probe import normalize
from prepare_support import CAMPAIGN, STUDY, CODE

_last_check = 0.
_stage_deadline = 1792283127


def guard():
    global _last_check
    if time.time() >= min(_stage_deadline, 1792283127):
        raise TimeoutError('Campaign deadline')
    if time.monotonic() - _last_check > 5:
        fields = {line.split(':')[0]: line.split(':')[1].strip() for line in Path('/proc/meminfo').read_text().splitlines()}
        if int(fields['MemAvailable'].split()[0]) * 1024 < 16 * 2**30:
            raise MemoryError('Host memory below16GiB floor')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 48 * 2**30:
            raise MemoryError('Graph host RSS above48GiB')
        disk_guard(ROOT)
        _last_check = time.monotonic()


def interrupt(*args):
    raise InterruptedError('Large-anchor preparation interrupted; incomplete artifacts preserved')


def run():
    global _stage_deadline
    started = time.monotonic()
    plan = json.loads((STUDY / 'contract.json').read_text())
    execution = json.loads((STUDY / 'execution.json').read_text())
    window = json.loads((STUDY / 'window.json').read_text())
    if sha256(STUDY / 'contract.json') != execution['contract_sha256'] or window['contract_sha256'] != execution['contract_sha256']:
        raise ValueError('Changed graph execution binding')
    if sha256(CODE / 'manifest.json') != execution['manifest_sha256']:
        raise ValueError('Changed graph code manifest')
    for name, digest in json.loads((CODE / 'manifest.json').read_text()).items():
        if sha256(CODE / name) != digest:
            raise ValueError('Changed frozen graph source')
    _stage_deadline = window['deadline_timestamp']
    assert _stage_deadline <= min(window['started_timestamp'] + 3600, 1792283127)
    assert plan['anchors'] == 4000000 and plan['rmm_allocation_limit_bytes'] == 28000000000
    for name, digest in plan['prepared_files'].items():
        if sha256(STUDY / name) != digest:
            raise ValueError('Changed prepared anchors')
    if sha256(ROOT / 'qualified-selection/complete.json') != plan['qualified_receipt_sha256']:
        raise ValueError('Changed qualified selection')
    panel = CAMPAIGN / 'density-2m-v1'
    if sha256(panel / 'contract.json') != plan['density_panel_contract_sha256']:
        raise ValueError('Changed density panel')
    panel_plan = json.loads((panel / 'contract.json').read_text())
    for name, digest in panel_plan['prepared_files'].items():
        if sha256(panel / name) != digest:
            raise ValueError('Changed panel identities')
    anchors = np.load(STUDY / 'anchor_store_rows.u32.npy')
    refs = np.load(panel / 'reference_store_rows.u32.npy')
    queries = np.load(panel / 'query_store_rows.u32.npy')
    evaluation = np.concatenate([refs, queries])
    if len(anchors) != 4000000 or len(evaluation) != 2005000:
        raise ValueError('Changed role counts')
    pool = np.load(ROOT / 'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')
    np.testing.assert_array_equal(anchors, pool[:len(anchors)])
    witness_store = np.array(pool[14000000:14000512])
    if np.intersect1d(witness_store, evaluation).size or np.intersect1d(witness_store, anchors).size:
        raise ValueError('Search-calibration role overlap')
    source_path = ROOT / 'candidate-pool/embeddings.f16.npy'
    source_receipt = json.loads((ROOT / 'candidate-pool/complete.json').read_text())
    if sha256(source_path) != source_receipt['files'][source_path.name]['sha256']:
        raise ValueError('Changed source vectors')
    source = np.load(source_path, mmap_mode='r')
    resource_plan = json.loads((STUDY / 'resource-admission.json').read_text())
    if sha256(STUDY / 'resource-admission.json') != execution['resource_admission_sha256']:
        raise ValueError('Changed graph resource receipt')
    if resource_plan['large_contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Changed resource admission')
    disk_guard(ROOT, resource_plan['additional_storage_plan_gib'] * 2**30)
    out = STUDY / 'graph'; out.mkdir(exist_ok=False)
    placement = STUDY / 'placement-search'; placement.mkdir(exist_ok=False)
    graph_witnesses = np.sort(np.random.default_rng(2026101807).choice(len(anchors), 512, replace=False))
    binding = {'status': 'registered', 'anchors': len(anchors), 'stored_k': 300,
        'metric': '1-dot of fp32-renormalized original fp16; CAGRA candidate search and fp32 cosine rerank',
        'large_contract_sha256': sha256(STUDY / 'contract.json'),
        'resource_admission_sha256': sha256(STUDY / 'resource-admission.json'),
        'anchor_ids_sha256': sha256(STUDY / 'anchor_store_rows.u32.npy'),
        'source_vectors_sha256': source_receipt['files'][source_path.name]['sha256'],
        'code_sha256': sha256(Path(__file__)), 'graph_witness_rows': graph_witnesses.tolist(),
        'placement_calibration_store_rows': witness_store.tolist(), 'final_test_queries_used': False}
    write_json(out / 'contract.json', binding)
    x = np.lib.format.open_memmap(out / 'anchor-vectors.f32.npy', mode='w+', dtype='<f4', shape=(len(anchors), 768))
    for begin in range(0, len(anchors), 32768):
        guard(); end = min(begin + 32768, len(anchors))
        x[begin:end] = normalize(source[anchors[begin:end]])
    x.flush()
    q_witness = normalize(source[witness_store])
    # Independent CPU arithmetic witnesses are computed before reserving the GPU.
    cpu_boundaries = {'graph': [], 'placement': []}
    for qi in range(4):
        dots = np.einsum('nd,d->n', x, x[graph_witnesses[qi]], dtype=np.float64)
        dots[graph_witnesses[qi]] = -np.inf
        cpu_boundaries['graph'].append({str(k): float(np.partition(dots, -k)[-k]) for k in [90, 300]})
        dots = np.einsum('nd,d->n', x, q_witness[qi], dtype=np.float64)
        cpu_boundaries['placement'].append(float(np.partition(dots, -30)[-30]))
        guard()
    neighbors = np.lib.format.open_memmap(out / 'neighbors.u32.npy', mode='w+', dtype='<u4', shape=(len(anchors), 300))
    distance = np.lib.format.open_memmap(out / 'cosine-distance.f32.npy', mode='w+', dtype='<f4', shape=neighbors.shape)
    nearest = np.lib.format.open_memmap(placement / 'nearest.u32.npy', mode='w+', dtype='<u4', shape=(len(evaluation), 30))
    similarity = np.lib.format.open_memmap(placement / 'cosine.f32.npy', mode='w+', dtype='<f4', shape=nearest.shape)
    gpu_started = time.monotonic()
    with WaitingGpuLease('openalex-refined-support4m-graph', ROOT, _stage_deadline, STUDY / 'gpu-admission-waits.jsonl') as lease:
        gpu_work_started = time.monotonic()
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra, brute_force
        statistics_mr = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit = rmm.mr.LimitingResourceAdaptor(statistics_mr, plan['rmm_allocation_limit_bytes'])
        rmm.mr.set_current_device_resource(limit)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        data = cp.asarray(x)
        lease.check(force=True)
        write_json(STUDY / 'preparation-progress.json', {'status': 'building_index', 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat()})
        index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
            graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
        cp.cuda.Stream.null.synchronize()
        lease.check(force=True)
        write_json(STUDY / 'gpu-allocation-observation.json', {'status': 'index_built',
            'RMM': asdict(statistics_mr.allocation_counts), 'observed_whole_device_peak_bytes': lease.peak_bytes,
            'updated_utc': datetime.now(timezone.utc).isoformat()})
        exact = brute_force.build(data, metric='inner_product')
        def exact_ids(query, k, own=None):
            collected = []
            for begin in range(0, len(query), 64):
                guard(); end = min(begin + 64, len(query))
                _, raw = brute_force.search(exact, cp.asarray(query[begin:end]), k + (own is not None))
                result = cp.asnumpy(cp.asarray(raw))
                if own is not None:
                    result = np.stack([row[row != me][:k] for row, me in zip(result, own[begin:end])])
                collected.append(result[:, :k]); lease.check()
            return np.concatenate(collected)
        graph_truth = exact_ids(x[graph_witnesses], 300, graph_witnesses)
        placement_truth = exact_ids(q_witness, 30)
        for qi in range(4):
            for k in [90, 300]:
                selected = np.einsum('nd,d->n', x[graph_truth[qi, :k]], x[graph_witnesses[qi]], dtype=np.float64)
                if selected.min() < cpu_boundaries['graph'][qi][str(k)] - 2e-6:
                    raise ValueError('Graph truth disagrees with full CPU witness')
            selected = np.einsum('nd,d->n', x[placement_truth[qi]], q_witness[qi], dtype=np.float64)
            if selected.min() < cpu_boundaries['placement'][qi] - 2e-6:
                raise ValueError('Placement truth disagrees with full CPU witness')
        def lookup(query, k, candidates, params, own=None):
            found, similarities = [], []
            for begin in range(0, len(query), 128):
                guard(); end = min(begin + 128, len(query))
                batch = cp.asarray(query[begin:end])
                _, raw = cagra.search(params, index, batch, candidates)
                candidate = cp.asarray(raw).astype(cp.int64); candidate.sort(axis=1)
                if bool(cp.any(candidate >= len(anchors))):
                    raise ValueError('Invalid neighbor candidate')
                cosine = cp.einsum('qkd,qd->qk', data[candidate], batch)
                duplicate = cp.zeros(candidate.shape, dtype=bool)
                duplicate[:, 1:] = candidate[:, 1:] == candidate[:, :-1]
                if own is not None:
                    duplicate |= candidate == cp.asarray(own[begin:end])[:, None]
                cosine[duplicate] = -cp.inf
                order = cp.argsort(-cosine, axis=1, kind='stable')[:, :k]
                chosen = cp.take_along_axis(candidate, order, axis=1)
                score = cp.take_along_axis(cosine, order, axis=1)
                if not bool(cp.isfinite(score).all()):
                    raise ValueError('Insufficient distinct non-self candidates')
                found.append(cp.asnumpy(chosen).astype(np.uint32)); similarities.append(cp.asnumpy(score))
                lease.check()
            return np.concatenate(found), np.concatenate(similarities)
        graph_attempts = []
        for itopk, width in [(1024, 8), (2048, 16), (4096, 32)]:
            graph_params = cagra.SearchParams(itopk_size=itopk, search_width=width, max_queries=128)
            found, _ = lookup(x[graph_witnesses], 300, 512, graph_params, graph_witnesses)
            quality = {}
            for k in [90, 300]:
                recall = np.array([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(found, graph_truth)])
                quality[str(k)] = {'mean': float(recall.mean()), 'p10': float(np.quantile(recall, .1)), 'minimum': float(recall.min())}
            graph_attempts.append({'itopk': itopk, 'width': width, 'quality': quality})
            write_json(out / 'search-audits.json', graph_attempts)
            if all(v['mean'] >= .995 and v['p10'] >= .98 for v in quality.values()):
                break
        else:
            raise ValueError('Large-anchor graph accuracy gate failed')
        placement_attempts = []
        for itopk, width in [(256, 4), (512, 8), (1024, 16), (2048, 32)]:
            placement_params = cagra.SearchParams(itopk_size=itopk, search_width=width, max_queries=128)
            found, _ = lookup(q_witness, 30, 128, placement_params)
            recall = np.array([len(set(a) & set(b)) / 30 for a, b in zip(found, placement_truth)])
            quality = {'mean': float(recall.mean()), 'p10': float(np.quantile(recall, .1)), 'minimum': float(recall.min())}
            placement_attempts.append({'itopk': itopk, 'width': width, **quality})
            write_json(placement / 'search-audits.json', placement_attempts)
            if quality['mean'] >= .995 and quality['p10'] >= 1:
                break
        else:
            raise ValueError('Large-anchor placement accuracy gate failed')
        for begin in range(0, len(anchors), 8192):
            end = min(begin + 8192, len(anchors)); own = np.arange(begin, end)
            found, scores = lookup(x[begin:end], 300, 512, graph_params, own)
            neighbors[begin:end], distance[begin:end] = found, np.maximum(0, 1 - scores)
            write_json(STUDY / 'preparation-progress.json', {'status': 'building_anchor_graph', 'rows': end,
                'total': len(anchors), 'seconds': time.monotonic() - started})
        neighbors.flush(); distance.flush()
        for begin in range(0, len(evaluation), 8192):
            end = min(begin + 8192, len(evaluation))
            nearest[begin:end], similarity[begin:end] = lookup(normalize(source[evaluation[begin:end]]), 30, 128, placement_params)
            write_json(STUDY / 'preparation-progress.json', {'status': 'searching_evaluation_to_anchors', 'rows': end,
                'total': len(evaluation), 'seconds': time.monotonic() - started})
        nearest.flush(); similarity.flush(); cp.cuda.Stream.null.synchronize(); lease.check(force=True)
        allocation_counts = asdict(statistics_mr.allocation_counts)
        assert allocation_counts['peak_bytes'] <= plan['rmm_allocation_limit_bytes']
        gpu_work_seconds = time.monotonic() - gpu_work_started
        write_json(STUDY / 'gpu-allocation-observation.json', {'status': 'GPU_work_complete',
            'RMM': allocation_counts, 'observed_whole_device_peak_bytes': lease.peak_bytes,
            'updated_utc': datetime.now(timezone.utc).isoformat()})
        del exact, index, data
        import gc
        gc.collect()
        cp.cuda.Stream.null.synchronize()
    for ids, scores, self_excluded, increasing in [(neighbors, distance, True, True), (nearest, similarity, False, False)]:
        for begin in range(0, len(ids), 8192):
            guard(); end = min(begin + 8192, len(ids)); batch = ids[begin:end]
            ordered = np.sort(batch, axis=1)
            if np.any(batch >= len(anchors)) or np.any(np.diff(ordered, axis=1) == 0):
                raise ValueError('Invalid persisted neighbor identities')
            if self_excluded and np.any(batch == np.arange(begin, end)[:, None]):
                raise ValueError('Persisted graph contains self edge')
            delta = np.diff(scores[begin:end], axis=1)
            if not np.isfinite(scores[begin:end]).all() or np.any(delta < 0 if increasing else delta > 0):
                raise ValueError('Invalid persisted neighbor distances')
    write_json(out / 'complete.json', {**binding, 'status': 'complete', 'audits': graph_attempts,
        'cpu_fp64_witnesses': cpu_boundaries['graph'], 'peak_device_bytes': lease.peak_bytes,
        'files': {p.name: sha256(p) for p in out.glob('*.npy')}})
    write_json(placement / 'complete.json', {**binding, 'status': 'complete', 'evaluation_rows': len(evaluation),
        'reference_rows': len(refs), 'query_rows': len(queries), 'audits': placement_attempts,
        'cpu_fp64_witnesses': cpu_boundaries['placement'], 'panel_contract_sha256': sha256(panel / 'contract.json'),
        'files': {p.name: sha256(p) for p in placement.glob('*.npy')}})
    write_json(STUDY / 'preparation-complete.json', {'status': 'complete', 'anchors': len(anchors),
        'seconds_total': time.monotonic() - started, 'seconds_since_gpu_admission': time.monotonic() - gpu_started,
        'GPU_work_seconds': gpu_work_seconds, 'GPU_admission_wait_seconds': gpu_work_started - gpu_started,
        'RMM_allocation_counts': allocation_counts,
        'peak_device_bytes': lease.peak_bytes, 'graph_receipt_sha256': sha256(out / 'complete.json'),
        'placement_receipt_sha256': sha256(placement / 'complete.json'), 'final_test_queries_used': False})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    try:
        run()
    except Exception:
        write_json(STUDY / 'failure.json', {'status': 'failed', 'utc': datetime.now(timezone.utc).isoformat(),
            'traceback': traceback.format_exc(), 'partial_artifacts_preserved': True})
        raise
