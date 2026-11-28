"""Source-space hierarchy baseline and equal-population global coverage.

Learn spherical centroids using only eligible native training anchors. Stream
the full corpus once into compact labels; never create an embedding copy.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import gc
import hashlib
import mmap
from pathlib import Path
import sys
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease

OUT = H/'monet-source-partitions-v1'
SOURCE = H/'monet-global-coverage-v1'
D = Path('/data2/monet')
N = 103816750
SPLIT = 19344847
BLOCK = 131072


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def normalize(raw):
    data = np.array(raw, np.float32, order='C', copy=True)
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    assert np.isfinite(data).all() and np.all(norms > 0)
    data /= norms
    return data


def fit(x, k, seed, name, lease):
    check(); start = time.monotonic(); rng = np.random.default_rng(seed)
    n = len(x); assert n >= k
    selected = []; best = torch.full((n,), -torch.inf, device='cuda', dtype=torch.float64)
    row = int(rng.integers(n)); centers = []
    for _ in range(k):
        selected.append(row); center = x[row]/torch.linalg.vector_norm(x[row]); centers.append(center)
        best = torch.maximum(best, x @ center)
        probability = torch.clamp(1-best, min=0).cpu().numpy(); probability[selected] = 0
        if len(selected) < k:
            assert probability.sum() > 0
            row = int(rng.choice(n, p=probability/probability.sum()))
    centers = torch.stack(centers); membership = torch.zeros((n, k), device='cuda', dtype=torch.float64)
    rows = torch.arange(n, device='cuda'); previous = -np.inf; objectives = []
    for iteration in range(30):
        check(); lease.check(); similarity = x @ centers.T
        value, labels = similarity.max(1); objective = float(value.mean())
        assert objective >= previous-2e-12; previous = objective; objectives.append(objective)
        membership.zero_(); membership[rows, labels] = 1
        counts = membership.sum(0); sums = membership.T @ x
        empty = torch.nonzero(counts == 0).flatten()
        if len(empty):
            weakest = torch.argsort(value)[:len(empty)]
            sums[empty] = x[weakest]
        norms = torch.linalg.vector_norm(sums, dim=1, keepdim=True); assert torch.all(norms > 0)
        centers = sums/norms
        write(OUT/'progress.json', {'status': 'training_source_partition_centroids', 'utc': now(),
              'model': name, 'iteration': iteration+1, 'iterations': 30, 'rows': n, 'clusters': k})
    # CPU centroid reconstruction uses the last memberships, independent of GPU GEMM.
    cpu = x.cpu().numpy(); last = labels.cpu().numpy(); result = centers.cpu().numpy()
    error = 0.
    for label in range(k):
        if np.any(last == label):
            center = cpu[last == label].sum(0); center /= np.linalg.norm(center)
            error = max(error, float(abs(center-result[label]).max()))
    assert error <= 1e-12
    similarity = x @ centers.T; final = similarity.argmax(1).cpu().numpy()
    objective = float(similarity.max(1).values.mean()); assert objective >= previous-2e-12
    return result, final, {'rows': n, 'clusters': k, 'seed': seed, 'iterations': 30,
             'objective_history': objectives+[objective], 'CPU_centroid_max_error': error,
             'seconds': time.monotonic()-start, 'initial_training_local_rows': selected,
             'final_cluster_counts': np.bincount(final, minlength=k).tolist()}


def analyze(labels, counts, prototypes):
    check(); specs = read(SOURCE/'query-roles.json'); query = np.load(SOURCE/'query-vectors.f32.npy').astype(np.float64)
    offsets = np.load(SOURCE/'truth-indptr.u32.npy'); truth = np.load(SOURCE/'truth-indices.u32.npy')
    mass = np.load(SOURCE/'truth-weights.f64.npy')
    flat_score = query @ prototypes['flat'].T; coarse_score = query @ prototypes['coarse'].T
    flat_route = np.argsort(-flat_score, axis=1, kind='stable')[:, :2]
    coarse_route = np.argsort(-coarse_score, axis=1, kind='stable')[:, :2]
    child_score = np.einsum('nd,nkd->nk', query, prototypes['children'][coarse_route[:, 0]])
    child_route = np.argsort(-child_score, axis=1, kind='stable')[:, :2]+4*coarse_route[:, :1]
    alternative_score = np.einsum('nd,nkd->nk', query, prototypes['children'][coarse_route[:, 1]])
    across = np.stack([child_route[:, 0], 4*coarse_route[:, 1]+alternative_score.argmax(1)], axis=1)
    definitions = {'flat1': ('flat', flat_route[:, :1]), 'flat2': ('flat', flat_route),
                   'hierarchy1': ('hierarchy', child_route[:, :1]), 'hierarchy2_siblings': ('hierarchy', child_route),
                   'hierarchy2_parents': ('hierarchy', across), 'coarse1': ('coarse', coarse_route[:, :1]),
                   'coarse2': ('coarse', coarse_route)}
    rows = []; result = {}
    radius = H/'monet-global-radius-v1'
    while not (radius/'terminal.json').exists(): check(); time.sleep(5)
    assert read(radius/'terminal.json')['status'] == 'complete'
    radius_record = read(radius/'summary.json')
    geometries = {}
    for d in [2, 3]:
        folder = radius/f'{d}d'; record = read(folder/'complete.json')
        for name, digest in record['files'].items(): checked(folder/name, digest)
        edges = np.load(folder/'source-truth-edge-indices.u32.npy')
        for mode in ['regional_center', 'native_query']:
            lower = np.load(folder/f'{mode}-lower.u32.npy'); upper = np.load(folder/f'{mode}-upper.u32.npy')
            geometries[d, mode] = (edges, lower.astype(np.int64), upper.astype(np.int64))
    for name, (kind, routes) in definitions.items():
        local = []
        for q, spec in enumerate(specs):
            lo, hi = offsets[q:q+2]; neighbors = truth[lo:hi]; weights = mass[lo:hi]
            source_labels = labels['hierarchy'][neighbors]//4 if kind == 'coarse' else labels[kind][neighbors]
            assert np.all(source_labels < (32 if kind == 'coarse' else 128))
            population = int(counts[kind][routes[q]].sum())
            coverage = float(weights[np.isin(source_labels, routes[q])].sum()/15)
            item = {**spec, 'mode': name, 'population': population, 'global_source15_coverage': coverage}
            for mode in ['regional_center', 'native_query']:
                edges, lower, upper = geometries[spec['dimension'], mode]
                where = np.searchsorted(edges, np.arange(lo, hi)); np.testing.assert_array_equal(edges[where], np.arange(lo, hi))
                credit = np.clip((population-lower[where])/(upper[where]-lower[where]), 0., 1.)
                item[f'equal_population_{mode}_coverage'] = float(weights @ credit/15)
            local.append(item)
        rows.extend(local)
        result[name] = {}
        for d in [2, 3]:
            selected = [r for r in local if r['dimension'] == d]
            result[name][str(d)] = {k: float(np.mean([r[k] for r in selected])) for k in
                ['population', 'global_source15_coverage', 'equal_population_regional_center_coverage', 'equal_population_native_query_coverage']}
            result[name][str(d)]['population_p10_median_p90'] = np.quantile([r['population'] for r in selected], [.1, .5, .9]).tolist()
    write(OUT/'coverage-rows.json', rows)
    return {'modes': result, 'radius_summary_sha256': sha(radius/'summary.json'), 'coverage_rows_sha256': sha(OUT/'coverage-rows.json')}


def run():
    start = time.monotonic(); plan = read(H/'monet-source-partitions-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    source_record = read(SOURCE/'summary.json')
    for name, digest in source_record['files'].items(): checked(SOURCE/name, digest)
    eligible = np.load(SOURCE/'eligible-reference.bool.npy')
    native_ids = np.load(D/'random-clip-4m/pool_pos.npy', mmap_mode='r')
    possible = np.flatnonzero(eligible[native_ids]); rng = np.random.default_rng(2026101908)
    train = np.sort(rng.choice(possible, 100000, replace=False)).astype(np.uint32)
    rows = native_ids[train].astype(np.uint32); assert len(np.unique(rows)) == len(rows) and eligible[rows].all()
    np.save(OUT/'training-anchor-indices.u32.npy', train); np.save(OUT/'training-fullpos.u32.npy', rows)
    mm = np.load(D/'pool-20m/clip512.f32.npy', mmap_mode='r'); train_data = normalize(mm[rows]); del mm
    np.save(OUT/'training-vector-digest.u8.npy', np.frombuffer(hashlib.sha256(memoryview(train_data).cast('B')).digest(), np.uint8))
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.use_deterministic_algorithms(True)
    lease = None
    while lease is None:
        check(); candidate = Lease('hierarchy-monet-source-partitions')
        try: candidate.__enter__(); lease = candidate
        except (BlockingIOError, RuntimeError, AssertionError) as error:
            if not any(t in str(error) for t in ['temporarily unavailable', 'GPU owner', 'compute process']): raise
            write(OUT/'progress.json', {'status': 'waiting_for_GPU_ownership', 'utc': now(), 'reason': str(error)}); time.sleep(5)
    try:
        torch.cuda.set_per_process_memory_fraction(.4); torch.cuda.reset_peak_memory_stats()
        x = torch.from_numpy(train_data.astype(np.float64)).to('cuda'); fitted = {}
        flat, flat_assignment, fitted['flat128'] = fit(x, 128, 2026101909, 'flat128', lease)
        coarse, coarse_assignment, fitted['coarse32'] = fit(x, 32, 2026101910, 'coarse32', lease)
        children = []
        for parent in range(32):
            chosen = np.flatnonzero(coarse_assignment == parent)
            child, child_assignment, record = fit(x[torch.from_numpy(chosen).to('cuda')], 4, 2026101911+parent, f'child{parent}', lease)
            children.append(child); fitted[f'child{parent}'] = record
        children = np.stack(children)
        # Exact full replay of the smaller coarse fit before any query coverage.
        repeated, assignments, replay = fit(x, 32, 2026101910, 'coarse32_replay', lease)
        np.testing.assert_array_equal(repeated, coarse); np.testing.assert_array_equal(assignments, coarse_assignment)
        fitted['coarse_replay_bit_exact'] = True
        prototypes = {'flat': flat, 'coarse': coarse, 'children': children}
        for name, array in prototypes.items(): np.save(OUT/f'{name}-centroids.f64.npy', array)
        write(OUT/'training-complete.json', {'status': 'complete', 'utc': now(), 'fits': fitted,
              'query_features_used_in_fit': False, 'centroid_hashes': {name: sha(OUT/f'{name}-centroids.f64.npy') for name in prototypes}})
        del x, train_data; gc.collect(); torch.cuda.empty_cache()
        all_centroids = np.concatenate([flat, coarse, children.reshape(128, 512)])
        centroids = torch.from_numpy(all_centroids).to('cuda')
        labels = {name: np.lib.format.open_memmap(OUT/f'{name}-labels.u8.npy', mode='w+', dtype=np.uint8, shape=(N,)) for name in ['flat', 'hierarchy']}
        for array in labels.values(): array[:] = 255
        counts = {name: np.zeros(128, np.int64) for name in labels}; hashes = {}; processed = 0; cpu_error = 0.
        for part, offset in [('pool-20m', 0), ('pool-complement-88m', SPLIT)]:
            path = D/part/'clip512.f32.npy'; mm = np.load(path, mmap_mode='r'); digest = hashlib.sha256()
            with path.open('rb') as f: digest.update(f.read(mm.offset))
            for begin in range(0, len(mm), BLOCK):
                check(); lease.check(); end = min(begin+BLOCK, len(mm)); raw = mm[begin:end]
                digest.update(memoryview(raw).cast('B')); mask = eligible[offset+begin:offset+end]
                positions = np.flatnonzero(mask).astype(np.uint32)+np.uint32(offset+begin)
                if len(positions):
                    vectors = normalize(raw[mask]).astype(np.float64); gpu = torch.from_numpy(vectors).to('cuda')
                    scores = gpu @ centroids.T
                    flat_id = scores[:, :128].argmax(1); coarse_id = scores[:, 128:160].argmax(1)
                    child_scores = scores[:, 160:].reshape(-1, 32, 4)[torch.arange(len(positions), device='cuda'), coarse_id]
                    hierarchy_id = 4*coarse_id+child_scores.argmax(1)
                    witness = np.unique(np.linspace(0, len(positions)-1, 32).astype(int))
                    oracle = vectors[witness] @ all_centroids.T
                    observed = scores[witness].cpu().numpy(); error = float(abs(oracle-observed).max())
                    assert error <= 1e-12; cpu_error = max(cpu_error, error)
                    expected_flat = oracle[:, :128].argmax(1); expected_coarse = oracle[:, 128:160].argmax(1)
                    expected_hier = 4*expected_coarse+oracle[:, 160:].reshape(-1, 32, 4)[np.arange(len(witness)), expected_coarse].argmax(1)
                    for name, index, expected in [('flat', flat_id, expected_flat), ('hierarchy', hierarchy_id, expected_hier)]:
                        array = index.cpu().numpy().astype(np.uint8); np.testing.assert_array_equal(array[witness], expected)
                        labels[name][positions] = array; counts[name] += np.bincount(array, minlength=128)
                    processed += len(positions)
                    del vectors, gpu, scores, flat_id, coarse_id, child_scores, hierarchy_id
                del raw; mm._mmap.madvise(mmap.MADV_DONTNEED)
                write(OUT/'progress.json', {'status': 'streaming_source_partition_assignments', 'utc': now(),
                      'full_rows_processed': offset+end, 'total_full_rows': N, 'eligible_rows_processed': processed,
                      'CPU_witness_max_score_error': cpu_error})
            hashes[str(path)] = digest.hexdigest(); del mm
        assert hashes == source_record['source_embedding_sha256'] and processed == source_record['reference_rows']
        for name, array in labels.items():
            array.flush(); assert int(counts[name].sum()) == processed
            assert np.all(array[~eligible] == 255) and np.all(array[eligible] < 128)
            np.save(OUT/f'{name}-counts.i64.npy', counts[name])
        counts['coarse'] = counts['hierarchy'].reshape(32, 4).sum(1)
        allocated = torch.cuda.max_memory_allocated(); reserved = torch.cuda.max_memory_reserved()
        del centroids; torch.cuda.empty_cache(); lease.check()
    except BaseException:
        lease.__exit__(*sys.exc_info()); raise
    else: lease.__exit__(None, None, None)
    result = analyze(labels, counts, prototypes)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, **result,
          'eligible_reference_rows': processed, 'training_rows': 100000, 'training_receipt_sha256': sha(OUT/'training-complete.json'),
          'source_embedding_sha256': hashes, 'CPU_assignment_witnesses_per_source_block': 32, 'CPU_max_score_error': cpu_error,
          'GPU_peak_allocated_bytes': allocated, 'GPU_peak_reserved_bytes': reserved, 'sampled_whole_device_peak_bytes': lease.peak,
          'files': {p.name: sha(p) for p in OUT.glob('*.npy')}, 'confirmation_quality_opened': False,
          'scope': 'Source-space spherical clustering baseline: flat128 versus coarse32 with4children each, trained on100K eligible native training anchors. Fullcorpusassignment andglobal512developmentquery coverage only. Not HSNE/HUMAP, not fittedmaprecall, and no hierarchy promotion.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
