"""GPU stages for the nested2M-reference development-density stress test."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import time
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np

from common import ROOT, disk_guard, sha256, write_json
from gpu import GpuLease
from validation_truth import boundary_members

CAMPAIGN = ROOT / 'research/fidelity-20261017'
PANEL = CAMPAIGN / 'density-2m-v1'
_last_host_check = 0.


def check_time():
    global _last_host_check
    if time.time() >= datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp():
        raise TimeoutError('Campaign deadline reached')
    if time.monotonic() - _last_host_check > 5:
        fields = {line.split(':')[0]: line.split(':')[1].strip() for line in Path('/proc/meminfo').read_text().splitlines()}
        if int(fields['MemAvailable'].split()[0]) * 1024 < 16 * 2**30:
            raise MemoryError('Host available memory below16GiB campaign floor')
        disk_guard(ROOT)
        _last_host_check = time.monotonic()


def interrupt(*args):
    raise InterruptedError('Density stage interrupted; incomplete output preserved')


def normalized(values):
    x = np.array(values, dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite normalized input')
    return x


def load_panel():
    contract = json.loads((PANEL / 'contract.json').read_text())
    audit = json.loads((PANEL / 'panel-audit.json').read_text())
    if audit['status'] != 'passed' or audit['contract_sha256'] != sha256(PANEL / 'contract.json'):
        raise ValueError('Unqualified panel identity')
    for name, digest in contract['prepared_files'].items():
        if sha256(PANEL / name) != digest:
            raise ValueError('Changed panel arrays')
    if sha256(ROOT / 'qualified-selection/complete.json') != contract['qualified_receipt_sha256']:
        raise ValueError('Changed qualified population')
    refs = np.load(PANEL / 'reference_store_rows.u32.npy')
    queries = np.load(PANEL / 'query_store_rows.u32.npy')
    if len(refs) != 2000000 or not np.array_equal(queries, np.arange(250000, 255000)):
        raise ValueError('Panel roles changed')
    if np.any((refs >= 250000) & (refs < 260000)):
        raise ValueError('Evaluation query used as reference')
    return contract, refs, queries


def source_store():
    path = ROOT / 'candidate-pool/embeddings.f16.npy'
    receipt = json.loads((ROOT / 'candidate-pool/complete.json').read_text())
    if sha256(path) != receipt['files']['embeddings.f16.npy']['sha256']:
        raise ValueError('Changed source embeddings')
    return np.load(path, mmap_mode='r')


def truth():
    stage_started = time.monotonic()
    contract, refs, queries = load_panel()
    out = PANEL / 'source-truth'
    out.mkdir(exist_ok=False)
    binding = {'panel_contract_sha256': sha256(PANEL / 'contract.json'),
        'code_sha256': sha256(Path(__file__)), 'queries': len(queries), 'references': len(refs),
        'source_k': 15, 'source_tolerance': 1e-12, 'final_test_queries_used': False,
        'metric': 'original fp16 -> numpy fp32 normalization -> exhaustive fp64 dots',
        'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out / 'contract.json', binding)
    store = source_store()
    x = np.empty((len(refs), 768), dtype=np.float32)
    for begin in range(0, len(refs), 32768):
        check_time()
        end = min(begin + 32768, len(refs))
        x[begin:end] = normalized(store[refs[begin:end]])
    q = normalized(store[queries])
    prior = ROOT / 'validation/source-truth'
    old = json.loads((prior / 'complete.json').read_text())
    for name, info in old['files'].items():
        if sha256(prior / name) != info['sha256']:
            raise ValueError('Original source truth changed')
    old_offsets = np.load(prior / 'offsets.u64.npy')
    old_ids = np.load(prior / 'reference_indices.u32.npy')
    old_mass = np.load(prior / 'mass.f64.npy')
    old_boundary = np.load(prior / 'boundary.f64.npy')
    # Compute independent witnesses before reserving the GPU.
    expected = {}
    for qi in [0, 1, 271, 4999]:
        score_cpu = np.einsum('nd,d->n', x, q[qi], dtype=np.float64)
        expected[qi] = boundary_members(score_cpu)
        prefix_ids, prefix_mass, prefix_boundary = boundary_members(score_cpu[:250000])
        a0, b0 = int(old_offsets[qi]), int(old_offsets[qi + 1])
        np.testing.assert_array_equal(prefix_ids, old_ids[a0:b0])
        np.testing.assert_allclose(prefix_mass, old_mass[a0:b0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(prefix_boundary, old_boundary[qi], rtol=0, atol=1e-12)
    offsets, indices, masses, boundaries = [0], [], [], []
    started = time.monotonic()
    disk_guard(ROOT, 2**30)
    with GpuLease('openalex-density2m-source-truth', ROOT) as lease:
        import torch
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        reference = torch.empty(x.shape, dtype=torch.float64, device='cuda')
        for begin in range(0, len(x), 32768):
            end = min(begin + 32768, len(x))
            reference[begin:end] = torch.from_numpy(x[begin:end]).cuda().double()
            lease.check(); check_time()
        for begin in range(0, len(q), 64):
            check_time()
            end = min(begin + 64, len(q))
            query = torch.from_numpy(q[begin:end].astype(np.float64)).cuda()
            score = query @ reference.T
            boundary = torch.topk(score, 15, dim=1, largest=True, sorted=False).values.min(dim=1).values
            inside = score > boundary[:, None] + 1e-12
            tied = torch.abs(score - boundary[:, None]) <= 1e-12
            strict_count = inside.sum(dim=1)
            tie_count = tied.sum(dim=1)
            selected = torch.nonzero(inside | tied)
            row_ids, ref_ids = selected[:, 0], selected[:, 1]
            weights = torch.where(inside[row_ids, ref_ids], torch.ones(len(selected), dtype=torch.float64, device='cuda'),
                (15 - strict_count[row_ids]).double() / tie_count[row_ids])
            ids_cpu = ref_ids.cpu().numpy().astype(np.uint32)
            weight_cpu = weights.cpu().numpy()
            lengths = torch.bincount(row_ids, minlength=end - begin).cpu().numpy()
            boundary_cpu = boundary.cpu().numpy()
            if np.any(boundary_cpu < old_boundary[begin:end] - 1e-12):
                raise ValueError('Adding references made the true cosine boundary worse')
            cursor = 0
            for length in lengths:
                length = int(length)
                if length < 15 or not np.isclose(weight_cpu[cursor:cursor + length].sum(), 15, rtol=0, atol=1e-9):
                    raise ValueError('Invalid truth mass')
                offsets.append(offsets[-1] + length)
                cursor += length
            indices.append(ids_cpu); masses.append(weight_cpu); boundaries.extend(boundary_cpu.tolist())
            lease.check()
            write_json(out / 'progress.json', {'status': 'exhaustive_scan', 'queries': end,
                'total_queries': len(q), 'seconds': time.monotonic() - started})
        lease.check(force=True)
    ids = np.concatenate(indices)
    mass = np.concatenate(masses)
    witnesses = []
    for qi in [0, 1, 271, 4999]:
        expected_ids, expected_mass, expected_boundary = expected[qi]
        a, b = offsets[qi], offsets[qi + 1]
        np.testing.assert_array_equal(ids[a:b], expected_ids)
        np.testing.assert_allclose(mass[a:b], expected_mass, rtol=0, atol=1e-12)
        np.testing.assert_allclose(boundaries[qi], expected_boundary, rtol=0, atol=1e-12)
        witnesses.append({'query': qi, 'members': len(expected_ids), 'full2m': 'passed', 'old250k_prefix': 'passed'})
    for name, values in [('offsets.u64.npy', np.array(offsets, dtype=np.uint64)),
                         ('reference_indices.u32.npy', ids), ('mass.f64.npy', mass),
                         ('boundary.f64.npy', np.array(boundaries, dtype=np.float64))]:
        np.save(out / name, values)
    write_json(out / 'complete.json', {**binding, 'status': 'complete',
        'exhaustive_cpu_witnesses': witnesses, 'old_boundary_monotonicity': 'all5000 passed',
        'maximum_members_per_query': int(np.diff(offsets).max()),
        'queries_with_more_than_k_members': int(np.count_nonzero(np.diff(offsets) > 15)),
        'seconds': time.monotonic() - started, 'seconds_total': time.monotonic() - stage_started,
        'timing_note': 'seconds covers GPU exhaustive scan plus result validation; seconds_total includes input and CPU-witness preparation',
        'peak_device_bytes': lease.peak_bytes,
        'files': {p.name: sha256(p) for p in out.glob('*.npy')}})


def anchors():
    stage_started = time.monotonic()
    contract, refs, queries = load_panel()
    out = PANEL / 'anchor-search'
    out.mkdir(exist_ok=False)
    old = ROOT / 'research/local-fidelity-v1/placement'
    old_receipt = json.loads((old / 'search-complete.json').read_text())
    for name, digest in old_receipt['files'].items():
        if sha256(old / name) != digest:
            raise ValueError('Changed original anchor search')
    graph = CAMPAIGN / 'tsne-graph'
    graph_receipt = json.loads((graph / 'complete.json').read_text())
    anchor_path = graph / 'anchor-vectors.f32.npy'
    if sha256(anchor_path) != graph_receipt['files'][anchor_path.name]:
        raise ValueError('Changed anchor vectors')
    from qualify_selection import load_qualified
    _, pool = load_qualified(ROOT)
    witness_ids = np.array(pool[14000000:14000512])
    if np.intersect1d(witness_ids, refs).size or np.intersect1d(witness_ids, queries).size:
        raise ValueError('Search-calibration witnesses overlap evaluation roles')
    store = source_store()
    x = np.load(anchor_path)
    q = normalized(store[witness_ids])
    binding = {'status': 'registered', 'panel_contract_sha256': sha256(PANEL / 'contract.json'),
        'anchor_graph_receipt_sha256': sha256(graph / 'complete.json'),
        'original_search_receipt_sha256': sha256(old / 'search-complete.json'),
        'source_metric': 'cosine on fp32-renormalized original fp16', 'k': 30,
        'witness_store_rows': witness_ids.tolist(),
        'witness_role': 'unused qualified candidates, outside training anchors and every evaluation role',
        'gate': {'mean_strict_recall30': .995, 'p10': 1.0},
        'original250k_and_query_lookup': 'copied unchanged; only1.75M added references searched',
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False}
    write_json(out / 'contract.json', binding)
    n = len(refs)
    ids = np.lib.format.open_memmap(out / 'nearest.u32.npy', mode='w+', dtype='<u4', shape=(n + len(queries), 30))
    cosine = np.lib.format.open_memmap(out / 'cosine.f32.npy', mode='w+', dtype='<f4', shape=ids.shape)
    old_ids = np.load(old / 'nearest.u32.npy', mmap_mode='r')
    old_cosine = np.load(old / 'cosine.f32.npy', mmap_mode='r')
    ids[:250000], cosine[:250000] = old_ids[:250000], old_cosine[:250000]
    ids[n:], cosine[n:] = old_ids[250000:255000], old_cosine[250000:255000]
    started = time.monotonic()
    disk_guard(ROOT, 2**30)
    with GpuLease('openalex-density2m-anchor-lookup', ROOT) as lease:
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
        _, raw_truth = brute_force.search(exact, cp.asarray(q), 30)
        truth_ids = cp.asnumpy(cp.asarray(raw_truth))
        for qi in range(4):
            score_cpu = np.einsum('nd,d->n', x, q[qi], dtype=np.float64)
            if score_cpu[truth_ids[qi]].min() < np.partition(score_cpu, -30)[-30] - 2e-6:
                raise ValueError('Anchor audit disagrees with independent CPU witness')
        def lookup(query, params):
            found, scores = [], []
            for begin in range(0, len(query), 256):
                check_time()
                batch = cp.asarray(query[begin:begin + 256])
                _, raw = cagra.search(params, index, batch, 128)
                candidate = cp.asarray(raw).astype(cp.int64)
                candidate.sort(axis=1)
                if bool(cp.any(candidate >= len(x))):
                    raise ValueError('Invalid anchor index')
                similarity = cp.einsum('qkd,qd->qk', data[candidate], batch)
                duplicate = cp.zeros(candidate.shape, dtype=bool)
                duplicate[:, 1:] = candidate[:, 1:] == candidate[:, :-1]
                similarity[duplicate] = -cp.inf
                order = cp.argsort(-similarity, axis=1, kind='stable')[:, :30]
                chosen = cp.take_along_axis(candidate, order, axis=1)
                selected = cp.take_along_axis(similarity, order, axis=1)
                if not bool(cp.isfinite(selected).all()):
                    raise ValueError('Fewer than30 distinct anchor candidates')
                found.append(cp.asnumpy(chosen).astype(np.uint32))
                scores.append(cp.asnumpy(selected))
                lease.check()
            return np.concatenate(found), np.concatenate(scores)
        attempts = []
        for itopk, width in [(256, 4), (512, 8), (1024, 16)]:
            params = cagra.SearchParams(itopk_size=itopk, search_width=width, max_queries=256)
            found, _ = lookup(q, params)
            recall = np.array([len(set(a) & set(b)) / 30 for a, b in zip(found, truth_ids)])
            attempts.append({'itopk': itopk, 'width': width, 'mean': float(recall.mean()),
                'p10': float(np.quantile(recall, .1)), 'minimum': float(recall.min())})
            write_json(out / 'search-audits.json', attempts)
            if recall.mean() >= .995 and np.quantile(recall, .1) >= 1:
                break
        else:
            raise ValueError('Anchor-search fidelity gate failed')
        covered = 0
        for begin in range(250000, n, 8192):
            end = min(begin + 8192, n)
            found, scores = lookup(normalized(store[refs[begin:end]]), params)
            ids[begin:end], cosine[begin:end] = found, scores
            covered += end - begin
            write_json(out / 'progress.json', {'status': 'searching_added_references', 'rows': covered,
                'total': n - 250000, 'seconds': time.monotonic() - started})
        if covered != n - 250000:
            raise ValueError('Incomplete added-reference search')
        ids.flush(); cosine.flush(); lease.check(force=True)
    for begin in range(0, len(ids), 8192):
        end = min(begin + 8192, len(ids))
        sorted_ids = np.sort(ids[begin:end], axis=1)
        if np.any(sorted_ids >= len(x)) or np.any(np.diff(sorted_ids, axis=1) == 0):
            raise ValueError('Invalid persisted neighbors')
        if not np.isfinite(cosine[begin:end]).all() or np.any(np.diff(cosine[begin:end], axis=1) > 0):
            raise ValueError('Invalid persisted similarities')
    np.testing.assert_array_equal(ids[:250000], old_ids[:250000])
    np.testing.assert_array_equal(ids[n:], old_ids[250000:255000])
    np.testing.assert_array_equal(cosine[:250000], old_cosine[:250000])
    np.testing.assert_array_equal(cosine[n:], old_cosine[250000:255000])
    write_json(out / 'complete.json', {**binding, 'status': 'complete', 'audits': attempts,
        'seconds': time.monotonic() - started, 'seconds_total': time.monotonic() - stage_started,
        'peak_device_bytes': lease.peak_bytes,
        'old_reference_and_query_lookup_reproduced_exactly': True,
        'files': {p.name: sha256(p) for p in out.glob('*.npy')}})


def project():
    stage_started = time.monotonic()
    contract, refs, queries = load_panel()
    import torch
    import native
    from score_validation import load_endpoint
    original = json.loads((ROOT / 'training/uniform-2000000/native-2d/complete.json').read_text())
    for filename in ['native.py', 'train.py']:
        if sha256(Path(__file__).with_name(filename)) != original['code_sha256'][filename]:
            raise ValueError('Native runtime changed')
    architecture = Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')
    if sha256(architecture) != original['code_sha256']['mlp.py']:
        raise ValueError('Native architecture changed')
    source = source_store()
    n = len(refs)
    maps = PANEL / 'maps'
    maps.mkdir(exist_ok=True)
    spec = {}
    arrays = {}
    parent_points = {}
    for endpoint in contract['endpoints']:
        if endpoint.startswith('tsne-'):
            continue
        folder = maps / endpoint
        folder.mkdir(exist_ok=False)
        if endpoint == 'provider':
            points, binding = load_endpoint(ROOT, endpoint)
            source_ids = np.load(PANEL / 'reference_source_rows.u32.npy')
            atlas = np.load(ROOT / 'supplied-atlas/coordinates.f32.npy', mmap_mode='r')
            array = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+', dtype='<f4', shape=(n + len(queries), 2))
            for begin in range(0, n, 32768):
                end = min(begin + 32768, n)
                array[begin:end] = atlas[source_ids[begin:end]]
                check_time()
            array[n:] = points[250000:255000]
            np.testing.assert_array_equal(array[:250000], points[:250000])
            if not np.isfinite(array).all():
                raise ValueError('Invalid provider coordinates')
            array.flush()
            write_json(folder / 'complete.json', {'status': 'complete', 'endpoint': endpoint,
                'dimension': 2, 'references': n, 'queries': len(queries), 'binding': binding,
                'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'),
                'panel_contract_sha256': sha256(PANEL / 'contract.json'),
                'original_reference_and_query_coordinates_reproduced_exactly': True,
                'final_test_queries_used': False})
            continue
        match = re.fullmatch(r'uniform-(4000000|12000000)-(2|3)d', endpoint)
        if match:
            rows, dim = map(int, match.groups())
            fit = ROOT / f'training/uniform-{rows}/native-{dim}d'
            receipt = json.loads((fit / 'complete.json').read_text())
            model_sha = receipt['files']['model.pt']['sha256']
            points, projection_binding = load_endpoint(ROOT, endpoint)
        else:
            match = re.fullmatch(r'2m-constant-(2|3)d-1000000', endpoint)
            if not match:
                raise ValueError('Unknown native endpoint')
            dim = int(match.group(1))
            fit = CAMPAIGN / f'dose/constant-{dim}d/u1000000'
            receipt = json.loads((fit / 'complete.json').read_text())
            if receipt['completed_total'] != 1000000:
                raise ValueError('Incomplete requested1M trajectory')
            model_sha = receipt['files']['model.pt']
            coordinate_sha = receipt['files']['evaluation.f32.npy']
            if sha256(fit / 'evaluation.f32.npy') != coordinate_sha:
                raise ValueError('Changed1M validation projection')
            points = np.load(fit / 'evaluation.f32.npy')
            projection_binding = {'coordinate_sha256': coordinate_sha}
        if receipt['status'] != 'complete' or sha256(fit / 'model.pt') != model_sha:
            raise ValueError('Unqualified native weights')
        arrays[endpoint] = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+', dtype='<f4', shape=(n + len(queries), dim))
        arrays[endpoint][:] = np.nan
        arrays[endpoint][:250000] = points[:250000]
        arrays[endpoint][n:] = points[250000:255000]
        parent_points[endpoint] = points
        spec[endpoint] = {'dimension': dim, 'model': str(fit / 'model.pt'), 'model_sha256': model_sha,
            'fit_receipt_sha256': sha256(fit / 'complete.json'), 'parent_projection': projection_binding}
    disk_guard(ROOT, 2**30)
    started = time.monotonic()
    checks = {}
    with GpuLease('openalex-density2m-native-projection', ROOT) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        models = {}
        for endpoint, info in spec.items():
            saved = torch.load(info['model'], map_location='cpu', weights_only=False)
            model = native.make_model(info['dimension']).eval()
            model.load_state_dict(saved['model'])
            models[endpoint] = model
        covered = 0
        with torch.inference_mode():
            for begin in range(250000, n, 16384):
                check_time()
                end = min(begin + 16384, n)
                # Preserve the trained input quantization, then use full-fp32 inference.
                inputs = normalized(source[refs[begin:end]]).astype(np.float16).astype(np.float32)
                device = torch.from_numpy(inputs).cuda()
                for endpoint, model in models.items():
                    values = model(device).cpu().numpy()
                    if not np.isfinite(values).all():
                        raise ValueError('Nonfinite projected points')
                    arrays[endpoint][begin:end] = values
                covered += end - begin
                lease.check()
                write_json(PANEL / 'projection-progress.json', {'status': 'projecting', 'added_rows': covered,
                    'total_added_rows': n - 250000, 'seconds': time.monotonic() - started})
            if covered != n - 250000:
                raise ValueError('Missing projected references')
            witnesses = np.array([250000, 250001, 1111111, 1999999])
            inputs = normalized(source[refs[witnesses]]).astype(np.float16).astype(np.float32)
            for endpoint, model in models.items():
                small = model(torch.from_numpy(inputs).cuda()).cpu().numpy()
                expected = arrays[endpoint][witnesses]
                np.testing.assert_allclose(small, expected, atol=1e-5, rtol=1e-5)
                checks[endpoint] = {'reference_indices': witnesses.tolist(),
                    'batch_shape_max_absolute_difference': float(np.abs(small - expected).max()),
                    'rtol': 1e-5, 'atol': 1e-5, 'status': 'passed'}
        lease.check(force=True)
    for endpoint, array in arrays.items():
        points = parent_points[endpoint]
        np.testing.assert_array_equal(array[:250000], points[:250000])
        np.testing.assert_array_equal(array[n:], points[250000:255000])
        if not np.isfinite(array).all():
            raise ValueError('Incomplete native map')
        array.flush()
        folder = maps / endpoint
        write_json(folder / 'complete.json', {'status': 'complete', 'endpoint': endpoint,
            'dimension': spec[endpoint]['dimension'], 'references': n, 'queries': len(queries),
            'binding': spec[endpoint], 'panel_contract_sha256': sha256(PANEL / 'contract.json'),
            'code_sha256': sha256(Path(__file__)), 'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'),
            'original_reference_and_query_coordinates_reproduced_exactly': True,
            'new_reference_batch_witnesses': checks[endpoint],
            'inference': 'normalized fp16 inputs promoted tofp32; fullfp32 weights; TF32 disabled',
            'final_test_queries_used': False})
    write_json(PANEL / 'projection-complete.json', {'status': 'complete', 'endpoints': ['provider', *spec],
        'seconds': time.monotonic() - started, 'seconds_total': time.monotonic() - stage_started,
        'peak_device_bytes': lease.peak_bytes,
        'map_receipt_sha256': {name: sha256(maps / name / 'complete.json') for name in ['provider', *spec]},
        'final_test_queries_used': False})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['truth', 'anchors', 'project'], required=True)
    args = parser.parse_args()
    globals()[args.stage]()
