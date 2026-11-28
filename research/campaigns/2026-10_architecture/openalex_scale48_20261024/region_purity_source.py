"""Public-only frozen source vocabularies and matched region-agreement inputs."""
from .common import *
from .public_source import Source
from .region_purity_core import (VOCABULARIES, budgets, BoundaryAccumulator,
    roundoff_bound, squared_distances, agreement)
import numpy as np
import sys
import time


REG = ROOT/'registrations/region-purity-v1.json'
BASE = ROOT/'data/region-purity'


def setup():
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    return torch


def nearest(torch, x, centers, device='cuda'):
    """FP64 Euclidean labels, with direct components for numerical near ties."""
    x = np.asarray(x, np.float64)
    c = np.asarray(centers, np.float64)
    xt = torch.as_tensor(x, device=device)
    ct = torch.as_tensor(c, device=device)
    d = ((xt*xt).sum(1)[:, None]+(ct*ct).sum(1)[None, :]-2*(xt@ct.T)).clamp_min(0)
    values, labels = torch.topk(d, 2, dim=1, largest=False, sorted=True)
    labels = labels[:, 0].cpu().numpy()
    values = values.cpu().numpy()
    tolerance = roundoff_bound(x.shape[1], max(float(np.max(np.sum(x*x, 1))),
                                               float(np.max(np.sum(c*c, 1)))))
    ambiguous = np.flatnonzero(values[:, 1]-values[:, 0] <= 2*tolerance)
    for row in ambiguous:
        labels[row] = np.argmin(squared_distances(x[row], c))
    return labels.astype(np.uint16), int(len(ambiguous))


def qualify():
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(19)
    x = rng.normal(size=(129, 17)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    centers = x[:31].astype(np.float64)
    centers[1] = centers[0]
    labels, count = nearest(torch, x, centers, 'cpu')
    oracle = np.array([np.argmin(squared_distances(row, centers)) for row in x])
    np.testing.assert_array_equal(labels, oracle)
    assert labels[0] == 0 and count > 0
    chunked = np.concatenate([nearest(torch, x[i:i+13], centers, 'cpu')[0] for i in range(0, len(x), 13)])
    np.testing.assert_array_equal(labels, chunked)
    write(ROOT/'reports/region-purity-source-qualification-v1.json', dict(status='passed',
        direct_component_labels=True, duplicate_centroid_lowest_id_tie=True, chunk_replay=True,
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('region_purity_core.py')), completed_utc=now()))


def check():
    r = read(REG)
    for name in ['region-purity-core-qualification-v1.json', 'region-purity-source-qualification-v1.json']:
        q = read(ROOT/'reports'/name)
        assert q['status'] == 'passed' and bind(q['source']['path']) == q['source']
    assert r['source_core'] == bind(Path(__file__))
    assert r['metric_core'] == bind(Path(__file__).with_name('region_purity_core.py'))
    return r


def codebooks(dataset):
    start = time.monotonic()
    reg = check()
    torch = setup()
    source = Source(dataset)
    rng = np.random.default_rng(reg['seed'])
    selected = np.sort(rng.choice(len(source.arrays('train_512k')[0]), reg['codebook_sample_rows'], replace=False))
    raw = source.vectors('train_512k', selected, normalize=True)
    x = raw.astype(np.float64)
    assert np.isfinite(x).all()
    folder = BASE/dataset/'codebooks'
    folder.mkdir(parents=True)
    assert not (folder/'complete.json').exists()
    np.save(folder/'training_role_positions.i64.npy', selected)
    result = []
    for k in VOCABULARIES:
        t = time.monotonic()
        initial = np.random.default_rng(reg['seed']+k).choice(len(x), k, replace=False)
        centers = x[initial].copy()
        trace = []
        for iteration in range(reg['lloyd_iterations']):
            labels, ambiguous = nearest(torch, x, centers)
            order = np.argsort(labels, kind='stable')
            values, first, counts = np.unique(labels[order], return_index=True, return_counts=True)
            # Stable label order and FP64 CPU reduction avoid unordered CUDA
            # atomics. Empty cells retain their previous center.
            totals = np.add.reduceat(x[order], first, axis=0, dtype=np.float64)
            centers[values] = totals/counts[:, None]
            inertia = float(np.sum((x-centers[labels])**2, dtype=np.float64))
            trace.append(dict(iteration=iteration, inertia_after_update=inertia,
                nonempty_centroids=len(values), ambiguous_rows_component_resolved=ambiguous))
            if iteration and inertia > trace[-2]['inertia_after_update'] + 1e-8:
                raise AssertionError('Lloyd objective increased')
        path = folder/f'centroids{k}.f64.npy'
        np.save(path, centers)
        result.append(dict(k=k, centers=bind(path), initial_sample_positions=initial.tolist(),
            trace=trace, seconds=time.monotonic()-t))
        print('REGION VOCABULARY', dataset, k, result[-1]['seconds'], flush=True)
    source.close()
    write(folder/'complete.json', dict(status='complete', dataset=dataset, vocabularies=result,
        selected_training_positions=bind(folder/'training_role_positions.i64.npy'),
        role_manifest=source.record['role_manifest'], training_role='train_512k',
        input_normalization='FP32 row normalization followed by unchanged FP64 promotion',
        codebook_fit='20 deterministic Lloyd iterations, Euclidean centroids of normalized source rows; empty centers retained',
        registration=bind(REG), protected_roles_opened=False, elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)), completed_utc=now()))


def blocks(counts, size=65536):
    begin = 0
    for boundary in counts:
        while begin < boundary:
            end = min(begin+size, boundary)
            yield begin, end
            begin = end


def universe(dataset, role):
    start = time.monotonic()
    reg = check()
    torch = setup()
    source = Source(dataset)
    cp = BASE/dataset/'codebooks/complete.json'
    cb = read(cp)
    assert cb['status'] == 'complete' and cb['registration'] == bind(REG)
    centers = []
    for v in cb['vocabularies']:
        assert bind(v['centers']['path']) == v['centers']
        centers.append(np.load(v['centers']['path']))
    if role == 'train_4m':
        counts = [524288, 2000000, 4000000]
        for n, smaller in zip(counts[:-1], ['train_512k', 'train_2m']):
            np.testing.assert_array_equal(source.arrays(role)[0][:n], source.arrays(smaller)[0])
            np.testing.assert_array_equal(source.arrays(role)[1][:n], source.arrays(smaller)[1])
    elif role == 'ref_heldout':
        counts = [1000000]
    else:
        assert dataset == 'openalex-denseon' and role == 'proj_8m'
        counts = [1000000, 2000000, 4000000, 8000000]
    assert len(source.arrays(role)[0]) >= counts[-1]
    qrows = np.sort(np.random.default_rng(reg['query_seed']).choice(
        len(source.arrays('dev_queries')[0]), reg['query_count'], replace=False))
    qids = np.asarray(source.arrays('dev_queries')[1][qrows])
    rids = source.arrays(role)[1][:counts[-1]]
    assert not np.intersect1d(qids, rids).size
    query = source.vectors('dev_queries', qrows, normalize=True).astype(np.float64)
    qlabels = np.column_stack([nearest(torch, query, c)[0] for c in centers])
    qt = torch.as_tensor(query, device='cuda')
    qnorm = (qt*qt).sum(1)
    requests = {n: budgets(n) for n in counts}
    kmax = max(int(b.max()) for b in requests.values())
    best = torch.full((len(query), kmax), float('inf'), dtype=torch.float64, device='cuda')
    labels = np.empty((counts[-1], len(centers)), np.uint16)
    cutoffs = {}
    ambiguous = np.zeros(len(centers), np.int64)
    folder = BASE/dataset/role
    folder.mkdir(parents=True)
    assert not (folder/'complete.json').exists()
    def distance(x):
        xt = torch.as_tensor(x, device='cuda')
        xn = (xt*xt).sum(1)
        assert bool(((xn > .999) & (xn < 1.001)).all())
        return (qnorm[:, None]+xn[None, :]-2*(qt@xt.T)).clamp_min(0)
    for begin, end in blocks(counts):
        x = source.vectors(role, slice(begin, end), normalize=True).astype(np.float64)
        for j, c in enumerate(centers):
            labels[begin:end, j], count = nearest(torch, x, c)
            ambiguous[j] += count
        d = distance(x)
        best = torch.topk(torch.cat((best, d), dim=1), kmax, dim=1, largest=False, sorted=False).values
        if end in counts:
            sorted_best = torch.sort(best, dim=1).values
            cutoffs[end] = sorted_best[:, torch.as_tensor(requests[end]-1, device='cuda')].cpu().numpy()
        write(folder/'progress.json', dict(phase='labels_and_cutoffs', done=end, total=counts[-1], updated_utc=now()))
    del best, d
    tolerance = roundoff_bound(query.shape[1], 2.)
    accumulators = {n: [[BoundaryAccumulator(cutoffs[n][i, j], tolerance, request, qlabels[i])
                        for j, request in enumerate(requests[n])] for i in range(len(query))] for n in counts}
    witness_rows = [0, len(query)//2, len(query)-1]
    direct = np.empty((len(witness_rows), counts[-1]), np.float64)
    for begin, end in blocks(counts):
        x = source.vectors(role, slice(begin, end), normalize=True).astype(np.float64)
        d = distance(x).cpu().numpy()
        for n in counts:
            if end > n:
                continue
            for i in range(len(query)):
                for accumulator in accumulators[n][i]:
                    accumulator.add(d[i], labels[begin:end], x, query[i])
        for wi, qi in enumerate(witness_rows):
            direct[wi, begin:end] = squared_distances(query[qi], x)
        write(folder/'progress.json', dict(phase='component_boundary_and_witnesses', done=end,
            total=counts[-1], updated_utc=now()))
    np.save(folder/'labels.u16.npy', labels)
    np.save(folder/'query_labels.u16.npy', qlabels)
    np.save(folder/'query_positions.i64.npy', qrows)
    panels = []
    for n in counts:
        values = np.empty((len(query), len(requests[n]), len(centers)), np.float64)
        details = []
        for i in range(len(query)):
            for j, accumulator in enumerate(accumulators[n][i]):
                assert accumulator.rows_seen == n
                values[i, j], detail = accumulator.finish()
                details.append(dict(query=i, budget=j, **detail))
        for wi, qi in enumerate(witness_rows):
            oracle = agreement(direct[wi, :n], labels[:n], qlabels[qi], requests[n])
            np.testing.assert_allclose(values[qi], oracle, rtol=0, atol=2e-15)
        path = folder/f'agreement-{n}.f64.npy'
        np.save(path, values)
        panels.append(dict(reference_count=n, budgets=requests[n].tolist(), source_agreement=bind(path),
            mean_agreement=values.mean(0).tolist(), boundary_details=details,
            full_component_witness_query_positions=witness_rows, full_component_witnesses_passed=True))
    from experiments.benchmark_20261019.truth import array_sha256
    source.close()
    write(folder/'complete.json', dict(status='complete', dataset=dataset, role=role, panels=panels,
        labels=bind(folder/'labels.u16.npy'), query_labels=bind(folder/'query_labels.u16.npy'),
        query_positions=bind(folder/'query_positions.i64.npy'),
        query_ids_sha256=array_sha256(np.asarray(qids, np.int64)),
        ordered_reference_ids_sha256={str(n): array_sha256(np.asarray(rids[:n], np.int64)) for n in counts},
        reference_ids_set_sha256={str(n): array_sha256(np.sort(np.asarray(rids[:n], np.int64))) for n in counts},
        role_manifest=source.record['role_manifest'], codebooks=bind(cp), registration=bind(REG),
        component_boundary_tolerance=tolerance, centroid_near_ties_component_resolved=ambiguous.tolist(),
        metric='Mean label agreement in exact normalized-source Euclidean neighborhoods; fractional expected cutoff-tie credit',
        protected_roles_opened=False, self_matches_absent=True, elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)), completed_utc=now()))
    print('REGION SOURCE COMPLETE', dataset, role, counts, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'codebooks': codebooks, 'universe': universe}[sys.argv[1]](*sys.argv[2:])
