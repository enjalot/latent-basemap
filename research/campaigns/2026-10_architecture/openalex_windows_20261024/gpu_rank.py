"""Exact FP64 map ranks via threshold histograms; globally eligible panels only."""
from .common import *
import numpy as np
import time
import triton
import triton.language as tl
from experiments.benchmark_20261019.metrics import _validate_truth, _map_distance
from experiments.benchmark_20261019.truth import array_sha256


@triton.jit
def distance_histogram(Q, R, QI, RI, T, M, D, H, E,
                       N: tl.constexpr, DIM: tl.constexpr, BINS: tl.constexpr, BLOCK: tl.constexpr, STEPS: tl.constexpr):
    q = tl.program_id(0)
    rows = tl.program_id(1)*BLOCK+tl.arange(0, BLOCK)
    valid = rows < N
    rid = tl.load(RI+rows, valid, other=0)
    valid = valid & (rid != tl.load(QI+q))
    dx = tl.load(R+rows*DIM, rows < N, other=0).to(tl.float64)-tl.load(Q+q*DIM).to(tl.float64)
    d = dx*dx
    for axis in tl.static_range(1, DIM):
        dx = tl.load(R+rows*DIM+axis, rows < N, other=0).to(tl.float64)-tl.load(Q+q*DIM+axis).to(tl.float64)
        d = d+dx*dx
    tl.store(D+q*N+rows, tl.where(valid, d, float('inf')), rows < N)
    count = tl.load(M+q)
    lower = tl.full((BLOCK,), 0, tl.int32)
    upper = tl.full((BLOCK,), 0, tl.int32)+count
    # Find first threshold strictly greater than distance, including exact ties.
    for _ in tl.static_range(0, STEPS):
        middle = (lower+upper)//2
        active = lower < upper
        threshold = tl.load(T+q*BINS+middle, active & (middle < count), other=float('inf'))
        goes_right = threshold <= d
        lower = tl.where(active & goes_right, middle+1, lower)
        upper = tl.where(active & ~goes_right, middle, upper)
    previous = tl.load(T+q*BINS+tl.maximum(lower-1, 0), valid & (lower > 0), other=-float('inf'))
    histogram = tl.histogram(lower, BINS, mask=valid)
    ties = tl.histogram(tl.maximum(lower-1, 0), BINS, mask=valid & (lower > 0) & (d == previous))
    bins = tl.arange(0, BINS)
    tl.atomic_add(H+q*BINS+bins, histogram, sem='relaxed')
    tl.atomic_add(E+q*BINS+bins, ties, sem='relaxed')


def exact_map_rank(query_map, reference_map, query_ids, reference_ids, truth, *, k=15, query_batch=16):
    from .prepare import setup
    torch = setup()
    start = time.monotonic()
    q = np.ascontiguousarray(query_map, dtype=np.float64)
    r = np.ascontiguousarray(reference_map, dtype=np.float64)
    qi, ri = np.asarray(query_ids, np.int64), np.asarray(reference_ids, np.int64)
    assert q.ndim == r.ndim == 2 and q.shape[1] == r.shape[1] and q.shape[1] in (2, 3)
    assert np.isfinite(q).all() and np.isfinite(r).all() and len(ri) == len(r) and len(qi) == len(q)
    assert len(ri) > 15 and len(ri) < 2**31 and ri.max() < np.iinfo(np.int64).max()
    offsets, ids, weights = _validate_truth(truth, qi, ri, k)
    order = np.argsort(ri, kind='stable')
    positions = np.searchsorted(ri[order], ids)
    assert (positions < len(ri)).all()
    positions = order[positions]
    np.testing.assert_array_equal(ri[positions], ids)
    rows = np.repeat(np.arange(len(q)), np.diff(offsets))
    assert np.all(ids != qi[rows]), 'Truth excludes self; reference self is handled separately.'
    strict = np.empty(len(ids), np.int64)
    equal = np.empty(len(ids), np.int64)
    top_positions = np.empty((len(q), 15), np.int64)
    top_distances = np.empty((len(q), 15), np.float64)
    rd = torch.from_numpy(r).cuda()
    rid = torch.from_numpy(np.array(ri, copy=True)).cuda()
    sentinel = np.iinfo(np.int64).max
    torch.cuda.reset_peak_memory_stats()
    for begin in range(0, len(q), query_batch):
        end = min(begin+query_batch, len(q))
        thresholds, inverse = [], []
        for row in range(begin, end):
            a, b = offsets[row:row+2]
            value, inv = np.unique(_map_distance(q[row], r[positions[a:b]]), return_inverse=True)
            thresholds.append(value)
            inverse.append(inv)
        bins = triton.next_power_of_2(max(map(len, thresholds))+1)
        assert bins <= 4096, 'Large truth tie expansion requires reviewed fallback.'
        tt = np.full((end-begin, bins), np.inf, np.float64)
        for i, value in enumerate(thresholds):
            tt[i, :len(value)] = value
        qd = torch.from_numpy(q[begin:end]).cuda()
        qid = torch.from_numpy(np.array(qi[begin:end], copy=True)).cuda()
        td = torch.from_numpy(tt).cuda()
        md = torch.tensor(list(map(len, thresholds)), dtype=torch.int32, device='cuda')
        distance = torch.empty((end-begin, len(r)), dtype=torch.float64, device='cuda')
        h = torch.zeros((end-begin, bins), dtype=torch.int32, device='cuda')
        e = torch.zeros_like(h)
        distance_histogram[(end-begin, triton.cdiv(len(r), 2048))](qd, rd, qid, rid, td, md, distance, h, e,
            len(r), q.shape[1], bins, 2048, bins.bit_length(), num_warps=4, enable_fp_fusion=False)
        cumulative = h.long().cumsum(dim=1).cpu().numpy()
        ties = e.cpu().numpy()
        for i, row in enumerate(range(begin, end)):
            a, b = offsets[row:row+2]
            strict[a:b] = cumulative[i, inverse[i]]
            equal[a:b] = ties[i, inverse[i]]
        # All strictly closer members are in raw top15. Replace arbitrary cutoff
        # ties with the smallest stable IDs, then sort the <=30 candidates.
        raw_d, raw_p = torch.topk(distance, 15, dim=1, largest=False, sorted=True)
        cutoff = raw_d[:, -1]
        strict_mask = raw_d < cutoff[:, None]
        masked_ids = torch.where(distance == cutoff[:, None], rid[None, :], sentinel)
        tied_ids, tied_p = torch.topk(masked_ids, 15, dim=1, largest=False, sorted=True)
        del masked_ids
        candidate_d = torch.cat((torch.where(strict_mask, raw_d, torch.inf),
            torch.where(tied_ids != sentinel, cutoff[:, None], torch.inf)), dim=1)
        candidate_i = torch.cat((torch.where(strict_mask, rid[raw_p], sentinel), tied_ids), dim=1)
        candidate_p = torch.cat((raw_p, tied_p), dim=1)
        by_id = torch.argsort(candidate_i, dim=1, stable=True)
        by_distance = torch.argsort(candidate_d.gather(1, by_id), dim=1, stable=True)
        selected = by_id.gather(1, by_distance)[:, :15]
        top_positions[begin:end] = candidate_p.gather(1, selected).cpu().numpy()
        top_distances[begin:end] = candidate_d.gather(1, selected).cpu().numpy()
        if begin % 512 == 0:
            print('EXACT GPU RANK', begin, len(q), len(r), flush=True)
    assert (equal > 0).all()
    return dict(rank_strictly_closer=strict, rank_tie_count=equal,
        map_top15_reference_positions=top_positions, map_top15_distance_squared=top_distances,
        query_ids_sha256=array_sha256(qi), reference_ids_set_sha256=array_sha256(np.sort(ri)),
        backend='triton-fp64-exhaustive-threshold-histogram',
        distance_arithmetic='FP64 component subtraction, square, ordered sum; compiler FP fusion disabled',
        tie_policy='Exact FP64 equality, fractional boundary credit; diagnostic cutoff ties sorted by stable ID',
        cuda_receipt=dict(seconds=time.monotonic()-start, query_batch=query_batch,
            torch_version=torch.__version__, triton_version=triton.__version__,
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()), core=bind(Path(__file__))))
