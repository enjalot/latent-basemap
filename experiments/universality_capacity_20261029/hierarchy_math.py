"""Deterministic frozen source-router, exhaustive anchors and chart transforms."""
import numpy as np
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def build_router(x, depth=4, seed=42):
    x = np.asarray(x, np.float64)
    vectors = np.zeros((2**(depth+1), x.shape[1]), np.float64)
    thresholds = np.zeros(len(vectors), np.float64)
    counts = np.zeros(len(vectors), np.int64)
    deviation = np.zeros(len(vectors), np.float64)
    rng = np.random.default_rng(seed)

    def node(rows, identity, level):
        counts[identity] = len(rows)
        assert len(rows) >= 32
        if level == depth:
            return
        a = x[rows]; center = a.mean(0); a = a-center
        direction = rng.normal(size=x.shape[1]); direction /= np.linalg.norm(direction)
        for _ in range(8):
            direction = a.T @ (a @ direction)
            norm = np.linalg.norm(direction)
            assert np.isfinite(norm) and norm > 0, 'Degenerate source partition'
            direction /= norm
        if direction[np.argmax(np.abs(direction))] < 0:
            direction *= -1
        score = np.einsum('ij,j->i', x[rows], direction, optimize=False)
        values = np.unique(score); assert len(values) > 1
        mid = len(values)//2
        cut = values[mid-1] + (values[mid]-values[mid-1])/2
        left = score < cut
        vectors[identity], thresholds[identity] = direction, cut
        deviation[identity] = float(score.std())
        node(rows[left], identity*2, level+1)
        node(rows[~left], identity*2+1, level+1)
    node(np.arange(len(x)), 1, 0)
    return dict(vectors=vectors, thresholds=thresholds, counts=counts, deviation=deviation, depth=np.array(depth))


def route(x, router):
    # Rowwise reduction gives one declared arithmetic regardless of batch size.
    x = np.asarray(x, np.float64)
    owner = np.ones(len(x), np.int64)
    for _ in range(int(router['depth'])):
        score = np.einsum('ij,ij->i', x, router['vectors'][owner], optimize=False)
        owner = owner*2 + (score >= router['thresholds'][owner])
    return owner-2**int(router['depth'])


def boundary_margin(x, router):
    x = np.asarray(x, np.float64); owner = np.ones(len(x), np.int64)
    margin = np.full(len(x), np.inf)
    for _ in range(int(router['depth'])):
        score = np.einsum('ij,ij->i', x, router['vectors'][owner], optimize=False)
        delta = score-router['thresholds'][owner]
        margin = np.minimum(margin, np.abs(delta)/np.maximum(router['deviation'][owner],1e-30))
        owner = owner*2+(delta >= 0)
    return margin


def nearest(q, r, qi, ri, k=15):
    """Exhaustive FP32 cosine with fixed256-row GEMM and stable-ID ties."""
    import torch
    from experiments.benchmark_20261019.truth_gpu import _cuda_distance
    from basemap.run_controller import require_active_lease
    require_active_lease()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    q, r = np.asarray(q, np.float32), np.asarray(r, np.float32)
    qi, ri = np.asarray(qi, np.int64), np.asarray(ri, np.int64)
    assert len(np.unique(ri)) == len(ri) and len(r) > k
    order = np.argsort(ri, kind='stable')
    ref = torch.as_tensor(np.ascontiguousarray(r[order]), device='cuda')
    ids = torch.as_tensor(np.ascontiguousarray(ri[order]), device='cuda')
    norm = torch.linalg.vector_norm(ref, dim=1).clamp_min(1e-30)
    padded = torch.zeros((256, q.shape[1]), device='cuda', dtype=torch.float32)
    output = np.empty((len(q), k), np.int32)
    distances = np.empty((len(q), k), np.float32)
    for begin in range(0, len(q), 256):
        n = min(256, len(q)-begin)
        padded.zero_(); padded[:n] = torch.as_tensor(q[begin:begin+n], device='cuda')
        qnorm = torch.linalg.vector_norm(padded, dim=1).clamp_min(1e-30)
        d = _cuda_distance(torch, padded, ref, 'cosine', qnorm, norm)[:n]
        d.masked_fill_(torch.as_tensor(qi[begin:begin+n], device='cuda')[:, None] == ids[None, :], torch.inf)
        selected = torch.argsort(d, dim=1, stable=True)[:, :k]
        ds = torch.gather(d, 1, selected)
        assert bool(torch.isfinite(ds).all())
        output[begin:begin+n] = order[selected.cpu().numpy()]
        distances[begin:begin+n] = ds.cpu().numpy()
    return output, distances


def interpolation(layout, nearest_rows, distances):
    distances = np.asarray(distances, np.float64)
    width = np.maximum(distances[:, -1]-distances[:, 0], 1e-6)
    weight = np.exp(-(distances-distances[:, :1])/width[:, None])
    weight /= weight.sum(1, keepdims=True)
    return np.einsum('ij,ijk->ik', weight, np.asarray(layout, np.float64)[nearest_rows], optimize=False).astype(np.float32)


def align_charts(local, parent, owner):
    aligned = np.empty_like(local); rotation = []; scale = []; translation = []
    for label in range(int(owner.max())+1):
        rows = np.flatnonzero(owner == label)
        a, b = local[rows].astype(np.float64), parent[rows].astype(np.float64)
        am, bm = a.mean(0), b.mean(0); ac, bc = a-am, b-bm
        u, s, vh = np.linalg.svd(ac.T @ bc, full_matrices=False)
        r = u @ vh
        v = float(s.sum()/np.maximum(np.square(ac).sum(), 1e-30))
        t = bm-v*am @ r
        aligned[rows] = (v*a @ r+t).astype(np.float32)
        rotation.append(r); scale.append(v); translation.append(t)
    return aligned, dict(rotation=np.stack(rotation), scale=np.asarray(scale), translation=np.stack(translation))


def check_search(q, r, qi, ri, indices, distances, witnesses=8):
    rows = np.unique(np.linspace(0, len(q)-1, min(witnesses,len(q)), dtype=int))
    r64 = r.astype(np.float64); r64 /= np.linalg.norm(r64, axis=1, keepdims=True)
    max_error = 0.; disagreements = 0
    for i in rows:
        a = q[i].astype(np.float64); a /= np.linalg.norm(a)
        d = np.clip(1-np.sum(r64*a[None,:], axis=1), 0, 2); d[ri == qi[i]] = np.inf
        cutoff = np.partition(d,14)[14]
        selected = indices[i]
        assert np.all(ri[selected] != qi[i]) and len(np.unique(selected)) == 15
        delta = np.max(np.abs(d[selected]-distances[i])); max_error=max(max_error,float(delta))
        assert delta <= 3e-6 and np.max(d[selected]) <= cutoff+3e-6
        exact = np.lexsort((ri,d))[:15]
        disagreements += int(not np.array_equal(np.sort(exact),np.sort(selected)))
    return dict(witnesses=rows.tolist(), max_fp64_distance_error=max_error,
                fp64_neighbor_set_disagreements=disagreements,
                tolerance=3e-6, scope='FP64 scalar witnesses of exhaustive FP32 cosine; boundary arithmetic differences retained.')
