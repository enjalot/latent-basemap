"""Part F4: containers on the ruler (OpenAlex L0 references, MONET R1 references; 4M each, 4,096 dev queries).

Stages, each in its own environment, all under the GPU lease:
  prep <ds>        env/emeans (torch + faiss 1.16): exact truth (top 4,000 = top 0.1% of 4M per query),
                   exact 15-NN graph of the 4M references, e-means fits on the 2M training rows
                   (k = 150, 512, 2048, 8192 seed 0; 8192 seed 1; 800 seeds 0 and 1), top-2 assignment of
                   references and queries to every centroid set, the bottom-up tree cut at each level,
                   exact 15-NN graphs among the 8,192 and 800 centroids
  leiden <ds>      env/cugraph: point-level Leiden (cuGraph, similarity-weighted 15-NN graph) over a
                   resolution grid with hunt-lab balancing (giants > 2.5x median split by spherical k-means
                   into ceil(size / 1.5 median) parts, dwarfs < 0.3x median dissolved to the nearest remaining
                   container mean), resolutions refined until the balanced count is near each target;
                   Leiden over centroids (leidenalg CPM, centroid reference masses as node sizes) the same way
  evaluate <ds>    env/emeans: shares of each query's true 15 and true top 0.1% in its container, one and two
                   homes, sizes, Gini, OpenAlex field and subfield purity
Outputs: f/f4/<ds>/.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'f' / 'f4'
N = 4000000; TOP = 4000; SEED = 20261112
TARGETS = (150, 512, 2048, 8192)
CTARGETS = (150, 512, 2048)
D3TREE = Path('/data/latent-basemap/ruler-20261109-overflow/d/d3-bottom-up/tree.npz')
MAXR, MINR, PARTR = 2.5, 0.3, 1.5
# Q8 adds a third seed: F4_Q8=1 fits e-means 150/512 seeds 1-2 and 8192 seed 2, and runs Leiden over 8,192 centroids for seed 2
EXTRA_SETS = [(150, 1), (150, 2), (512, 1), (512, 2), (8192, 2)] if os.environ.get('F4_Q8') else []
CSEEDS = (0, 1, 2) if os.environ.get('F4_Q8') else (0, 1)


def odir(ds):
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True); return d


def lease(tag):
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-f4-{tag}'); g.acquire(); wait_gpu_free(); return g


def wait_gpu_free(need_mib=28000, limit_s=300):
    """The previous lease holder may release before its process exits and frees its cached memory; wait for it."""
    import subprocess
    t = time.monotonic()
    while time.monotonic() - t < limit_s:
        free = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0])
        if free >= need_mib:
            return
        time.sleep(3)
    print('warning: GPU memory still busy after', limit_s, 's', flush=True)


def unit(x):
    x = np.array(x, np.float32, copy=True); x /= np.linalg.norm(x, axis=1, keepdims=True); return x


def load(ds, part):
    """Unit float32 references (4M), queries (4,096) or training rows (2M)."""
    if ds == 'openalex':
        if part == 'R':
            x = np.load(ROOT / 'scratch/proj8m.f16.npy', mmap_mode='r'); return np.concatenate([unit(x[a:a + 500000]) for a in range(0, N, 500000)])
        if part == 'Q':
            return unit(np.load(ROOT / 'l0/queries.f32.npy'))
        x = np.load(ROOT / 'scratch/train2m.f16.npy', mmap_mode='r'); return np.concatenate([unit(x[a:a + 500000]) for a in range(0, 2000000, 500000)])
    if part == 'R':
        x = np.load('/data2/latent-basemap-research/next-20261105/shared/monet-reference/scratch/canonical.npy', mmap_mode='r')
        return np.concatenate([unit(x[a:a + 500000]) for a in range(0, N, 500000)])
    if part == 'Q':
        q = np.load('/data2/latent-basemap-research/universality-capacity-20261028/data/monet/evaluation-v1/queries.npz')
        return unit(q['vectors'][:4096])
    x = np.load(ROOT / 'scratch/monet-train2m.f16.npy', mmap_mode='r'); return np.concatenate([unit(x[a:a + 500000]) for a in range(0, 2000000, 500000)])


# ------------------------------------------------------------------ prep (torch)
def topk_t(X, Y, k, chunk, exclude_self=False):
    import torch
    I = torch.empty((len(X), k), dtype=torch.int32); S = torch.empty((len(X), k), dtype=torch.float16)
    for a in range(0, len(X), chunk):
        s = X[a:a + chunk] @ Y.T
        if exclude_self:
            s[torch.arange(len(s), device=s.device), torch.arange(a, a + len(s), device=s.device)] = -9
        v, i = torch.topk(s, k, dim=1); I[a:a + len(s)] = i.int().cpu(); S[a:a + len(s)] = v.half().cpu()
    return I.numpy(), S.numpy()


def emeans_fit(X, k, seed):
    import torch
    from faiss.contrib.e_means import Emeans
    em = Emeans(X.shape[1], k, nepochs=5, seed=seed, spherical=True); C, _ = em.train(X)
    C = C.float(); return C / C.norm(dim=1, keepdim=True)


def weighted_lloyd(V, w, k, iters=25):
    import torch
    g = torch.Generator(device='cuda').manual_seed(SEED)
    C = V[torch.multinomial(w / w.sum(), k, replacement=False, generator=g)].clone()
    for _ in range(iters):
        a = (V @ C.T).argmax(1); S = torch.zeros_like(C).index_add_(0, a, V * w[:, None])
        live = S.norm(dim=1) > 0; C[live] = S[live] / S[live].norm(dim=1, keepdim=True)
    a = (V @ C.T).argmax(1); keep = torch.bincount(a, minlength=k) > 0; remap = torch.cumsum(keep, 0) - 1
    return C[keep], remap[a]


def nearest(X, C, chunk=4096):
    import torch
    out = torch.empty(len(X), dtype=torch.int64, device='cuda'); chunk = max(256, min(chunk, 2**28 // len(C)))
    for a in range(0, len(X), chunk):
        out[a:a + chunk] = (X[a:a + chunk] @ C.T).argmax(1)
    return out


def prep(ds):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False; d = odir(ds); rec = json.loads((d / 'prep.json').read_text()) if (d / 'prep.json').exists() else {}
    Rh, Qh, Xh = load(ds, 'R'), load(ds, 'Q'), load(ds, 'X')
    g = lease(f'prep-{ds}'); t0 = time.monotonic()
    try:
        R = torch.from_numpy(Rh).cuda(); Q = torch.from_numpy(Qh).cuda(); X = torch.from_numpy(Xh).cuda(); del Rh, Xh
        if not (d / 'truth-top4000.npy').exists():
            t = time.monotonic(); I, S = topk_t(Q, R, TOP, 256); np.save(d / 'truth-top4000.npy', I); np.save(d / 'truth-top4000-sim.npy', S); rec['truth_seconds'] = time.monotonic() - t
        if not (d / 'graph15.npy').exists():
            t = time.monotonic(); I, S = topk_t(R, R, 15, 256, exclude_self=True); np.save(d / 'graph15.npy', I); np.save(d / 'graph15-sim.npy', S)
            rec['graph_seconds'] = time.monotonic() - t; print('graph', rec['graph_seconds'], flush=True)
        sets = [(k, 0) for k in TARGETS] + [(8192, 1), (800, 0), (800, 1)] + EXTRA_SETS  # EXTRA_SETS: Q8's extra seeds
        for k, s in sets:
            name = f'emeans-k{k}-s{s}'
            if (d / f'{name}.npz').exists():
                continue
            t = time.monotonic(); C = emeans_fit(X, k, SEED + s); ft = time.monotonic() - t
            ar = topk_t(R, C, 2, 8192)[0]; aq = topk_t(Q, C, 2, 4096)[0]
            G, GS = topk_t(C, C, 15, 4096, exclude_self=True) if k in (8192, 800) else (np.zeros((0, 15), np.int32), np.zeros((0, 15), np.float16))
            np.savez(d / f'{name}.npz', centroids=C.cpu().numpy(), ref=ar, query=aq, graph=G, graph_sim=GS)
            rec[name] = dict(fit_seconds=ft); print(name, ft, flush=True)
        if not (d / 'tree.npz').exists():
            t = time.monotonic()
            if ds == 'openalex':
                z = np.load(D3TREE); l1, l2, l3 = (torch.from_numpy(z[k]).cuda() for k in ('l1', 'l2', 'l3')); p2 = torch.from_numpy(z['p2']).long().cuda(); p3 = torch.from_numpy(z['p3']).long().cuda()
                w3 = torch.bincount(nearest(X, l3), minlength=len(l3)).float()
            else:  # D3's bottom-up recipe on E3's 262K MONET centroids
                zz = np.load(ROOT / 'e/e3-k262144/live.npz'); l3 = torch.from_numpy(zz['vectors']).float().cuda()
                w3 = torch.bincount(nearest(X, l3), minlength=len(l3)).float(); assert (w3 > 0).all()
                l2, p3 = weighted_lloyd(l3, w3, 8192); w2 = torch.zeros(len(l2), device='cuda').index_add_(0, p3, w3)
                l1, p2 = weighted_lloyd(l2, w2, 512)
            w2 = torch.zeros(len(l2), device='cuda').index_add_(0, p3, w3); w1 = torch.zeros(len(l1), device='cuda').index_add_(0, p2, w2)
            c2048, q2048 = weighted_lloyd(l2, w2, 2048); c150, q150 = weighted_lloyd(l1, w1, 150)
            leaf_r = nearest(R, l3); leaf_q = nearest(Q, l3)
            anc = {8192: p3, 512: p2[p3], 2048: q2048[p3], 150: q150[p2[p3]]}; nodes = {8192: l2, 512: l1, 2048: c2048, 150: c150}
            out = {}
            for k in TARGETS:
                cr = anc[k][leaf_r]; cq = anc[k][leaf_q]
                sr = topk_t(R, nodes[k], 2, 8192)[0]; sq = topk_t(Q, nodes[k], 2, 4096)[0]
                sec_r = np.where(sr[:, 0] == cr.cpu().numpy(), sr[:, 1], sr[:, 0]); sec_q = np.where(sq[:, 0] == cq.cpu().numpy(), sq[:, 1], sq[:, 0])
                out[f'ref{k}'] = np.c_[cr.cpu().numpy(), sec_r].astype(np.int32); out[f'query{k}'] = np.c_[cq.cpu().numpy(), sec_q].astype(np.int32)
                out[f'nodes{k}'] = nodes[k].cpu().numpy()
            np.savez(d / 'tree.npz', **out); rec['tree'] = dict(seconds=time.monotonic() - t, sizes={k: int(len(nodes[k])) for k in TARGETS},
                                                                source='D3 bottom-up tree (512, 8192 kept; 2048 and 150 by weighted Lloyd of the 8192 and 512 nodes)' if ds == 'openalex' else 'D3 bottom-up recipe on E3 262K centroids')
    finally:
        g.release()
    rec['gpu_seconds_this_run'] = time.monotonic() - t0; (d / 'prep.json').write_text(json.dumps(rec, indent=1)); print('prep', ds, rec, flush=True)


# ------------------------------------------------------------------ leiden (cupy / cugraph / leidenalg)
def balance(lab, vec_sizes, member_vectors_fn, mean_fn, split_fn):
    """Hunt-lab balancing, made robust to many tiny communities (OpenAlex's kNN graph has small disconnected families):
    first dissolve dwarfs below MINR x the mean community size (total / raw count) into the nearest remaining container
    mean, then split giants above MAXR x the median of the remaining sizes into ceil(size / (PARTR x median)) parts
    by spherical k-means. vec_sizes: size per member (1 for points, reference mass for centroids)."""
    lab = lab.copy(); sizes = np.bincount(lab, weights=vec_sizes); live = sizes > 0; mean = sizes[live].sum() / live.sum()
    small = np.flatnonzero(live & (sizes < MINR * mean)); nxt = int(lab.max()) + 1
    if len(small) and len(small) < live.sum():
        keep = np.setdiff1d(np.flatnonzero(live), small); M = mean_fn(lab, nxt)[keep]
        mv = np.flatnonzero(np.isin(lab, small)); lab[mv] = keep[member_vectors_fn(mv, M)]
    sizes = np.bincount(lab, weights=vec_sizes, minlength=nxt); med = float(np.median(sizes[sizes > 0])); splits = 0
    for c in np.flatnonzero(sizes > MAXR * med):
        m = np.flatnonzero(lab == c); parts = min(max(2, int(np.ceil(sizes[c] / (PARTR * med)))), len(m))
        if parts < 2:
            continue
        sub = split_fn(m, parts); lab[m[sub > 0]] = nxt + sub[sub > 0] - 1; nxt += parts - 1; splits += 1
    u, lab = np.unique(lab, return_inverse=True)
    return lab.astype(np.int32), dict(giants_split=splits, dwarfs_merged=int(len(small)), k=int(len(u)), mean_before=float(mean), median_after_merge=med,
                                      rule='dwarfs < 0.3 x mean dissolved first, then giants > 2.5 x median split')


def leiden(ds):
    import cupy as cp, cudf, cugraph
    d = odir(ds); res = json.loads((d / 'leiden.json').read_text()) if (d / 'leiden.json').exists() else {}
    Rh = load(ds, 'R'); g = lease(f'leiden-{ds}'); R = cp.asarray(Rh); del Rh

    def spherical_kmeans(m, k, iters=25, seed=1, chunk=65536):
        """Spherical k-means of the rows R[m], streamed in chunks (a giant can hold millions of rows)."""
        mg = cp.asarray(m); rs = cp.random.RandomState(seed); C = R[mg[rs.choice(len(m), k, replace=False)]].copy()
        assign = lambda: cp.concatenate([(R[mg[a:a + chunk]] @ C.T).argmax(1) for a in range(0, len(m), chunk)])
        for _ in range(iters):
            S = cp.zeros_like(C)
            for a in range(0, len(m), chunk):
                xb = R[mg[a:a + chunk]]; cp.add.at(S, (xb @ C.T).argmax(1), xb)
            nrm = cp.linalg.norm(S, axis=1); live = nrm > 0; C[live] = S[live] / nrm[live, None]
        return cp.asnumpy(assign())

    def means(lab, n):
        S = cp.zeros((n, R.shape[1]), cp.float32); cp.add.at(S, cp.asarray(lab), R); S /= cp.maximum(cp.linalg.norm(S, axis=1, keepdims=True), 1e-12); return S

    def near(mv, M):
        out = np.empty(len(mv), np.int64)
        for a in range(0, len(mv), 65536):
            out[a:a + 65536] = cp.asnumpy((R[cp.asarray(mv[a:a + 65536])] @ M.T).argmax(1))
        return out

    t0 = time.monotonic()
    try:
        # ---- point-level Leiden on the similarity-weighted 15-NN graph (made undirected by cuGraph)
        if 'point' not in res:
            I = np.load(d / 'graph15.npy'); S = np.load(d / 'graph15-sim.npy').astype(np.float32)
            src = np.repeat(np.arange(N, dtype=np.int32), 15); keep = I.ravel() != src
            df = cudf.DataFrame({'s': src[keep], 'd': I.ravel()[keep], 'w': np.clip(S.ravel()[keep], 1e-4, None)})
            G = cugraph.Graph(directed=False); G.from_cudf_edgelist(df, 's', 'd', 'w', renumber=False)
            runs = {}

            def run(r, seed):
                key = f'{r:.4g}-s{seed}'
                if key in runs:
                    return runs[key]
                t = time.monotonic(); parts, mod = cugraph.leiden(G, resolution=float(r), random_state=seed, max_iter=100)
                parts = parts.sort_values('vertex'); lab = parts['partition'].to_numpy().astype(np.int64); assert len(lab) == N
                raw = int(len(np.unique(lab))); _, lab = np.unique(lab, return_inverse=True)
                bl, info = balance(lab, np.ones(N), near, means, lambda m, p: spherical_kmeans(m, p))
                runs[key] = dict(resolution=float(r), seed=seed, raw_k=raw, modularity=float(mod), seconds=time.monotonic() - t, **info, labels=bl)
                print('leiden', ds, key, raw, info, round(runs[key]['seconds']), 's', flush=True); return runs[key]

            for r in (0.05, 0.2, 1, 4, 16, 64):
                run(r, 0)
            chosen = {}
            for T in TARGETS:
                for _ in range(8):  # bisect resolution in log space on the balanced count
                    ks = sorted((v['k'], v['resolution']) for v in runs.values() if v['seed'] == 0)
                    best = min(ks, key=lambda kr: abs(np.log(kr[0] / T)))
                    if abs(np.log(best[0] / T)) < np.log(1.15):
                        break
                    lo = max([kr for kr in ks if kr[0] < T], default=None, key=lambda kr: kr[0]); hi = min([kr for kr in ks if kr[0] > T], default=None, key=lambda kr: kr[0])
                    r = np.sqrt(lo[1] * hi[1]) if lo and hi else (best[1] * 4 if best[0] < T else best[1] / 4)
                    run(r, 0)
                best = min((v for v in runs.values() if v['seed'] == 0), key=lambda v: abs(np.log(v['k'] / T)))
                chosen[T] = [best, run(best['resolution'], 1)]
            res['point'] = {str(T): [{k: v for k, v in x.items() if k != 'labels'} for x in c] for T, c in chosen.items()}
            res['point_grid'] = [{k: v for k, v in x.items() if k != 'labels'} for x in runs.values()]
            np.savez(d / 'leiden-point.npz', **{f'k{T}-s{i}': c[i]['labels'] for T, c in chosen.items() for i in (0, 1)})
            (d / 'leiden.json').write_text(json.dumps(res, indent=1)); del G, df

        # ---- Leiden over centroids: CPM with centroid reference masses as node sizes
        import igraph as ig, leidenalg as la
        for per, k, seeds in ((500, 8192, CSEEDS), (5000, 800, (0, 1))):
            for s in seeds:
                key = f'centroid{per}-s{s}'
                if key in res:
                    continue
                z = np.load(d / f'emeans-k{k}-s{s}.npz'); C = z['centroids']; mass = np.bincount(z['ref'][:, 0], minlength=k).astype(float)
                live = mass > 0; G = z['graph']; W = z['graph_sim'].astype(float)
                src = np.repeat(np.arange(k), 15); e = np.c_[src, G.ravel()]; w = W.ravel(); ok = live[e[:, 0]] & live[e[:, 1]]
                e, w = e[ok], w[ok]; a, b = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])  # undirected, merge duplicate edges (max)
                key2 = a.astype(np.int64) * k + b; u, inv = np.unique(key2, return_inverse=True); wu = np.zeros(len(u)); np.maximum.at(wu, inv, w)
                gr = ig.Graph(n=k, edges=np.c_[u // k, u % k].tolist()); sizes = mass / mass[live].mean()
                Ct = cp.asarray(C)

                def cpart(gamma):
                    p = la.find_partition(gr, la.CPMVertexPartition, weights=wu.tolist(), node_sizes=sizes.tolist(), resolution_parameter=float(gamma), seed=s + 1, n_iterations=-1)
                    lab = np.asarray(p.membership, np.int64); lab[~live] = -1
                    lab_l = lab.copy(); _, lab_l[live] = np.unique(lab[live], return_inverse=True)
                    return lab_l, live

                def _cbal(lab_l):
                    idx = np.flatnonzero(live); sub = lab_l[live]

                    def cmeans(L, n):
                        S = cp.zeros((n, C.shape[1]), cp.float32); cp.add.at(S, cp.asarray(L), Ct[cp.asarray(idx)] * cp.asarray(mass[idx], cp.float32)[:, None])
                        S /= cp.maximum(cp.linalg.norm(S, axis=1, keepdims=True), 1e-12); return S

                    def csplit(m, parts):
                        Xs = Ct[cp.asarray(idx[m])]; wt = mass[idx[m]]; rng = np.random.default_rng(1)
                        Cc = Xs[cp.asarray(rng.choice(len(m), parts, replace=False, p=wt / wt.sum()))].copy(); wt = cp.asarray(wt, cp.float32)
                        for _ in range(25):
                            asg = (Xs @ Cc.T).argmax(1); Sx = cp.zeros_like(Cc); cp.add.at(Sx, asg, Xs * wt[:, None]); nr = cp.linalg.norm(Sx, axis=1); lv = nr > 0
                            Cc[lv] = Sx[lv] / nr[lv, None]
                        return cp.asnumpy((Xs @ Cc.T).argmax(1))

                    bl, info = balance(sub, mass[idx], lambda mv, M: cp.asnumpy((Ct[cp.asarray(idx[mv])] @ M.T).argmax(1)), cmeans, csplit)
                    full = np.full(k, -1, np.int32); full[idx] = bl; return full, info

                runs = {}

                def crun(gamma):
                    if gamma in runs:
                        return runs[gamma]
                    lab_l, _ = cpart(gamma); raw = int(lab_l[live].max() + 1); full, info = _cbal(lab_l)
                    runs[gamma] = dict(resolution=float(gamma), raw_k=raw, **info, labels=full); return runs[gamma]

                for gm in np.logspace(-4, 0, 9):
                    crun(float(gm))
                chosen = {}
                for T in (CTARGETS if per == 500 else CTARGETS[:2]):
                    for _ in range(12):
                        ks = sorted((v['k'], v['resolution']) for v in runs.values()); best = min(ks, key=lambda kr: abs(np.log(kr[0] / T)))
                        if abs(np.log(best[0] / T)) < np.log(1.1):
                            break
                        lo = max([kr for kr in ks if kr[0] < T], default=None, key=lambda kr: kr[0]); hi = min([kr for kr in ks if kr[0] > T], default=None, key=lambda kr: kr[0])
                        crun(float(np.sqrt(lo[1] * hi[1])) if lo and hi else (best[1] * 10 if best[0] < T else best[1] / 10))
                    chosen[T] = min(runs.values(), key=lambda v: abs(np.log(v['k'] / T)))
                res[key] = {str(T): {kk: vv for kk, vv in v.items() if kk != 'labels'} for T, v in chosen.items()}
                np.savez(d / f'leiden-{key}.npz', **{f'k{T}': v['labels'] for T, v in chosen.items()})
                (d / 'leiden.json').write_text(json.dumps(res, indent=1)); print(key, res[key], flush=True)
    finally:
        g.release()
    res['gpu_seconds_last_run'] = time.monotonic() - t0; (d / 'leiden.json').write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------ evaluate (torch)
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def purity(cell, lab):
    ok = lab >= 0; c, l = cell[ok].astype(np.int64), lab[ok].astype(np.int64); L = int(l.max()) + 1
    u, n = np.unique(c * L + l, return_counts=True); best = np.zeros(int(c.max()) + 1, np.int64); np.maximum.at(best, u // L, n); return float(best.sum() / ok.sum())


def evaluate(ds):
    import torch
    d = odir(ds); Rh, Qh = load(ds, 'R'), load(ds, 'Q'); g = lease(f'evaluate-{ds}')
    try:
        _evaluate(ds, d, torch.from_numpy(Rh).cuda(), torch.from_numpy(Qh).cuda())
    finally:
        g.release()


def _evaluate(ds, d, R, Q):
    import torch
    T = np.load(d / 'truth-top4000.npy').astype(np.int64)
    labs = None
    if ds == 'openalex':
        z = np.load(ROOT / 'l0/labels.npz'); labs = {lv: z[f'r_{lv}'][:N] for lv in ('field', 'subfield')}

    def second_by_means(lab, X, k):
        """Nearest container mean other than the own one, for points X."""
        S = torch.zeros((k, R.shape[1]), device='cuda').index_add_(0, torch.from_numpy(lab).long().cuda(), R); S /= S.norm(dim=1, keepdim=True).clamp(min=1e-12)
        out = np.empty((len(X), 2), np.int64)
        for a in range(0, len(X), 65536):
            out[a:a + 65536] = torch.topk(X[a:a + 65536] @ S.T, 2, dim=1).indices.cpu().numpy()
        return S, out

    def measure(name, ref2, q2, k, extra=None):
        """ref2, q2: [n, 2] first and second home."""
        r1, r2 = ref2[:, 0], ref2[:, 1]; cq = q2[:, 0]
        res = dict(method=name, k_live=int(len(np.unique(r1))), k_target=k)
        for tag, homes in (('one_home', [r1]), ('two_homes', [r1, r2])):
            hit = np.zeros(T.shape, bool)
            for h in homes:
                hit |= h[T] == cq[:, None]
            res[tag] = dict(true15_share=float(hit[:, :15].mean()), top01_share=float(hit.mean()))
        # second home only for the quarter of points closest to their second container (by own-container rank gap)
        sizes = np.bincount(r1); occ = sizes[sizes > 0]
        res.update(median=float(np.median(occ)), largest=int(occ.max()), smallest=int(occ.min()), gini=gini(occ), two_home_membership_growth=2.0)
        if labs:
            res.update(field_purity=purity(r1, labs['field']), subfield_purity=purity(r1, labs['subfield']))
        if extra:
            res.update(extra)
        print(json.dumps(res), flush=True); return res

    rows = []
    for k in TARGETS:
        z = np.load(d / f'emeans-k{k}-s0.npz'); rows.append(measure('emeans', z['ref'], z['query'], k))
    z = np.load(d / 'tree.npz')
    for k in TARGETS:
        rows.append(measure('tree', z[f'ref{k}'], z[f'query{k}'], k))
    if (d / 'leiden-point.npz').exists():
        zp = np.load(d / 'leiden-point.npz'); info = json.loads((d / 'leiden.json').read_text())
        for k in TARGETS:
            for s in (0, 1):
                lab = zp[f'k{k}-s{s}'].astype(np.int64); kk = int(lab.max()) + 1
                Smeans, r2 = second_by_means(lab, R, kk); sec = np.where(r2[:, 0] == lab, r2[:, 1], r2[:, 0])
                qq = torch.topk(Q @ Smeans.T, 2, dim=1).indices.cpu().numpy()
                rows.append(measure(f'leiden-point-s{s}', np.c_[lab, sec], qq, k, dict(query_rule='nearest container mean', leiden=info['point'][str(k)][s])))
                # the same containers, query placed by the majority container of its true 15 (a server with the exact index)
                maj = np.array([np.bincount(lab[t]).argmax() for t in T[:, :15]])
                rows.append(measure(f'leiden-point-s{s}-q15', np.c_[lab, sec], np.c_[maj, maj], k, dict(query_rule='majority container of the query\'s true 15 references')))
        for per, kc in ((500, 8192), (5000, 800)):
            for s in (CSEEDS if per == 500 else (0, 1)):
                key = f'centroid{per}-s{s}'
                if not (d / f'leiden-{key}.npz').exists():
                    continue
                zc = np.load(d / f'leiden-{key}.npz'); ze = np.load(d / f'emeans-k{kc}-s{s}.npz')
                for f in zc.files:
                    k = int(f[1:]); cl = zc[f].astype(np.int64); lab = cl[ze['ref'][:, 0]]; assert (lab >= 0).all(); kk = int(lab.max()) + 1
                    Smeans, r2 = second_by_means(lab, R, kk); sec = np.where(r2[:, 0] == lab, r2[:, 1], r2[:, 0])
                    qlab = cl[ze['query'][:, 0]]; qlab = np.where(qlab >= 0, qlab, torch.topk(Q @ Smeans.T, 1, dim=1).indices.cpu().numpy()[:, 0])
                    rows.append(measure(f'leiden-{key}', np.c_[lab, sec], np.c_[qlab, qlab], k, dict(query_rule="its nearest centroid's container", leiden=info[key][str(k)])))
    (d / 'evaluate.json').write_text(json.dumps(rows, indent=1))



# ------------------------------------------------------------------ interiors (cuML) and their scores (pinned env)
NCONT = 20


def picked(ds):
    """20 of the 150 e-means containers, evenly spaced in rank of reference count."""
    z = np.load(odir(ds) / 'emeans-k150-s0.npz'); lab = z['ref'][:, 0]; n = np.bincount(lab, minlength=150)
    order = np.argsort(n, kind='stable'); return order[np.linspace(0, len(order) - 1, NCONT).round().astype(int)], lab, z['query'][:, 0], n


def interiors(ds):
    """Fresh 3D UMAP of each picked container's members (cuML, cosine, 15 neighbors, min_dist 0.1), queries transformed."""
    from cuml.manifold import UMAP
    d = odir(ds) / 'interiors'; d.mkdir(exist_ok=True); pick, lab, qlab, n = picked(ds)
    R = load(ds, 'R'); Q = load(ds, 'Q'); g = lease(f'umap-{ds}'); rec = []
    try:
        for c in pick:
            p = d / f'umap-c{c}.npz'
            if p.exists():
                continue
            m = np.flatnonzero(lab == c); qi = np.flatnonzero(qlab == c); t = time.monotonic()
            u = UMAP(n_components=3, n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42, init='spectral')
            Y = u.fit_transform(R[m]); Yq = u.transform(Q[qi]) if len(qi) else np.zeros((0, 3), np.float32)
            np.savez(p, members=m, queries=qi, ref=np.asarray(Y, np.float32), query=np.asarray(Yq, np.float32))
            rec.append(dict(container=int(c), members=int(len(m)), queries=int(len(qi)), seconds=time.monotonic() - t)); print(rec[-1], flush=True)
    finally:
        g.release()
    (d / 'umap.json').write_text(json.dumps(rec, indent=1))


def interior_score(ds):
    from collections import Counter
    from scipy.spatial import cKDTree
    d = odir(ds) / 'interiors'; pick, lab, qlab, n = picked(ds); R = load(ds, 'R'); Q = load(ds, 'Q')
    if ds == 'openalex':
        net3 = ROOT / 'e/e2-net3-c'; uc = ROOT / 'l0/coords/UC_W2048_D3'; z = np.load(ROOT / 'l0/labels.npz'); rt, qt = z['r_topic'][:N], z['q_topic']
    else:
        net3 = ROOT / 'e/e3-net3-k262144-exact'; uc = Path('/data2/latent-basemap-research/coarse-20261109/coordinates/monet/UC_W2048_D3'); rt = qt = None
    pos = {'net3_exact': (np.load(net3 / 'reference.npy', mmap_mode='r'), np.load(net3 / 'query.npy')),
           'UC_W2048_D3': (np.load(uc / 'reference.npy', mmap_mode='r'), np.load(uc / 'query.npy')[:4096])}
    vote = lambda L: Counter(L[L >= 0].tolist()).most_common(1)[0][0] if (L >= 0).any() else -2
    per = {k: dict(b15=[], top01=[], vote=[], vote_emb=[], container=[]) for k in ('fresh_umap', 'net3_exact', 'UC_W2048_D3')}
    for c in pick:
        u = np.load(d / f'umap-c{c}.npz'); m, qi = u['members'], u['queries']
        if not len(qi):
            continue
        S = Q[qi] @ R[m].T; t15 = np.argsort(-S, axis=1)[:, :15]; ntop = max(1, int(round(len(m) * 0.001)))
        thr = -np.sort(-S, axis=1)[:, ntop - 1]
        coords = {'fresh_umap': (u['ref'], u['query'])}; coords.update({k: (np.asarray(v[0][m], np.float64), np.asarray(v[1][qi], np.float64)) for k, v in pos.items()})
        for k, (rm, qm) in coords.items():
            _, I = cKDTree(np.asarray(rm, np.float64)).query(np.asarray(qm, np.float64), k=15)
            sim = np.take_along_axis(S, I, 1)
            per[k]['b15'] += [len(set(a) & set(b)) / 15 for a, b in zip(I, t15)]
            per[k]['top01'] += list((sim >= thr[:, None]).mean(1))
            per[k]['container'] += [int(c)] * len(qi)
            if rt is not None:
                L = rt[m]
                per[k]['vote'] += [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(I, qi)]
                per[k]['vote_emb'] += [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(t15, qi)]
    out = dict(containers=[int(c) for c in pick], container_sizes=[int(n[c]) for c in pick], ntop_rule='top 0.1% of members, at least 1')
    rng = np.random.default_rng(20261111)
    for k, v in per.items():
        b15, t01 = np.array(v['b15']), np.array(v['top01']); row = dict(queries=int(len(b15)), B15=float(b15.mean() * 100), top01=float(t01.mean() * 100))
        if v['vote']:
            a, e = np.array(v['vote']), np.array(v['vote_emb']); ok = ~np.isnan(a); row['topic_retention'] = float(a[ok].mean() / e[ok].mean() * 100)
        per[k]['_arrays'] = (b15, t01, np.array(v['vote']) if v['vote'] else None, np.array(v['vote_emb']) if v['vote'] else None)
        out[k] = row
    # paired differences against the fresh UMAP, bootstrap over queries
    f = per['fresh_umap']['_arrays']
    for k in ('net3_exact', 'UC_W2048_D3'):
        a = per[k]['_arrays']; ix = rng.integers(0, len(f[0]), size=(2000, len(f[0])))
        for j, name in ((0, 'B15'), (1, 'top01')):
            dlt = (a[j] - f[j]) * 100; out[k][f'{name}_minus_fresh'] = [float(dlt.mean()), *map(float, np.quantile(dlt[ix].mean(1), [.025, .975]))]
        if a[2] is not None:
            ok = ~np.isnan(a[2]); e = f[3][ok]; g = (a[2][ok] - f[2][ok]); ixx = rng.integers(0, ok.sum(), size=(2000, ok.sum()))
            out[k]['topic_retention_minus_fresh'] = [float(g.mean() / e.mean() * 100), *map(float, np.quantile(g[ixx].mean(1) / e[ixx].mean(1) * 100, [.025, .975]))]
    (d / 'interior-score.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def scale(ds='openalex'):
    """Largest OpenAlex population the rules allow, assigned to the 150-level e-means containers (fit on 2M training rows):
    the ruler's proj_8m, the universality clean references, and F3's free training rows (all outside protected, sealed,
    held-out and query roles), read from the verified float16 store."""
    import torch
    assert ds == 'openalex'
    Bm = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon'); U = Path('/data2/latent-basemap-research/universality-capacity-20261028/data/openalex')
    rows = np.unique(np.concatenate([np.load(Bm / 'roles-rowwise-v1/proj_8m.source_rows.i64.npy'), np.load(U / 'roles/reference_clean.rows.u32.npy').astype(np.int64),
                                     np.load(ROOT / 'f/f3/train-rows.u32.npy').astype(np.int64)]))
    prot = np.load(Bm / 'identity/protected_store_rows.v3.u32.npy').astype(np.int64)
    held = np.concatenate([np.load(Bm / 'roles-rowwise-v1/dev_queries.source_rows.i64.npy')] + [np.load(U / f'roles/{r}.rows.u32.npy').astype(np.int64) for r in
                           ('alignment_check', 'alignment_fit', 'calibration', 'confirmation_sealed', 'dev', 'fitted_A', 'fitted_B', 'fitted_C')])
    rows = rows[~np.isin(rows, prot) & ~np.isin(rows, held) & (rows >= 260000)]
    store = np.load('/data/openalex-denseon/20261012T073823Z/candidate-pool/embeddings.f16.npy', mmap_mode='r')
    C = torch.from_numpy(np.load(odir(ds) / 'emeans-k150-s0.npz')['centroids']).cuda(); lab = np.empty(len(rows), np.int32)
    g = lease('scale'); t = time.monotonic()
    try:
        for a in range(0, len(rows), 1 << 20):
            x = torch.from_numpy(unit(store[rows[a:a + (1 << 20)]])).cuda(); lab[a:a + len(x)] = (x @ C.T).argmax(1).int().cpu().numpy()
    finally:
        g.release()
    n = np.bincount(lab, minlength=150); occ = n[n > 0]
    rec = dict(population=int(len(rows)), containers=150, median=float(np.median(occ)), largest=int(occ.max()), smallest=int(occ.min()), gini=gini(occ),
               p90=float(np.quantile(occ, .9)), seconds=time.monotonic() - t, roles='proj_8m + universality reference_clean + F3 free training rows, minus protected/held-out')
    (odir(ds) / 'scale.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
