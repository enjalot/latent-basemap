"""Part D1: global centroids (Lloyd, e-means) against C1's per-tile Lloyd on the same 2M training rows.

Arms, each at 65K and 262K centroids on `train_2m` (unit vectors, 768-d):
  tiles-lloyd   C1's centroids (`c/c1-k{65536,262144}/kept.npz`), per-tile spherical Lloyd, 15 steps
  global-lloyd  faiss.Kmeans spherical, 20 iterations, GPU (sm120 faiss 1.14.3 build, base .venv python)
  emeans-2/-5   faiss.contrib.e_means.Emeans spherical, 2 and 5 epochs, GPU (env/emeans: faiss 1.16)

`fit <arm> <k>` runs in the arm's environment and writes d/d1-<arm>-k<k>/{centroids.npy,fit.json}.
`evaluate <arm> <k>` runs in the pinned October env on the GPU: mean cosine to the assigned centroid over the
first 4M unseen `proj_8m` references, training-row mass statistics, then the swap into C1's 256 tiles by
member majority (layout and pq32 placement exactly as C1) for scoring at 4M.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
D1 = ROOT / 'd'
TRAIN = ROOT / 'scratch/train2m.f16.npy'
REF = ROOT / 'scratch/proj8m.f16.npy'
SEED = 20261112


def unit_rows(path, a, b):
    x = np.load(path, mmap_mode='r'); v = np.asarray(x[a:b], np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True); return v


def train_matrix():
    X = np.concatenate([unit_rows(TRAIN, a, min(a + 250000, 2000000)) for a in range(0, 2000000, 250000)])
    assert X.shape == (2000000, 768) and np.isfinite(X).all()
    return X


def lease(tag):
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-d1-{tag}'); g.acquire(); return g


def fit(arm, k):
    k = int(k); out = D1 / f'd1-{arm}-k{k}'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'fit.json').exists():
        return
    X = train_matrix(); g = lease(f'{arm}-k{k}'); rec = dict(arm=arm, k=k, rows=len(X), inputs_finite=True, seed=SEED)
    try:
        if arm.startswith('emeans'):
            import torch
            from faiss.contrib.e_means import Emeans
            ep = int(arm.split('-')[1]); xg = torch.from_numpy(X).cuda(); torch.cuda.synchronize(); t = time.monotonic()
            em = Emeans(768, k, nepochs=ep, seed=SEED, spherical=True)
            C, _ = em.train(xg); torch.cuda.synchronize(); wall = time.monotonic() - t
            C = C.float().cpu().numpy()
            rec.update(device=torch.cuda.get_device_name(0), wall_seconds=wall, recipe={a: b for a, b in em.recipe.items() if len(json.dumps(b, default=str)) < 600},
                       assignment_backend=em.recipe['assignment_backend'], faiss_version=__import__('faiss').__version__, torch=torch.__version__)
        elif arm == 'global-lloyd':
            import faiss
            assert faiss.get_num_gpus() >= 1
            km = faiss.Kmeans(768, k, niter=20, spherical=True, gpu=True, seed=SEED % 2**31, verbose=True)
            sub = min(len(X), k * km.cp.max_points_per_centroid); t = time.monotonic(); km.train(X); wall = time.monotonic() - t
            C = km.centroids.astype(np.float32)
            rec.update(device='RTX 5090 (faiss GPU, sm120 build)', wall_seconds=wall, niter=20, subsample_rows=int(sub),
                       max_points_per_centroid=int(km.cp.max_points_per_centroid), faiss_version=faiss.__version__, objective=[float(o) for o in km.obj])
        else:
            raise ValueError(arm)
    finally:
        g.release()
    C /= np.linalg.norm(C, axis=1, keepdims=True); assert np.isfinite(C).all()
    np.save(out / 'centroids.npy', C); (out / 'fit.json').write_text(json.dumps(rec, indent=1, default=str)); print('fit', json.dumps({a: rec[a] for a in ('arm', 'k', 'wall_seconds', 'device')}), flush=True)


def centroids(arm, k):
    if arm == 'tiles-lloyd':
        keep = {65536: 65536, 262144: 262144}[int(k)]
        return np.load(ROOT / f'c/c1-k{keep}/kept.npz')['vectors'].astype(np.float32)
    return np.load(D1 / f'd1-{arm}-k{int(k)}' / 'centroids.npy')


def assign(get, n, C, chunk=16384):
    """Exact nearest centroid (max inner product, float32, TF32 off) on the GPU; returns label and cosine."""
    chunk = max(256, min(chunk, 2**28 // len(C)))  # score block <= 1 GiB (1M centroids x 16K rows needed 61 GiB)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    Ct = torch.from_numpy(np.ascontiguousarray(C)).cuda(); lab = np.empty(n, np.int64); cos = np.empty(n, np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n); v, i = (torch.from_numpy(get(a, b)).cuda() @ Ct.T).max(1)
        lab[a:b] = i.cpu().numpy(); cos[a:b] = v.cpu().numpy()
    return lab, cos


def evaluate(arm, k, nref=4000000):
    from experiments.ruler_20261109 import c_layer as CL, l1_lookup as L
    k = int(k); name = f'd1-{arm}-k{k}'; d = D1 / name; d.mkdir(parents=True, exist_ok=True)
    C = centroids(arm, k); g = lease(f'eval-{arm}-k{k}')
    try:
        t = time.monotonic()
        lab_t, cos_t = assign(lambda a, b: unit_rows(TRAIN, a, b), 2000000, C)
        _, cos_r = assign(lambda a, b: unit_rows(REF, a, b), nref, C); eval_seconds = time.monotonic() - t
        mass = np.bincount(lab_t, minlength=len(C)); mean = mass.mean()
        stats = dict(arm=arm, k=k, centroids=int(len(C)), mean_cosine_reference_4m=float(cos_r.mean()), mean_cosine_train=float(cos_t.mean()),
                     share_below_tenth_mean_mass=float((mass < 0.1 * mean).mean()), empty=int((mass == 0).sum()),
                     mass_cv=float(mass.std() / mean), mass_quantiles=np.quantile(mass, [0, .01, .1, .5, .9, .99, 1]).tolist(), assign_seconds=eval_seconds)
        (d / 'quality.json').write_text(json.dumps(stats, indent=1)); print('quality', json.dumps(stats), flush=True)
        if arm == 'tiles-lloyd':
            return  # already scored as C_c1-k{k}-nearest
        # swap into C1's tiles: owner = majority tile of the members; start = mean coarse position of those members
        p, owner, initial = CL.windows_partition(); live = np.flatnonzero(mass > 0)
        T = int(owner.max()) + 1; vote = np.zeros((len(C), T), np.int32); np.add.at(vote, (lab_t, owner), 1)
        own = vote.argmax(1).astype(np.int32)[live]
        member = own[np.searchsorted(live, lab_t)] == owner  # training rows that sit in their centroid's majority tile
        init = np.zeros((len(C), 2)); cnt = np.zeros(len(C)); sel_rows = np.flatnonzero(member)
        np.add.at(init, lab_t[sel_rows], np.asarray(initial[sel_rows], np.float64)); np.add.at(cnt, lab_t[sel_rows], 1)
        sel = dict(vectors=C[live], owner=own, mass=mass[live], initial=(init[live] / cnt[live, None]))
        order = np.argsort(sel['owner'], kind='stable'); sel = {a: b[order] for a, b in sel.items()}
        world, lay = CL.layout(CL.cell_dir(name), sel, p, 42, 0.)
        np.savez(CL.cell_dir(name) / 'kept.npz', world=world, **sel)
        pq = L.lookup('pq32'); D = pq.index().sa_decode(pq.index().sa_encode(sel['vectors'])).astype(np.float32)
        os.environ['RULER_TOPK_DEVICE'] = 'cuda'
        prec, _, _ = CL.place(name, world, sel['owner'], D, p, lambda s: L.unit(s), nref, rules=('nearest',))
    finally:
        g.release()
    stats.update(swap=dict(member_share_in_majority_tile=float(member.mean()), **lay, **prec,
                           request_bytes=len(D) * 48 + pq.bytes()['codebook'] + len(D) * 2 + 256 * 32))
    (d / 'quality.json').write_text(json.dumps(stats, indent=1, default=float)); print('swap', name, json.dumps(stats['swap'], default=float), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
