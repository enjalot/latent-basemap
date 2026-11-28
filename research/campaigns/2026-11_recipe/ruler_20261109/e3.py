"""Part E3: the E1-named centroid arm on MONET (frozen-PCA DINO, 768-d), scored on R1's MONET instrument.

  fit <k>             e-means, spherical, 5 epochs, on the 2M MONET training rows (env/emeans, GPU)
  gpu <k>             live centroids, exact training assignment, pq32 (C2's codebook, training rows only)
                      and exact top-15 for the first 4M clean references and the R1 dev queries, exact
                      centroid graph (GPU)
  cell <arm> <k> <lookup> [seed]   positions for the arm, micro_source10 against the 15 nearest centroids
                      over all centroids (lookup pq32 or exact), no tiles
  clip <maps...>      CLIP retention of each map's 15 nearest (R1's second opinion)
"""
import csv, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
E = ROOT / 'e'
TRAIN = ROOT / 'scratch/monet-train2m.f16.npy'
REF = Path('/data2/latent-basemap-research/next-20261105/shared/monet-reference/scratch/canonical.npy')
M2 = ROOT / 'c/c2-monet'
ROSTER = '/home/enjalot/code/latent-labs/research/campaigns/basemap-coarse-20261109/registrations/measurement-roster-v1.json'
SEED = 20261112
NREF = 4000000


def d(k):
    p = E / f'e3-k{int(k)}'; p.mkdir(parents=True, exist_ok=True); return p


def unit_rows(a, b):
    x = np.load(TRAIN, mmap_mode='r'); v = np.asarray(x[a:b], np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True); return v


def fit(k):
    import torch
    from faiss.contrib.e_means import Emeans
    k = int(k); out = d(k)
    if (out / 'fit.json').exists():
        return
    X = np.concatenate([unit_rows(a, min(a + 250000, 2000000)) for a in range(0, 2000000, 250000)])
    assert X.shape == (2000000, 768) and np.isfinite(X).all()
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-e3-fit-k{k}'); g.acquire()
    try:
        xg = torch.from_numpy(X).cuda(); torch.cuda.synchronize(); t = time.monotonic()
        em = Emeans(768, k, nepochs=5, seed=SEED, spherical=True); C, _ = em.train(xg); torch.cuda.synchronize(); wall = time.monotonic() - t
        C = C.float().cpu().numpy()
    finally:
        g.release()
    C /= np.linalg.norm(C, axis=1, keepdims=True); assert np.isfinite(C).all(); np.save(out / 'centroids.npy', C)
    rec = dict(dataset='monet', k=k, rows=2000000, epochs=5, seed=SEED, wall_seconds=wall, assignment_backend=em.recipe['assignment_backend'],
               faiss_version=__import__('faiss').__version__, torch=torch.__version__, inputs_finite=True)
    (out / 'fit.json').write_text(json.dumps(rec, indent=1, default=str)); print('fit', rec, flush=True)


# ------------------------------------------------------------------ pinned-env parts
def pq():
    import faiss
    return faiss.read_index(str(M2 / 'pq.faiss'))


def queries():
    from experiments.ruler_20261109 import r1
    return r1.queries('monet')[0].astype(np.float32)


def refs():
    R = np.load(REF, mmap_mode='r')
    return lambda s: np.asarray(R[np.asarray(s)], np.float32)


def live(k):
    z = np.load(d(k) / 'live.npz'); return z['vectors'], z['mass']


def gpu(k):
    from experiments.ruler_20261109 import c_layer as CL, d1
    k = int(k); out = d(k); os.environ['RULER_TOPK_DEVICE'] = 'cuda'
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-e3-gpu-k{k}'); g.acquire(); rec = {}
    try:
        t = time.monotonic()
        if not (out / 'live.npz').exists():
            C = np.load(out / 'centroids.npy'); lab, cos = d1.assign(unit_rows, 2000000, C)
            mass = np.bincount(lab, minlength=len(C)); keep = np.flatnonzero(mass > 0)
            remap = np.full(len(C), -1, np.int64); remap[keep] = np.arange(len(keep))
            np.savez(out / 'live.npz', vectors=C[keep], mass=mass[keep], fit_index=keep); np.save(out / 'train-label.npy', remap[lab].astype(np.int32))
            rec.update(empty=int((mass == 0).sum()), mean_cosine_train=float(cos.mean()))
        V, _ = live(k); x = pq(); D = x.sa_decode(x.sa_encode(V)).astype(np.float32)
        R = np.load(REF, mmap_mode='r'); assert R.shape == (NREF, 768)
        smp = np.asarray(R[:4096], np.float32); rec['reference_norm_range'] = [float(np.linalg.norm(smp, axis=1).min()), float(np.linalg.norm(smp, axis=1).max())]
        for tag, X in (('pq32', D), ('exact', V)):
            if not (out / f'top15-{tag}-reference.npy').exists():
                np.save(out / f'top15-{tag}-query.npy', CL.topk(lambda s: queries()[s], len(queries()), X))
                np.save(out / f'top15-{tag}-reference.npy', CL.topk(refs(), NREF, X, log=f'e3 {tag} k{k}'))
        if not (out / 'graph-exact16.npy').exists():
            np.save(out / 'graph-exact16.npy', CL.topk(lambda s: V[s], len(V), V, k=16))
        _, cos_r = d1.assign(lambda a, b: refs()(np.arange(a, b)), NREF, V); rec['mean_cosine_reference_4m'] = float(cos_r.mean())
        rec['seconds'] = time.monotonic() - t
    finally:
        g.release()
    (out / 'gpu.json').write_text(json.dumps(rec, indent=1)); print('gpu', k, rec, flush=True)


def network(arm):
    from basemap.coarse.models import global_checkpoint
    from basemap.coarse.io import sha
    item = next(m for m in json.loads(Path(ROSTER).read_text())['maps'] if m['dataset'] == 'monet' and m['arm'] == arm)
    assert sha(item['model']['path']) == item['model']['sha256']
    net, meta = global_checkpoint(item['model']['path'], 'cpu'); return net, item


def project(arm, X):
    import torch
    from basemap.coarse.models import forward_global
    torch.set_num_threads(int(os.environ.get('RULER_THREADS', '8'))); net, item = network(arm)
    return np.concatenate([forward_global(net, X[a:a + 65536], input_policy=item['input_policy']) for a in range(0, len(X), 65536)])


def positions(arm, k, seed=0):
    V, mass = live(k)
    if arm in ('net2', 'net3'):
        return project('UC_W2048_D2' if arm == 'net2' else 'UC_W2048_D3', V).astype(np.float64)
    if arm == 'mean3':
        lab = np.load(d(k) / 'train-label.npy'); P = project('UC_W2048_D3', np.concatenate([unit_rows(a, min(a + 250000, 2000000)) for a in range(0, 2000000, 250000)]))
        W = np.zeros((len(V), 3)); np.add.at(W, lab, P.astype(np.float64)); return W / mass[:, None]
    if arm in ('refit2', 'refit3'):
        from experiments.ruler_20261109 import l2
        dim = int(arm[-1]); dst = d(k) / f'refit{dim}-s{seed}.npy'
        if not dst.exists():
            np.savez(d(k) / f'refit{dim}-input.npz', w0=positions(f'net{dim}', k).astype(np.float64), g0=np.load(d(k) / 'graph-exact16.npy'))
            subprocess.run([l2.TSNE_PY, '-m', 'experiments.ruler_20261109.e1_tsne', str(d(k) / f'refit{dim}-input.npz'), str(dst), '8', str(seed), '0.1'],
                           check=True, cwd='/tmp', env={'PYTHONPATH': '/home/enjalot/code/latent-basemap', 'OMP_NUM_THREADS': '1', 'PATH': '/usr/bin:/bin'})
        return np.load(dst).astype(np.float64)
    raise ValueError(arm)


def cell(arm, k, lookup='pq32', seed=0):
    from experiments.ruler_20261109 import e1 as E1
    from experiments.ruler_20261109 import l1_lookup as L
    k, seed = int(k), int(seed); name = f'e3-{arm}-k{k}-{lookup}' + (f'-s{seed}' if seed else ''); out = E / name; out.mkdir(exist_ok=True)
    if (out / 'cell.json').exists():
        print('done', name); return
    t0 = time.monotonic(); V, _ = live(k); W = positions(arm, k, seed); np.save(out / 'centroid-world.npy', W)
    x = pq(); D = V if lookup == 'exact' else x.sa_decode(x.sa_encode(V)).astype(np.float32)
    Ir = np.load(d(k) / f'top15-{lookup}-reference.npy', mmap_mode='r'); Iq = np.load(d(k) / f'top15-{lookup}-query.npy')
    # E1's parallel placement reads OpenAlex vectors through l1_lookup; point it at MONET for this process
    R = np.load(REF, mmap_mode='r'); Q = queries()
    L.unit = lambda s: np.asarray(R[np.asarray(s)], np.float32); L.queries = lambda: Q
    t1 = time.monotonic(); ref = E1.place_all(Ir, W, D, False); q = E1.place_all(Iq, W, D, True); place_s = time.monotonic() - t1
    assert np.isfinite(ref).all() and np.isfinite(q).all()
    np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q.astype(np.float32))
    rec = dict(dataset='monet', arm=arm, centroids=int(len(V)), lookup=lookup, seed=seed, references=NREF, place_wall_seconds=place_s, wall_seconds=time.monotonic() - t0,
               request_bytes=len(V) * (32 if lookup == 'pq32' else 768 * 4) + (786518 if lookup == 'pq32' else 0) + len(V) * W.shape[1] * 8)
    (out / 'cell.json').write_text(json.dumps(rec, indent=1, default=float)); print('cell', name, json.dumps(rec, default=float), flush=True)


def clip(*maps):
    """R1's MONET CLIP second opinion (monet_clip.py) for the given maps' saved top-15."""
    from experiments.ruler_20261109 import r1
    sys.argv = sys.argv[:1]
    import importlib.util
    spec = importlib.util.spec_from_file_location('mc', '/home/enjalot/code/latent-basemap/experiments/ruler_20261109/monet_clip.py')
    src = open(spec.origin).read().replace('\nmain()\n', '\n')
    ns = {'__name__': 'mc'}; exec(compile(src, spec.origin, 'exec'), ns)
    qrows = r1.queries('monet')[2]; rrows = np.load(r1.UC / 'monet/roles/reference_clean.rows.u32.npy', mmap_mode='r')[:NREF].astype(np.int64)
    Cq = ns['read'](qrows); Cr = ns['read'](np.asarray(rrows)); rows = []
    for N in r1.TIERS['monet']:
        ctx = np.load(r1.OUT / 'context/monet' / f'context-{N}.npz'); rnd = ctx['random_rows']; rand = (Cq @ Cr[rnd].T).mean(1)
        mc = lambda top: np.einsum('qd,qkd->qk', Cq, Cr[top.ravel()].reshape(len(top), 15, -1)).mean(1)
        truth = mc(ctx['top_idx'][:, :15])
        for m in maps:
            p = r1.OUT / 'per-query/monet' / m / f'{N}.npz'
            if not p.exists():
                continue
            v = mc(np.load(p)['top15'])
            rows.append(dict(map=m, references=N, clip_retention=float((v - rand).mean() / (truth - rand).mean()), per_query=None))
            # paired against UC_W2048_D3 on the same queries
            b = mc(np.load(r1.OUT / 'per-query/monet/UC_W2048_D3' / f'{N}.npz')['top15'])
            rng = np.random.Generator(np.random.PCG64(20261111)); ix = rng.integers(0, len(v), size=(2000, len(v)))
            den = (truth - rand)[ix].mean(1); g = ((v - b)[ix].mean(1)) / den
            rows[-1].update(gain_vs_uc=float((v - b).mean() / (truth - rand).mean()), gain_lo=float(np.quantile(g, .025)), gain_hi=float(np.quantile(g, .975)))
            rows[-1].pop('per_query'); print(rows[-1], flush=True)
    with open(E / 'e3-clip.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
