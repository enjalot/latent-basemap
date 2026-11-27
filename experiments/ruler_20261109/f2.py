"""Part F2: the client lookup on MONET. E3's 262K centroids at their UC_W2048_D3 positions, references placed with
exact vectors (E3's exact cell), queries with each F1 query-side lookup (c, d15, d50, d100, d200). R1 MONET
instrument at 4M; CLIP second opinion written to f/f2-clip.csv (E3's file is not touched).

  cell <x>        place queries, write f/f2-<x>/{query.npy, reference.npy -> E3 exact}
  clip <maps...>  CLIP retention, paired against UC_W2048_D3
"""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np

from experiments.ruler_20261109 import c_layer as CL, e1 as E1, e3 as E3, f1 as F1, l1_lookup as L

F = F1.F; K = 262144


def cell(x):
    out = F1.fdir(f'f2-{x}')
    if (out / 'cell.json').exists():
        print('done', x); return
    t0 = time.monotonic(); V, _ = E3.live(K); V = V.astype(np.float32); W = np.load(E3.E / 'e3-net3-k262144-exact' / 'centroid-world.npy')
    Vx = F1.f16(V); pq = E3.pq(); Dpq = pq.sa_decode(pq.sa_encode(V)).astype(np.float32); Q = E3.queries(); rec = dict(cell=x)
    if x == 'c':
        Iq, D = np.load(E3.d(K) / 'top15-pq32-query.npy'), Dpq
    elif x == 'd15':
        Iq, D = np.load(E3.d(K) / 'top15-pq32-query.npy'), Vx
    else:
        S = int(x[1:]); p = F / 'f2' / 'short200-query-pq32.npy'; p.parent.mkdir(exist_ok=True)
        if not p.exists():
            np.save(p, CL.topk(lambda s: Q[s], len(Q), Dpq, k=200))
        Iq = F1.rerank(np.load(p)[:, :S], lambda s: Q[s], Vx, len(Q)); D = Vx
        ex = np.load(E3.d(K) / 'top15-exact-query.npy'); rec['top15_overlap_with_exact'] = float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15)
    L.queries = lambda: Q
    q = E1.place_all(Iq, W, D, True); assert np.isfinite(q).all(); np.save(out / 'query.npy', q.astype(np.float32))
    ref = E3.E / 'e3-net3-k262144-exact' / 'reference.npy'
    if (out / 'reference.npy').is_symlink() or (out / 'reference.npy').exists():
        (out / 'reference.npy').unlink()
    os.symlink(ref, out / 'reference.npy'); rec.update(reference=f'symlink to {ref}', wall_seconds=time.monotonic() - t0)
    (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print('cell', x, rec, flush=True)


def clip(*maps):
    """E3.clip's computation, written to f/f2-clip.csv."""
    import importlib.util
    from experiments.ruler_20261109 import r1
    spec = importlib.util.spec_from_file_location('mc', '/home/enjalot/code/latent-basemap/experiments/ruler_20261109/monet_clip.py')
    src = open(spec.origin).read().replace('\nmain()\n', '\n'); ns = {'__name__': 'mc'}; sys.argv = sys.argv[:1]; exec(compile(src, spec.origin, 'exec'), ns)
    qrows = r1.queries('monet')[2]; rrows = np.load(r1.UC / 'monet/roles/reference_clean.rows.u32.npy', mmap_mode='r')[:E3.NREF].astype(np.int64)
    Cq = ns['read'](qrows); Cr = ns['read'](np.asarray(rrows)); rows = []; N = 4000000
    ctx = np.load(r1.OUT / 'context/monet' / f'context-{N}.npz'); rand = (Cq @ Cr[ctx['random_rows']].T).mean(1)
    mc = lambda top: np.einsum('qd,qkd->qk', Cq, Cr[top.ravel()].reshape(len(top), 15, -1)).mean(1)
    truth = mc(ctx['top_idx'][:, :15]); b = mc(np.load(r1.OUT / 'per-query/monet/UC_W2048_D3' / f'{N}.npz')['top15'])
    for m in maps:
        v = mc(np.load(r1.OUT / 'per-query/monet' / m / f'{N}.npz')['top15'])
        ix = np.random.Generator(np.random.PCG64(20261111)).integers(0, len(v), size=(2000, len(v))); g = (v - b)[ix].mean(1) / (truth - rand)[ix].mean(1)
        rows.append(dict(map=m, references=N, clip_retention=float((v - rand).mean() / (truth - rand).mean()), gain_vs_uc=float((v - b).mean() / (truth - rand).mean()),
                         gain_lo=float(np.quantile(g, .025)), gain_hi=float(np.quantile(g, .975)))); print(rows[-1], flush=True)
    with open(F / 'f2-clip.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
