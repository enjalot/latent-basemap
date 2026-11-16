"""Part I, I1: the MONET lookup on H2's 69.7M build at 2^20 and 2^21p. Queries only; references stay exactly placed (H2's
layers, read in place).

Codebooks:
  c2     C2's MONET pq32 (500K training rows), as H2's d50
  refit  pq32 fitted on 500K population rows (seeded sample, T1's rule for MiniLM)
  opq    OPQ rotation (faiss OPQMatrix, 32 subspaces) + pq32, same rows
  pq64   pq64 (64-byte codes), same rows
Cells: c2-d100 / d200 / d400 (prefixes of one pq shortlist of 400), refit-d50 / d100, opq-d50, pq64-d50. Every shortlist is reranked by float16
centroid vectors (the client's fetch) and the query is placed with micro_source10 against the reranked 15 (H2's rule).
Scores at 69.7M on H2's instrument, paired against the network and the exact lookup (H2's per-query files).

  fit        CPU: the three new codebooks
  shortlist  CPU: top-400 (c2) / top-100 (refit) / top-50 (opq, pq64) among the decoded centroids, per count
  cells      CPU: rerank, overlap with exact 15, placement
  score      CPU: H2's score at 69.7M
  client     bytes per cell
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import h2 as H2  # noqa: E402

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'i' / 'i1'; OUT.mkdir(parents=True, exist_ok=True); D = 768; SEED = 20261116
COUNTS = ('20', '21p')
CELLS = {'c2-d100': ('c2', 100), 'c2-d200': ('c2', 200), 'c2-d400': ('c2', 400), 'refit-d50': ('refit', 50), 'refit-d100': ('refit', 100), 'opq-d50': ('opq', 50), 'pq64-d50': ('pq64', 50)}
DEPTH = {'c2': 400, 'refit': 100, 'opq': 50, 'pq64': 50}
KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')


def _lease(tag):
    from experiments.ruler_20261109.t2 import lease
    return lease(f'i1-{tag}')


def train_rows():
    p = OUT / 'train-rows.npy'
    if not p.exists():
        np.save(p, np.sort(np.random.default_rng(SEED).choice(H2.NTOT, 500000, replace=False)))
    return np.load(p)


def fit():
    import faiss
    faiss.omp_set_num_threads(16); X = None; rec = {}
    for name in ('refit', 'opq', 'pq64'):
        p = OUT / f'{name}.faiss'
        if p.exists():
            continue
        if X is None:
            X = np.ascontiguousarray(H2.Pop()[train_rows()], np.float32)
        t = time.monotonic()
        if name == 'refit':
            ix = faiss.IndexPQ(D, 32, 8, faiss.METRIC_INNER_PRODUCT)
        elif name == 'pq64':
            ix = faiss.IndexPQ(D, 64, 8, faiss.METRIC_INNER_PRODUCT)
        else:
            ix = faiss.index_factory(D, 'OPQ32,PQ32', faiss.METRIC_INNER_PRODUCT)
        ix.train(X); faiss.write_index(ix, str(p)); rec[name] = time.monotonic() - t; print('fit', name, round(rec[name]), 's', flush=True)
    (OUT / 'fit.json').write_text(json.dumps(dict(rows='500K population rows, seed 20261116', seconds=rec, opq='faiss OPQ32 + PQ32'), indent=1))


def index(name):
    import faiss
    return H2.pq() if name == 'c2' else faiss.read_index(str(OUT / f'{name}.faiss'))


def decoded(ix, V):
    return ix.sa_decode(ix.sa_encode(V)).astype(np.float32)


def shortlist():
    from experiments.ruler_20261109 import c_layer as CL
    os.environ['RULER_TOPK_DEVICE'] = 'cpu'; Qv = H2.queries_v(); todo = [(c, b) for c in COUNTS for b in DEPTH if not (OUT / f'q-short-{b}-k{c}.npy').exists()]
    if not todo:
        print('done'); return
    t = time.monotonic()  # 4,096 queries: CPU, no lease
    for c, b in todo:
        Dq = decoded(index(b), H2.unit_c(c)); np.save(OUT / f'q-short-{b}-k{c}.npy', CL.topk(lambda s: Qv[s], len(Qv), Dq, k=DEPTH[b]).astype(np.int32)); del Dq
        print('shortlist', c, b, round(time.monotonic() - t), 's', flush=True)


def cells():
    from experiments.ruler_20261109 import e1 as E1, f1 as F1, l1_lookup as L
    Qv = H2.queries_v(); L.queries = lambda: Qv; rec = json.loads((OUT / 'cells.json').read_text()) if (OUT / 'cells.json').exists() else {}
    for c in COUNTS:
        V = H2.unit_c(c); Vx = F1.f16(V); W = H2.world(c); ex = np.load(H2.OUT / f'q-top15-exact-k{c}.npy')
        cand = dict(CELLS); cand['c2-d50'] = ('c2', 50)  # H2's d50, recomputed from the same shortlist as a check
        for cell, (b, depth) in cand.items():
            key = f'{cell}-k{c}'
            if key in rec:
                continue
            S = np.load(OUT / f'q-short-{b}-k{c}.npy')[:, :depth]; I = np.empty((len(Qv), 15), np.int32)
            for a in range(0, len(Qv), 512):
                I[a:a + 512] = F1.rerank(S[a:a + 512], lambda s, a=a: Qv[a + s], Vx, len(S[a:a + 512]))
            np.save(OUT / f'q-top15-{key}.npy', I); np.save(OUT / f'query-{key}.npy', E1.place_all(I, W, Vx, True).astype(np.float32))
            rec[key] = dict(exact15_found=float(np.mean([len(set(x) & set(y)) for x, y in zip(I, ex)]) / 15), fetch_bytes=int(depth * D * 2))
            print(key, rec[key], flush=True); (OUT / 'cells.json').write_text(json.dumps(rec, indent=1))


def _here():
    """H2's score with outputs under i/i1/per-query; the inputs H2's score reads from its own folder are linked."""
    for f in ('context', 'tier-perm.u32.npy'):
        try:
            os.symlink(H2.OUT / f, OUT / f)
        except FileExistsError:
            pass
    old = H2.map_coords; H2OUT = H2.OUT

    def mc(m):
        if m.startswith('i1:'):
            key = m[3:]; c = key.rsplit('-k', 1)[1]
            return np.load(OUT / f'query-{key}.npy'), np.load(H2OUT / f'layer-k{c}.f32.npy', mmap_mode='r')
        return old(m)
    H2.map_coords = mc; H2.OUT = OUT


def score(*keys):
    _here()
    for key in keys:
        H2.score(f'i1:{key}', H2.NTOT)


def pairs(a, b):
    """Paired difference a - b in points over queries at 69.7M, 95% interval (normal)."""
    za, zb = np.load(a), np.load(b); out = {}
    for k in KEYS:
        d = (za[k] - zb[k]) * 100; d = d[np.isfinite(d)]; m = float(d.mean()); s = float(d.std(ddof=1) / np.sqrt(len(d))); out[k] = [m, m - 1.96 * s, m + 1.96 * s]
    return out


def client():
    import faiss
    rec = {}
    for c in COUNTS:
        K = H2.CNT[c]
        for b in DEPTH:
            ix = index(b); M = 64 if b == 'pq64' else 32
            cb = (faiss.vector_to_array(faiss.downcast_index(ix.index).pq.centroids).size if b == 'opq' else faiss.vector_to_array(ix.pq.centroids).size) * 4
            rot = D * D * 4 if b == 'opq' else 0
            rec[f'{b}-k{c}'] = dict(codes=K * M, positions=K * 12, codebook=int(cb), rotation=rot, client_file_bytes=int(K * M + K * 12 + cb + rot))
    (OUT / 'client.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


def report():
    cl = json.loads((OUT / 'client.json').read_text()); ce = json.loads((OUT / 'cells.json').read_text()); n = H2.NTOT; rec = {}
    for c in COUNTS:
        net = H2.OUT / 'per-query' / 'network' / f'{n}.npz'; exa = H2.OUT / 'per-query' / f'exact-k{c}' / f'{n}.npz'
        zx, zn = np.load(exa), np.load(net); gain_ex = float(np.nanmean(zx['in_top_0.1%']) - np.nanmean(zn['in_top_0.1%'])) * 100
        for cell in ['c2-d50'] + list(CELLS):
            key = f'{cell}-k{c}'; f = OUT / 'per-query' / f'i1:{key}' / f'{n}.npz'
            if not f.exists():
                continue
            z = np.load(f); vn = pairs(f, net); vx = pairs(f, exa); gain = float(np.nanmean(z['in_top_0.1%']) - np.nanmean(zn['in_top_0.1%'])) * 100
            b = CELLS.get(cell, ('c2', 50))[0]
            r = dict(scores={k: float(np.nanmean(z[k])) * 100 for k in KEYS}, vs_network=vn, vs_exact=vx, share_of_exact_gain=gain / gain_ex, **ce[key], client_file_bytes=cl[f'{b}-k{c}']['client_file_bytes'])
            r['passes'] = bool(vn['R0.1%'][0] >= -2 and r['share_of_exact_gain'] >= .95 and r['fetch_bytes'] < 1e6); rec[key] = r
    (OUT / 'report.json').write_text(json.dumps(rec, indent=1))
    for k, r in rec.items():
        print(k, 'R0.1 vs net %.2f (%.2f, %.2f)' % tuple(r['vs_network']['R0.1%']), 'top0.1 %.2f' % r['scores']['in_top_0.1%'], 'gain %.3f' % r['share_of_exact_gain'], 'found %.3f' % r['exact15_found'],
              'fetch', r['fetch_bytes'], 'file', r['client_file_bytes'], 'PASS' if r['passes'] else '')



# ---------------------------------------------------------------- the best cells at 4M on E3's 262K centroids (F2's cell)
def check4m(*cells):
    """F2's MONET cell (E3's 262K at UC_W2048_D3 positions, exact references) with I1's query lookups; R1 at 4M,
    outputs under i/i1/r1 (context linked from r1)."""
    from experiments.ruler_20261109 import r1, e3 as E3, e1 as E1, f1 as F1, c_layer as CL, l1_lookup as L
    base = OUT / 'r1'; (base / 'context').mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(r1.OUT / 'context' / 'monet', base / 'context' / 'monet')
    except FileExistsError:
        pass
    old = r1.coordinates; r1.OUT = base

    def coords(ds, arm, N):
        if arm.startswith('I_'):
            d = OUT / 'cells4m' / arm[2:]; return np.array(np.load(d / 'query.npy')[:4096], np.float32), np.array(np.load(d / 'reference.npy', mmap_mode='r')[:N], np.float32)
        return old(ds, arm, N)
    r1.coordinates = coords
    V, _ = E3.live(262144); V = V.astype(np.float32); W = np.load(E3.E / 'e3-net3-k262144-exact' / 'centroid-world.npy'); Q = E3.queries(); Vx = F1.f16(V); L.queries = lambda: Q
    ex = np.load(E3.d(262144) / 'top15-exact-query.npy'); rec = json.loads((OUT / 'check4m.json').read_text()) if (OUT / 'check4m.json').exists() else {}
    os.environ['RULER_TOPK_DEVICE'] = 'cpu'
    for cell in cells:
        b, depth = CELLS.get(cell, ('c2', 50)); d = OUT / 'cells4m' / cell; d.mkdir(parents=True, exist_ok=True)
        if not (d / 'query.npy').exists():
            ix = E3.pq() if b == 'c2' else index(b); S = CL.topk(lambda s: Q[s], len(Q), decoded(ix, V), k=depth)
            I = F1.rerank(S, lambda s: Q[s], Vx, len(Q)); np.save(d / 'query.npy', E1.place_all(I, W, Vx, True).astype(np.float32))
            try:
                os.symlink(E3.E / 'e3-net3-k262144-exact' / 'reference.npy', d / 'reference.npy')
            except FileExistsError:
                pass
            rec[cell] = dict(exact15_found=float(np.mean([len(set(a) & set(c)) for a, c in zip(I, ex)]) / 15))
        r1.score('monet', f'I_{cell}', 4000000)
        z = base / 'per-query' / 'monet' / f'I_{cell}' / '4000000.npz'; R1P = Path('/data2/latent-basemap-research/ruler-20261109/r1/per-query/monet')
        rec[cell].update(vs_f2_d50=pairs(z, R1P / 'F_f2-d50' / '4000000.npz'), vs_exact=pairs(z, R1P / 'E_e3-net3-k262144-exact' / '4000000.npz'), vs_network=pairs(z, R1P / 'UC_W2048_D3' / '4000000.npz'),
                         scores={k: 100 * float(np.nanmean(np.load(z)[k])) for k in KEYS})
        (OUT / 'check4m.json').write_text(json.dumps(rec, indent=1)); print(cell, json.dumps(rec[cell])[:600], flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
