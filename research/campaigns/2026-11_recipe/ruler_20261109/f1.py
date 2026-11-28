"""Part F1: a lookup a client can afford (OpenAlex, net3 at 262K centroids, 4M references, L0 instrument).

net3 = D1's emeans-5 262K centroids at their UC_W2048_D3 positions (E1's centroid-world), 15 nearest
centroids, micro_source10. References are placed once with exact vectors (E2's net3-c cell); only the query
side changes, except a100 where references also use the pq32 shortlist with exact rerank.

  a      pq32 / pq32                       (E1 cell e1-net3-k262144)
  b      exact / exact                     (E2 cell e2-net3-c)
  c      exact / pq32
  d15    exact / pq32 picks 15, exact float16 vectors weight them
  d50..  exact / pq32 shortlist of S, reranked to 15 by exact float16 vectors (fetched per query)
  e64, e96, e8   exact / pq64, pq96, 8-bit scalar codes (search and weights on decoded centroids)
  a100   pq32 shortlist of 100 with exact rerank on both sides

Codes are fitted on L1's 500K train_4m sample (never on references or queries), as pq32 was.
Reranked vectors are float16, as a client would fetch them (1,536 bytes each).

  gpu            shortlists and code searches (GPU lease)
  cell <x>       place and write f/f1-<x>/{query,reference}.npy
  bytes          the client-file and per-query fetch table
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

from experiments.ruler_20261109 import c_layer as CL, e1 as E1, l1_lookup as L

F = Path('/data2/latent-basemap-research/ruler-20261109/f'); G = F / 'f1'
E = E1.E; K = 262144; N = 4000000
SHORT = (50, 100, 200)


def fdir(name):
    d = F / name; d.mkdir(parents=True, exist_ok=True); return d


def base():
    V, _ = E1.centroids(K); W = np.load(E / 'e1-net3-k262144' / 'centroid-world.npy')
    assert len(W) == len(V); return V.astype(np.float32), W


def code(name):
    """faiss codec for the query side, fitted on the 500K train_4m sample."""
    import faiss
    if name == 'pq32':
        return L.lookup('pq32').index()
    p = fdir('f1') / f'{name}.faiss'
    if not p.exists():
        faiss.omp_set_num_threads(8)
        ix = faiss.IndexPQ(768, int(name[2:]), 8, faiss.METRIC_INNER_PRODUCT) if name.startswith('pq') else \
            faiss.IndexScalarQuantizer(768, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
        t = time.monotonic(); ix.train(L.train_rows()); faiss.write_index(ix, str(p)); print('trained', name, round(time.monotonic() - t), 's', flush=True)
    return faiss.read_index(str(p))


def decoded(name):
    V, _ = base(); ix = code(name); return ix.sa_decode(ix.sa_encode(V)).astype(np.float32)


def f16(V):
    return V.astype(np.float16).astype(np.float32)


def gpu():
    g = E1.lease('f1'); os.environ['RULER_TOPK_DEVICE'] = 'cuda'; rec = {}; t0 = time.monotonic()
    try:
        Q = lambda s: L.queries()[s]
        for name in ('pq32', 'pq64', 'pq96', 'sq8'):
            p = G / f'top15-query-{name}.npy'
            if not p.exists():
                np.save(p, CL.topk(Q, CL.NQ, decoded(name)))
        if not (G / 'short200-query-pq32.npy').exists():
            np.save(G / 'short200-query-pq32.npy', CL.topk(Q, CL.NQ, decoded('pq32'), k=200))
        if not (G / f'short100-reference-pq32-{N}.npy').exists():
            t = time.monotonic(); np.save(G / f'short100-reference-pq32-{N}.npy', CL.topk(lambda s: L.unit(s), N, decoded('pq32'), k=100, log='short100'))
            rec['short100_reference_seconds'] = time.monotonic() - t
        # the saved pq32 top-15 must agree with E1's search on the same decoded centroids
        rec['agreement_with_e1_top15_query'] = float((np.load(G / 'top15-query-pq32.npy') == np.load(E / 'e1-k262144' / 'top15-query.npy')).all(1).mean())
    finally:
        g.release()
    rec['seconds'] = time.monotonic() - t0; (G / 'gpu.json').write_text(json.dumps(rec, indent=1)); print('gpu', rec, flush=True)


def rerank(S, vec, Vx, n):
    """Reorder each row's shortlist S by exact inner product with Vx and keep the top 15 (ties by shortlist rank)."""
    out = np.empty((n, 15), np.int32)
    for a in range(0, n, 65536):
        s = np.asarray(S[a:a + 65536]); x = vec(np.arange(a, min(a + 65536, n)))
        sim = np.einsum('bd,bkd->bk', x, Vx[s]); o = np.argsort(-sim, axis=1, kind='stable')[:, :15]
        out[a:a + len(s)] = np.take_along_axis(s, o, 1)
    return out


def cell(x):
    out = fdir(f'f1-{x}')
    if (out / 'cell.json').exists():
        print('done', x); return
    t0 = time.monotonic(); V, W = base(); Vx = f16(V); rec = dict(cell=x)
    Q = lambda s: L.queries()[s]
    ref_exact = E / 'e2-net3-c' / 'reference.npy'
    if x == 'c':
        Iq, D = np.load(G / 'top15-query-pq32.npy'), decoded('pq32')
    elif x == 'd15':
        Iq, D = np.load(G / 'top15-query-pq32.npy'), Vx
    elif x.startswith('d'):
        S = int(x[1:]); Iq = rerank(np.load(G / 'short200-query-pq32.npy')[:, :S], Q, Vx, CL.NQ); D = Vx
        ex = np.load(E / 'e2' / 'exact15-centroids-query.npy'); rec['top15_same_set_as_exact'] = float(np.mean([len(set(a) & set(b)) == 15 for a, b in zip(Iq, ex)]))
        rec['top15_overlap_with_exact'] = float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15)
    elif x in ('e64', 'e96', 'e8'):
        name = {'e64': 'pq64', 'e96': 'pq96', 'e8': 'sq8'}[x]; Iq, D = np.load(G / f'top15-query-{name}.npy'), decoded(name)
    elif x == 'a100':
        Iq = rerank(np.load(G / 'short200-query-pq32.npy')[:, :100], Q, Vx, CL.NQ); D = Vx
        Ir = rerank(np.load(G / f'short100-reference-pq32-{N}.npy', mmap_mode='r'), lambda s: L.unit(s), Vx, N)
        ex = np.load(E / 'e2' / f'exact15-centroids-reference-{N}.npy', mmap_mode='r')[:200000]
        rec['reference_top15_overlap_with_exact_first200k'] = float((np.sort(Ir[:200000], 1)[:, :, None] == np.sort(ex, 1)[:, None, :]).any(2).mean())
        t = time.monotonic(); ref = E1.place_all(Ir, W, D, False); rec['reference_place_seconds'] = time.monotonic() - t
        np.save(out / 'reference.npy', ref.astype(np.float32)); ref_exact = None
    else:
        raise ValueError(x)
    t = time.monotonic(); q = E1.place_all(Iq, W, D, True); rec['query_place_seconds'] = time.monotonic() - t
    assert np.isfinite(q).all(); np.save(out / 'query.npy', q)
    if ref_exact is not None:
        if (out / 'reference.npy').exists() or (out / 'reference.npy').is_symlink():
            (out / 'reference.npy').unlink()
        os.symlink(ref_exact, out / 'reference.npy'); rec['reference'] = f'symlink to {ref_exact} (exact placement)'
    rec['wall_seconds'] = time.monotonic() - t0
    (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print('cell', x, json.dumps(rec), flush=True)


def bytes_table():
    V, W = base(); n = len(V); pos = n * 3 * 8; rows = {}
    for name in ('pq32', 'pq64', 'pq96', 'sq8'):
        ix = code(name); cb = ix.pq.M * ix.pq.ksub * ix.pq.dsub * 4 if name.startswith('pq') else 2 * 768 * 4
        rows[name] = dict(code_bytes_per_centroid=int(ix.sa_code_size()), file_bytes=int(n * ix.sa_code_size() + cb + pos))
    rows['exact_f16'] = dict(code_bytes_per_centroid=1536, file_bytes=int(n * 1536 + pos))
    fetch = {'a': 0, 'b': 0, 'c': 0, 'd15': 15 * 1536, 'd50': 50 * 1536, 'd100': 100 * 1536, 'd200': 200 * 1536, 'e64': 0, 'e96': 0, 'e8': 0, 'a100': 100 * 1536}
    file = {'a': 'pq32', 'b': 'exact_f16', 'c': 'pq32', 'd15': 'pq32', 'd50': 'pq32', 'd100': 'pq32', 'd200': 'pq32', 'e64': 'pq64', 'e96': 'pq96', 'e8': 'sq8', 'a100': 'pq32'}
    res = {x: dict(client_file=file[x], client_file_bytes=rows[file[x]]['file_bytes'], fetch_bytes_per_query=fetch[x]) for x in fetch}
    res['_codes'] = rows; res['_positions'] = 'three float64 numbers per centroid, as G5'; (G / 'bytes.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'gpu': gpu, 'cell': cell, 'bytes': bytes_table}[sys.argv[1]](*sys.argv[2:])
