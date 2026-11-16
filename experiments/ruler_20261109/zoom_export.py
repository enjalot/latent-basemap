"""Export for the "look closer" figure of the millions article (part 11): the 84.7M MiniLM build (N6, 2^21) at network
positions and at H1's refined positions, seen around a few development queries at five scales.

For each anchor (an outside dev query) and each map: boxes centered on the query's placed position that hold about
1M, 100K, 10K and 400 population rows, plus the whole map. Each box keeps a sample of its rows with the row's cosine to
the anchor (so the page can color by the query's true top 0.1% and 1% thresholds from T1's context) and its 150-level
Leiden container (Q10). The 400-row box and the query's true 15 carry chunk text.

Reads only clean references and development queries. Writes zoom/a<i>.bin, zoom/a<i>.json, zoom/index.json.
"""
import json, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'zoom'
T1 = ROOT / 'g/t1-n6'; ARM = ROOT / 'h/h1/full/minilm-k21/refine-200-md0.5-s42'
E = '/data/embeddings/{}-chunked-120-all-MiniLM-L6-v2/train'
CORPORA = ['fineweb-edu-sample-10BT', 'RedPajama-Data-V2-sample-10B', 'pile-uncopyrighted']
D = 384; NA = 6
LEVELS = [('whole', None, 40000), ('1m', 1000000, 40000), ('100k', 100000, 30000), ('10k', 10000, 10000), ('400', 400, 400)]


class Full:
    """Every row of the three corpora in the benchmark's order (the 'global' row id)."""
    def __init__(self):
        from experiments.ruler_20261109 import f5
        self.parts = [(g, np.memmap(path, dtype=np.float32, mode='r', shape=(n, D)), Path(path)) for g, n, path in f5.records()]
        self.starts = np.array([p[0] for p in self.parts]); self.n = self.parts[-1][0] + len(self.parts[-1][1])

    def vec(self, gids):
        gids = np.asarray(gids, np.int64); out = np.empty((len(gids), D), np.float32); o = np.argsort(gids); p = np.searchsorted(self.starts, gids[o], 'right') - 1
        for k in np.unique(p):
            s = o[p == k]; out[s] = self.parts[k][1][gids[s] - self.starts[k]]
        n = np.linalg.norm(out, axis=1, keepdims=True); return out / np.maximum(n, 1e-12)

    def text(self, gids):
        gids = np.asarray(gids, np.int64); res = [''] * len(gids); p = np.searchsorted(self.starts, gids, 'right') - 1
        for k in np.unique(p):
            f = self.parts[k][2]; pf = Path(str(f.parent).replace('/data/embeddings/', '/data/chunks/').replace('-all-MiniLM-L6-v2', '')) / (f.stem + '.parquet')
            t = pq.ParquetFile(pf); assert t.metadata.num_rows >= len(self.parts[k][1]), pf
            col = next(c for c in t.schema_arrow.names if c in ('chunk_text', 'text', 'chunk'))
            ends = np.cumsum([t.metadata.row_group(g).num_rows for g in range(t.num_row_groups)]); sel = np.flatnonzero(p == k); loc = gids[sel] - self.starts[k]; rg = np.searchsorted(ends, loc, 'right')
            for g in np.unique(rg):
                tab = t.read_row_group(int(g), columns=[col]).column(0); off = 0 if g == 0 else ends[g - 1]
                for j in np.flatnonzero(rg == g):
                    res[sel[j]] = ' '.join(str(tab[int(loc[j] - off)].as_py()).split())[:320]
        return res


def main():
    OUT.mkdir(exist_ok=True); rng = np.random.default_rng(20261116)
    full = Full(); d2g = np.load(T1 / 'd2-global.i64.npy'); pop = np.load(T1 / 'population-d2.u32.npy'); gpop = d2g[pop]
    assert full.n >= d2g.max() + 1, (full.n, d2g.max())
    maps = {'base': (np.load(T1 / 'layer-k21.f32.npy', mmap_mode='r'), np.load(T1 / 'query-d50-k21.npy')),
            'even': (np.load(ARM / 'layer.f32.npy', mmap_mode='r'), np.load(ARM / 'query-d50.npy'))}
    Y = {m: np.ascontiguousarray(np.asarray(v[0])[pop]) for m, v in maps.items()}; QP = {m: v[1].astype(np.float64) for m, v in maps.items()}
    lab = np.load(ROOT / 'g/q10/minilm/labels.npy'); cont = np.load(ROOT / 'g/q10/minilm/leiden-k150-s0.npy')[lab].astype(np.int64); assert len(cont) == len(pop)
    ctx = np.load(T1 / 'context/context-84674573.npz'); tiers = np.load(T1 / 'tiers-d2.u32.npy'); inside = np.load(T1 / 'dev-inside-d2.npy')
    Qv = np.load(ROOT / 'f/f5/queries.f32.npy'); Qv = Qv / np.linalg.norm(Qv, axis=1, keepdims=True); qid = np.load(ROOT / 'f/f5/queries.ids.npy').astype(np.int64)
    # the query vectors must be the corpus rows the ids name
    chk = full.vec(qid[:50]); assert np.abs((chk * Qv[:50]).sum(1) - 1).max() < 1e-4, 'query ids do not address the full row order'
    d2_of_pop = np.full(100000000, -1, np.int64); d2_of_pop[pop] = np.arange(len(pop))
    # anchors: outside queries nearest the centers of a k-means of their base positions
    import faiss
    out_q = np.flatnonzero(~inside); P = QP['base'][out_q].astype(np.float32); km = faiss.Kmeans(3, NA, niter=30, seed=5); km.train(P); _, near = faiss.IndexFlatL2(3), None
    ix = faiss.IndexFlatL2(3); ix.add(P); _, near = ix.search(km.centroids, 1); anchors = [int(out_q[i]) for i in near[:, 0]]
    whole = np.sort(rng.choice(len(pop), LEVELS[0][2], replace=False))
    frame = {}
    for m in Y:
        c = np.median(Y[m][::200], axis=0).astype(np.float64); dd = np.abs(Y[m][::200] - c).max(1); frame[m] = (c, float(np.quantile(dd, .999) * 1.05))
    index = dict(levels=[l[0] for l in LEVELS], maps=list(Y), population=int(len(pop)), anchors=[])
    for ai, q in enumerate(anchors):
        qv = Qv[q]; t15 = tiers[ctx['top_idx'][q, :15]]; t15p = d2_of_pop[t15]; assert (t15p >= 0).all()
        meta = dict(query=q, text=full.text([qid[q]])[0], thr01=float(ctx['thr'][q, 0]), thr1=float(ctx['thr'][q, 1]), true15=dict(cos=[float(x) for x in ctx['top_sim'][q, :15]], text=full.text(gpop[t15p])), maps={})
        blob = []; off = 0
        for m in Y:
            a = QP[m][q]; dist = np.abs(Y[m] - a.astype(np.float32)).max(1); lv = []
            for name, n, keep in LEVELS:
                if n is None:
                    c, h = frame[m]; sel = whole
                else:
                    h = float(np.partition(dist, n)[n]); c = a; sel = np.flatnonzero(dist <= h)
                    if len(sel) > keep:
                        sel = np.sort(rng.choice(sel, keep, replace=False))
                    elif name == '400':
                        sel = sel[np.argsort(dist[sel])]
                xyz = (Y[m][sel].astype(np.float64) - c) / h; ok = np.abs(xyz).max(1) <= 1; sel = sel[ok]; xyz = xyz[ok]
                cs = full.vec(gpop[sel]) @ qv
                rec = np.zeros(len(sel), dtype=[('p', '<u2', 3), ('c', 'u1'), ('k', 'u1')]); rec['p'] = np.round((xyz + 1) / 2 * 65535).astype(np.uint16)
                rec['c'] = np.round(np.clip(cs, 0, 1) * 255).astype(np.uint8); rec['k'] = (cont[sel] % 256).astype(np.uint8)
                t15xyz = (Y[m][t15p].astype(np.float64) - c) / h
                d = dict(name=name, n=int(len(sel)), in_box=(int(len(pop)) if n is None else int((dist <= h).sum())), offset=off, half=h, center=[float(x) for x in c], anchor=[float(x) for x in (a - c) / h],
                         true15=[[round(float(x), 4) for x in r] for r in t15xyz], top01=float((cs >= meta['thr01']).mean()), top1=float((cs >= meta['thr1']).mean()), mean_cos=float(cs.mean()))
                if name == '400':
                    d['text'] = full.text(gpop[sel]); d['cos'] = [round(float(x), 3) for x in cs]
                lv.append(d); blob.append(rec.tobytes()); off += rec.nbytes
            meta['maps'][m] = lv
            print(ai, m, [(d['name'], d['n'], round(d['half'], 3), round(d['top01'], 3), round(d['top1'], 3)) for d in lv], flush=True)
        (OUT / f'a{ai}.bin').write_bytes(b''.join(blob)); (OUT / f'a{ai}.json').write_text(json.dumps(meta))
        index['anchors'].append(dict(id=ai, text=meta['text'][:160]))
    index['containers'] = int(cont.max() + 1); (OUT / 'index.json').write_text(json.dumps(index, indent=1)); print('done', flush=True)


if __name__ == '__main__':
    main()
