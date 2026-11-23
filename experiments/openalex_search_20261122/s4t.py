"""S4 at equal work: our centroid search over a nested tree layout, and Lance's points on the same axes (env).

Tree: every row's 2^20 cell is its nearest 2^20 centroid (Q19's saved top-15 first); each 2^20 centroid's parent is its
nearest 2^18 centroid and each 2^18 centroid's parent its nearest 2^15 centroid (the chain's saved parents, exact cosine).
Rows are stored sorted by (2^15 ancestor, 2^18 ancestor, 2^20 cell), so a node at any level is one contiguous byte range.
A search at level L ranks that level's centroids exactly, opens the N best nodes, scores every work in them from its PQ32
code, and reranks the best R from stored vectors.

  build              tree-ordered files in OUT/s4/tree/: order.i32 (row index i at each position), node offsets per level,
                     blocks.bin (id u32 | PQ32 code | labels 7 B = 43 B per work), vec-i4.bin (int4, one scale per dimension,
                     384 B per work); the PQ32 codes also kept in row order (pq32-rows.u8) for the simulation
  sim <level> <Ns> <Rs> [queries]   per setting: works scanned, code bytes, requests (one per node, and contiguous runs in the
                     tree layout), partition recall@10/@100 (true neighbours inside the opened nodes = exact scoring of all
                     opened), recall@10/@100 after PQ scoring and rerank of R from exact vectors and from int4 vectors,
                     rerank bytes and requests -> s4/tree-sim-<level>-<queries>.json
  flat15             partition recall of the flat 2^15 assignment (each row's own nearest 2^15) against the tree's 2^15 nodes
  lance <index>      Lance's points on the same axes from its own partitions: works scanned for nprobes, partition recall,
                     bytes read by structure (PQ48 codes + row ids, refine vectors) and range requests
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

from common import OUT, N, D, Q19, QC, CENT20, STORE, Cost, log, rows, unit, qcache

S4 = OUT / 's4'; T = S4 / 'tree'; T.mkdir(parents=True, exist_ok=True); S1 = OUT / 's1'; S3 = OUT / 's3'
OA18 = Path('/data2/latent-basemap-research/ruler-20261109/g/t2/openalex/emeans-k262144-n6000000/centroids.npy')
LEVELS = {15: 1 << 15, 18: 1 << 18, 20: 1 << 20}


def tree():
    fine = np.ascontiguousarray(np.load(Q19 / 'top15-k20.i32.npy', mmap_mode='r')[:, 0]).astype(np.int64)
    p18 = np.load(QC / 'par-20-18.i32.npy', mmap_mode='r')[:, 0].astype(np.int64); p15 = np.load(QC / 'par-18-15.i32.npy', mmap_mode='r')[:, 0].astype(np.int64)
    return fine, p18, p15


def build():
    import faiss
    c = Cost('s4t-build'); faiss.omp_set_num_threads(12); R = rows(); fine, p18, p15 = tree(); a18 = p18[fine]; a15 = p15[a18]
    order = np.lexsort((fine, a18, a15)).astype(np.int64); np.save(T / 'order.i32.npy', order.astype(np.int32))
    for L, a in ((15, a15), (18, a18), (20, fine)):
        cnt = np.bincount(a[order], minlength=LEVELS[L]); off = np.zeros(LEVELS[L] + 1, np.int64); off[1:] = np.cumsum(cnt)
        # nodes in layout order: node ids sorted by their first position; for contiguity a node's rows must be one run
        first = np.full(LEVELS[L], -1, np.int64); pos = np.arange(N); s = a[order]; ch = np.r_[True, s[1:] != s[:-1]]; assert len(np.unique(s[ch])) == ch.sum(), f'level {L} not contiguous'
        st = np.full(LEVELS[L], N, np.int64); en = np.full(LEVELS[L], N, np.int64); st[s[ch]] = pos[ch]; en[s[ch]] = np.r_[pos[ch][1:], N]
        np.save(T / f'node{L}-start.i64.npy', st); np.save(T / f'node{L}-end.i64.npy', en)
    ix = faiss.read_index(str(Q19 / 'pq32.faiss')); z = np.load(S3 / 'labels.npz'); S = np.load(STORE, mmap_mode='r')
    smp = np.sort(np.random.default_rng(1).choice(N, 200000, replace=False)); Xs = unit(S[R[smp]]); scale = (np.abs(Xs).max(0) / 7).astype(np.float32); scale.tofile(T / 'i4-scale.f32')
    pqr = np.lib.format.open_memmap(T / 'pq32-rows.u8.npy', mode='w+', dtype=np.uint8, shape=(N, 32))
    fb = open(T / 'blocks.bin', 'wb'); fv = open(T / 'vec-i4.bin', 'wb'); B = 1 << 20
    for a_ in range(0, N, B):
        b_ = min(a_ + B, N); ii = order[a_:b_]; src = R[ii]; o = np.argsort(src); X = np.empty((b_ - a_, D), np.float32); X[o] = S[src[o]]; X = unit(X)
        codes = ix.sa_encode(X); q = (np.clip(np.rint(X / scale), -7, 7).astype(np.int8) + 8).astype(np.uint8); q4 = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
        lab = np.empty((b_ - a_, 7), np.uint8); lab[:, 0] = z['field'][ii]; lab[:, 1:3] = z['subfield'][ii].astype('<u2').view(np.uint8).reshape(-1, 2)
        lab[:, 3:5] = z['topic'][ii].astype('<u2').view(np.uint8).reshape(-1, 2); lab[:, 5:7] = z['year'][ii].astype('<i2').view(np.uint8).reshape(-1, 2)
        # blocks: a range [start, end) of positions maps to bytes [43 * start, 43 * end): store row-major 43-byte records
        rec = np.concatenate([ii.astype('<u4').view(np.uint8).reshape(-1, 4), codes, lab], 1); fb.write(rec.tobytes()); fv.write(q4.tobytes()); pqr[ii] = codes
        if a_ // B % 4 == 0:
            log('tree build', b_)
    fb.close(); fv.close(); pqr.flush()
    deq = lambda x: (np.clip(np.rint(x / scale), -7, 7)) * scale
    rec = dict(files={p.name: p.stat().st_size for p in T.iterdir()}, int4_dequant_cos_median=float(np.median((unit(deq(Xs)) * Xs).sum(1))), **c.done())
    (T / 'build.json').write_text(json.dumps(rec, indent=1)); log(rec)


class Sim:
    def __init__(self):
        self.order = np.load(T / 'order.i32.npy'); self.pos = np.empty(N, np.int64); self.pos[self.order] = np.arange(N)
        self.pq = np.load(T / 'pq32-rows.u8.npy', mmap_mode='r'); self.R = rows(); self.S = np.load(STORE, mmap_mode='r')
        import faiss
        ix = faiss.read_index(str(Q19 / 'pq32.faiss')); pq = faiss.downcast_index(ix).pq; self.cb = faiss.vector_to_array(pq.centroids).reshape(pq.M, pq.ksub, pq.dsub).astype(np.float32)
        self.scale = np.fromfile(T / 'i4-scale.f32', np.float32); self.v4 = np.memmap(T / 'vec-i4.bin', np.uint8, 'r', shape=(N, D // 2)); self.ar = np.arange(32)
        self.C = {15: unit(np.load(QC / 'level15.npy')), 18: unit(np.load(OA18)), 20: unit(np.load(CENT20))}
        self.st = {L: np.load(T / f'node{L}-start.i64.npy') for L in LEVELS}; self.en = {L: np.load(T / f'node{L}-end.i64.npy') for L in LEVELS}

    def vecs_exact(self, ii):
        o = np.argsort(self.R[ii]); X = np.empty((len(ii), D), np.float32); X[o] = self.S[self.R[ii][o]]; return unit(X)

    def vecs_i4(self, ii):
        p = self.pos[ii]; b = self.v4[np.sort(p)]; inv = np.argsort(np.argsort(p)); b = b[inv]
        q = np.empty((len(ii), D), np.int8); q[:, 0::2] = (b & 15).astype(np.int8) - 8; q[:, 1::2] = (b >> 4).astype(np.int8) - 8; return q.astype(np.float32) * self.scale


def _runs(p):
    """Contiguous runs among sorted integer positions (adjacent positions or touching ranges merge into one request)."""
    p = np.sort(np.asarray(p)); return int(1 + (np.diff(p) > 1).sum()) if len(p) else 0


def sim(level, ns, rs='100,400,1600', which='dev', nq=1024):
    level = int(level); S_ = Sim(); C = S_.C[level]; st, en = S_.st[level], S_.en[level]; nq = int(nq)
    if which == 'dev':
        Q, _ = qcache(); TT = np.load(OUT / 'exact' / 'dev-top100.npz')['idx']
    else:
        Q = np.load(S3 / 'typed.npz')['E']; TT = np.load(S3 / 'typed-exact.npz')['idx_none']
    Q, TT = Q[:nq], TT[:nq]; Rs = [int(x) for x in rs.split(',')]; out = []; c = Cost(f's4t-sim-{level}-{which}')
    # node position of each node (start) to count runs of opened nodes in layout order
    for n in map(int, ns.split(',')):
        acc = {k: [] for k in ('works', 'req_node', 'req_runs', 'p10', 'p100')}; rr = {r: {k: [] for k in ('r10x', 'r100x', 'r10q', 'r100q', 'req')} for r in Rs}
        for q, t in zip(Q, TT):
            sc = C @ q; top = np.argpartition(-sc, n)[:n]; top = top[st[top] < en[top]]; a, b = st[top], en[top]
            idx = np.concatenate([np.arange(x, y) for x, y in zip(a, b)]) if len(top) else np.zeros(0, np.int64); ii = S_.order[idx].astype(np.int64)
            acc['works'].append(len(ii)); acc['req_node'].append(len(top))
            o = np.argsort(a); acc['req_runs'].append(int(1 + (a[o][1:] != b[o][:-1]).sum()) if len(top) else 0)
            inset = np.isin(t, ii); acc['p10'].append(inset[:10].mean()); acc['p100'].append(inset.mean())
            LUT = np.einsum('mkd,md->mk', S_.cb, q.reshape(32, -1)); s = LUT[S_.ar, S_.pq[np.sort(ii)]].sum(1) if len(ii) else np.zeros(0); iis = np.sort(ii)
            for r in Rs:
                j = np.argsort(-s)[:r]; cand = iis[j]
                for tag, V in (('x', S_.vecs_exact(cand)), ('q', S_.vecs_i4(cand))):
                    got = cand[np.argsort(-(V @ q))[:100]]
                    rr[r][f'r10{tag}'].append(len(set(got[:10]) & set(t[:10])) / 10); rr[r][f'r100{tag}'].append(len(set(got) & set(t)) / 100)
                rr[r]['req'].append(_runs(S_.pos[cand]))
        base = dict(level=level, N=n, queries=which, nq=nq, works_scanned=float(np.mean(acc['works'])), code_kib=float(np.mean(acc['works']) * 43 / 1024),
                    requests_one_per_node=float(np.mean(acc['req_node'])), requests_contiguous=float(np.mean(acc['req_runs'])),
                    partition_recall10=float(np.mean(acc['p10'])), partition_recall100=float(np.mean(acc['p100'])))
        for r in Rs:
            out.append(dict(base, R=r, recall10_exact_rerank=float(np.mean(rr[r]['r10x'])), recall100_exact_rerank=float(np.mean(rr[r]['r100x'])),
                            recall10_int4_rerank=float(np.mean(rr[r]['r10q'])), recall100_int4_rerank=float(np.mean(rr[r]['r100q'])),
                            rerank_kib_int4=r * 384 / 1024, rerank_requests=float(np.mean(rr[r]['req']))))
            log({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[-1].items()})
    c.done(); (S4 / f'tree-sim-{level}-{which}.json').write_text(json.dumps(out, indent=1))


def flat15():
    """Partition recall at 2^15 with each row's own nearest 2^15 centroid (S1's GPU assignment) against the tree's nodes."""
    a = np.load(S1 / 'assign15.i32.npy'); fine, p18, p15 = tree(); t15 = p15[p18[fine]]; Q, _ = qcache(); TT = np.load(OUT / 'exact' / 'dev-top100.npz')['idx'][:1024]; C = unit(np.load(QC / 'level15.npy')); out = []
    for n in (4, 8, 16, 32, 64):
        p = {'flat': [], 'tree': []}; w = {'flat': [], 'tree': []}; cf = np.bincount(a, minlength=1 << 15); ct = np.bincount(t15, minlength=1 << 15)
        for q, t in zip(Q[:1024], TT):
            top = np.argpartition(-(C @ q), n)[:n]
            for k, lab, cn in (('flat', a, cf), ('tree', t15, ct)):
                p[k].append(np.isin(lab[t], top).mean()); w[k].append(cn[top].sum())
        out.append(dict(N=n, **{f'{k}_partition_recall100': float(np.mean(v)) for k, v in p.items()}, **{f'{k}_works': float(np.mean(v)) for k, v in w.items()})); log(out[-1])
    (S4 / 'tree-flat15.json').write_text(json.dumps(out, indent=1))


def lance(index, which='dev', nq=1024):
    """Structural cost of Lance's search: its partitions (exact L2 to its centroids, as its search ranks them), works scanned,
    partition recall; bytes = works x (PQ48 code 48 B + row id 8 B) + k x refine x 1,536 B (the refine reads float16 rows);
    requests ~ one per probed partition + one per refined row (an upper bound; adjacent rows may coalesce)."""
    import lance as L_
    p = OUT / 'lance' / f'clone-{index}.lance'; ds = L_.dataset(str(p if p.exists() else OUT / 'lance' / 'works.lance'))
    Ca = ds.centroids(index_name=index); C = np.asarray(Ca.flatten().to_numpy(zero_copy_only=False), np.float32).reshape(len(Ca), -1)
    asg = np.load(S1 / f'assign-{index}.i32.npy'); cnt = np.bincount(asg, minlength=len(C)); c2 = (C ** 2).sum(1)
    if which == 'dev':
        Q, _ = qcache(); TT = np.load(OUT / 'exact' / 'dev-top100.npz')['idx']
    else:
        Q = np.load(S3 / 'typed.npz')['E']; TT = np.load(S3 / 'typed-exact.npz')['idx_none']
    Q, TT = Q[:nq], TT[:nq]; ex = json.loads((S3 / f'example-{index}.json').read_text())['sweep'] if which == 'dev' else []; out = []
    for npr in (8, 16, 32, 64, 128):
        w = []; pr10 = []; pr100 = []
        for q, t in zip(Q, TT):
            top = np.argpartition(c2 - 2 * C @ q, npr)[:npr]; w.append(cnt[top].sum()); ins = np.isin(asg[t], top); pr10.append(ins[:10].mean()); pr100.append(ins.mean())
        for rf in (None, 5, 20):
            m = [x for x in ex if x['nprobes'] == npr and x['refine_factor'] == rf]
            for k in (10, 100):
                refine = k * (rf or 0); out.append(dict(index=index, queries=which, nprobes=npr, refine_factor=rf, k=k, works_scanned=float(np.mean(w)),
                                                        code_kib=float(np.mean(w)) * 56 / 1024, refine_kib=refine * 1536 / 1024, requests_upper=npr + refine,
                                                        partition_recall10=float(np.mean(pr10)), partition_recall100=float(np.mean(pr100)),
                                                        recall=m[0][f'recall{k}'] if m else None))
        log(out[-3])
    (S4 / f'lance-points-{index}-{which}.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
