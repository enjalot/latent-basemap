"""Part J, G4: all eligible MiniLM rows on T1's 2^21 file, placed with J1's named chain. Outputs under j/g4.

Index space ("unified"): Q18's 200M index (each corpus' first 66.67M rows) followed by the tail (each corpus' remaining
rows, corpus by corpus). Eligibility is T1's population rule over every row. Rows already searched are read in place:
T1's population (g/t1-n6) and Q18's new rows (i/q18); only the tail is searched here (exact top 15 at 2^21 and N6
positions, Q18's search with its globals pointed at the tail).

  population   CPU: the tail's eligibility, the unified population and its global ids
  search       GPU: the tail's new rows
  truth        GPU: the dev queries' truth over the whole population (Q18's recipe)
  context      CPU
  place <map>  CPU: every population row against its 15 nearest 2^21 centroids at J1 map <map>'s centroid positions
  score <map>  CPU: T1's table at the full population (<map> = network or a J1 map placed above)
  wide <map>   CPU: I3's wider score at 15 .. 10,000
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import t1, d2, q18  # noqa: E402

ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'j' / 'g4'; OUT.mkdir(parents=True, exist_ok=True)
_ROWS200 = q18.rows200  # the original reader; q18.rows200 is repointed below for Q18's own search and truth code
Q18 = ROOT / 'i' / 'q18'; T1D = ROOT / 'g' / 't1-n6'; D = 384; N200 = q18.N2; KS = (15, 100, 400, 2000, 10000)


def rows_tail():
    """Each corpus' rows after its first WANT rows, corpus by corpus, as one index space (registry shapes, as Q18)."""
    from experiments.ruler_20261109 import f5
    recs = json.loads((f5.B / 'identity/vector-sources.json').read_text())['source_records']; gstart = {r[2]: r[0] for r in f5.records()}  # global ids as Q18 (source_rows_start is per corpus)
    R = d2.Rows.__new__(d2.Rows); R.parts = []; g = 0; R.global0 = []
    for (name, _), want in zip(d2.CORPORA, q18.WANT):
        seen = 0
        for x in recs:
            if f'/{name}-chunked-120-' not in x['path']:
                continue
            n = x['shape'][0]; skip = max(0, min(n, want - seen)); seen += n
            if skip >= n:
                continue
            m = np.memmap(x['path'], dtype=np.float32, mode='r', shape=tuple(x['shape']))[skip:]; R.parts.append((g, m)); R.global0.append((g, gstart[x['path']] + skip, len(m))); g += len(m)
    R.starts = np.array([p[0] for p in R.parts]); R.n = g; return R


class RowsAll:
    """Q18's 200M index followed by the tail."""
    def __init__(self):
        n2 = q18.N2; q18.N2 = N200
        try:
            a = _ROWS200()  # Q18's reader checks its total against q18.N2, which truth() raises to the unified count
        finally:
            q18.N2 = n2
        b = rows_tail(); self.parts = list(a.parts) + [(s + N200, m) for s, m in b.parts]; self.starts = np.array([p[0] for p in self.parts]); self.n = N200 + b.n
    read = d2.Rows.read


def _patch():
    q18.OUT = OUT; q18.rows200 = rows_tail; q18.N2 = rows_tail().n


def population():
    from experiments.ruler_20261109 import t1_pop as TP
    if (OUT / 'population.json').exists():
        print('done'); return
    t = time.monotonic(); R = rows_tail(); n = R.n; gt = np.empty(n, np.int64)
    for s, g0, ln in R.global0:
        gt[s:s + ln] = np.arange(g0, g0 + ln)
    np.save(OUT / 'gtail.i64.npy', gt)
    comp = np.asarray(TP.components()); I_, RV = TP.I, TP.RV; NG = TP.NG
    prot = np.load(I_ / 'protected-source-rows.i64.npy').astype(np.int64); prior = np.load(I_ / 'prior-protected-rows.i64.npy').astype(np.int64)
    invalid = np.fromfile(I_ / 'invalid-rows.u64.bin', dtype=np.uint64).astype(np.int64)
    bad = np.zeros(NG, bool); bad[comp[prot]] = True
    fam = TP.words(I_ / 'family-keys.v16.npy'); mf = TP.isin16(fam, TP.words(I_ / 'shared-text-protection-union-v5d/shared-text-protected-family-keys-v5.v16.npy')); del fam; bad[np.unique(comp[mf])] = True; del mf
    dig = TP.words(I_ / 'vector-digests.v16.npy'); mv = TP.isin16(dig, TP.words(I_ / 'shard37-protected-vector-digests.v16.npy')); del dig; bad[np.unique(comp[mv])] = True; del mv
    eligible = ~bad[comp]; del bad
    devc = np.load(RV / 'dev_queries.identity_components.source_rows.u64.npy').astype(np.int64); testc = np.load(RV / 'test_queries.identity_components.source_rows.u64.npy').astype(np.int64)
    qc = np.zeros(NG, bool); qc[devc] = True; qc[testc] = True; in_q = qc[comp]; del comp
    pm = np.zeros(NG, bool); pm[prot] = True; pr = np.zeros(NG, bool); pr[prior] = True; iv = np.zeros(NG, bool); iv[invalid] = True
    keep = np.ones(n, bool); steps = {'tail rows': int(n)}
    for name, m in (('invalid-vector quarantine', iv[gt]), ('prior held-out registries', pr[gt]), ('protected registry', pm[gt]),
                    ('protected component closure', ~eligible[gt]), ('component shared with dev or test queries', in_q[gt])):
        steps[name] = int((keep & m).sum()); keep &= ~m
    assert not np.isin(gt, np.asarray(np.load(Q18 / 'g200.i64.npy', mmap_mode='r'))).any(), 'tail overlaps the first 200M'
    np.save(OUT / 'new-candidates.u32.npy', np.flatnonzero(keep).astype(np.uint32)); steps['tail candidates before zero check'] = int(keep.sum())
    (OUT / 'population.json').write_text(json.dumps(dict(steps=steps, seconds=time.monotonic() - t, rule="T1's population rules over each corpus' rows after its first 66.67M"), indent=1)); print(steps, flush=True)


def search():
    _patch(); q18.search()


def popall():
    """Unified population (ascending), source (0 T1, 1 Q18 new, 2 tail) and location in that source's arrays."""
    p = OUT / 'popall.npz'
    if not p.exists():
        old = np.load(Q18 / 'old-new.u32.npy').astype(np.int64); qc = np.load(Q18 / 'new-candidates.u32.npy').astype(np.int64); qok = np.load(Q18 / 'new-ok.npy')
        P1 = np.concatenate([old, qc[qok]]); s1 = np.concatenate([np.zeros(len(old), np.int8), np.ones(int(qok.sum()), np.int8)]); l1 = np.concatenate([np.arange(len(old)), np.flatnonzero(qok)])
        cand = np.load(OUT / 'new-candidates.u32.npy').astype(np.int64); ok = np.load(OUT / 'new-ok.npy')
        P = np.concatenate([P1, N200 + cand[ok]]); o = np.argsort(P, kind='stable'); src = np.concatenate([s1, np.full(int(ok.sum()), 2, np.int8)]); loc = np.concatenate([l1, np.flatnonzero(ok)])
        P, src, loc = P[o], src[o], loc[o]; np.savez(p, P=P, src=src, loc=loc)
    z = np.load(p); return z['P'], z['src'], z['loc']


def gid(P):
    """Global (registry) ids of unified indices."""
    g200 = np.load(Q18 / 'g200.i64.npy', mmap_mode='r'); gt = np.load(OUT / 'gtail.i64.npy', mmap_mode='r'); out = np.empty(len(P), np.int64); a = P < N200
    out[a] = g200[P[a]]; out[~a] = gt[P[~a] - N200]; return out


def truth():
    q18.OUT = OUT; q18.pop200 = popall; q18.rows200 = RowsAll; q18.N2 = RowsAll().n; q18.truth()


def context():
    p = OUT / 'context.npz'
    if p.exists():
        print('done'); return
    from basemap.ruler import score as S
    NB = q18.NBINS; z = np.load(OUT / 'truth-stream.npz'); n = int(z['n']); P, _, _ = popall(); hist = z['hist'].astype(np.int64); nq = len(hist)
    cum = np.cumsum(hist[:, ::-1], 1); thr = np.empty((nq, 3), np.float32); thr[:, 0] = z['thr01']
    for j, f in ((1, .01), (2, .1)):
        k = int(n * f); bb = np.argmax(cum >= k, axis=1); thr[:, j] = 1 - (bb + 1) * (2 / NB)
    tv, ti_ = z['top_v'], z['top_i']; g = gid(P[ti_.ravel()]).reshape(ti_.shape); tru = dict(offsets=[0], ids=[], weights=[]); cut = np.empty(nq, np.float32)
    for i in range(nq):
        a, w, c = S.mass_truth_from_sims(tv[i], g[i]); tru['ids'].append(a); tru['weights'].append(w); tru['offsets'].append(tru['offsets'][-1] + len(a)); cut[i] = c
    np.savez_compressed(p, top_sim=tv, top_idx=ti_, thr=thr, rand=z['rand'], truth_offsets=np.array(tru['offsets'], np.int64), truth_ids=np.concatenate(tru['ids']),
                        truth_weights=np.concatenate(tru['weights']), cutoff=cut, note=np.array('top_idx = unified population positions'))


# ---------------------------------------------------------------- placement with a J1 map's centroid positions
_G = {}


def _ids(src, loc):
    out = np.empty((len(src), 15), np.int32)
    for s in (0, 1, 2):
        m = src == s
        if m.any():
            l = loc[m]; o = np.argsort(l); out[np.flatnonzero(m)[o]] = np.asarray(_G['ids'][s][(_G['P1'][l[o]] if s == 0 else l[o])])
    return out


def _place(ab):
    from threadpoolctl import threadpool_limits
    from experiments.ruler_20261109 import t3
    a, b = ab; P = _G['P'][a:b]; R = _G['R']; x = np.empty((b - a, D), np.float32); blk = P >> 18; cut = np.r_[0, np.flatnonzero(np.diff(blk)) + 1, len(P)]
    for u, v in zip(cut[:-1], cut[1:]):
        lo = int(P[u]); hi = int(P[v - 1]) + 1; x[u:v] = R.read(lo, hi)[P[u:v] - lo]
    x /= np.linalg.norm(x, axis=1, keepdims=True); I = _ids(_G['src'][a:b], _G['loc'][a:b])
    with threadpool_limits(limits=1):
        return a, t3.place(I, x, _G['W'], _G['V'], _G['tree']).astype(np.float32)


def place(m, procs=12):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import j1 as J1
    done = OUT / f'place-{m}.json'
    if done.exists():
        print('done'); return
    W, _ = J1.world('minilm', m); V = t1.unit_centroids(21); P, src, loc = popall(); n = len(P)
    _G.update(P=P, src=src, loc=loc, R=RowsAll(), W=W, V=V, tree=cKDTree(np.unique(W, axis=0)), P1=t1.pop().astype(np.int64),
              ids={0: np.load(T1D / 'top15-k21.i32.npy', mmap_mode='r'), 1: np.load(Q18 / 'top15-new-k21.i32.npy', mmap_mode='r'), 2: np.load(OUT / 'top15-new-k21.i32.npy', mmap_mode='r')})
    lay = np.lib.format.open_memmap(OUT / f'layer-{m}.f32.npy', mode='w+', dtype=np.float32, shape=(n, 3)); t = time.monotonic(); k = 0
    tasks = [(a, min(a + 262144, n)) for a in range(0, n, 262144)]
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p in pool.imap_unordered(_place, tasks):
            lay[a:a + len(p)] = p; k += 1
            if k % 100 == 0:
                print('g4 place', m, k, len(tasks), round(time.monotonic() - t), 's', flush=True)
    lay.flush(); assert np.isfinite(np.load(OUT / f'layer-{m}.f32.npy', mmap_mode='r')[::1009]).all()
    done.write_text(json.dumps(dict(map=m, rows=int(n), wall_seconds=time.monotonic() - t, procs=int(procs), rule='micro_source10 against the exact 15 nearest 2^21 centroids, radius .45'), indent=1))


def coords(m):
    """(queries, population positions in unified population order)."""
    P, src, loc = popall()
    if m == 'network':
        A = np.load(T1D / 'network.f32.npy', mmap_mode='r'); B = np.load(Q18 / 'network-new.f32.npy', mmap_mode='r'); C = np.load(OUT / 'network-new.f32.npy', mmap_mode='r')
        P1 = t1.pop().astype(np.int64); rm = np.empty((len(P), 3), np.float64)
        for s, arr, f in ((0, A, lambda l: P1[l]), (1, B, lambda l: l), (2, C, lambda l: l)):
            mk = src == s; l = loc[mk]; o = np.argsort(l); idx = np.flatnonzero(mk)[o]; rm[idx] = np.asarray(arr[f(l[o])], np.float64)
        return np.asarray(np.load(t1.QNET), np.float64), rm
    return np.load(ROOT / 'j' / 'minilm' / 'maps' / m / 'query.npy').astype(np.float64), np.asarray(np.load(OUT / f'layer-{m}.f32.npy', mmap_mode='r'), np.float64)


class _Vecs:
    def __init__(self, P):
        self.P = P; self.R = RowsAll()
    def __getitem__(self, idx):
        d = self.P[np.asarray(idx).ravel()]; o = np.argsort(d); ds = d[o]; out = np.empty((len(d), D), np.float32); part = np.searchsorted(self.R.starts, ds, 'right') - 1
        for p in np.unique(part):
            s0, mm = self.R.parts[p]; sel = np.flatnonzero(part == p); out[o[sel]] = mm[ds[sel] - s0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def score(m):
    from basemap.ruler import score as S
    from experiments.ruler_20261109 import f5 as F5
    target = OUT / 'per-query' / m / 'full.npz'
    if target.exists():
        print('done'); return
    t = time.monotonic(); P, _, _ = popall(); n = len(P); ctx = dict(np.load(OUT / 'context.npz')); qm, rm = coords(m); assert np.isfinite(rm).all(), m
    qi = np.load('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v5/dev_queries.source_rows.i64.npy').astype(np.int64)
    truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                 meta=dict(metric='cosine', tie_policy='gpu-fp32 stream, exact equality, fractional boundary mass', k=15))
    res, I = S.score_map(qm, rm, gid(P), qi, truth, ctx, F5.Q(), _Vecs(P), None, None); del rm
    res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
    print('g4 scored', m, n, {k: round(float(np.nanmean(res[k])), 4) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, round(time.monotonic() - t), 's', flush=True)


def wide(m):
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import f5 as F5
    p = OUT / 'per-query' / m / 'wide.npz'
    if p.exists():
        print('done'); return
    P, _, _ = popall(); qm, rm = coords(m); t = time.monotonic(); tree = cKDTree(rm, leafsize=32, balanced_tree=False); del rm; K = max(KS)
    I = np.concatenate([tree.query(qm[a:a + 256], k=K, workers=8)[1] for a in range(0, len(qm), 256)]); del tree
    thr = np.load(OUT / 'context.npz')['thr'][:, :2]; Qv = F5.Q(); V = _Vecs(P); hit01 = np.zeros(I.shape, bool); hit1 = np.zeros(I.shape, bool)
    outside = ~np.load(OUT / 'dev-inside.npy') if (OUT / 'dev-inside.npy').exists() else np.ones(len(Qv), bool)
    for q0 in range(0, len(Qv), 16):
        sim = np.einsum('qkd,qd->qk', V[I[q0:q0 + 16].ravel()].reshape(len(I[q0:q0 + 16]), K, D), Qv[q0:q0 + 16]); hit01[q0:q0 + 16] = sim >= thr[q0:q0 + 16, 0, None]; hit1[q0:q0 + 16] = sim >= thr[q0:q0 + 16, 1, None]
    out = {f'top01_k{k}': hit01[:, :k].mean(1) for k in KS} | {f'top1_k{k}': hit1[:, :k].mean(1) for k in KS}
    p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, outside=outside, **out)
    print('g4 wide', m, {k: round(100 * float(out[f'top01_k{k}'][outside].mean()), 1) for k in KS}, round(time.monotonic() - t), 's', flush=True)


def dev_inside():
    """Dev queries 'inside' as T1 defines them: their rows are among D2's rows, which fitted the 2^21 file. Populations already
    exclude dev components, so a population-membership test is always false (the first version did that)."""
    from experiments.ruler_20261109 import t1
    np.save(OUT / 'dev-inside.npy', np.load(t1.OUT / 'dev-inside-d2.npy'))
    for m in ('c21-18-15', 'network'):
        p = OUT / 'per-query' / m / 'wide.npz'
        if p.exists():
            z = dict(np.load(p)); z['outside'] = ~np.load(OUT / 'dev-inside.npy'); np.savez(p, **z)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
