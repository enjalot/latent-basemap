"""Part I queue, Q18: the 84.7M MiniLM population grown to every eligible row of the first 200M, on T1's 2^21 centroids
unchanged (the N6 build). Outputs under i/q18.

The first 200M: each corpus' first 66,666,667 / 66,666,667 / 66,666,666 rows (D2's 100M is the per-corpus prefix).
Eligibility as T1's population (t1_pop: invalid vectors, prior registries, protected registry, protected component
closure, components shared with dev or test queries, zero-norm rows). Rows already in T1's population keep T1's
saved top-15 ids, network positions and exact layer (read in place); only the new rows are searched, positioned and
placed (one top-15 file). Truth for the dev queries at the full population (one GPU pass, T1's truth recipe), then
T1's table (network, exact-k21, d50-k21) at that size.

  population   CPU
  search       GPU: new rows' exact float32 top 15 at 2^21 and their N6 network positions; zero-norm rows excluded
  truth        GPU
  context      CPU
  place        CPU
  score <map>  CPU
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import t1, d2  # noqa: E402

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'i' / 'q18'; OUT.mkdir(parents=True, exist_ok=True); T1D = ROOT / 'g' / 't1-n6'; T1G = ROOT / 'g' / 't1'
WANT = [66666667, 66666667, 66666666]; N2 = sum(WANT); D = 384; NBINS = 65536


def rows200():
    """Each corpus' first WANT rows as one index space, from the registry's shapes (one fineweb shard has 802 trailing
    bytes the registry ignores, so the shards are not globbed)."""
    from experiments.ruler_20261109 import f5
    import json as _j
    recs = _j.loads((f5.B / 'identity/vector-sources.json').read_text())['source_records']; R = d2.Rows.__new__(d2.Rows); R.parts = []; g = 0
    for (name, _), want in zip(d2.CORPORA, WANT):
        got = 0
        for x in recs:
            if f'/{name}-chunked-120-' not in x['path'] or got >= want:
                continue
            m = np.memmap(x['path'], dtype=np.float32, mode='r', shape=tuple(x['shape'])); take = min(len(m), want - got); R.parts.append((g, m[:take])); g += take; got += take
        assert got == want, (name, got)
    assert g == N2; R.starts = np.array([p[0] for p in R.parts]); return R


def _lease(tag):
    return t1.lease(f'q18-{tag}')


def population():
    from experiments.ruler_20261109 import t1_pop as TP, f5
    if (OUT / 'population.json').exists():
        print('done'); return
    t = time.monotonic(); R = rows200(); recs = f5.records(); gstart = {r[2]: r[0] for r in recs}; g200 = np.empty(N2, np.int64)
    for s, m in R.parts:
        fn = m.filename if getattr(m, 'filename', None) else m.base.filename
        g200[s:s + len(m)] = np.arange(gstart[str(fn)], gstart[str(fn)] + len(m))
    np.save(OUT / 'g200.i64.npy', g200)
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
    keep = np.ones(N2, bool); steps = {'rows': int(N2)}
    for name, m in (('invalid-vector quarantine', iv[g200]), ('prior held-out registries', pr[g200]), ('protected registry', pm[g200]),
                    ('protected component closure', ~eligible[g200]), ('component shared with dev or test queries', in_q[g200])):
        steps[name] = int((keep & m).sum()); keep &= ~m
    # T1's population (old d2 indices) in the new index; zero rows of D2 excluded as T1 did, the new rows' zero rows in the search
    d2g = np.load(T1G / 'd2-global.i64.npy'); P1 = t1.pop().astype(np.int64); o = np.argsort(g200); pos = o[np.searchsorted(g200[o], d2g[P1])]; assert np.array_equal(g200[pos], d2g[P1])
    old = np.zeros(N2, bool); old[pos] = True; inD2 = np.zeros(N2, bool); inD2[o[np.searchsorted(g200[o], d2g)]] = True
    assert not (old & ~keep).any(), 'a T1 row fails the rules'
    new = keep & ~inD2; steps['in D2 but not T1 (zero rows / T1 rules)'] = int((keep & inD2 & ~old).sum()); steps['old'] = int(old.sum()); steps['new before zero check'] = int(new.sum())
    np.save(OUT / 'old-new.u32.npy', pos.astype(np.uint32)); np.save(OUT / 'new-candidates.u32.npy', np.flatnonzero(new).astype(np.uint32))
    dev = np.load(RV / 'dev_queries.source_rows.i64.npy').astype(np.int64); np.save(OUT / 'dev-inside.npy', np.isin(dev, g200[keep]))
    (OUT / 'population.json').write_text(json.dumps(dict(steps=steps, seconds=time.monotonic() - t, rule='T1 population rules over each corpus first 66.67M rows'), indent=1)); print(steps, flush=True)


def search():
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    if (OUT / 'search.json').exists():
        print('done'); return
    cand = np.load(OUT / 'new-candidates.u32.npy').astype(np.int64); n = len(cand); R = rows200()
    top = np.lib.format.open_memmap(OUT / 'top15-new-k21.i32.npy', mode='w+', dtype=np.int32, shape=(n, 15)); net = np.lib.format.open_memmap(OUT / 'network-new.f32.npy', mode='w+', dtype=np.float32, shape=(n, 3))
    ok = np.zeros(n, bool); V = t1.unit_centroids(21); CH = 1 << 20
    blocks = np.unique(cand >> 20); g = _lease('search'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Vt = torch.from_numpy(V).cuda(); model, _ = global_checkpoint(t1.MODEL, 'cuda')
        tasks = [(int(bk) << 20, min((int(bk) << 20) + CH, N2)) for bk in blocks]; done = 0
        for a, xh in t1._prefetch(R, tasks):
            lo, hi = np.searchsorted(cand, [a, a + len(xh)]); sel = cand[lo:hi] - a
            x = torch.from_numpy(xh[sel]).cuda(); nr = x.norm(dim=1); good = nr > 1e-6; x = x / nr.clamp(min=1e-12)[:, None]
            I = torch.cat([torch.topk(x[r:r + 512] @ Vt.T, 15, dim=1).indices for r in range(0, len(x), 512)]).int()  # 512 x 2.1M x 4 B = 4.3 GB
            xc = x.cpu().numpy(); p = torch.from_numpy(np.concatenate([forward_global(model, xc[r:r + 131072]) for r in range(0, len(xc), 131072)]))
            top[lo:hi] = I.cpu().numpy(); net[lo:hi] = p.numpy(); ok[lo:hi] = good.cpu().numpy(); done += 1
            if done % 10 == 0:
                el = time.monotonic() - t0; print('q18 search', hi, n, f'{el:.0f}s', f'forecast {el / hi * n / 3600:.2f} h', flush=True)
    finally:
        g.release()
    top.flush(); net.flush(); np.save(OUT / 'new-ok.npy', ok); np.save(OUT / 'population-new.u32.npy', cand[ok].astype(np.uint32))
    (OUT / 'search.json').write_text(json.dumps(dict(new_rows=int(ok.sum()), zero_rows=int((~ok).sum()), gpu_seconds=time.monotonic() - t0, model=str(t1.MODEL)), indent=1))


def pop200():
    """Population (new index, ascending) and, per row, where it lives: old (T1 population position) or new (candidate position)."""
    old = np.load(OUT / 'old-new.u32.npy').astype(np.int64); cand = np.load(OUT / 'new-candidates.u32.npy').astype(np.int64); ok = np.load(OUT / 'new-ok.npy')
    allp = np.concatenate([old, cand[ok]]); src = np.concatenate([np.zeros(len(old), np.int8), np.ones(int(ok.sum()), np.int8)])
    loc = np.concatenate([np.arange(len(old)), np.flatnonzero(ok)]); o = np.argsort(allp); return allp[o], src[o], loc[o]


def truth():
    import torch
    from experiments.ruler_20261109 import f5 as F5
    if (OUT / 'truth-stream.npz').exists():
        print('done'); return
    P, _, _ = pop200(); n = len(P); ntop = max(1, int(n * 0.001)); rnd = np.sort(np.random.default_rng(0).choice(n, 2000, replace=False)); isr = np.zeros(n, bool); isr[rnd] = True
    Qv = F5.Q(); nq = len(Qv); R = rows200(); CH = 1 << 20; blocks = np.unique(P >> 20); g = _lease('truth'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(Qv).cuda()
        tv = torch.full((nq, 32), -9.0, device='cuda'); ti = torch.zeros((nq, 32), dtype=torch.int64, device='cuda'); thr = torch.full((nq, ntop), -9.0, device='cuda')
        hist = torch.zeros((nq, NBINS), dtype=torch.int32, device='cuda'); rsum = torch.zeros(nq, dtype=torch.float64, device='cuda')
        tasks = [(int(bk) << 20, min((int(bk) << 20) + CH, N2)) for bk in blocks]; k = 0
        for a, xh in t1._prefetch(R, tasks):
            lo, hi = np.searchsorted(P, [a, a + len(xh)]); x = torch.from_numpy(xh[P[lo:hi] - a]).cuda(); x /= x.norm(dim=1, keepdim=True)
            rr = torch.arange(lo, hi, device='cuda'); rc = torch.from_numpy(np.flatnonzero(isr[lo:hi])).cuda()
            for q0 in range(0, nq, 128):  # 128 x 1M x 4 B = 0.5 GB of scores; thr 4096 x ntop (n/1000) floats
                q1 = q0 + 128; s = Qt[q0:q1] @ x.T
                v, i = torch.topk(torch.cat([tv[q0:q1], s], 1), 32, dim=1); old = torch.gather(ti[q0:q1], 1, i.clamp(max=31)); ti[q0:q1] = torch.where(i < 32, old, rr[(i - 32).clamp(min=0)]); tv[q0:q1] = v
                thr[q0:q1] = torch.topk(torch.cat([thr[q0:q1], s], 1), ntop, dim=1).values
                bins = ((s.clamp(-1, 1 - 1e-7) + 1) * (NBINS / 2)).long(); hist[q0:q1].scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.int32)); del bins
                if len(rc):
                    rsum[q0:q1] += s[:, rc].double().sum(1)
                del s
            k += 1
            if k % 10 == 0:
                print('q18 truth', hi, n, round(time.monotonic() - t0), 's', flush=True)
        np.savez(OUT / 'truth-stream.npz', n=n, top_v=tv.cpu().numpy(), top_i=ti.cpu().numpy(), thr01=thr[:, -1].cpu().numpy(), hist=hist.cpu().numpy(), rand=(rsum / 2000).cpu().numpy(), random_ranks=rnd)
        gs = time.monotonic() - t0
    finally:
        g.release()
    (OUT / 'truth.json').write_text(json.dumps(dict(population=n, gpu_seconds=gs, precision='float32'), indent=1))


def context():
    from basemap.ruler import score as S
    p = OUT / 'context.npz'
    if p.exists():
        print('done'); return
    z = np.load(OUT / 'truth-stream.npz'); n = int(z['n']); P, _, _ = pop200(); g200 = np.load(OUT / 'g200.i64.npy')
    hist = z['hist'].astype(np.int64); nq = len(hist); cum = np.cumsum(hist[:, ::-1], 1); thr = np.empty((nq, 3), np.float32); thr[:, 0] = z['thr01']
    for j, f in ((1, .01), (2, .1)):
        k = int(n * f); bb = np.argmax(cum >= k, axis=1); thr[:, j] = 1 - (bb + 1) * (2 / NBINS)
    tv, ti_ = z['top_v'], z['top_i']; gid = g200[P[ti_.ravel()]].reshape(ti_.shape); tru = dict(offsets=[0], ids=[], weights=[]); cut = np.empty(nq, np.float32)
    for i in range(nq):
        a, w, c = S.mass_truth_from_sims(tv[i], gid[i]); tru['ids'].append(a); tru['weights'].append(w); tru['offsets'].append(tru['offsets'][-1] + len(a)); cut[i] = c
    np.savez_compressed(p, top_sim=tv, top_idx=ti_, thr=thr, rand=z['rand'], truth_offsets=np.array(tru['offsets'], np.int64), truth_ids=np.concatenate(tru['ids']),
                        truth_weights=np.concatenate(tru['weights']), cutoff=cut, note=np.array('top_idx = population positions (new index order)'))


def place(procs=12):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    done = OUT / 'place.json'
    if done.exists():
        print('done'); return
    cand = np.load(OUT / 'new-candidates.u32.npy').astype(np.int64); ok = np.load(OUT / 'new-ok.npy'); n = len(cand); W = t1.world(21)
    t1._P.update(keep=ok, ids=np.load(OUT / 'top15-new-k21.i32.npy', mmap_mode='r'), rows=_CandRows(cand), W=W, D=t1.unit_centroids(21), tree=cKDTree(np.unique(W, axis=0)))
    lay = np.lib.format.open_memmap(OUT / 'layer-new-k21.f32.npy', mode='w+', dtype=np.float32, shape=(n, 3)); t = time.monotonic()
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p, o in pool.imap_unordered(t1._place, [(a, min(a + 262144, n)) for a in range(0, n, 262144)]):
            lay[a:a + len(p)] = p
    lay.flush(); done.write_text(json.dumps(dict(rows=int(ok.sum()), wall_seconds=time.monotonic() - t, procs=int(procs)), indent=1))


class _CandRows:
    """read(a, b) over candidate positions a..b (their rows in the 200M index; sorted, so reads are runs)."""
    def __init__(self, cand):
        self.cand = cand; self.R = None
    def read(self, a, b):
        if self.R is None:
            self.R = rows200()
        c = self.cand[a:b]; out = np.empty((len(c), D), np.float32); blk = c >> 18; cut = np.r_[0, np.flatnonzero(np.diff(blk)) + 1, len(c)]
        for u, v in zip(cut[:-1], cut[1:]):
            lo = int(c[u]); hi = int(c[v - 1]) + 1; x = self.R.read(lo, hi); out[u:v] = x[c[u:v] - lo]
        return out


class _Vecs:
    def __init__(self, P):
        self.P = P; self.R = rows200()
    def __getitem__(self, idx):
        d = self.P[np.asarray(idx).ravel()]; o = np.argsort(d); ds = d[o]; out = np.empty((len(d), D), np.float32); part = np.searchsorted(self.R.starts, ds, 'right') - 1
        for p in np.unique(part):
            s0, m = self.R.parts[p]; sel = np.flatnonzero(part == p); out[o[sel]] = m[ds[sel] - s0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def score(m):
    """m: network | exact-k21 | d50-k21, at the full grown population."""
    from basemap.ruler import score as S
    from experiments.ruler_20261109 import f5 as F5
    target = OUT / 'per-query' / m / 'full.npz'
    if target.exists():
        print('done'); return
    t = time.monotonic(); P, src, loc = pop200(); n = len(P); g200 = np.load(OUT / 'g200.i64.npy'); ctx = dict(np.load(OUT / 'context.npz'))
    if m == 'network':
        qm = np.load(t1.QNET); A = np.load(T1D / 'network.f32.npy', mmap_mode='r'); B = np.load(OUT / 'network-new.f32.npy', mmap_mode='r')
    else:
        x = m.split('-k')[0]; qm = np.load(T1D / f'query-{x}-k21.npy'); A = np.load(T1D / 'layer-k21.f32.npy', mmap_mode='r'); B = np.load(OUT / 'layer-new-k21.f32.npy', mmap_mode='r')
    P1 = t1.pop().astype(np.int64); rm = np.empty((n, 3), np.float64); so = src == 0; sn = ~so
    rm[so] = np.asarray(A[P1[loc[so]]], np.float64); rm[sn] = np.asarray(B[loc[sn]], np.float64); assert np.isfinite(rm).all(), m
    qi = np.load('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v5/dev_queries.source_rows.i64.npy').astype(np.int64)
    truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                 meta=dict(metric='cosine', tie_policy='gpu-fp32 stream, exact equality, fractional boundary mass', k=15))
    res, I = S.score_map(np.asarray(qm, np.float64), rm, g200[P], qi, truth, ctx, F5.Q(), _Vecs(P), None, None); del rm
    res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
    print('scored', m, n, {k: round(float(np.nanmean(res[k])), 4) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, round(time.monotonic() - t), 's', flush=True)


def report():
    KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%'); n1 = t1.tier_sizes()[-1]; rec = dict(population=json.loads((OUT / 'population.json').read_text()), search=json.loads((OUT / 'search.json').read_text()))
    for m in ('network', 'exact-k21', 'd50-k21'):
        z = np.load(OUT / 'per-query' / m / 'full.npz'); z1 = np.load(T1D / 'per-query' / m / f'{n1}.npz')
        rec[m] = dict(grown={k: 100 * float(np.nanmean(z[k])) for k in KEYS}, t1_84_7m={k: 100 * float(np.nanmean(z1[k])) for k in KEYS})
        rec[m]['difference'] = {k: rec[m]['grown'][k] - rec[m]['t1_84_7m'][k] for k in KEYS}
    (OUT / 'report.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
