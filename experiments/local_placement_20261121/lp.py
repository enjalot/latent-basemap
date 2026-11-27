"""T6: local placement benchmark (micro_source10 against fast alternatives), CPU only.

Plan: latent-labs/guides/plan-local-placement-benchmark-20261121.md. Inputs are T3's (experiments/ruler_20261109/t3.py):
the same space(ds), the same exact top-15 reference anchors (t3.space()['I15']) and d50-reranked query anchors, the same
scoring (t3.score) and J1's wider score (j1.wide), read in place. Outputs only under OUT.

  fixtures <ds>              1,000 real references + all 4,096 dev queries with their anchors (small; for qualify/latency)
  qualify                    unit suite: synthetic degenerate fixtures + real fixtures (batch/single, finite, bounds, ms10 == T3)
  latency <ds> <n> [reps] [tag]  single-threaded client latency, batch of 1, first n dev queries (tag clean: under lock, 3 s background checks)
  place <ds> <stage> <arms>  4M references + 4,096 queries, 10 processes, single-threaded BLAS ('all' = every arm)
  score <ds> <stage> <arm>   T3's ruler table + leaf occupancy -> OUT/per-query/<ds>/<arm>.npz
  wide <ds> <stage> <arms>   J1's wider score at 15..10,000 via exact top-0.1% / 1% membership -> <arm>.wide.npz
  offline <ds> [reps]        clean offline throughput: 409,600 references on 10 processes, per arm, holding timed.lock
  report                     paired tables and the promotion bar
"""
import json, os, resource, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_placement_20261121 import arms as A  # noqa: E402

OUT = Path('/data2/latent-basemap-research/local-placement-20261121'); T3 = Path('/data2/latent-basemap-research/ruler-20261109/g/t3')
J4 = Path('/data2/latent-basemap-research/ruler-20261109/j'); LOCK = '/data2/latent-basemap-research/centroid-trainers-20261121/timed.lock'
N = 4000000; NQ = 4096; THREADS = int(os.environ.get('LP_THREADS', '10')); SPACES = ('openalex', 'monet', 'minilm')
T0 = time.time()


def ledger(job, ok):
    r = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    rec = dict(job=job, ok=ok, start_utc=time.strftime('%FT%TZ', time.gmtime(T0)), wall_s=time.time() - T0, cpu_s=sum(x.ru_utime + x.ru_stime for x in r), maxrss_gb=r[0].ru_maxrss / 2**20)
    with open(OUT / 'cpu-ledger.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')


# ---------------------------------------------------------------- background CPU (other processes, process-level counters)
def _busy():
    v = list(map(int, open('/proc/stat').readline().split()[1:])); return v[0] + v[1] + v[2] + v[5] + v[6] + v[7]


def _tree_cpu(root=None):
    root = root or os.getpid(); kids = {}; cpu = {}
    for p in os.listdir('/proc'):
        if not p.isdigit():
            continue
        try:
            r = open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split()
        except OSError:
            continue
        kids.setdefault(int(r[1]), []).append(int(p)); cpu[int(p)] = sum(int(x) for x in r[11:15])
    tot, st = 0, [root]
    while st:
        p = st.pop(); tot += cpu.get(p, 0); st += kids.get(p, [])
    return tot


def background(sec=3.):
    b0, m0, t0 = _busy(), _tree_cpu(), time.monotonic(); time.sleep(sec); b1, m1, t1 = _busy(), _tree_cpu(), time.monotonic()
    return ((b1 - b0) - (m1 - m0)) / os.sysconf('SC_CLK_TCK') / (t1 - t0)


class Locked:
    """Exclusive timed.lock (the trainers benchmark takes it around each timed run)."""
    held = os.environ.get('LP_HELD') == '1'   # lockrun.sh already holds it for this process tree

    def __enter__(self):
        import fcntl
        if not self.held:
            self.f = open(LOCK, 'a'); fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        import fcntl
        if not self.held:
            fcntl.flock(self.f, fcntl.LOCK_UN); self.f.close()


def clean_windows(fn, reps, patience=300, wait=60):
    """Run fn() `reps` times in one hold of timed.lock, with other processes' CPU measured over 3 s before and after each.
    Waits up to `patience` s for a hold where the background is under 1 core; after that, runs at the next hold anyway (flagged)."""
    t0 = time.monotonic()
    while True:
        with Locked():
            b0 = background(); late = time.monotonic() - t0 > patience
            if b0 < 1 or late:
                out = []
                for k in range(int(reps)):
                    bb = background() if k else b0; res = fn(); ba = background()
                    out.append((res, bb, ba, bool(bb < 1 and ba < 1)))
                    print(f'rep {k} background {bb:.2f}/{ba:.2f} clean={bb < 1 and ba < 1}', flush=True)
                return out, late
            print(f'background {b0:.2f} cores, waiting', flush=True)
        time.sleep(wait)


# ---------------------------------------------------------------- inputs
def space(ds):
    from experiments.ruler_20261109 import t3, f1 as F1
    s = t3.space(ds); s['Vx'] = F1.f16(s['V']); s['Iq'] = t3.rerank(s['S50'], s['Q'], s['Vx'])[:, :15]
    from scipy.spatial import cKDTree
    s['gap'] = cKDTree(np.unique(s['W'], axis=0)).query(s['W'], k=2)[0][:, 1]; return s


def fixtures(ds):
    from experiments.ruler_20261109 import t3
    p = OUT / 'fixtures' / f'{ds}.npz'; p.parent.mkdir(exist_ok=True)
    s = space(ds); rows = np.sort(np.random.default_rng(20261121).choice(N, 1000, replace=False))
    Ir = np.asarray(s['I15'][rows]); xr = np.asarray(s['R'](rows), np.float32); Iq = s['Iq']
    base_r = np.load(T3 / ds / 'base' / 'reference.npy', mmap_mode='r')[rows]; base_q = np.load(T3 / ds / 'base' / 'query.npy')
    from scipy.spatial import cKDTree
    t3pos = t3.place(Ir, xr, s['W'], s['V'], cKDTree(np.unique(s['W'], axis=0)))   # T3's own code on the same rows
    np.savez(p, rows=rows, rD=s['V'][Ir], rx=xr, rW=s['W'][Ir], rgap=s['gap'][Ir[:, 0]], rbase=base_r, rt3=t3pos,
             qD=s['Vx'][Iq], qx=s['Q'], qW=s['W'][Iq], qgap=s['gap'][Iq[:, 0]], qbase=base_q, Iq=Iq)
    print('fixtures', ds, p.stat().st_size / 2**20, 'MB', flush=True)


def fx(ds, which):
    z = np.load(OUT / 'fixtures' / f'{ds}.npz'); return z[f'{which}D'], z[f'{which}x'], z[f'{which}W'], z[f'{which}gap'], z


# ---------------------------------------------------------------- qualification
def synthetic(rng, n=2048, d=32):
    D = rng.normal(size=(n, 15, d)); D /= np.linalg.norm(D, axis=2, keepdims=True)
    x = D[:, 0] + .3 * rng.normal(size=(n, d)); x /= np.linalg.norm(x, axis=1, keepdims=True)
    s = np.einsum('bd,bkd->bk', x, D); o = np.argsort(-s, 1); D = np.take_along_axis(D, o[:, :, None], 1)
    W = rng.normal(size=(n, 15, 3)) * rng.uniform(.01, 2, size=(n, 1, 1)); gap = rng.uniform(.001, .5, size=n) * np.sqrt((W[:, 1:] - W[:, :1]) ** 2).sum(2).min(1)
    tag = np.zeros(n, '<U12')
    k = 0
    def put(name, m):
        nonlocal k
        tag[k:k + m] = name; sl = slice(k, k + m); k += m; return sl
    sl = put('x=D0', 64); x[sl] = D[sl, 0]
    sl = put('dupD', 64); D[sl, 1:6] = D[sl, :1]
    sl = put('dupDW', 64); D[sl, 1:6] = D[sl, :1]; W[sl, 1:6] = W[sl, :1]
    sl = put('allsameD', 32); D[sl] = D[sl, :1]; x[sl] = D[sl, 0]
    sl = put('allsameW', 32); W[sl] = W[sl, :1]; gap[sl] = 0
    sl = put('collinW', 64); t = rng.normal(size=(64, 15, 1)); W[sl] = W[sl, :1] + t * rng.normal(size=(64, 1, 3))
    sl = put('collinD', 64); D[sl] = D[sl, :1] + rng.normal(size=(64, 15, 1)) * (D[sl, 1:2] - D[sl, :1])
    sl = put('gap0', 64); gap[sl] = 0
    sl = put('tinygap', 64); gap[sl] = 1e-12; W[sl, 1:] = W[sl, :1] + 1e-9 * rng.normal(size=(64, 14, 3))
    sl = put('f32', 64); D[sl] = D[sl].astype(np.float32); x[sl] = x[sl].astype(np.float32)
    return D.astype(np.float32), x.astype(np.float32), W, gap, tag


def run_arms(P, names=A.ORDER):
    return {a: A.ARMS[a](P) for a in names}


def qualify():
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(20261121); rep = dict(arms=list(A.ORDER), open_choices=A.OPEN_CHOICES); fail = []
    with threadpool_limits(limits=1):
        # chart_parts reproduces source_chart bitwise (rank weights, ridge .1 and .01)
        D, x, W, gap, tag = synthetic(rng); P = A.prep(D, x, W, gap); g = A.unpack(P['packed'])
        for r in (.1, .01):
            d, s2, _ = A.chart_parts(g, W, np.broadcast_to(A.RANKW, (len(W), 15)), r)
            ok = np.array_equal(A.squash(d, s2), A.source_chart(P['packed'], W, A.ones(len(W)), r)); rep[f'chart_parts_bitwise_ridge{r}'] = bool(ok); ok or fail.append(f'chart{r}')
        sets = {'synthetic': (D, x, W, gap, tag)}
        for ds in SPACES:
            if (OUT / 'fixtures' / f'{ds}.npz').exists():
                for w in ('r', 'q'):
                    Dd, xx, WW, gg, z = fx(ds, w); m = slice(0, 1000)
                    sets[f'{ds}-{w}'] = (Dd[m], xx[m], WW[m], gg[m], np.full(1000, 'real'))
                    if w == 'r':   # ms10 == T3 (own code, and the saved base layer)
                        Y = A.a_ms10(A.prep(Dd, xx, WW, gg)); rep[f'{ds}_ms10_vs_t3place_maxabs'] = float(abs(Y - z['rt3']).max())
                        rep[f'{ds}_ms10_f32_equal_t3_base_reference'] = int((Y.astype(np.float32) == z['rbase']).all(1).sum())
                        (np.array_equal(Y, z['rt3'])) or fail.append(f'{ds} ms10 != t3.place')
                    else:
                        Y = A.a_ms10(A.prep(Dd[:1000], xx[:1000], WW[:1000], gg[:1000])); rep[f'{ds}_ms10_f32_equal_t3_base_query_first1000'] = int((Y.astype(np.float32) == z['qbase'][:1000]).all(1).sum())
        for name, (Dd, xx, WW, gg, tg) in sets.items():
            P = A.prep(Dd, xx, WW, gg); out = run_arms(P); r = rep.setdefault(name, {})
            pick = np.random.default_rng(1).choice(len(xx), 100, replace=False)
            for a, Y in out.items():
                fin = int((~np.isfinite(Y)).any(1).sum()); ex = A.bound_excess(a, P, Y); esc = int(A.escaped(a, P, Y).sum())
                single = np.concatenate([A.ARMS[a](A.prep(Dd[i:i + 1], xx[i:i + 1], WW[i:i + 1], gg[i:i + 1])) for i in pick])
                diff = float(abs(single - Y[pick]).max())
                r[a] = dict(nonfinite_rows=fin, escaped_rows=esc, max_abs_excess=float(ex.max()), batch_vs_single_maxabs=diff,
                            nonfinite_by_tag={t: int((~np.isfinite(Y[tg == t])).any(1).sum()) for t in np.unique(tg)})
                if fin or esc or diff >= 1e-5:
                    fail.append(f'{name} {a} fin={fin} esc={esc} diff={diff:.2e}')
    rep['failures'] = fail; rep['status'] = 'passed' if not fail else 'FAILED'
    (OUT / 'qualify.json').write_text(json.dumps(rep, indent=1)); print('QUALIFY', rep['status'], fail[:20], flush=True)
    for k, v in rep.items():
        if not isinstance(v, (dict, list)):
            print(' ', k, v)


# ---------------------------------------------------------------- client latency
def latency(ds, n=1000, reps=1, tag='check'):
    from threadpoolctl import threadpool_limits
    names = A.ORDER; Dq, xq, Wq, gq, _ = fx(ds, 'q'); n = int(n); res = {}
    def one():
        out = {}
        for a in names:
            f = A.ARMS[a]; ts = np.empty(n)
            for i in range(min(50, n)):   # warm-up
                f(A.prep(Dq[i:i + 1], xq[i:i + 1], Wq[i:i + 1], gq[i:i + 1]))
            for i in range(n):
                t = time.perf_counter_ns(); f(A.prep(Dq[i:i + 1], xq[i:i + 1], Wq[i:i + 1], gq[i:i + 1])); ts[i] = time.perf_counter_ns() - t
            out[a] = dict(p50_ms=float(np.median(ts)) / 1e6, p95_ms=float(np.quantile(ts, .95)) / 1e6, mean_ms=float(ts.mean()) / 1e6)
        return out
    with threadpool_limits(limits=1):
        if tag == 'check':
            res['runs'] = [dict(arms=one(), background_before=None)]
        else:
            out, late = clean_windows(one, reps); res['ran_after_patience'] = late
            res['runs'] = [dict(arms=o, background_before=b0, background_after=b1, clean=c) for o, b0, b1, c in out]
    res.update(n=n, ds=ds, batch=1, threads=1, includes='prep (15-anchor Gram + cosines from the stored vectors) and the arm; excludes the anchor search, identical for every arm')
    p = OUT / 'timing' / f'latency-{tag}-{ds}.json'; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(res, indent=1))
    for a in names:
        v = [r['arms'][a] for r in res['runs']]; print(ds, a, 'p50', round(np.median([x['p50_ms'] for x in v]), 4), 'p95', round(np.median([x['p95_ms'] for x in v]), 4), flush=True)


# ---------------------------------------------------------------- 4M placement
_G = {}


def _blk(ab):
    from threadpoolctl import threadpool_limits
    a, b, kind = ab; s = _G['s']; names = _G['names']; out = {n: np.empty((b - a, 3)) for n in names}; cpu = dict.fromkeys(('prep',) + names, 0.)
    with threadpool_limits(limits=1):
        t = time.process_time()
        if kind == 'ref':
            X = s['R'](np.arange(a, b)); I = s['I15']; Dsrc = s['V']
        else:
            X = s['Q'][a:b]; I = s['Iq']; Dsrc = s['Vx']
        cpu['prep'] += time.process_time() - t
        for c in range(0, b - a, 2048):
            t = time.process_time(); loc = np.asarray(I[a + c:a + c + 2048])[:, :15]
            P = A.prep(Dsrc[loc], X[c:c + 2048], s['W'][loc], s['gap'][loc[:, 0]]); cpu['prep'] += time.process_time() - t
            for n in names:
                t = time.process_time(); out[n][c:c + len(loc)] = A.ARMS[n](P); cpu[n] += time.process_time() - t
    return a, kind, out, cpu


def place(ds, stage, *names):
    names = A.ORDER if names in ((), ('all',)) else tuple(names); d = OUT / stage / ds; d.mkdir(parents=True, exist_ok=True)
    if (d / 'place.json').exists():
        print('done', ds, stage); return
    t0 = time.monotonic(); s = space(ds); tload = time.monotonic() - t0
    refs = {n: np.lib.format.open_memmap(d / f'{n}.reference.npy', mode='w+', dtype=np.float32, shape=(N, 3)) for n in names}
    qs = {n: np.empty((NQ, 3)) for n in names}; cpu = dict.fromkeys(('prep',) + names, 0.); _G.update(s=s, names=names)
    tasks = [(a, min(a + 65536, N), 'ref') for a in range(0, N, 65536)] + [(a, min(a + 2048, NQ), 'q') for a in range(0, NQ, 2048)]
    t1 = time.monotonic(); done = 0
    with get_context('fork').Pool(THREADS) as pool:
        for a, kind, out, c in pool.imap_unordered(_blk, tasks):
            for n in names:
                (refs[n] if kind == 'ref' else qs[n])[a:a + len(out[n])] = out[n]
            for k in cpu:
                cpu[k] += c[k]
            done += 1
            if done % 10 == 0:
                for n in names:
                    refs[n].flush()
                print('blocks', done, len(tasks), round(time.monotonic() - t1), 's', flush=True)
    rec = dict(ds=ds, stage=stage, arms=list(names), load_s=tload, place_wall_s=time.monotonic() - t1, cpu_s=cpu, workers=THREADS, checks={})
    for n in names:
        refs[n].flush(); r = np.load(d / f'{n}.reference.npy', mmap_mode='r'); q = qs[n]
        fin = bool(np.isfinite(r).all() and np.isfinite(q).all()); assert fin, n
        assert r.shape == (N, 3) and q.shape == (NQ, 3)
        np.save(d / f'{n}.query.npy', q.astype(np.float32)); rec['checks'][n] = dict(finite=fin, rows=int(len(r)), queries=int(len(q)))
    if 'ms10' in names:   # against T3's saved base layer
        br = np.load(T3 / ds / 'base' / 'reference.npy', mmap_mode='r'); bq = np.load(T3 / ds / 'base' / 'query.npy'); r = np.load(d / 'ms10.reference.npy', mmap_mode='r')
        eq = 0; mx = 0.
        for a in range(0, N, 1 << 20):
            x, y = np.asarray(r[a:a + (1 << 20)]), np.asarray(br[a:a + (1 << 20)]); eq += int((x == y).all(1).sum()); mx = max(mx, float(abs(x.astype(np.float64) - y).max()))
        qq = np.load(d / 'ms10.query.npy'); rec['vs_t3_base'] = dict(reference_rows_bitwise=eq, reference_maxabs=mx, query_rows_bitwise=int((qq == bq).all(1).sum()), query_maxabs=float(abs(qq.astype(np.float64) - bq).max()))
        z = np.load(T3 / ds / 'top50-exact-reference.npy', mmap_mode='r'); ag = 0
        for a in range(0, N, 1 << 20):
            ag += int((np.asarray(z[a:a + (1 << 20), :15]) == np.asarray(s['I15'][a:a + (1 << 20)])).all(1).sum())
        rec['I15_rows_equal_top50_first15'] = ag
    (d / 'place.json').write_text(json.dumps(rec, indent=1)); print('placed', json.dumps(rec)[:2000], flush=True)


def coords(ds, stage, arm):
    d = OUT / stage / ds; return np.load(d / f'{arm}.query.npy').astype(np.float64), np.load(d / f'{arm}.reference.npy').astype(np.float64)


# ---------------------------------------------------------------- scores
def occupancy(Y):
    from experiments.ruler_20261109.q7 import leaves
    G, occ, cnt = leaves(np.asarray(Y, np.float64), cap=74, gmax=512); c = np.sort(cnt).astype(np.float64); n = len(c)
    gini = float((2 * np.arange(1, n + 1) - n - 1) @ c / (n * c.sum()))
    return dict(grid=int(G), share_in_leaves_over_300=float((occ > 300).mean()), largest_leaf=int(cnt.max()), median_leaf=float(np.median(cnt)), leaf_gini=gini, leaves=int(n))


def score(ds, stage, arm):
    from basemap.ruler import score as S
    target = OUT / 'per-query' / ds / f'{arm}.npz'
    if target.exists():
        print('done'); return
    t = time.monotonic(); qm, rm = coords(ds, stage, arm)
    if ds == 'openalex':
        from experiments.ruler_20261109 import l0_score as L0
        qids, rids, ctx, truth, ql, rl = L0.setup(N)
        res, I = S.score_map(qm, rm, rids, qids, truth, ctx, np.load(L0.L0 / 'queries.f32.npy'), L0.Units(N), ql, rl)
    elif ds == 'monet':
        from experiments.ruler_20261109 import r1
        Qv, qi, _, _ = r1.queries('monet'); ids = np.asarray(r1.reference_ids('monet'))[:N].astype(np.int64); ctx = dict(np.load(r1.OUT / 'context/monet/context-4000000.npz'))
        R = np.load(r1.NEXT / 'shared/monet-reference/scratch/canonical.npy', mmap_mode='r')
        res, I = S.score_map(qm, rm, ids, qi, r1.truth_for('monet', N, ctx), ctx, Qv, R, {}, {})
    else:
        from experiments.ruler_20261109 import f5 as F5
        ids = np.load(F5.F5 / 'ref4m.ids.npy'); qi = np.load(F5.F5 / 'queries.ids.npy'); ctx = dict(np.load(F5.F5 / 'context/context-4000000.npz'))
        truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), N, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))
        res, I = S.score_map(qm, rm, ids, qi, truth, ctx, F5.Q(), F5.R(), None, None)
    res['top15'] = I[:, :15].astype(np.int32); occ = occupancy(rm)
    for k in ('in_top_0.1%', 'B15', 'R1%'):
        assert np.isfinite(res[k]).all() and len(res[k]) == NQ, k
    target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res); (target.parent / f'{arm}.occupancy.json').write_text(json.dumps(occ))
    print('scored', ds, arm, {k: round(100 * float(np.nanmean(res[k])), 2) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%', 'vote_topic') if k in res}, occ, round(time.monotonic() - t), 's', flush=True)


KS = (15, 100, 400, 2000, 10000)


def thresholds(ds):
    p = {'openalex': J4 / 'i3w/openalex4m/thr.npy', 'monet': J4 / 'i3w/monet4m/thr.npy', 'minilm': J4 / 'i3w/minilm4m/thr.npy'}[ds]
    return np.load(p)[:, :2].astype(np.float32)


def membership(ds, s):
    """Per dev query, sorted reference rows with sim >= the top-1% / top-0.1% threshold (J1's wide rule: unit refs, Qv as stored)."""
    Qv = np.asarray(s['Q'], np.float32); thr = thresholds(ds); r1, q1, f01 = [], [], []; t = time.monotonic()
    for a in range(0, N, 16384):
        x = np.asarray(s['R'](np.arange(a, min(a + 16384, N))), np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True)
        S = Qv @ x.T; qi, ri = np.nonzero(S >= thr[:, 1, None]); f01.append(S[qi, ri] >= thr[qi, 0]); q1.append(qi.astype(np.int32)); r1.append((ri + a).astype(np.int32))
    q1 = np.concatenate(q1); r1 = np.concatenate(r1); f01 = np.concatenate(f01); o = np.lexsort((r1, q1)); q1, r1, f01 = q1[o], r1[o], f01[o]
    off = np.r_[0, np.cumsum(np.bincount(q1, minlength=NQ))]; print('membership', ds, len(r1), round(time.monotonic() - t), 's', flush=True)
    return off, r1, f01


def wide(ds, stage, *names):
    from scipy.spatial import cKDTree
    from threadpoolctl import threadpool_limits
    names = A.ORDER if names in ((), ('all',)) else tuple(names); todo = [n for n in names if not (OUT / 'per-query' / ds / f'{n}.wide.npz').exists()]
    if not todo:
        print('done'); return
    from experiments.ruler_20261109 import t3
    with threadpool_limits(limits=THREADS):
        off, r1, f01 = membership(ds, t3.space(ds))
    ids01 = [r1[off[i]:off[i + 1]][f01[off[i]:off[i + 1]]] for i in range(NQ)]; ids1 = [r1[off[i]:off[i + 1]] for i in range(NQ)]
    def hits(I):
        h01 = np.zeros(I.shape, bool); h1 = np.zeros(I.shape, bool)
        for i in range(NQ):
            for h, ids in ((h01, ids01[i]), (h1, ids1[i])):
                if len(ids):
                    p = np.minimum(np.searchsorted(ids, I[i]), len(ids) - 1); h[i] = ids[p] == I[i]
        return h01, h1
    checks = {}
    if ds in ('openalex', 'monet', 'minilm'):   # J1's flat18 cell = T3 base: our hit rule on its saved kNN must give its saved wide score
        j = J4 / f'{ds}4m' / 'maps' / 'flat18'; h01, h1 = hits(np.load(j / 'knn10000.i32.npy')); w = np.load(j / 'wide.npz')
        checks['j1_flat18_maxabs'] = max(float(abs(h01[:, :k].mean(1) - w[f'top01_k{k}']).max()) for k in KS)
        checks['j1_flat18_mean_diff_pp'] = {k: 100 * float(h01[:, :k].mean(1).mean() - w[f'top01_k{k}'].mean()) for k in KS}
        print('wide check vs J1 flat18', checks, flush=True)
    for n in todo:
        t = time.monotonic(); qm, rm = coords(ds, stage, n); tree = cKDTree(rm, leafsize=32, balanced_tree=False); del rm
        I = np.empty((NQ, max(KS)), np.int32)
        for a in range(0, NQ, 512):
            I[a:a + 512] = tree.query(qm[a:a + 512], k=max(KS), workers=THREADS)[1]
        del tree; h01, h1 = hits(I); out = {}
        for k in KS:
            out[f'top01_k{k}'] = h01[:, :k].mean(1); out[f'top1_k{k}'] = h1[:, :k].mean(1)
        p = OUT / 'per-query' / ds / f'{n}.wide.npz'; p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, checks=json.dumps(checks), **out)
        print('wide', ds, n, {k: round(100 * float(out[f'top01_k{k}'].mean()), 2) for k in KS}, round(100 * float(out['top1_k10000'].mean()), 2), round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- clean offline throughput
def _offline_worker(ds, rows, names, bar, q):
    from threadpoolctl import threadpool_limits
    s = _G['s']
    with threadpool_limits(limits=1):
        bar.wait(); t = time.process_time(); X = s['R'](rows); Ps = []
        for c in range(0, len(rows), 2048):
            loc = np.asarray(s['I15'][rows[c]:rows[c] + min(2048, len(rows) - c)])[:, :15]; Ps.append(A.prep(s['V'][loc], X[c:c + 2048], s['W'][loc], s['gap'][loc[:, 0]]))
        cpu = {'prep': time.process_time() - t}; del X; bar.wait()
        for n in names:
            bar.wait(); t = time.process_time()
            for P in Ps:
                Y = A.ARMS[n](P)
            cpu[n] = time.process_time() - t; bar.wait()
    q.put(cpu)


def offline(ds, reps=3, rows=409600, tag=''):
    ctx = get_context('fork'); s = space(ds); _G['s'] = s; names = A.ORDER; rows = int(rows); per = rows // THREADS; res = []
    def one():
        bar = ctx.Barrier(THREADS + 1); q = ctx.Queue()
        ps = [ctx.Process(target=_offline_worker, args=(ds, np.arange(i * per, (i + 1) * per), names, bar, q)) for i in range(THREADS)]
        [p.start() for p in ps]; wall = {}
        bar.wait(); t = time.monotonic(); bar.wait(); wall['prep'] = time.monotonic() - t
        for n in names:
            bar.wait(); t = time.monotonic(); bar.wait(); wall[n] = time.monotonic() - t
        cpus = [q.get() for _ in ps]; [p.join() for p in ps]
        return dict(wall_s=wall, cpu_s={k: sum(c[k] for c in cpus) for k in wall})
    out, late = clean_windows(one, reps)
    for o, b0, b1, c in out:
        o.update(background_before=b0, background_after=b1, clean=c); res.append(o); print('offline', ds, {n: round(v, 2) for n, v in o['cpu_s'].items()}, flush=True)
    p = OUT / 'timing' / f'offline{tag}-{ds}.json'; p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(dict(ds=ds, rows=rows, workers=THREADS, scale_to_4m=N / rows, runs=res, ran_after_patience=late, utc=time.strftime('%FT%TZ', time.gmtime()), includes='prep = reference vector read + 15-anchor Gram + cosines (shared by every arm); arm = the placer alone'), indent=1))


# ---------------------------------------------------------------- report
MET = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')
T3REF = {'openalex': {'in_top_0.1%': 85.2, 'B15': 14.0, 'R1%': 76.7}, 'monet': {'in_top_0.1%': 93.4, 'B15': 17.5, 'R1%': 89.6}, 'minilm': {'in_top_0.1%': 77.7, 'B15': 10.1, 'R1%': 70.9}}


def boot(a, b, reps=1000, seed=20261121, den=None):
    """Paired bootstrap over queries of mean(a - b) (x100, or / mean(den) for retention). Returns mean, lo, hi."""
    ok = ~(np.isnan(a) | np.isnan(b) | (np.isnan(den) if den is not None else False)); a, b = a[ok], b[ok]; d = a - b
    ix = np.random.default_rng(seed).integers(0, len(d), size=(reps, len(d)))
    if den is None:
        m, bs = d.mean(), d[ix].mean(1)
    else:
        e = den[ok]; m, bs = d.mean() / e.mean(), d[ix].mean(1) / e[ix].mean(1)
    return [100 * float(m), *(100 * np.quantile(bs, [.025, .975])).tolist()]


def _timing(ds):
    o = OUT / 'timing'; t = {}
    p = o / f'offline-r2-{ds}.json'   # a repeat taken at a quieter point, where one exists
    p = p if p.exists() else o / f'offline-{ds}.json'
    if p.exists():
        t['_offline_file'] = p.name
        z = json.loads(p.read_text()); sc = z['scale_to_4m']
        for k in z['runs'][0]['cpu_s']:
            c = [r['cpu_s'][k] * sc for r in z['runs']]; w = [r['wall_s'][k] * sc for r in z['runs']]
            t.setdefault(k, {}).update(offline_cpu_s_4m=float(np.median(c)), offline_cpu_spread=[float(min(c)), float(max(c))], offline_wall_s_4m=float(np.median(w)), offline_wall_spread=[float(min(w)), float(max(w))])
        t['_background'] = [[r['background_before'], r['background_after']] for r in z['runs']]
        t['prep_wall'] = {'offline_wall_s_4m': t['prep']['offline_wall_s_4m']}
    p = o / f'latency-clean-{ds}.json'
    if p.exists():
        z = json.loads(p.read_text())
        for k in z['runs'][0]['arms']:
            p50 = [r['arms'][k]['p50_ms'] for r in z['runs']]; p95 = [r['arms'][k]['p95_ms'] for r in z['runs']]
            t.setdefault(k, {}).update(p50_ms=float(np.median(p50)), p50_spread=[min(p50), max(p50)], p95_ms=float(np.median(p95)), p95_spread=[min(p95), max(p95)])
        t['_latency_background'] = [[r['background_before'], r['background_after']] for r in z['runs']]
    return t


def report():
    rep = {}; pq = OUT / 'per-query'
    for ds in SPACES:
        if not (pq / ds / 'ms10.npz').exists():
            continue
        base = np.load(pq / ds / 'ms10.npz'); bw = np.load(pq / ds / 'ms10.wide.npz') if (pq / ds / 'ms10.wide.npz').exists() else None; emb = None
        if ds == 'openalex':
            from experiments.ruler_20261109 import l0_score as L0
            emb = L0.embedding(N)['vote_topic']
        tim = _timing(ds); rows = {}
        for arm in A.ORDER:
            if not (pq / ds / f'{arm}.npz').exists():
                continue
            z = np.load(pq / ds / f'{arm}.npz'); r = {k: 100 * float(np.nanmean(z[k])) for k in MET}
            r.update({f'd_{k}': boot(z[k], base[k]) for k in MET})
            if emb is not None:
                ok = ~(np.isnan(z['vote_topic']) | np.isnan(emb)); r['topic_retention'] = 100 * float(z['vote_topic'][ok].mean() / emb[ok].mean())
                r['d_topic_retention'] = boot(z['vote_topic'], base['vote_topic'], den=emb)
            wp = pq / ds / f'{arm}.wide.npz'
            if wp.exists() and bw is not None:
                w = np.load(wp)
                for k in KS:
                    r[f'wide{k}'] = 100 * float(w[f'top01_k{k}'].mean()); r[f'd_wide{k}'] = boot(w[f'top01_k{k}'], bw[f'top01_k{k}'])
                r['wide10000_top1'] = 100 * float(w['top1_k10000'].mean())
            r['occupancy'] = json.loads((pq / ds / f'{arm}.occupancy.json').read_text())
            r['timing'] = tim.get(arm, {})
            if 'offline_cpu_s_4m' in tim.get('prep', {}) and 'offline_cpu_s_4m' in r['timing']:
                r['timing']['offline_total_cpu_s_4m'] = tim['prep']['offline_cpu_s_4m'] + r['timing']['offline_cpu_s_4m']
            rows[arm] = r
        m = rows['ms10']; rep[ds] = dict(rows=rows, timing_background=tim.get('_background'), offline_file=tim.get('_offline_file'), latency_background=tim.get('_latency_background'),
                                         stage0={k: dict(ours=m[k], t3=T3REF[ds][k], diff=m[k] - T3REF[ds][k]) for k in T3REF[ds]}, prep=tim.get('prep'))
    # promotion bar (plan, Stage 2)
    bar = {}
    for arm in A.ORDER[1:]:
        wins, regress, cost, per = 0, [], True, {}
        for ds in rep:
            r = rep[ds]['rows'].get(arm); m = rep[ds]['rows']['ms10']
            if r is None:
                cost = None; continue
            b15 = r['d_B15']; t01 = r['d_in_top_0.1%']; lv = 100 * (r['occupancy']['share_in_leaves_over_300'] - m['occupancy']['share_in_leaves_over_300'])
            acc = b15[0] >= 1.5 and b15[1] > 0; even = lv <= -10 and b15[2] >= 0 and t01[2] >= 0
            for k in ('d_in_top_0.1%', 'd_R1%', 'd_topic_retention'):
                if k in r and r[k][0] <= -.3 and r[k][2] < 0:
                    regress.append(f'{ds} {k[2:]} {r[k][0]:.2f} ({r[k][1]:.2f}, {r[k][2]:.2f})')
            tt = r['timing']; p95 = tt.get('p95_ms'); tot = tt.get('offline_total_cpu_s_4m'); mt = m['timing'].get('offline_total_cpu_s_4m')
            c_ok = None if p95 is None or tot is None else bool(p95 <= .5 and tot <= 3 * mt)
            cost = c_ok if cost is True else (cost and c_ok)
            wins += bool(acc or even); per[ds] = dict(accuracy_win=bool(acc), evenness_win=bool(even), leaves300_delta_pp=lv, B15=b15, p95_ms=p95, cpu_ratio=None if tot is None else tot / mt)
        bar[arm] = dict(spaces_winning=wins, regressions=regress, cost_holds=cost, advances=bool(wins >= 2 and not regress and cost), per_space=per)
    rep['promotion_bar'] = bar; rep['advancing'] = [a for a, v in bar.items() if v['advances']]; rep['open_choices'] = A.OPEN_CHOICES
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1))
    for ds in SPACES:
        if ds not in rep:
            continue
        print(f'\n## {ds}  stage0', {k: round(v['diff'], 3) for k, v in rep[ds]['stage0'].items()})
        for arm, r in rep[ds]['rows'].items():
            f = lambda k: f"{r[k][0]:+.2f} ({r[k][1]:+.2f},{r[k][2]:+.2f})" if k in r else '-'
            print(f"{arm:13s} t01 {r['in_top_0.1%']:.2f} {f('d_in_top_0.1%')} | B15 {r['B15']:.2f} {f('d_B15')} | R1 {r['R1%']:.2f} {f('d_R1%')} | topic {r.get('topic_retention', float('nan')):.2f} {f('d_topic_retention')} | "
                  f"wide {' / '.join(f'{r.get(f'wide{k}', float('nan')):.1f}' for k in KS)} | >300 {100 * r['occupancy']['share_in_leaves_over_300']:.1f} | "
                  f"cpu {r['timing'].get('offline_total_cpu_s_4m', float('nan')):.0f} | p50/p95 {r['timing'].get('p50_ms', float('nan')):.3f}/{r['timing'].get('p95_ms', float('nan')):.3f}")
    print('\nadvancing', rep['advancing'])
    for a, v in bar.items():
        print(a, v['spaces_winning'], v['cost_holds'], v['regressions'][:4])


if __name__ == '__main__':
    job = ' '.join(sys.argv[1:]); ok = False
    try:
        globals()[sys.argv[1]](*sys.argv[2:]); ok = True
    finally:
        ledger(job, ok)
