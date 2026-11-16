"""Part I, I2: nested and finer files on the 84.7M MiniLM map (H3 with Part I's two changes).

Outputs under i/i2. H3's code (h3.py) is reused with its OUT pointed here; the nested children are read in place from
h/h3/nested (a symlink, no copy).

  flat       2^22 e-means flat on D2's 100M rows (d2.fit, 3 epochs) if probe fits, else in parts (h3.coarse/fit_parts)
  sample     the 8-parent against 32-parent decision on T1's 4M tier: exact nested8 / nested32 top 15 for those rows only
             (sparse full-size files), micro_source10 placement, exact queries, T1's instrument at 4M
  decide     npar = 8 unless nested8 is more than 1 point behind nested32 on any of T1's scores at 4M
  search     one pass over the population: exact float32 top 15 at 2^22, top-npar parents at 2^18, nested top 15
  place / queries / score (32M and 84.7M only) / occupancy / client   as h3
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import h3  # noqa: E402

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'i' / 'i2'; T1D = h3.T1D; N = h3.N; D = h3.D; K18 = h3.K18
OUT.mkdir(parents=True, exist_ok=True)
if not (OUT / 'nested').exists():
    os.symlink(ROOT / 'h' / 'h3' / 'nested', OUT / 'nested')
h3.OUT = OUT
SCORE_TIERS = (32000000, 84674573)
KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')


def _flatfile():
    for p in (OUT / 'flat22' / 'centroids.npy', OUT / 'd2-k4194304' / 'centroids.npy'):
        if p.exists():
            return p
    raise FileNotFoundError('no 2^22 centroids yet')


def vectors(m):
    return h3.unit(np.load(_flatfile())) if m == 'flat22' else np.load(OUT / 'nested' / 'children.npy')


h3.vectors = vectors


def probe():
    h3.probe()


def flat():
    """d2.fit(2^22) into i/i2 when the probe fits, else h3's coarse + fit_parts."""
    if (OUT / 'd2-k4194304' / 'centroids.npy').exists() or (OUT / 'flat22' / 'centroids.npy').exists():
        print('done'); return
    if json.loads((OUT / 'probe.json').read_text()).get('fits') and not (OUT / 'flat-oom.json').exists():
        from experiments.ruler_20261109 import d2
        d2.OUT = OUT; d2.BUDGET_H = 4.0; g = h3._lease('flat22')
        try:
            rec = d2.fit(1 << 22)
        finally:
            g.release()
        print(json.dumps({k: v for k, v in rec.items() if k not in ('corpora',)}, default=str)[:2000], flush=True)
    else:
        h3.coarse(); h3.fit_parts()


# ---------------------------------------------------------------- the 8 / 32 decision on the 4M tier
SAMPLE = 4000000


def sample_search():
    import torch
    from experiments.ruler_20261109 import t1
    if (OUT / 'sample-search.json').exists():
        print('done'); return
    T = t1.tiers()[:SAMPLE].astype(np.int64); rows_ = np.sort(T); R = h3.rows(); V18 = h3.unit(np.load(h3.CENT18)); pad, gid = h3.padded_children()
    out = {m: np.lib.format.open_memmap(OUT / f'sample-top15-{m}.i32.npy', mode='w+', dtype=np.int32, shape=(N, 15)) for m in ('nested8', 'nested32')}
    g = h3._lease('sample'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; V18t = torch.from_numpy(V18).cuda(); padt = torch.from_numpy(pad).cuda(); gidt = torch.from_numpy(gid).cuda(); del pad
        for c in range(0, len(rows_), 1 << 18):
            r = rows_[c:c + (1 << 18)]; xh = _gather(R, r)
            x = torch.from_numpy(xh).cuda(); x /= x.norm(dim=1, keepdim=True); n = len(x); P32 = torch.empty((n, 32), dtype=torch.int64, device='cuda')
            for b in range(0, n, 4096):
                P32[b:b + 4096] = torch.topk(x[b:b + 4096] @ V18t.T, 32, dim=1).indices
            for npar, m in ((8, 'nested8'), (32, 'nested32')):
                res = torch.empty((n, 15), dtype=torch.int32, device='cuda')
                for b in range(0, n, 2048):
                    pp = P32[b:b + 2048, :npar]; cv = padt[pp].reshape(len(pp), npar * 16, D); ci = gidt[pp].reshape(len(pp), npar * 16)
                    s = torch.bmm(cv, x[b:b + 2048, :, None])[:, :, 0]; s[ci < 0] = -9; i = torch.topk(s, 15, dim=1).indices; res[b:b + 2048] = torch.gather(ci, 1, i).int()
                out[m][r] = res.cpu().numpy()
            print('sample search', c + len(r), round(time.monotonic() - t0), 's', flush=True)
    finally:
        g.release()
    for mm in out.values():
        mm.flush()
    (OUT / 'sample-search.json').write_text(json.dumps(dict(rows=SAMPLE, tier='T1 4M', seconds=time.monotonic() - t0), indent=1))


def _gather(R, r):
    """Rows r (sorted d2 ids) read in runs of the 1M-row blocks they fall in."""
    out = np.empty((len(r), D), np.float32); blk = r >> 20; cut = np.r_[0, np.flatnonzero(np.diff(blk)) + 1, len(r)]
    for u, v in zip(cut[:-1], cut[1:]):
        a = int(blk[u]) << 20; x = R.read(a, min(a + (1 << 20), N)); out[u:v] = x[r[u:v] - a]
    return out


def sample_place(procs=12):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import t1
    W = h3.world('nested'); keep = np.zeros(N, bool); keep[t1.tiers()[:SAMPLE]] = True; blocks = np.unique(np.flatnonzero(keep) // 262144)
    for m in ('nested8', 'nested32'):
        done = OUT / f'sample-place-{m}.json'
        if done.exists():
            continue
        t1._P.update(keep=keep, ids=np.load(OUT / f'sample-top15-{m}.i32.npy', mmap_mode='r'), rows=h3.rows(), W=W, D=h3.unit(vectors(m)), tree=cKDTree(np.unique(W, axis=0)))
        lay = np.lib.format.open_memmap(OUT / f'sample-layer-{m}.f32.npy', mode='w+', dtype=np.float32, shape=(N, 3)); t = time.monotonic()
        with get_context('fork').Pool(int(procs)) as pool:
            for a, p, o in pool.imap_unordered(t1._place, [(int(b) * 262144, min(int(b) * 262144 + 262144, N)) for b in blocks]):
                k = keep[a:a + len(p)]; lay[a:a + len(p)][k] = p[k]
        lay.flush(); done.write_text(json.dumps(dict(map=m, wall_seconds=time.monotonic() - t, procs=int(procs)), indent=1)); print('sample place', m, round(time.monotonic() - t), 's', flush=True)


def sample_queries():
    from experiments.ruler_20261109 import e1 as E1, f5 as F5, c_layer as CL
    from experiments.ruler_20261109 import l1_lookup as L
    p = OUT / 'q-top32-exact-k18.npy'; Qv = F5.Q(); L.queries = lambda: Qv  # E1.place_all reads query vectors from L
    if not p.exists():
        os.environ['RULER_TOPK_DEVICE'] = 'cuda'; g = h3._lease('sample-q')
        try:
            np.save(p, CL.topk(lambda s: Qv[s], len(Qv), h3.unit(np.load(h3.CENT18)), k=32))
        finally:
            g.release()
    pad, gid = h3.padded_children(); Wn = h3.world('nested'); Cc = vectors('nested'); Pex = np.load(p)
    for npar in (8, 32):
        ci = gid[Pex[:, :npar]].reshape(len(Qv), -1); s = np.einsum('qd,qkd->qk', Qv, Cc[np.maximum(ci, 0)]); s[ci < 0] = -9; I = np.take_along_axis(ci, np.argsort(-s, axis=1, kind='stable')[:, :15], 1)
        np.save(OUT / f'query-exact-nested{npar}.npy', E1.place_all(I, Wn, Cc, True).astype(np.float32)); np.save(OUT / f'q-top15-exact-nested{npar}.npy', I)


def _t1_here():
    from experiments.ruler_20261109 import t1
    t1.OUT = OUT; (OUT / 'per-query').mkdir(exist_ok=True)
    for f in ('tiers-d2.u32.npy', 'd2-global.i64.npy', 'context', 'dev-inside-d2.npy', 'population-d2.u32.npy'):
        if not (OUT / f).exists():
            os.symlink(T1D / f, OUT / f)
    return t1


def sample_score():
    t1 = _t1_here(); rec = {}
    for m in ('nested8', 'nested32'):
        q = np.load(OUT / f'query-exact-{m}.npy'); lay = np.load(OUT / f'sample-layer-{m}.f32.npy', mmap_mode='r'); name = f'sample-exact-{m}'
        old = t1.map_coords; t1.map_coords = lambda nm, q=q, lay=lay, name=name, old=old: (q, lay) if nm == name else old(nm)
        t1.score(name, SAMPLE); z = np.load(OUT / 'per-query' / name / f'{SAMPLE}.npz'); rec[m] = {k: float(np.nanmean(z[k])) * 100 for k in KEYS}
    gap = {k: rec['nested32'][k] - rec['nested8'][k] for k in KEYS}; npar = 32 if max(gap.values()) > 1.0 else 8
    (OUT / 'decide.json').write_text(json.dumps(dict(tier=SAMPLE, scores=rec, nested32_minus_nested8=gap, npar=npar, rule='32 only if nested8 is more than 1 point behind nested32 on any score'), indent=1))
    print('decide', npar, gap, flush=True)


def npar():
    return int(json.loads((OUT / 'decide.json').read_text())['npar'])


# ---------------------------------------------------------------- the full pass (flat22 and the chosen nested file)
def search():
    import torch
    from experiments.ruler_20261109 import t1
    if (OUT / 'search.json').exists():
        print('done'); return
    P_ = npar(); nm = f'nested{P_}'; maps = ('flat22', nm)
    P = np.load(T1D / 'population-d2.u32.npy').astype(np.int64); keep = np.zeros(N, bool); keep[P] = True; R = h3.rows()
    mode = 'r+' if (OUT / 'top15-flat22.i32.npy').exists() else 'w+'
    out = {m: np.lib.format.open_memmap(OUT / f'top15-{m}.i32.npy', mode=mode, dtype=np.int32, shape=(N, 15)) for m in maps}
    par = np.lib.format.open_memmap(OUT / f'top{P_}-k18.i32.npy', mode=mode, dtype=np.int32, shape=(N, P_))
    prog = OUT / 'search-progress.json'; start = json.loads(prog.read_text())['next'] if prog.exists() and mode == 'r+' else 0
    V22 = vectors('flat22'); V18 = h3.unit(np.load(h3.CENT18)); pad, gid = h3.padded_children(); CH = 1 << 20
    tasks = [(a, min(a + CH, N)) for a in range(start, N, CH)]; g = h3._lease('search'); t0 = time.monotonic(); cs = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; V22t = torch.from_numpy(V22).cuda(); del V22; V18t = torch.from_numpy(V18).cuda(); padt = torch.from_numpy(pad).cuda(); gidt = torch.from_numpy(gid).cuda(); del pad
        for a, xh in t1._prefetch(R, tasks):
            tc = time.monotonic(); b = a + len(xh); sel = np.flatnonzero(keep[a:b])
            if not len(sel):
                continue
            x = torch.from_numpy(xh[sel]).cuda(); x /= x.norm(dim=1, keepdim=True); n = len(x)
            res = {m: torch.empty((n, 15), dtype=torch.int32, device='cuda') for m in maps}; PP = torch.empty((n, P_), dtype=torch.int64, device='cuda')
            for r in range(0, n, 256):  # 256 x 4.2M x 4 B = 4.3 GB
                res['flat22'][r:r + 256] = torch.topk(x[r:r + 256] @ V22t.T, 15, dim=1).indices.int()
            for r in range(0, n, 4096):
                PP[r:r + 4096] = torch.topk(x[r:r + 4096] @ V18t.T, P_, dim=1).indices
            for r in range(0, n, 2048):
                pp = PP[r:r + 2048]; cv = padt[pp].reshape(len(pp), P_ * 16, D); ci = gidt[pp].reshape(len(pp), P_ * 16)
                s = torch.bmm(cv, x[r:r + 2048, :, None])[:, :, 0]; s[ci < 0] = -9; i = torch.topk(s, 15, dim=1).indices; res[nm][r:r + 2048] = torch.gather(ci, 1, i).int()
            for m in maps:
                v = np.full((b - a, 15), -1, np.int32); v[sel] = res[m].cpu().numpy(); out[m][a:b] = v
            v = np.full((b - a, P_), -1, np.int32); v[sel] = PP.int().cpu().numpy(); par[a:b] = v
            torch.cuda.synchronize(); cs.append(time.monotonic() - tc)
            if len(cs) % 5 == 0 or len(cs) <= 3:
                for mm in list(out.values()) + [par]:
                    mm.flush()
                prog.write_text(json.dumps(dict(next=b))); el = time.monotonic() - t0
                print('i2 search', b, f'{el:.0f}s', f'chunk {cs[-1]:.1f}s', f'forecast {el / (b - start) * (N - start) / 3600:.2f} h', flush=True)
    finally:
        g.release()
    for mm in list(out.values()) + [par]:
        mm.flush()
    prog.write_text(json.dumps(dict(next=N))); (OUT / 'search.json').write_text(json.dumps(dict(wall_seconds=time.monotonic() - t0, npar=P_, precision='float32 (allow_tf32=False)', chunk_median=float(np.median(cs))), indent=1))


def place(m, procs=12):
    h3.place(m, procs)


def queries():
    """flat22: exact and d50 (T1's pq32 codebook, shortlist 50, float16 rerank); nested: exact parents / client parents (T1's 2^18 d50)."""
    import faiss
    from experiments.ruler_20261109 import e1 as E1, f1 as F1, f5 as F5, c_layer as CL
    from experiments.ruler_20261109 import l1_lookup as L
    Qv = F5.Q(); L.queries = lambda: Qv; os.environ['RULER_TOPK_DEVICE'] = 'cuda'; rec = {}; P_ = npar()
    V22 = vectors('flat22'); ix = faiss.read_index(str(T1D / 'pq32.faiss'))
    if not (OUT / 'q-top50-pq32-flat22.npy').exists():
        g = h3._lease('queries')
        try:
            np.save(OUT / 'q-top15-exact-flat22.npy', CL.topk(lambda s: Qv[s], len(Qv), V22, k=15))
            np.save(OUT / 'q-top50-pq32-flat22.npy', CL.topk(lambda s: Qv[s], len(Qv), ix.sa_decode(ix.sa_encode(V22)).astype(np.float32), k=50))
        finally:
            g.release()
    W = h3.world('flat22'); Vx = F1.f16(V22); ex = np.load(OUT / 'q-top15-exact-flat22.npy'); Iq = F1.rerank(np.load(OUT / 'q-top50-pq32-flat22.npy'), lambda s: Qv[s], Vx, len(Qv))
    np.save(OUT / 'query-exact-flat22.npy', E1.place_all(ex, W, V22, True).astype(np.float32)); np.save(OUT / 'query-d50-flat22.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))
    rec['flat22'] = dict(top15_overlap_d50_exact=float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15))
    pad, gid = h3.padded_children(); Wn = h3.world('nested'); Cc = vectors('nested'); Ccx = F1.f16(Cc); V18x = F1.f16(h3.unit(np.load(h3.CENT18)))
    S50 = np.load(T1D / 'q-top50-pq32-k18.npy'); sim = np.einsum('bd,bkd->bk', Qv, V18x[S50]); short = np.take_along_axis(S50, np.argsort(-sim, axis=1, kind='stable'), 1)
    Pex = np.load(OUT / 'q-top32-exact-k18.npy')
    for tag, parents, Cv in (('exact', Pex[:, :P_], Cc), ('client', short[:, :P_], Ccx)):
        ci = gid[parents].reshape(len(Qv), -1); s = np.einsum('qd,qkd->qk', Qv, Cv[np.maximum(ci, 0)]); s[ci < 0] = -9; I = np.take_along_axis(ci, np.argsort(-s, axis=1, kind='stable')[:, :15], 1)
        np.save(OUT / f'query-{tag}-nested{P_}.npy', E1.place_all(I, Wn, Cv, True).astype(np.float32)); np.save(OUT / f'q-top15-{tag}-nested{P_}.npy', I)
    a, b = np.load(OUT / f'q-top15-exact-nested{P_}.npy'), np.load(OUT / f'q-top15-client-nested{P_}.npy')
    rec[f'nested{P_}'] = dict(top15_overlap_client_exact=float(np.mean([len(set(x) & set(y)) for x, y in zip(a, b)]) / 15))
    (OUT / 'queries.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def score(m):
    t1 = _t1_here(); x, mm = m.split('-'); q = np.load(OUT / f'query-{x}-{mm}.npy'); lay = np.load(OUT / f'layer-{mm}.f32.npy', mmap_mode='r')
    old = t1.map_coords; t1.map_coords = lambda name: (q, lay) if name == m else old(name)
    for n_ in SCORE_TIERS:
        t1.score(m, n_)


def occupancy():
    from experiments.ruler_20261109 import t1
    P = np.load(T1D / 'population-d2.u32.npy'); sub = np.sort(np.random.default_rng(3).choice(P, 20000000, replace=False)); rec = {}
    for mm in ('flat22', f'nested{npar()}'):
        Y = np.load(OUT / f'layer-{mm}.f32.npy', mmap_mode='r'); rec[mm] = t1.grid_occupancy(np.asarray(Y[sub], np.float64)); print(mm, rec[mm], flush=True)
    (OUT / 'occupancy.json').write_text(json.dumps(rec, indent=1))


def client():
    import faiss
    ix = faiss.read_index(str(T1D / 'pq32.faiss')); K22 = 1 << 22; cnt = np.diff(np.load(OUT / 'nested' / 'offsets.npy')); P_ = npar()
    rec = dict(flat22=dict(codes_bytes=int(K22 * 32), positions_bytes=int(K22 * 12), codebook_bytes=int(ix.pq.centroids.size() * 4), per_query_fetch_bytes=50 * D * 2))
    rec['flat22']['client_file_bytes'] = rec['flat22']['codes_bytes'] + rec['flat22']['positions_bytes'] + rec['flat22']['codebook_bytes']
    t18 = json.loads((T1D / 'client.json').read_text())['18']
    rec[f'nested{P_}'] = dict(client_file_bytes=t18['client_file_bytes'], parent_fetch_bytes=50 * D * 2, mean_children_fetched=float(np.mean(cnt) * P_),
                              children_fetch_bytes_float16_and_positions=float(np.mean(cnt) * P_ * (D * 2 + 12)), children_fetch_bytes_pq32_and_positions=float(np.mean(cnt) * P_ * (32 + 12)))
    (OUT / 'client.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
