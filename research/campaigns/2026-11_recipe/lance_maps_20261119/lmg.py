"""GPU steps of the Lance maps plan (run in the ruler's pinned October env through run.sh oct; torch, lease, 26 GiB cap).

  truth1 monet                 MONET dev queries' true top-1% cosine threshold (65,536-bin histogram on [-1,1], own row
                               excluded; L2's rule), OUT/truth/monet-thr1.npy. Wikipedia uses L2's true-thr1.npy.
  near <space> <idx> [code]    every row's 15 nearest partition centroids of index <idx> (squared L2 between the unit
                               vector and the centroid, Lance's assignment rule for cosine); `code` uses the row's PQ
                               decode (centroid + codebook) instead of its vector. uint16 ids. Queries too (wiki).
  score <space> <map,map,...>  wider score at 15 / 100 / 400 / 2,000 / 10,000, share at 0.1% and 1%, B15, per query;
                               OUT/maps/<space>/<map>/score.npz + score.json. One vector pass for the 1% share of all maps.

A map directory holds either layer.f32.npy (row positions, our row order) or i0.json (positions = top[assign]), and, for
Wikipedia (queries outside the table), query.f32.npy. MONET queries are rows: their positions are their rows', and their
own row is excluded from map neighbors and from the true sets (M1's rule).
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, KS, NQ, WIKI, MONET, Cost, log, sd, space, unit, gpu_ledger, lease  # noqa: E402

CH = 1 << 20


def vec_chunks(sp, n=None):
    n = n or sp.n
    for a in range(0, n, CH):
        b = min(n, a + CH); yield a, sp.take(np.arange(a, b))


def thr1_of(s):
    return np.load(WIKI / 'true-thr1.npy') if s == 'wiki' else np.load(OUT / 'truth' / f'{s}-thr1.npy')


def truthx(s):
    """Exact truth for a space with outside queries (LAION): each query's true top 0.1% (ids by descending cosine) and its
    top-1% threshold (65,536-bin histogram, L2's rule); one float32 GPU pass."""
    import torch
    p = OUT / 'truth' / f'{s}-top.i32.npy'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        print('done'); return
    sp = space(s); n = sp.n; ntop = n // 1000; Qt = torch.from_numpy(sp.queries()).cuda(); NB = 1 << 16; c = Cost(f'truthx-{s}')
    g = lease(f'truthx-{s}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        tv = torch.full((NQ, ntop), -9.0, device='cuda'); ti = torch.zeros((NQ, ntop), dtype=torch.int32, device='cuda'); hist = torch.zeros((NQ, NB), dtype=torch.int64, device='cuda')
        for a, x in vec_chunks(sp):
            xt = torch.from_numpy(unit(x)).cuda(); ids = torch.arange(a, a + len(xt), device='cuda', dtype=torch.int32)
            for q0 in range(0, NQ, 256):
                sm = Qt[q0:q0 + 256] @ xt.T; b = ((sm.clamp(-1, 1) + 1) / 2 * (NB - 1)).long(); hist[q0:q0 + 256].scatter_add_(1, b, torch.ones_like(b))
                v, i = torch.topk(torch.cat([tv[q0:q0 + 256], sm], 1), ntop, dim=1); del sm, b
                old = torch.gather(ti[q0:q0 + 256], 1, i.clamp(max=ntop - 1)); new = ids[(i - ntop).clamp(min=0)]
                ti[q0:q0 + 256] = torch.where(i < ntop, old, new); tv[q0:q0 + 256] = v
            if (a // CH) % 8 == 0:
                log('truthx', s, a, n, round(time.monotonic() - t0), 's')
        cum = torch.cumsum(hist.flip(1), 1); bb = torch.argmax((cum >= n // 100).int(), 1); thr = 2 * (NB - 1 - bb).float() / (NB - 1) - 1
        np.save(OUT / 'truth' / f'{s}-thr1.npy', thr.cpu().numpy()); np.save(p, ti.cpu().numpy()); sec = time.monotonic() - t0
    finally:
        g.release()
    gold = sp.gold(); T = np.load(p, mmap_mode='r'); agree = float(np.mean([len(set(gold[i, :100]) & set(np.asarray(T[i, :100]))) / 100 for i in range(NQ)]))
    gpu_ledger(f'truthx-{s}', sec, 'one vector pass'); log('truthx', c.done(gpu_s=sec, gold_top100_agreement=agree))


def truth1(s):
    import torch
    assert s == 'monet'; p = OUT / 'truth' / 'monet-thr1.npy'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        print('done'); return
    sp = space(s); n = sp.n; qpos = sp.query_rows(); Qt = torch.from_numpy(sp.queries()).cuda(); NB = 1 << 16; c = Cost('truth1-monet')
    g = lease('truth1-monet'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; hist = torch.zeros((NQ, NB), dtype=torch.int64, device='cuda'); qp = torch.from_numpy(qpos).cuda()
        for a, x in vec_chunks(sp):
            xt = torch.from_numpy(unit(x)).cuda()
            for q0 in range(0, NQ, 256):
                sm = Qt[q0:q0 + 256] @ xt.T; me = qp[q0:q0 + 256] - a; ok = (me >= 0) & (me < len(xt))
                if ok.any():
                    sm[torch.nonzero(ok)[:, 0], me[ok]] = -1.0          # own row to the bottom bin, removed below
                b = ((sm.clamp(-1, 1) + 1) / 2 * (NB - 1)).long(); hist[q0:q0 + 256].scatter_add_(1, b, torch.ones_like(b)); del sm, b
        hist[:, 0] -= 1; k1 = (n - 1) // 100; cum = torch.cumsum(hist.flip(1), 1); bb = torch.argmax((cum >= k1).int(), 1); thr = 2 * (NB - 1 - bb).float() / (NB - 1) - 1
        np.save(p, thr.cpu().numpy()); sec = time.monotonic() - t0
    finally:
        g.release()
    gpu_ledger('truth1-monet', sec, 'one vector pass'); log('truth1', c.done(gpu_s=sec))


# ---------------------------------------------------------------- nearest partition centroids
def idxdir(s, tag):
    return OUT / 'idx' / s / tag


def near(s, tag, mode='vec'):
    import torch
    d = idxdir(s, tag); p = d / f'near15-{mode}.u16.npy'
    if p.exists():
        print('done'); return
    sp = space(s); n = sp.n; C = np.load(d / 'centroids.f32.npy'); P = len(C); assert P <= 65536; c = Cost(f'near-{s}-{tag}-{mode}')
    if mode == 'code':
        A = np.load(d / 'assign.i32.npy'); pq = np.load(d / 'pq.u8.npy', mmap_mode='r'); cb = np.load(d / 'codebook.f32.npy'); M = cb.shape[0]
    g = lease(f'near-{s}-{tag}-{mode}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Ct = torch.from_numpy(C).cuda(); cn = (Ct ** 2).sum(1)
        out = np.lib.format.open_memmap(str(p) + '.part.npy', 'w+', np.uint16, (n, 15)); blk = max(1024, (1 << 29) // P)
        if mode == 'code':
            cbt = torch.from_numpy(cb).cuda(); At = torch.from_numpy(A).cuda(); ar = torch.arange(M, device='cuda')[None, :]
        agree = 0
        for a in range(0, n, CH):
            b = min(n, a + CH)
            if mode == 'vec':
                x = torch.from_numpy(unit(sp.take(np.arange(a, b)))).cuda()
            else:
                code = torch.from_numpy(np.asarray(pq[a:b]).astype(np.int64)).cuda(); x = Ct[At[a:b].long()] + cbt[ar, code].reshape(b - a, -1)
            res = []
            for c0 in range(0, len(x), blk):
                sc = 2 * x[c0:c0 + blk] @ Ct.T - cn[None]; res.append(torch.topk(sc, 15, dim=1).indices)
            I = torch.cat(res); out[a:b] = I.cpu().numpy().astype(np.uint16)
            if mode == 'vec':
                agree += int((I[:, 0] == torch.from_numpy(np.load(d / 'assign.i32.npy', mmap_mode='r')[a:b].astype(np.int64)).cuda()).sum())
            if (a // CH) % 8 == 0:
                log('near', s, tag, mode, a, n, round(time.monotonic() - t0), 's')
        out.flush(); del out
        if sp.query_rows() is None:
            Q = torch.from_numpy(sp.queries()).cuda(); np.save(d / 'near15-query.u16.npy', torch.topk(2 * Q @ Ct.T - cn[None], 15, dim=1).indices.cpu().numpy().astype(np.uint16))
        sec = time.monotonic() - t0
    finally:
        g.release()
    os.replace(str(p) + '.part.npy', p); gpu_ledger(f'near-{s}-{tag}-{mode}', sec, 'one vector pass' if mode == 'vec' else 'PQ codes only')
    rec = c.done(gpu_s=sec, passes=1 if mode == 'vec' else 0, nearest_is_lance_partition=(agree / n if mode == 'vec' else None))
    (d / f'near15-{mode}.json').write_text(json.dumps(rec, indent=1)); log('near', rec)


# ---------------------------------------------------------------- scores
def mapdir(s, m):
    return OUT / 'maps' / s / m


def positions(s, m):
    d = mapdir(s, m)
    if (d / 'layer.f32.npy').exists():
        R = np.load(d / 'layer.f32.npy')
    elif (d / 'layer.path').exists():
        R = np.asarray(np.load((d / 'layer.path').read_text().strip(), mmap_mode='r'), np.float32)
    else:
        j = json.loads((d / 'i0.json').read_text()); R = np.load(j['top']).astype(np.float32)[np.load(j['assign'])]
    sp = space(s); assert R.shape == (sp.n, 3) and np.isfinite(R).all(), (m, R.shape)
    if sp.query_rows() is None:
        Q = np.load(d / 'query.f32.npy').astype(np.float32)
    else:
        Q = R[sp.query_rows()]
    assert Q.shape == (NQ, 3) and np.isfinite(Q).all(); return np.ascontiguousarray(R, np.float32), np.ascontiguousarray(Q, np.float32)


def score(s, maps):
    import torch
    maps = [m for m in maps.split(',') if not (mapdir(s, m) / 'score.json').exists()]
    if not maps:
        print('done'); return
    sp = space(s); n = sp.n; K = n // 1000 if s == 'wiki' else (n - 0) // 1000; K1 = n // 100; true = sp.truth(); thr1 = thr1_of(s); qrows = sp.query_rows()
    assert true.shape[0] == NQ and true.shape[1] >= K, (true.shape, K)
    c = Cost(f'score-{s}-{len(maps)}'); g = lease(f'score-{s}'); t0 = time.monotonic(); res = {}
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; qr = torch.from_numpy(qrows).cuda() if qrows is not None else None
        for m in maps:
            R, Q = positions(s, m); Rt = torch.from_numpy(R).cuda(); Qt = torch.from_numpy(Q).cuda()
            wide = np.zeros((NQ, len(KS)), np.float32); r01 = np.zeros(NQ, np.float32); b15 = np.zeros(NQ, np.float32); mthr = np.zeros(NQ, np.float32); top15 = np.zeros((NQ, 15), np.int32); B = 8
            for q0 in range(0, NQ, B):
                d = ((Qt[q0:q0 + B, None, :] - Rt[None]) ** 2).sum(-1)
                if qr is not None:
                    d[torch.arange(len(d), device='cuda'), qr[q0:q0 + B]] = float('inf')
                v, i = torch.topk(d, K, dim=1, largest=False); mthr[q0:q0 + B] = torch.kthvalue(d, K1, dim=1).values.cpu().numpy(); del d
                tb = torch.from_numpy(np.asarray(true[q0:q0 + B, :K])).cuda()
                for j in range(len(i)):
                    hit = torch.isin(i[j], tb[j]); cs = torch.cumsum(hit.float(), 0)
                    wide[q0 + j] = [float(cs[k - 1]) / k for k in KS]; r01[q0 + j] = float(cs[-1]) / K; b15[q0 + j] = float(torch.isin(i[j, :15], tb[j, :15]).float().mean())
                top15[q0:q0 + B] = i[:, :15].cpu().numpy()
            res[m] = dict(wide=wide, r01=r01, b15=b15, mthr=mthr, top15=top15); del Rt, Qt; torch.cuda.empty_cache()
            log('score map', s, m, round(time.monotonic() - t0), 's', [round(100 * float(wide[:, i].mean()), 2) for i in range(len(KS))])
        # share at 1%: one pass over the vectors for every map
        Rs = {}; Qs = {}
        for m in maps:
            R, Q = positions(s, m); Rs[m] = torch.from_numpy(R).cuda(); Qs[m] = torch.from_numpy(Q).cuda()
        Mt = {m: torch.from_numpy(res[m]['mthr']).cuda() for m in maps}; T1 = torch.from_numpy(thr1.astype(np.float32)).cuda(); Qv = torch.from_numpy(sp.queries()).cuda()
        both = {m: torch.zeros(NQ, dtype=torch.int64, device='cuda') for m in maps}; tc = torch.zeros(NQ, dtype=torch.int64, device='cuda')
        for a, x in vec_chunks(sp):
            xt = torch.from_numpy(unit(x)).cuda()
            for c0 in range(0, len(xt), 131072):
                tm = (Qv @ xt[c0:c0 + 131072].T) >= T1[:, None]
                if qr is not None:
                    me = qr - (a + c0); ok = (me >= 0) & (me < tm.shape[1])
                    if ok.any():
                        tm[torch.nonzero(ok)[:, 0], me[ok]] = False
                tc += tm.sum(1)
                for m in maps:
                    r = Rs[m][a + c0:a + c0 + tm.shape[1]]; q = Qs[m]
                    dd = (q[:, None, 0] - r[None, :, 0]) ** 2 + (q[:, None, 1] - r[None, :, 1]) ** 2 + (q[:, None, 2] - r[None, :, 2]) ** 2
                    both[m] += (tm & (dd <= Mt[m][:, None])).sum(1); del dd
                del tm
        tcn = tc.cpu().numpy()
        for m in maps:
            res[m]['r1'] = (both[m].cpu().numpy() / np.maximum(tcn, 1)).astype(np.float32)
        del Rs, Qs; torch.cuda.empty_cache(); sec = time.monotonic() - t0
    finally:
        g.release()
    gpu_ledger(f'score-{s}', sec, f'{len(maps)} maps: ' + ','.join(maps)); cost = c.done(gpu_s=sec, maps=maps)
    for m in maps:
        z = res[m]; np.savez(mapdir(s, m) / 'score.npz', **z, true1_count=tcn)
        rec = dict(space=s, map=m, queries=NQ, **{f'wide{k}': round(100 * float(z['wide'][:, i].mean()), 2) for i, k in enumerate(KS)},
                   R01=round(100 * float(z['r01'].mean()), 2), R1=round(100 * float(z['r1'].mean()), 2), B15=round(100 * float(z['b15'].mean()), 2), gpu_s_shared=sec, cost=cost)
        (mapdir(s, m) / 'score.json').write_text(json.dumps(rec, indent=1)); log('score', json.dumps({k: rec[k] for k in rec if k != 'cost'}))


def scoresub(s, m, subset):
    """Wider score, share at 0.1% and B15 restricted to a row subset ('A' = growth half A / old rows, 'B' = new rows):
    map neighbors among subset rows only; truth = the query's full true top 0.1% filtered to the subset, its first
    n_sub/1000 rows (the filtered list is about that long; shorter for some queries, then all of it)."""
    import torch
    from common import halves
    p = mapdir(s, m) / f'score-{subset}.json'
    if p.exists():
        print('done'); return
    sp = space(s); A, B = halves(sp.n); S = A if subset == 'A' else B; n = len(S); K = n // 1000; pos = np.full(sp.n, -1, np.int64); pos[S] = np.arange(n)
    true = sp.truth(); R, Q = positions(s, m); R = R[S]; qr = sp.query_rows(); qs = pos[qr] if qr is not None else None
    g = lease(f'scoresub-{s}'); t0 = time.monotonic()
    try:
        Rt = torch.from_numpy(np.ascontiguousarray(R)).cuda(); Qt = torch.from_numpy(Q).cuda(); wide = np.zeros((NQ, len(KS)), np.float32); r01 = np.zeros(NQ, np.float32); b15 = np.zeros(NQ, np.float32); kq = np.zeros(NQ, np.int32)
        for q0 in range(0, NQ, 8):
            d = ((Qt[q0:q0 + 8, None, :] - Rt[None]) ** 2).sum(-1)
            if qs is not None:
                for j in range(len(d)):
                    if qs[q0 + j] >= 0:
                        d[j, int(qs[q0 + j])] = float('inf')
            v, i = torch.topk(d, max(K, max(KS)), dim=1, largest=False); del d
            for j in range(len(i)):
                t = pos[np.asarray(true[q0 + j])]; t = t[t >= 0][:K]; kq[q0 + j] = len(t); tb = torch.from_numpy(t).cuda()
                hit = torch.isin(i[j], tb); cs = torch.cumsum(hit.float(), 0); wide[q0 + j] = [float(cs[k - 1]) / k for k in KS]; r01[q0 + j] = float(cs[K - 1]) / len(t)
                b15[q0 + j] = float(torch.isin(i[j, :15], tb[:15]).float().mean())
        sec = time.monotonic() - t0
    finally:
        g.release()
    gpu_ledger(f'scoresub-{s}-{m}-{subset}', sec); np.savez(mapdir(s, m) / f'score-{subset}.npz', wide=wide, r01=r01, b15=b15, kq=kq)
    rec = dict(space=s, map=m, subset=subset, rows=n, K=K, truth_rows_median=float(np.median(kq)), truth_short_share=float((kq < K).mean()),
               **{f'wide{k}': round(100 * float(wide[:, i].mean()), 2) for i, k in enumerate(KS)}, R01=round(100 * float(r01.mean()), 2), B15=round(100 * float(b15.mean()), 2))
    p.write_text(json.dumps(rec, indent=1)); log('scoresub', json.dumps(rec))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
