"""Map measure at 32,768 (P1's arm I1 with each trainer's centroids as the top level; seed 0 everywhere).

  umap <space> <tag> <seed>  cuML env, GPU: cuML UMAP 3D of the unit centroids (15 neighbors, min_dist 0.1, cosine,
                          spectral init, random_state = seed; seeds 0, 1, 2)                                 -> cents/.../top-umap-s0.npy
  place <space> <tag> <seed>  oct env, CPU: every row placed by micro_source10 (ruler t3.place_all, RULER_THREADS processes,
                          one BLAS thread each) among its 15 nearest unit centroids (evalg near); Wikipedia queries
                          (outside the table) by the same rule from their vectors      -> maps/<space>/<tag>.u<seed>/layer.f32.npy
  score <space> <tag,...> emeans env, GPU: the Lance run's wider score (lance_maps lmg.score, copied): 15 / 100 / 400 /
                          2,000 / 10,000, share at 0.1% and 1%, B15, on the 4,096 development queries and their truth
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ct import OUT, LM, WIKI, Cost, log, space, unit, lease, gpu_ledger, sd  # noqa: E402

K = 32768; KS = (15, 100, 400, 2000, 10000); NQ = 4096


def cd(s, tag):
    return OUT / 'cents' / s / f'k{K}' / f'{tag}.s0'


def umap(s, tag, seed=0):
    seed = int(seed)
    from cuml.manifold import UMAP
    p = cd(s, tag) / f'top-umap-s{seed}.npy'
    if p.exists():
        print('done'); return
    C = unit(np.load(cd(s, tag) / 'centroids.f32.npy')); c = Cost(f'umap-{s}-{tag}')
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from experiments.ruler_20261109.j_umap import lease as Lz
    g = Lz(f'trainers-umap-{s}-{tag}'); t = time.monotonic()
    try:
        Y = UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', random_state=seed, init='spectral').fit_transform(C)
    finally:
        g.release()
    sec = time.monotonic() - t; Y = np.asarray(Y, np.float64); assert Y.shape == (len(C), 3) and np.isfinite(Y).all(); np.save(p, Y)
    gpu_ledger(f'umap-{s}-{tag}-s{seed}', sec, f'{len(C)} centroids'); c.done(gpu_s=sec)


class _I32:
    def __init__(self, I):
        self.I = I

    def __len__(self):
        return len(self.I)

    def __getitem__(self, k):
        return np.asarray(self.I[k]).astype(np.int32)


def place(s, tag, seed=0):
    from experiments.ruler_20261109 import t3
    seed = int(seed); out = sd('maps', s, f'{tag}.u{seed}')
    if (out / 'place.json').exists():
        print('done'); return
    d = cd(s, tag); sp = space(s); W = np.load(d / f'top-umap-s{seed}.npy').astype(np.float64); C = unit(np.load(d / 'centroids.f32.npy')); c = Cost(f'place-{s}-{tag}')
    if (out / 'layer.f32.npy').exists() and (sp.query_rows() is not None or (out / 'query.f32.npy').exists()):
        (out / 'place.json').write_text(json.dumps(dict(space=s, tag=tag, umap_seed=seed, note='placed in an earlier step whose record failed to write (fixed); cost not recorded'), indent=1)); return
    I = np.load(d / 'near15.u16.npy', mmap_mode='r'); assert I.shape == (sp.n, 15)
    R = t3.place_all(_I32(I), lambda r: unit(sp.take(np.arange(int(r[0]), int(r[-1]) + 1))), W, C, {}); assert R.shape == (sp.n, 3) and np.isfinite(R).all()
    np.save(out / 'layer.f32.npy', R.astype(np.float32))
    if sp.query_rows() is None:
        Q = sp.queries(); q = t3.place_all(np.load(d / 'near15-query.u16.npy').astype(np.int32), lambda r: Q[r], W, C, {}); np.save(out / 'query.f32.npy', q.astype(np.float32))
    (out / 'place.json').write_text(json.dumps(dict(space=s, tag=tag, arm='I1 (P1): rows among their 15 nearest unit centroids, micro_source10', umap_seed=seed, cost={x: v for x, v in c.done(passes=1).items() if x != 'tag'}), indent=1))
    log('place', s, tag, seed)


def positions(s, tag):
    d = OUT / 'maps' / s / tag; R = np.load(d / 'layer.f32.npy'); sp = space(s); assert R.shape == (sp.n, 3) and np.isfinite(R).all()
    Q = np.load(d / 'query.f32.npy').astype(np.float32) if sp.query_rows() is None else R[sp.query_rows()]
    assert Q.shape == (NQ, 3) and np.isfinite(Q).all(); return np.ascontiguousarray(R, np.float32), np.ascontiguousarray(Q, np.float32)


def thr1_of(s):
    return np.load(WIKI / 'true-thr1.npy') if s == 'wiki' else np.load(LM / 'truth' / f'{s}-thr1.npy')


def score(s, tags):
    """lance_maps_20261119 lmg.score, copied unchanged in substance (map dirs here)."""
    import torch
    from ct import chunks
    maps = [m for m in tags.split(',') if not (OUT / 'maps' / s / m / 'score.json').exists()]
    if not maps:
        print('done'); return
    sp = space(s); n = sp.n; Kt = n // 1000; K1 = n // 100; true = sp.truth(); thr1 = thr1_of(s); qrows = sp.query_rows(); assert true.shape[0] == NQ and true.shape[1] >= Kt
    c = Cost(f'score-{s}-{len(maps)}'); g = lease(f'score-{s}'); t0 = time.monotonic(); res = {}
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; qr = torch.from_numpy(qrows).cuda() if qrows is not None else None
        for m in maps:
            R, Q = positions(s, m); Rt = torch.from_numpy(R).cuda(); Qt = torch.from_numpy(Q).cuda()
            wide = np.zeros((NQ, len(KS)), np.float32); r01 = np.zeros(NQ, np.float32); b15 = np.zeros(NQ, np.float32); mthr = np.zeros(NQ, np.float32); B = 8
            for q0 in range(0, NQ, B):
                d = ((Qt[q0:q0 + B, None, :] - Rt[None]) ** 2).sum(-1)
                if qr is not None:
                    d[torch.arange(len(d), device='cuda'), qr[q0:q0 + B]] = float('inf')
                v, i = torch.topk(d, Kt, dim=1, largest=False); mthr[q0:q0 + B] = torch.kthvalue(d, K1, dim=1).values.cpu().numpy(); del d
                tb = torch.from_numpy(np.asarray(true[q0:q0 + B, :Kt])).cuda()
                for j in range(len(i)):
                    hit = torch.isin(i[j], tb[j]); cs = torch.cumsum(hit.float(), 0)
                    wide[q0 + j] = [float(cs[k - 1]) / k for k in KS]; r01[q0 + j] = float(cs[-1]) / Kt; b15[q0 + j] = float(torch.isin(i[j, :15], tb[j, :15]).float().mean())
            res[m] = dict(wide=wide, r01=r01, b15=b15, mthr=mthr); del Rt, Qt; torch.cuda.empty_cache()
            log('score map', s, m, round(time.monotonic() - t0), 's', [round(100 * float(wide[:, i].mean()), 2) for i in range(len(KS))])
        Rs = {}; Qs = {}
        for m in maps:
            R, Q = positions(s, m); Rs[m] = torch.from_numpy(R).cuda(); Qs[m] = torch.from_numpy(Q).cuda()
        Mt = {m: torch.from_numpy(res[m]['mthr']).cuda() for m in maps}; T1 = torch.from_numpy(thr1.astype(np.float32)).cuda(); Qv = torch.from_numpy(sp.queries()).cuda()
        both = {m: torch.zeros(NQ, dtype=torch.int64, device='cuda') for m in maps}; tc = torch.zeros(NQ, dtype=torch.int64, device='cuda')
        for a, x in chunks(sp, np.arange(n)):
            xt = torch.from_numpy(x).cuda()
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
        z = res[m]; np.savez(OUT / 'maps' / s / m / 'score.npz', **z, true1_count=tcn)
        rec = dict(space=s, map=m, queries=NQ, **{f'wide{k}': round(100 * float(z['wide'][:, i].mean()), 2) for i, k in enumerate(KS)},
                   R01=round(100 * float(z['r01'].mean()), 2), R1=round(100 * float(z['r1'].mean()), 2), B15=round(100 * float(z['b15'].mean()), 2), gpu_s_shared=sec, cost=cost)
        (OUT / 'maps' / s / m / 'score.json').write_text(json.dumps(rec, indent=1)); log('score', json.dumps({k: rec[k] for k in rec if k != 'cost'}))


def shrink(s, tags):
    """after scoring: keep each layer (and query positions) as float16 for disk; the score was taken on float32"""
    for m in tags.split(','):
        d = OUT / 'maps' / s / m
        if (d / 'score.json').exists() and (d / 'layer.f32.npy').exists():
            np.save(d / 'layer.f16.npy', np.load(d / 'layer.f32.npy').astype(np.float16)); os.remove(d / 'layer.f32.npy'); log('shrink', s, m)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
