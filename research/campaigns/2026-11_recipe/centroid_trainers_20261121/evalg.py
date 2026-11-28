"""GPU measures (ruler emeans env: torch; lease, fail-closed wait, 26 GiB cap). Exact float32 (TF32 off). Amended measures
2 to 4 (review items 3 and 6).

  pass1 <space> [k]   every centroid set under OUT/cents/<space>/ (sweep points included) without eval2.json:
     quantization error on the 1M held-out rows, both ways: mean cosine to the nearest unit-normalized centroid, and the
       mean squared Euclidean distance to the nearest centroid as returned (Lance's L2 rule, unit rows)
     partition recall with no quantizer, on all 4,096 development queries: the share of a query's true 10 nearest whose
       partition is among the query's nprobes nearest centroids, for the unit and the as-returned (L2 rule) partitions
       (per-query arrays saved)
     balance on every row (non-sweep sets; every seed below 65,536, seed 0 at 65,536 and 262,144): sizes under the unit assignment
       and under the as-returned L2 assignment -> largest, empty, Gini for both
     for the sets listed in OUT/search-sets.txt ("space k tag", seed 0): part-asis.i32.npy (Lance-rule partition of every
       row), and for unit returners the member means under that assignment -> centroids-mean.f32.npy
  pass2 <space> [k]   for the rescaled sets: part-mean.i32.npy, balance and partition recall of the mean centroids
  near <space> <k> <tag,tag>   15 nearest unit centroids of every row (uint16) and of the outside queries (map arm)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ct import OUT, Cost, log, space, heldout, chunks, unit, lease, gpu_ledger  # noqa: E402

NPROBES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def is_sweep(tag):
    return any(p.startswith(('e', 'r')) and p[1:].replace('.', '').isdigit() for p in tag.split('-')[1:])


def search_sets():
    p = OUT / 'search-sets.txt'
    return {tuple(l.split()[:3]) for l in p.read_text().splitlines() if l.strip() and not l.startswith('#')} if p.exists() else set()


def sets(s, need, k=None):
    out = []
    for d in sorted((OUT / 'cents' / s).glob('k*/*.s*')):
        if '.invalid' in d.name or not (d / 'centroids.f32.npy').exists() or not need(d):
            continue
        kk = int(d.parent.name[1:]); tag, seed = d.name.rsplit('.s', 1)
        if not seed.isdigit():          # set-aside directories (.invalid*, .f16)
            continue
        if k is None or kk == int(k):
            out.append(dict(dir=d, k=kk, tag=tag, seed=int(seed)))
    return out


def gini(sz):
    x = np.sort(sz.astype(np.float64)); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def bal(sz):
    return dict(largest=int(sz.max()), largest_over_mean=float(sz.max() / sz.mean()), empty=int((sz == 0).sum()), gini=gini(sz), p99_over_mean=float(np.quantile(sz, .99) / sz.mean()))


def block_for(k):
    return max(256, min(65536, (1 << 29) // k))


def truth_rows(sp):
    T = np.asarray(sp.truth()[:, :10]).astype(np.int64); u, inv = np.unique(T.ravel(), return_inverse=True)
    return sp.queries(), u, inv.reshape(T.shape), unit(sp.take(u))


def part_recall(torch, Qt, Xt_truth, inv, C, rule, qb=256):
    """per-query share of the true 10 whose partition is among the query's nprobes nearest (rule 'unit' or 'l2')"""
    W = C / C.norm(dim=1, keepdim=True) if rule == 'unit' else C; cn = torch.zeros(len(C), device='cuda') if rule == 'unit' else (C ** 2).sum(1)
    px_all = torch.cat([(2 * (Xt_truth[b:b + 4096] @ W.T) - cn[None]).argmax(1) for b in range(0, len(Xt_truth), 4096)])
    out = []; inv_t = torch.from_numpy(inv).cuda(); ar = torch.arange(max(NPROBES), dtype=torch.int32, device='cuda')
    for q0 in range(0, len(Qt), qb):
        sq = 2 * (Qt[q0:q0 + qb] @ W.T) - cn[None]; order = torch.topk(sq, max(NPROBES), dim=1).indices; del sq
        px = px_all[inv_t[q0:q0 + qb]]                                         # (qb, 10)
        r = torch.where(order[:, None, :] == px[:, :, None], ar[None, None, :], torch.full_like(ar, 10 ** 6)[None, None, :]).min(2).values   # rank of each true neighbour's partition
        out.append(np.stack([(r < p).float().mean(1).cpu().numpy() for p in NPROBES], 1))
    return np.concatenate(out)


def pass1(s, k=None):
    import torch
    todo = sets(s, lambda d: not (d / 'eval2.json').exists(), k)
    if not todo:
        print('done'); return
    sp = space(s); n = sp.n; H = heldout(s); c = Cost(f'evalg-pass1-{s}'); SS = search_sets()
    for t in todo:
        C = np.load(t['dir'] / 'centroids.f32.npy'); t['unit_ret'] = abs(float(np.median(np.linalg.norm(C, axis=1))) - 1) < 1e-3
        t['bal'] = not is_sweep(t['tag']) and (t['k'] < 65536 or t['seed'] == 0)       # GPU budget: every seed below 65,536, seed 0 above
        t['index'] = t['seed'] == 0 and (s, str(t['k']), t['tag']) in SS
    log('pass1', s, len(todo), 'sets; balance', sum(t['bal'] for t in todo), 'index', sum(t['index'] for t in todo))
    Q, u, inv, Xtr = truth_rows(space('monet') if s == 'm128' else sp)
    if s == 'm128':
        Xtr = unit(Xtr[:, :128]); Q = unit(Q[:, :128])
    g = lease(f'pass1-{s}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        Qt = torch.from_numpy(Q).cuda(); Xt_truth = torch.from_numpy(Xtr).cuda(); res = {}
        # held-out rows and partition recall: one group of sets at a time (bounded GPU memory)
        for t in todo:
            C = torch.from_numpy(np.load(t['dir'] / 'centroids.f32.npy')).cuda(); U = C / C.norm(dim=1, keepdim=True); cn = (C ** 2).sum(1)
            qe = torch.zeros((), dtype=torch.float64, device='cuda'); l2 = torch.zeros((), dtype=torch.float64, device='cuda'); B = block_for(t['k'])
            for a, x in chunks(sp, H):
                xt = torch.from_numpy(x).cuda()
                for b in range(0, len(xt), B):
                    qe += (xt[b:b + B] @ U.T).max(1).values.double().sum()
                    l2 += (1 + (-(2 * (xt[b:b + B] @ C.T) - cn[None])).min(1).values).double().sum()   # ||x - c||^2 with ||x|| = 1
            if s == 'm128':            # timing and quantization only (no truth in the 128-d space)
                pr_u = pr_l = np.full((1, len(NPROBES)), np.nan)
            else:
                pr_u = part_recall(torch, Qt, Xt_truth, inv, C, 'unit'); pr_l = pr_u if t['unit_ret'] else part_recall(torch, Qt, Xt_truth, inv, C, 'l2')
                np.savez(t['dir'] / 'part-recall.npz', nprobes=np.array(NPROBES), unit=pr_u, asis=pr_l)
            res[id(t)] = dict(unit_returned=t['unit_ret'], qe_mean_cos_unit=float(qe.item() / len(H)), qe_mean_sqdist_asis=float(l2.item() / len(H)), heldout_rows=len(H),
                              part_recall10_unit={p: float(pr_u[:, i].mean()) for i, p in enumerate(NPROBES)}, part_recall10_asis={p: float(pr_l[:, i].mean()) for i, p in enumerate(NPROBES)},
                              queries=len(Q))
            del C, U, cn
        log('pass1', s, 'held-out + partition recall done', round(time.monotonic() - t0), 's')
        balt = [t for t in todo if t['bal'] or t['index']]
        for kk in sorted({t['k'] for t in balt}):          # one read of every row per centroid count
            grp = [t for t in balt if t['k'] == kk]; G = {}
            for t in grp:
                C = torch.from_numpy(np.load(t['dir'] / 'centroids.f32.npy')).cuda()
                G[id(t)] = dict(U=C / C.norm(dim=1, keepdim=True), C=C, cn=(C ** 2).sum(1), su=torch.zeros(kk, dtype=torch.int64, device='cuda'), sa=torch.zeros(kk, dtype=torch.int64, device='cuda'))
                if t['index']:
                    G[id(t)]['part'] = np.empty(n, np.int32)
                    if t['unit_ret']:
                        G[id(t)]['sum'] = torch.zeros(C.shape, dtype=torch.float64, device='cuda')
            B = block_for(kk)
            for a, x in chunks(sp, np.arange(n)):
                xt = torch.from_numpy(x).cuda()
                for t in grp:
                    g_ = G[id(t)]; pa = []
                    for b in range(0, len(xt), B):
                        lu = (xt[b:b + B] @ g_['U'].T).argmax(1); g_['su'] += torch.bincount(lu, minlength=kk)
                        la = lu if t['unit_ret'] else (2 * (xt[b:b + B] @ g_['C'].T) - g_['cn'][None]).argmax(1)
                        if not t['unit_ret']:
                            g_['sa'] += torch.bincount(la, minlength=kk)
                        if t['index']:
                            pa.append(la)
                            if t['unit_ret']:
                                g_['sum'].index_add_(0, lu, xt[b:b + B].double())
                    if t['index']:
                        g_['part'][a:a + len(xt)] = torch.cat(pa).int().cpu().numpy()
                if (a // (1 << 20)) % 8 == 0:
                    log('pass1', s, kk, a, n, round(time.monotonic() - t0), 's')
            for t in grp:
                g_ = G[id(t)]; su = g_['su'].cpu().numpy(); sa = su if t['unit_ret'] else g_['sa'].cpu().numpy(); assert su.sum() == n and sa.sum() == n
                np.save(t['dir'] / 'sizes-unit.i64.npy', su); np.save(t['dir'] / 'sizes-asis.i64.npy', sa)
                res[id(t)].update(balance_unit=bal(su), balance_asis=bal(sa), rows=n)
                if t['index']:
                    assert (g_['part'] >= 0).all() and (g_['part'] < kk).all(); np.save(t['dir'] / 'part-asis.i32.npy', g_['part'])
                    if t['unit_ret']:
                        S = g_['sum'].cpu().numpy(); M = np.where(su[:, None] > 0, S / np.maximum(su, 1)[:, None], g_['U'].cpu().numpy() * 0.5).astype(np.float32)
                        np.save(t['dir'] / 'centroids-mean.f32.npy', M); res[id(t)]['mean_norm_median'] = float(np.median(np.linalg.norm(M, axis=1)))
            del G; torch.cuda.empty_cache()
        sec = time.monotonic() - t0
    finally:
        g.release()
    gpu_ledger(f'evalg-pass1-{s}', sec, f'{len(todo)} sets'); c.done(gpu_s=sec, sets=len(todo))
    for t in todo:
        (t['dir'] / 'eval2.json').write_text(json.dumps(dict(res[id(t)], gpu_s_shared=sec), indent=1)); log('eval', s, t['k'], t['tag'], t['seed'], round(res[id(t)]['qe_mean_cos_unit'], 5))


def pass2(s, k=None):
    import torch
    todo = sets(s, lambda d: (d / 'centroids-mean.f32.npy').exists() and not (d / 'part-mean.i32.npy').exists(), k)
    if not todo:
        print('done'); return
    sp = space(s); n = sp.n; c = Cost(f'evalg-pass2-{s}'); Q, u, inv, Xtr = truth_rows(sp); g = lease(f'pass2-{s}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(Q).cuda(); Xt_truth = torch.from_numpy(Xtr).cuda(); G = {}
        for t in todo:
            C = torch.from_numpy(np.load(t['dir'] / 'centroids-mean.f32.npy')).cuda(); G[id(t)] = dict(C=C, cn=(C ** 2).sum(1), part=np.empty(n, np.int32))
            G[id(t)]['pr'] = part_recall(torch, Qt, Xt_truth, inv, C, 'l2')
        for a, x in chunks(sp, np.arange(n)):
            xt = torch.from_numpy(x).cuda()
            for t in todo:
                g_ = G[id(t)]; B = block_for(t['k'])
                g_['part'][a:a + len(xt)] = torch.cat([(2 * (xt[b:b + B] @ g_['C'].T) - g_['cn'][None]).argmax(1) for b in range(0, len(xt), B)]).int().cpu().numpy()
        sec = time.monotonic() - t0
        for t in todo:
            g_ = G[id(t)]; np.save(t['dir'] / 'part-mean.i32.npy', g_['part']); sz = np.bincount(g_['part'], minlength=t['k'])
            np.savez(t['dir'] / 'part-recall-mean.npz', nprobes=np.array(NPROBES), mean=g_['pr'])
            (t['dir'] / 'eval2-mean.json').write_text(json.dumps(dict(balance_mean=bal(sz), part_recall10_mean={p: float(g_['pr'][:, i].mean()) for i, p in enumerate(NPROBES)}), indent=1))
        del G; torch.cuda.empty_cache()
    finally:
        g.release()
    gpu_ledger(f'evalg-pass2-{s}', sec, f'{len(todo)} sets'); c.done(gpu_s=sec, sets=len(todo)); log('pass2', s, [(t['k'], t['tag']) for t in todo])


def near(s, k, tags):
    import torch
    k = int(k); sp = space(s); n = sp.n; todo = [OUT / 'cents' / s / f'k{k}' / f'{tag}.s0' for tag in tags.split(',')]
    todo = [d for d in todo if not (d / 'near15.u16.npy').exists()]
    if not todo:
        print('done'); return
    c = Cost(f'evalg-near-{s}-{k}'); g = lease(f'near-{s}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; G = []
        for d in todo:
            C = torch.from_numpy(unit(np.load(d / 'centroids.f32.npy'))).cuda(); G.append((d, C, np.lib.format.open_memmap(str(d / 'near15.part.npy'), 'w+', np.uint16, (n, 15))))
        B = block_for(k)
        for a, x in chunks(sp, np.arange(n)):
            xt = torch.from_numpy(x).cuda()
            for d, C, out in G:
                out[a:a + len(xt)] = torch.cat([torch.topk(xt[b:b + B] @ C.T, 15, dim=1).indices for b in range(0, len(xt), B)]).cpu().numpy().astype(np.uint16)
        if sp.query_rows() is None:
            Qt = torch.from_numpy(sp.queries()).cuda()
            for d, C, out in G:
                np.save(d / 'near15-query.u16.npy', torch.topk(Qt @ C.T, 15, dim=1).indices.cpu().numpy().astype(np.uint16))
        sec = time.monotonic() - t0
        for d, C, out in G:
            out.flush()
        del G; torch.cuda.empty_cache()
    finally:
        g.release()
    for d in todo:
        os.replace(d / 'near15.part.npy', d / 'near15.u16.npy')
    gpu_ledger(f'evalg-near-{s}-{k}', sec, ','.join(d.name for d in todo)); c.done(gpu_s=sec)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
