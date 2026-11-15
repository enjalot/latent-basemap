"""Part H, H2: MONET at full size.

Population: Q4's 69,722,800 universality clean references (frozen-PCA DINO 768-d, float16, role order). Queries: the
4,096 R1 dev queries. No query is a reference (role construction; checked in the manifest).

  data          the network's training rows: the free MONET stream rows (Q12's rule: union of stream_A..F less every
                held role's rows and components), seeded permutation 20261115, first 6M; read through the
                byte-verified frozen PCA; train6m.f16.npy in permutation order (the first 2M are Q15's rows)
  stage         the 50,722,800 references after Q3's 19M head, read once through the frozen PCA into float16
                (ref-tail.f16.npy), so later passes read NVMe instead of the PCA
  graph / fit   T2's graph and fit (width 2048, 3D, seed 42, 650,874 updates) on those rows
  ... (later stages below)
"""
import json, os, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
H = ROOT / 'h'; OUT = H / 'h2'
U = Path('/data2/latent-basemap-research/universality-capacity-20261028/data/monet')
NTOT = 69722800; HEAD = 19000000; D = 768; SEED = 20261115
Q3 = ROOT / 'f/q3/monet-ref19m.f16.npy'; TAIL = OUT / 'ref-tail.f16.npy'


def rows_of(r):
    return np.load(U / 'roles' / f'{r}.rows.u32.npy').astype(np.int64)


_SRC = {}


def _reader_init():
    from threadpoolctl import threadpool_limits
    from experiments.universality_capacity_20261028 import sources
    _SRC['s'] = sources.Source('monet'); _SRC['lim'] = threadpool_limits(limits=4)


def _read_global(args):
    """Global source rows (any order) through the verified frozen PCA; returned in the given order."""
    a, rows = args; o = np.argsort(rows); out = np.empty((len(rows), D), np.float16); out[o] = _SRC['s'].raw_rows(rows[o]); return a, out


def _read_role(ab):
    a, b = ab; r = _SRC.setdefault('ref', _SRC['s'].role('reference_clean')); return a, np.asarray(r[np.arange(a, b)], np.float16)


def data():
    OUT.mkdir(parents=True, exist_ok=True); m = OUT / 'manifest.json'
    if (OUT / 'data.json').exists():
        print('done'); return
    t = time.monotonic()
    streams = np.unique(np.concatenate([rows_of(f'stream_{x}') for x in 'ABCDEF']))
    held_names = ('alignment_check', 'alignment_fit', 'calibration', 'confirmation_sealed', 'dev', 'reference_clean', 'fitted_A', 'fitted_B', 'fitted_C')
    held = np.concatenate([rows_of(r) for r in held_names]); comp = np.load(U / 'components.u32.npy', mmap_mode='r')
    free = streams[~np.isin(streams, held)]; hc = np.unique(np.asarray(comp[held])); free = free[~np.isin(np.asarray(comp[free]), hc)]
    perm = np.random.default_rng(SEED).permutation(len(free)); rows = free[perm[:6000000]]
    np.save(OUT / 'train-rows.i64.npy', rows)
    checks = dict(stream_union_A_to_F=int(len(streams)), free_rows=int(len(free)), held_roles_row_ids_only=list(held_names),
                  in_reference_clean=int(np.isin(rows, rows_of('reference_clean')).sum()), in_dev=int(np.isin(rows, rows_of('dev')).sum()),
                  shares_component_with_held=int(np.isin(np.asarray(comp[rows]), hc).sum()), unique=bool(len(np.unique(rows)) == len(rows)),
                  in_E3_train_A_2000000=int(np.isin(rows, rows_of('train_A_2000000')).sum()),
                  note='confirmation_sealed opened as row ids only (roles.json: sealed_metadata_only), as Q12 did; no sealed vectors read')
    assert checks['in_reference_clean'] == 0 and checks['in_dev'] == 0 and checks['shares_component_with_held'] == 0 and checks['unique']
    m.write_text(json.dumps(dict(rule="union of stream_A..F, less every held role's rows and identity components (Q12's count)", permutation_seed=SEED, rows=6000000,
                                 first_2m='Q15 (N2 on MONET)', checks=checks), indent=1))
    dst = np.lib.format.open_memmap(OUT / 'train6m.f16.npy', mode='w+', dtype=np.float16, shape=(len(rows), D))
    with get_context('spawn').Pool(6, initializer=_reader_init) as pool:
        for k, (a, x) in enumerate(pool.imap_unordered(_read_global, [(a, rows[a:a + 200000]) for a in range(0, len(rows), 200000)])):
            dst[a:a + len(x)] = x
            if k % 5 == 0:
                print('data', k, round(time.monotonic() - t), 's', flush=True)
    dst.flush(); del dst; x = np.load(OUT / 'train6m.f16.npy', mmap_mode='r')
    nrm = np.linalg.norm(np.asarray(x[::997], np.float32), axis=1); assert np.isfinite(nrm).all() and abs(nrm.mean() - 1) < 1e-2
    (OUT / 'data.json').write_text(json.dumps(dict(seconds=time.monotonic() - t, rows=6000000, file=str(OUT / 'train6m.f16.npy'), unit_norm_mean=float(nrm.mean())), indent=1))
    print('data done', time.monotonic() - t, flush=True)


def stage(procs=6):
    """The tail of the population (role positions 19M..69.7M) through the frozen PCA into float16, in role order."""
    if (OUT / 'stage.json').exists():
        print('done'); return
    OUT.mkdir(parents=True, exist_ok=True); n = NTOT - HEAD; mode = 'r+' if TAIL.exists() else 'w+'
    dst = np.lib.format.open_memmap(TAIL, mode=mode, dtype=np.float16, shape=(n, D)); prog = OUT / 'stage-progress.json'
    done = set(json.loads(prog.read_text())['done']) if prog.exists() and mode == 'r+' else set()
    tasks = [(a, min(a + 250000, NTOT)) for a in range(HEAD, NTOT, 250000) if a not in done]; t = time.monotonic()
    with get_context('spawn').Pool(int(procs), initializer=_reader_init) as pool:
        for k, (a, x) in enumerate(pool.imap_unordered(_read_role, tasks)):
            dst[a - HEAD:a - HEAD + len(x)] = x; done.add(a)
            if k % 20 == 19:  # flush dirty pages and record progress (memmap dirty-page rule)
                dst.flush(); del dst; dst = np.lib.format.open_memmap(TAIL, mode='r+'); prog.write_text(json.dumps(dict(done=sorted(done))))
                el = time.monotonic() - t; print('stage', len(done), 'chunks', round(el), 's', f'forecast {el / (k + 1) * len(tasks) / 3600:.2f} h', flush=True)
    dst.flush(); del dst; prog.write_text(json.dumps(dict(done=sorted(done))))
    x = np.load(TAIL, mmap_mode='r'); s = np.random.default_rng(0).choice(n, 2000, replace=False); nrm = np.linalg.norm(np.asarray(x[np.sort(s)], np.float32), axis=1)
    assert np.isfinite(nrm).all() and abs(nrm.mean() - 1) < 1e-2
    (OUT / 'stage.json').write_text(json.dumps(dict(seconds=time.monotonic() - t, rows=n, file=str(TAIL), procs=int(procs), check='every row verified against the frozen PCA digest by the reader'), indent=1))


class Pop:
    """The 69.7M unit population vectors by role position: Q3's head, then the staged tail."""
    def __init__(self):
        self.head = np.load(Q3, mmap_mode='r'); self.tail = np.load(TAIL, mmap_mode='r')
    def read(self, a, b):
        out = []
        if a < HEAD:
            out.append(np.asarray(self.head[a:min(b, HEAD)]))
        if b > HEAD:
            out.append(np.asarray(self.tail[max(a, HEAD) - HEAD:b - HEAD]))
        return np.concatenate(out) if len(out) > 1 else out[0]
    def __getitem__(self, idx):
        idx = np.asarray(idx).ravel(); o = np.argsort(idx); s = idx[o]; out = np.empty((len(idx), D), np.float32); h = s < HEAD
        if h.any():
            out[o[h]] = self.head[s[h]]
        if (~h).any():
            out[o[~h]] = self.tail[s[~h] - HEAD]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


# ---------------------------------------------------------------- the network (T2's graph and fit, monet registered)
def _t2():
    from experiments.ruler_20261109 import t2
    t2.T2 = OUT; t2.DIM['monet'] = D
    _tp = t2.tpath.__wrapped__ if hasattr(t2.tpath, '__wrapped__') else t2.tpath
    def tpath(ds):
        return OUT / 'monet' / 'train6m.f16.npy' if ds == 'monet' else _tp(ds)
    tpath.__wrapped__ = _tp; t2.tpath = tpath
    (OUT / 'monet').mkdir(parents=True, exist_ok=True)
    if not (OUT / 'monet' / 'train6m.f16.npy').exists():
        os.symlink(OUT / 'train6m.f16.npy', OUT / 'monet' / 'train6m.f16.npy')
    return t2


def graph(n=6000000):
    _t2().graph('monet', int(n))


def fit(n=6000000, seed=42):
    _t2().fit('monet', int(n), seed=int(seed))



# ---------------------------------------------------------------- centroids (env/emeans), all fitted on the 69.7M references
CNT = {'18': 1 << 18, '20': 1 << 20, '20p': 1 << 20, '21p': 1 << 21}
TIERS = (1000000, 4000000, 16000000, NTOT)


def cdir(c):
    p = OUT / f'centroids-{c}'; p.mkdir(parents=True, exist_ok=True); return p


def _lease(tag):
    from experiments.ruler_20261109.t2 import lease
    return lease(f'h2-{tag}')


def _gather_iter(pop, batches, depth=3):
    """Prefetch sorted gathers of population rows (unit float32) in a thread."""
    import queue, threading
    q = queue.Queue(depth); end = object()
    def work():
        for b in batches:
            q.put((b, pop[np.sort(b)]))
        q.put(end)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not end:
        yield x


BLOCK = 65536


def _blocks_iter(pop, order, depth=4):
    """Prefetch contiguous 65,536-row blocks (unit float32, rows shuffled inside the block) in the given block order."""
    import queue, threading
    q = queue.Queue(depth); end = object(); rng = np.random.default_rng(SEED + 7)
    def work():
        for j in order:
            a = int(j) * BLOCK; x = pop.read(a, min(a + BLOCK, NTOT)).astype(np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True); q.put(x[rng.permutation(len(x))])
        q.put(end)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not end:
        yield x


def emeans_flat(c, epochs=3):
    """Streamed e-means over all 69.7M, spherical, seed 20261115. As D2: each epoch visits 65,536-row contiguous blocks in a
    fresh random order, rows shuffled inside each block (a deviation from a per-row permutation, which would turn every
    batch into random single-row reads); batches are cut from that stream at the recipe's batch size."""
    import torch
    from faiss.contrib.e_means import Emeans
    out = cdir(c); k = CNT[c]
    if (out / 'centroids.npy').exists():
        print('done', c); return
    pop = Pop(); rng = np.random.default_rng(SEED); init = np.sort(rng.choice(NTOT, k, replace=False)); start = np.empty((k, D), np.float32)
    for a in range(0, k, 1 << 18):
        start[a:a + (1 << 18)] = pop[init[a:a + (1 << 18)]]
    g = _lease(f'emeans-{c}'); t = time.monotonic(); rec = dict(count=c, k=k, rows=NTOT, epochs=int(epochs), seed=SEED, spherical=True, streamed=True, order='D2 rule: random block order, shuffled within blocks')
    try:
        torch.cuda.reset_peak_memory_stats(); em = Emeans(D, k, nepochs=int(epochs), seed=SEED, spherical=True); em.begin(NTOT, torch.from_numpy(start).cuda()); del start
        B = int(em.recipe['batch_size']); P = 1 << 18 if k <= 1 << 18 else 1 << 16; rec.update(batch_size=B, piece=P, epoch_rows=[int(x) for x in em.recipe['epoch_rows']])
        nblk = (NTOT + BLOCK - 1) // BLOCK
        for e, nrows in enumerate(em.recipe['epoch_rows']):
            te = time.monotonic(); fed = 0; inb = 0; buf = []
            for x in _blocks_iter(pop, rng.permutation(nblk)):
                buf.append(x)
                while buf and fed < nrows:
                    cur = np.concatenate(buf) if len(buf) > 1 else buf[0]; buf = []
                    take = min(B - inb, nrows - fed, len(cur), P); piece, rest = cur[:take], cur[take:]
                    r = em.accumulate(torch.from_numpy(piece).cuda()); inb += take; fed += take
                    if inb == B or fed == nrows:
                        em.update(r); inb = 0
                    if len(rest):
                        buf = [rest]
                if fed >= nrows:
                    break
                if (fed // BLOCK) % 100 == 0:
                    el = time.monotonic() - te; print('emeans', c, 'epoch', e, fed, nrows, round(el), 's', f'forecast epoch {el / max(fed, 1) * nrows / 3600:.2f} h', flush=True)
            em.end_epoch()
        C = em.finalize(); torch.cuda.synchronize(); rec.update(wall_seconds=time.monotonic() - t, peak_bytes=int(torch.cuda.max_memory_allocated()), backend=em.recipe['assignment_backend'])
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); assert np.isfinite(C).all(); np.save(out / 'centroids.npy', C)
    (out / 'fit.json').write_text(json.dumps(rec, indent=1)); print('emeans', rec, flush=True)


def coarse():
    """1,024 coarse e-means cells (fitted on 2M rows of the population permutation), and every row's cell (GPU pass)."""
    import torch
    from faiss.contrib.e_means import Emeans
    p = OUT / 'coarse'; p.mkdir(exist_ok=True)
    if (p / 'labels.npy').exists():
        print('done'); return
    pop = Pop(); perm = tier_perm(); X = pop[np.sort(perm[:2000000])]; g = _lease('coarse'); t = time.monotonic()
    try:
        em = Emeans(D, 1024, nepochs=3, seed=SEED, spherical=True); C, _ = em.train(torch.from_numpy(X).cuda()); C = C.float(); C = C / C.norm(dim=1, keepdim=True); del X
        lab = np.empty(NTOT, np.int32); torch.backends.cuda.matmul.allow_tf32 = False
        for a in range(0, NTOT, 1 << 20):
            x = torch.from_numpy(pop.read(a, min(a + (1 << 20), NTOT)).astype(np.float32)).cuda(); x /= x.norm(dim=1, keepdim=True)
            lab[a:a + len(x)] = torch.cat([(x[b:b + 65536] @ C.T).argmax(1) for b in range(0, len(x), 65536)]).int().cpu().numpy()
        Cn = C.cpu().numpy()
    finally:
        g.release()
    np.save(p / 'centroids.npy', Cn); np.save(p / 'labels.npy', lab); sz = np.bincount(lab, minlength=1024)
    (p / 'coarse.json').write_text(json.dumps(dict(cells=1024, fit_rows='first 2M of the population permutation', seconds=time.monotonic() - t, size_min=int(sz.min()), size_median=float(np.median(sz)), size_max=int(sz.max())), indent=1))


def _alloc(sz, K):
    q = K * sz / sz.sum(); kc = np.floor(q).astype(int); kc[np.argsort(-(q - kc))[:K - kc.sum()]] += 1; assert kc.sum() == K and (kc <= sz).all(); return kc


def emeans_parts(cs='20p,21p', epochs=3, groups=8):
    """Fit in parts: each of the 1,024 coarse cells gets centroids in proportion to its rows (largest remainder) and an
    e-means fit (3 epochs, spherical) on its own rows. Cells are processed in groups; each group's rows are collected by one
    sequential pass over the population, and every count in `cs` is fitted from the same rows."""
    import torch
    from faiss.contrib.e_means import Emeans
    cs = [c for c in cs.split(',') if not (cdir(c) / 'centroids.npy').exists()]
    if not cs:
        print('done'); return
    lab = np.load(OUT / 'coarse' / 'labels.npy'); sz = np.bincount(lab, minlength=1024); kc = {c: _alloc(sz, CNT[c]) for c in cs}
    grp = np.zeros(1024, int); cum = np.cumsum(sz); grp = np.minimum((cum - 1) * int(groups) // cum[-1], int(groups) - 1)
    pop = Pop(); C = {c: [None] * 1024 for c in cs}; g = _lease('parts'); t = time.monotonic()
    try:
        for G in range(int(groups)):
            cells = np.flatnonzero(grp == G); want = np.isin(lab, cells); rows = {int(j): [] for j in cells}; tg = time.monotonic()
            for a in range(0, NTOT, 1 << 20):
                b = min(a + (1 << 20), NTOT); m = want[a:b]
                if not m.any():
                    continue
                x = pop.read(a, b)[m]; l = lab[a:b][m]; o = np.argsort(l, kind='stable'); l = l[o]; x = x[o]; cut = np.r_[0, np.flatnonzero(np.diff(l)) + 1, len(l)]
                for u, v in zip(cut[:-1], cut[1:]):
                    rows[int(l[u])].append(x[u:v])
            print('parts group', G, len(cells), 'cells read', round(time.monotonic() - tg), 's', flush=True)
            for j in cells:
                X = np.concatenate(rows.pop(int(j))).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True); Xt = torch.from_numpy(X).cuda()
                for c in cs:
                    k = int(kc[c][j])
                    if k == 0:
                        C[c][j] = np.zeros((0, D), np.float32); continue
                    if k >= len(X):
                        C[c][j] = X[:k]; continue
                    em = Emeans(D, k, nepochs=int(epochs), seed=SEED + int(j), spherical=True); cj, _ = em.train(Xt); C[c][j] = cj.float().cpu().numpy()
                del Xt
            print('parts group', G, 'fitted', round(time.monotonic() - t), 's', flush=True)
    finally:
        g.release()
    for c in cs:
        V = np.concatenate(C[c]).astype(np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True); assert len(V) == CNT[c] and np.isfinite(V).all()
        np.save(cdir(c) / 'centroids.npy', V); np.save(cdir(c) / 'cell.npy', np.repeat(np.arange(1024), kc[c]).astype(np.int32))
        (cdir(c) / 'fit.json').write_text(json.dumps(dict(count=c, k=CNT[c], rows=NTOT, epochs=int(epochs), coarse_cells=1024, allocation='largest remainder, K x cell rows / N',
                                                         per_cell_seed='20261115 + cell', wall_seconds_all_counts=time.monotonic() - t, counts_fitted_together=cs), indent=1))


# ---------------------------------------------------------------- tiers, network, search
def tier_perm():
    p = OUT / 'tier-perm.u32.npy'
    if not p.exists():
        np.save(p, np.random.default_rng(SEED + 1).permutation(NTOT).astype(np.uint32))
    return np.load(p)


NETDIR = OUT / 'monet' / 'fits' / 'monet-n6000000-w2048-d3-s42'


def model():
    return next(NETDIR.glob('model-u*.pt'))


def unit_c(c):
    C = np.load(cdir(c) / 'centroids.npy').astype(np.float32); return C / np.linalg.norm(C, axis=1, keepdims=True)


SEARCH = ('18', '20', '21p')  # every row; '20p' only for rows in the 16M tier (the flat / parts comparison)


def search():
    """One pass over the population in role order: exact float32 top-15 at each count, the top-1 cosine, the 6M network's position."""
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    if (OUT / 'search.json').exists():
        print('done'); return
    perm = tier_perm(); in16 = np.zeros(NTOT, bool); in16[perm[:16000000]] = True
    cs = SEARCH + ('20p',); mode = 'r+' if (OUT / 'top15-k20p.i32.npy').exists() else 'w+'
    ids = {c: np.lib.format.open_memmap(OUT / f'top15-k{c}.i32.npy', mode=mode, dtype=np.int32, shape=(NTOT, 15)) for c in cs}
    cos = {c: np.lib.format.open_memmap(OUT / f'cos1-k{c}.f16.npy', mode=mode, dtype=np.float16, shape=(NTOT,)) for c in cs}
    pos = np.lib.format.open_memmap(OUT / 'network.f32.npy', mode=mode, dtype=np.float32, shape=(NTOT, 3))
    prog = OUT / 'search-progress.json'; start = json.loads(prog.read_text())['next'] if prog.exists() and mode == 'r+' else 0
    CH = 1 << 19; tasks = [(a, min(a + CH, NTOT)) for a in range(start, NTOT, CH)]; Cs = {c: unit_c(c) for c in cs}; pop = Pop()
    import queue, threading
    qq = queue.Queue(3); end = object()
    def work():
        for a, b in tasks:
            qq.put((a, pop.read(a, b)))
        qq.put(end)
    threading.Thread(target=work, daemon=True).start()
    g = _lease('search'); t0 = time.monotonic(); rec = dict(precision='float32 (allow_tf32=False)', start=start, counts=list(cs), k20p_rows='16M tier only'); chunk_s = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Ct = {c: torch.from_numpy(Cs[c]).cuda() for c in cs}; net, meta = global_checkpoint(model(), 'cuda')
        blk = {c: max(256, (1 << 30) // len(Cs[c])) for c in cs}
        while (it := qq.get()) is not end:
            a, xh = it; tc = time.monotonic(); b_ = a + len(xh); x = torch.from_numpy(xh.astype(np.float32)).cuda(); x /= x.norm(dim=1, keepdim=True)
            for c in cs:
                sel = np.arange(len(xh)) if c != '20p' else np.flatnonzero(in16[a:b_])
                I = np.full((len(xh), 15), -1, np.int32); v1 = np.zeros(len(xh), np.float16); xs = x[torch.from_numpy(sel).cuda()] if c == '20p' else x
                Ig = torch.empty((len(xs), 15), dtype=torch.int32, device='cuda'); vg = torch.empty(len(xs), device='cuda')
                for r in range(0, len(xs), blk[c]):
                    v, i = torch.topk(xs[r:r + blk[c]] @ Ct[c].T, 15, dim=1); Ig[r:r + blk[c]] = i.int(); vg[r:r + blk[c]] = v[:, 0]
                I[sel] = Ig.cpu().numpy(); v1[sel] = vg.cpu().numpy().astype(np.float16); ids[c][a:b_] = I; cos[c][a:b_] = v1
            xc = x.cpu().numpy(); pos[a:b_] = np.concatenate([forward_global(net, xc[r:r + 131072]) for r in range(0, len(xc), 131072)])
            torch.cuda.synchronize(); chunk_s.append(time.monotonic() - tc)
            if len(chunk_s) % 8 == 0 or len(chunk_s) <= 3:
                for m in list(ids.values()) + list(cos.values()) + [pos]:
                    m.flush()
                prog.write_text(json.dumps(dict(next=b_))); el = time.monotonic() - t0
                print('h2 search', b_, f'{el:.0f}s', f'chunk {chunk_s[-1]:.1f}s', f'forecast {el / (b_ - start) * (NTOT - start) / 3600:.2f} h', flush=True)
        rec.update(wall_seconds=time.monotonic() - t0, chunk_seconds_median=float(np.median(chunk_s)))
    finally:
        g.release()
    for m in list(ids.values()) + list(cos.values()) + [pos]:
        m.flush()
    prog.write_text(json.dumps(dict(next=NTOT))); (OUT / 'search.json').write_text(json.dumps(rec, indent=1)); print('search', rec, flush=True)


def masses():
    rec = {}
    for c in SEARCH + ('20p',):
        I = np.load(OUT / f'top15-k{c}.i32.npy', mmap_mode='r'); lab = np.concatenate([np.asarray(I[a:a + (1 << 22), 0]) for a in range(0, NTOT, 1 << 22)]); lab = lab[lab >= 0]
        m = np.bincount(lab, minlength=CNT[c]); np.save(OUT / f'mass-k{c}.npy', m); o = m[m > 0]
        rec[c] = dict(k=CNT[c], rows=int(len(lab)), empty=int((m == 0).sum()), median=float(np.median(o)), mean=float(o.mean()), max=int(o.max()), references_per_centroid=len(lab) / CNT[c])
        print(c, rec[c], flush=True)
    (OUT / 'masses.json').write_text(json.dumps(rec, indent=1))


# ---------------------------------------------------------------- truth at 1M / 4M / 16M (69.7M is Q4's context)
NBINS = 65536


def queries_v():
    from experiments.ruler_20261109 import e3 as E3
    return E3.queries()


def truth():
    import torch
    if (OUT / 'truth-stream.npz').exists():
        print('done'); return
    perm = tier_perm(); rank = np.empty(NTOT, np.uint32); rank[perm] = np.arange(NTOT, dtype=np.uint32); NT = TIERS[:3]
    rng = np.random.default_rng(0); rnd = [np.sort(rng.choice(n, 2000, replace=False)) for n in NT]; isr = np.zeros((len(NT), NT[-1]), bool)
    for j, r in enumerate(rnd):
        isr[j, r] = True
    Qv = queries_v(); nq = len(Qv); pop = Pop(); CH = 1 << 20; g = _lease('truth'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(Qv).cuda(); st = []
        for n in NT:
            ntop = max(1, int(n * 0.001))
            st.append(dict(n=n, ntop=ntop, top_v=torch.full((nq, 32), -9.0, device='cuda'), top_i=torch.zeros((nq, 32), dtype=torch.int64, device='cuda'),
                           thr=torch.full((nq, ntop), -9.0, device='cuda'), hist=torch.zeros((nq, NBINS), dtype=torch.int32, device='cuda'), rsum=torch.zeros(nq, dtype=torch.float64, device='cuda')))
        for a in range(0, NTOT, CH):
            b = min(a + CH, NTOT); r_all = rank[a:b]; k = r_all < NT[-1]
            if not k.any():
                continue
            r = r_all[k].astype(np.int64); x = torch.from_numpy(pop.read(a, b)[k].astype(np.float32)).cuda(); x /= x.norm(dim=1, keepdim=True); rt = torch.from_numpy(r).cuda()
            for j, s_ in enumerate(st):
                cm = rt < s_['n']
                if not bool(cm.any()):
                    continue
                cols = torch.nonzero(cm)[:, 0]; xr = x[cols]; rr = rt[cols]; rc = torch.from_numpy(np.flatnonzero(isr[j, r[cols.cpu().numpy()]])).cuda()
                for q0 in range(0, nq, 256):
                    q1 = q0 + 256; s = Qt[q0:q1] @ xr.T
                    v, i = torch.topk(torch.cat([s_['top_v'][q0:q1], s], 1), 32, dim=1)
                    old = torch.gather(s_['top_i'][q0:q1], 1, i.clamp(max=31)); new = rr[(i - 32).clamp(min=0)]
                    s_['top_i'][q0:q1] = torch.where(i < 32, old, new); s_['top_v'][q0:q1] = v
                    s_['thr'][q0:q1] = torch.topk(torch.cat([s_['thr'][q0:q1], s], 1), s_['ntop'], dim=1).values
                    bins = ((s.clamp(-1, 1 - 1e-7) + 1) * (NBINS / 2)).long(); s_['hist'][q0:q1].scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.int32)); del bins
                    if len(rc):
                        s_['rsum'][q0:q1] += s[:, rc].double().sum(1)
                    del s
            if (a // CH) % 10 == 0:
                print('truth', b, round(time.monotonic() - t0), 's', flush=True)
        save = {}
        for s_, r_ in zip(st, rnd):
            n = s_['n']; save.update({f'top_v_{n}': s_['top_v'].cpu().numpy(), f'top_i_{n}': s_['top_i'].cpu().numpy(), f'thr01_{n}': s_['thr'][:, -1].cpu().numpy(),
                                      f'hist_{n}': s_['hist'].cpu().numpy(), f'rand_{n}': (s_['rsum'] / 2000).cpu().numpy(), f'random_ranks_{n}': r_})
        np.savez(OUT / 'truth-stream.npz', tiers=np.array(NT), **save); gs = time.monotonic() - t0
    finally:
        g.release()
    (OUT / 'truth.json').write_text(json.dumps(dict(tiers=list(NT), gpu_seconds=gs, precision='float32', full_tier='f/q4/context.npz (same population and queries)'), indent=1))


def refids():
    return np.asarray(np.load(U / 'roles' / 'reference_clean.ids.npy', mmap_mode='r')).astype(np.int64)


def context():
    from basemap.ruler import score as S
    z = np.load(OUT / 'truth-stream.npz'); perm = tier_perm(); ids = refids(); (OUT / 'context').mkdir(exist_ok=True)
    for n in [int(x) for x in z['tiers']]:
        p = OUT / 'context' / f'context-{n}.npz'
        if p.exists():
            continue
        ti_ = z[f'top_i_{n}']; tv = z[f'top_v_{n}']; hist = z[f'hist_{n}'].astype(np.int64); nq = len(hist); cum = np.cumsum(hist[:, ::-1], 1)
        thr = np.empty((nq, 3), np.float32); thr[:, 0] = z[f'thr01_{n}']
        for j, f in ((1, .01), (2, .1)):
            k = int(n * f); bb = np.argmax(cum >= k, axis=1); thr[:, j] = 1 - (bb + 1) * (2 / NBINS)
        gid = ids[perm[ti_.ravel()]].reshape(ti_.shape); tru = dict(offsets=[0], ids=[], weights=[]); cut = np.empty(nq, np.float32)
        for i in range(nq):
            a, w, c = S.mass_truth_from_sims(tv[i], gid[i]); tru['ids'].append(a); tru['weights'].append(w); tru['offsets'].append(tru['offsets'][-1] + len(a)); cut[i] = c
        np.savez_compressed(p, top_sim=tv, top_idx=ti_, thr=thr, rand=z[f'rand_{n}'], truth_offsets=np.array(tru['offsets'], np.int64), truth_ids=np.concatenate(tru['ids']),
                            truth_weights=np.concatenate(tru['weights']), cutoff=cut, note=np.array('top_idx = tier positions'))
    q4 = OUT / 'context' / f'context-{NTOT}.npz'
    if not q4.exists():
        os.symlink(ROOT / 'f/q4/context.npz', q4)


# ---------------------------------------------------------------- positions, placement, queries, client
def net_cpu(X):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    torch.set_num_threads(8); net = global_checkpoint(model(), 'cpu')[0]
    return np.concatenate([forward_global(net, np.asarray(X[a:a + 65536], np.float32)) for a in range(0, len(X), 65536)])


def world(c):
    p = OUT / f'world-k{c}.npy'
    if not p.exists():
        np.save(p, net_cpu(unit_c(c)).astype(np.float64))
    return np.load(p)


_P = {}


def _place(ab):
    from threadpoolctl import threadpool_limits
    from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
    a, b = ab; loc_all = np.asarray(_P['ids'][a:b]); x = _P['pop'].read(a, b).astype(np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True)
    sel = np.flatnonzero(loc_all[:, 0] >= 0); pos = np.full((b - a, 3), np.nan, np.float32); off = np.full((b - a, 3), np.nan, np.float16); W, Dv, tree = _P['W'], _P['D'], _P['tree']
    with threadpool_limits(limits=1):
        for c in range(0, len(sel), 4096):
            s = sel[c:c + 4096]; loc = loc_all[s]; v = x[s]; center = W[loc[:, 0]]; radius = .45 * tree.query(center, k=2)[0][:, 1]
            z = Dv[loc].astype(np.float64) - v[:, None, :].astype(np.float64); gram = np.einsum('bid,bjd->bij', z, z, optimize=False)[:, TRI[0], TRI[1]].astype(np.float32)
            o = source_chart(gram, W[loc], np.ones((len(loc), 15), bool), .1); pos[s] = center + radius[:, None] * o; off[s] = o
    return a, pos, off


def place(c, procs=12, W=None, tag=''):
    """micro_source10 against each reference's exact 15 nearest at the 6M network's centroid positions (or W)."""
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    done = OUT / f'place-k{c}{tag}.json'
    if done.exists():
        print('done'); return
    W = world(c) if W is None else W; _P.update(ids=np.load(OUT / f'top15-k{c}.i32.npy', mmap_mode='r'), pop=Pop(), W=W, D=unit_c(c), tree=cKDTree(np.unique(W, axis=0)))
    lay = np.lib.format.open_memmap(OUT / f'layer-k{c}{tag}.f32.npy', mode='w+', dtype=np.float32, shape=(NTOT, 3))
    off = np.lib.format.open_memmap(OUT / f'offset-k{c}{tag}.f16.npy', mode='w+', dtype=np.float16, shape=(NTOT, 3))
    tasks = [(a, min(a + 262144, NTOT)) for a in range(0, NTOT, 262144)]; t = time.monotonic(); k = 0
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p, o in pool.imap_unordered(_place, tasks):
            lay[a:a + len(p)] = p; off[a:a + len(p)] = o; k += 1
            if k % 40 == 0:
                print('place', c, k, len(tasks), round(time.monotonic() - t), 's', flush=True)
    lay.flush(); off.flush()
    done.write_text(json.dumps(dict(k=c, wall_seconds=time.monotonic() - t, procs=int(procs), rule='micro_source10, exact float32 centroid vectors, radius .45 x nearest-centroid gap', network=str(model())), indent=1))


def pq():
    import faiss
    return faiss.read_index(str(ROOT / 'c/c2-monet/pq.faiss'))


def queries():
    """Dev queries: exact top-15 and pq32 shortlist of 50 at each count (C2's MONET codebook, training rows only); d50; placement."""
    from experiments.ruler_20261109 import c_layer as CL, e1 as E1, f1 as F1
    from experiments.ruler_20261109 import l1_lookup as L
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; Qv = queries_v(); rec = {}; ix = pq(); L.queries = lambda: Qv
    for c in SEARCH + ('20p',):
        V = unit_c(c); Dpq = ix.sa_decode(ix.sa_encode(V)).astype(np.float32)
        if not (OUT / f'q-top15-exact-k{c}.npy').exists():
            g = _lease(f'queries-{c}')
            try:
                np.save(OUT / f'q-top15-exact-k{c}.npy', CL.topk(lambda s: Qv[s], len(Qv), V, k=15)); np.save(OUT / f'q-top50-pq32-k{c}.npy', CL.topk(lambda s: Qv[s], len(Qv), Dpq, k=50))
            finally:
                g.release()
        W = world(c); Vx = F1.f16(V); ex = np.load(OUT / f'q-top15-exact-k{c}.npy'); Iq = F1.rerank(np.load(OUT / f'q-top50-pq32-k{c}.npy'), lambda s: Qv[s], Vx, len(Qv))
        np.save(OUT / f'query-exact-k{c}.npy', E1.place_all(ex, W, V, True).astype(np.float32)); np.save(OUT / f'query-d50-k{c}.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))
        rec[c] = dict(top15_overlap_d50_exact=float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15))
    np.save(OUT / 'query-network.npy', net_cpu(Qv).astype(np.float32)); (OUT / 'queries.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def client():
    ix = pq(); rec = {}
    import faiss
    for c in SEARCH:
        dd = OUT / f'client-k{c}'; dd.mkdir(exist_ok=True); V = unit_c(c); codes = ix.sa_encode(V); codes.tofile(dd / 'codes.u8'); world(c).astype(np.float32).tofile(dd / 'positions.f32')
        faiss.vector_to_array(ix.pq.centroids).astype(np.float32).tofile(dd / 'codebook.f32'); V.astype(np.float16).tofile(dd / 'vectors.f16')
        (dd / 'index.json').write_text(json.dumps(dict(centroids=len(V), dim=D, pq=dict(M=32, nbits=8, source='c/c2-monet/pq.faiss'), network=str(model())), indent=1))
        rec[c] = {f.name: f.stat().st_size for f in dd.iterdir()}; rec[c]['client_file_bytes'] = sum(v for k, v in rec[c].items() if k != 'vectors.f16'); rec[c]['per_query_fetch_bytes'] = 50 * D * 2
    (OUT / 'client.json').write_text(json.dumps(rec, indent=1)); print(rec)


# ---------------------------------------------------------------- scores
class Vecs:
    """Unit population vectors by tier position."""
    def __init__(self, n):
        self.perm = tier_perm()[:n]; self.pop = Pop()
    def __getitem__(self, idx):
        return self.pop[self.perm[np.asarray(idx).ravel()]]


def map_coords(m):
    """network (6M net), uc (UC_W2048_D3, Q4's positions), q4 (E3 262K layer at net3, Q4's cell with F2's d50 queries), {exact,d50}-k<c>."""
    if m == 'network':
        return np.load(OUT / 'query-network.npy'), np.load(OUT / 'network.f32.npy', mmap_mode='r')
    if m == 'uc':
        return np.load('/data2/latent-basemap-research/coarse-20261109/coordinates/monet/UC_W2048_D3/query.npy')[:4096], np.load(ROOT / 'f/q4/reference-network.npy', mmap_mode='r')
    if m == 'q4':
        return np.load(ROOT / 'f/f2-d50/query.npy'), np.load(ROOT / 'f/q4/reference-layer.npy', mmap_mode='r')
    x, c = m.split('-k'); tag = ''
    if '@' in c:
        c, tag = c.split('@'); tag = '-' + tag
    return np.load(OUT / f'query-{x}-k{c}{tag}.npy'), np.load(OUT / f'layer-k{c}{tag}.f32.npy', mmap_mode='r')


def score(m, n=None):
    from basemap.ruler import score as S
    from experiments.ruler_20261109 import r1
    perm = tier_perm(); ids = refids(); qm, rfull = map_coords(m); qi = r1.queries('monet')[1]; Qv = queries_v()
    for n in ([int(n)] if n else TIERS):
        target = OUT / 'per-query' / m / f'{n}.npz'
        if target.exists() or (m.endswith('20p') and n > 16000000):
            continue
        t = time.monotonic(); ctx = dict(np.load(OUT / 'context' / f'context-{n}.npz'))
        if n == NTOT:  # role order, as Q4
            rm = np.asarray(rfull, np.float64); rid = ids; R = Pop()
        else:
            p = perm[:n]; rm = np.empty((n, 3), np.float64)
            for a in range(0, n, 1 << 22):
                pp = p[a:a + (1 << 22)]; o = np.argsort(pp); rm[a + o] = np.asarray(rfull[pp[o]], np.float64)
            rid = ids[p]; R = Vecs(n)
        truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='gpu-fp32 stream, exact equality, fractional boundary mass', k=15))
        assert np.isfinite(rm).all(), m
        res, I = S.score_map(np.asarray(qm, np.float64), rm, rid, qi, truth, ctx, Qv, R, None, None); del rm
        res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
        print('scored', m, n, {k: round(float(np.nanmean(res[k])), 4) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- Part H extras: H1's arm on this build, occupancy, CLIP kept, Q10 containers
H1F = H / 'h1' / 'full'; ARM = 'refine-200-md0.5-s42'; ATAG = 'r200'


def h1_knn(c):
    """Pinned env, GPU: H1's inputs for the MONET build at count c (centroids, base positions, exact 16-NN, self first)."""
    import torch
    d = H1F / f'monet-k{c}'; d.mkdir(parents=True, exist_ok=True); V = unit_c(c)
    if not (d / 'centroids.npy').exists():
        np.save(d / 'centroids.npy', V)
    if not (d / 'base-world.npy').exists():
        np.save(d / 'base-world.npy', world(c))
    p = d / 'knn.npz'
    if p.exists():
        print('done'); return
    n = len(V); g = _lease(f'h1-knn-monet-{c}'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Vt = torch.from_numpy(V).cuda(); I = np.empty((n, 16), np.int64); S = np.empty((n, 16), np.float32); blk = max(256, (1 << 30) // n)
        for a in range(0, n, blk):
            s = Vt[a:a + blk] @ Vt.T; s[torch.arange(len(s)), torch.arange(a, a + len(s))] = 2.0
            v, i = torch.topk(s, 16, dim=1); I[a:a + len(s)] = i.cpu().numpy(); S[a:a + len(s)] = v.cpu().numpy(); del s
        gs = time.monotonic() - t
    finally:
        g.release()
    S[:, 0] = 1.0; np.savez(p, I=I, D=np.clip(1 - S, 0, 2).astype(np.float32)); (d / 'knn.json').write_text(json.dumps(dict(k=c, n=n, gpu_seconds=gs))); print('knn', c, n, round(gs), 's', flush=True)


def h1_place(c, procs=12):
    """References and queries placed at H1's arm positions for count c (tag @r200)."""
    from experiments.ruler_20261109 import e1 as E1, f1 as F1
    from experiments.ruler_20261109 import l1_lookup as L
    W = np.load(H1F / f'monet-k{c}' / ARM / 'world.npy'); assert np.isfinite(W).all()
    place(c, procs, W=W, tag='-' + ATAG)
    Qv = queries_v(); L.queries = lambda: Qv; V = unit_c(c); Vx = F1.f16(V); ex = np.load(OUT / f'q-top15-exact-k{c}.npy')
    Iq = F1.rerank(np.load(OUT / f'q-top50-pq32-k{c}.npy'), lambda s: Qv[s], Vx, len(Qv))
    np.save(OUT / f'query-exact-k{c}-{ATAG}.npy', E1.place_all(ex, W, V, True).astype(np.float32)); np.save(OUT / f'query-d50-k{c}-{ATAG}.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))


def _c150():
    """150-container spherical k-means over the 2^18 centroids, weighted by mass (T1's rule); a row's container is its nearest 2^18 centroid's."""
    p = OUT / 'containers150.u8.npy'
    if not p.exists():
        import faiss
        V = unit_c('18'); mass = np.load(OUT / 'mass-k18.npy').astype(np.float32)
        km = faiss.Kmeans(D, 150, niter=25, spherical=True, seed=20261114); km.train(V, weights=mass); _, c150 = km.index.search(V, 1); c150 = c150[:, 0]
        ids = np.load(OUT / 'top15-k18.i32.npy', mmap_mode='r'); lab = np.empty(NTOT, np.uint8)
        for a in range(0, NTOT, 1 << 22):
            lab[a:a + (1 << 22)] = c150[np.asarray(ids[a:a + (1 << 22), 0])]
        np.save(p, lab)
    return np.load(p)


LAYERS = ('network', 'uc', 'q4', 'exact-k18', 'exact-k20', 'exact-k21p', f'exact-k21p@{ATAG}', f'exact-k18@{ATAG}')


def occupancy(*maps):
    """Q7's leaf measures (T1's bisection) on a 20M sample of each reference layer, and inside 20 of 150 containers."""
    from experiments.ruler_20261109.t1 import grid_occupancy
    lab = _c150(); sz = np.bincount(lab, minlength=150); pick = np.argsort(sz)[np.linspace(0, 149, 20).round().astype(int)]
    sub = np.sort(np.random.default_rng(3).choice(NTOT, 20000000, replace=False)); (OUT / 'occupancy').mkdir(exist_ok=True)
    for m in (maps or LAYERS):
        p = OUT / 'occupancy' / f'{m.replace("exact-", "layer-")}.json'
        if p.exists():
            continue
        try:
            Y = map_coords(m)[1]
        except FileNotFoundError:
            print('missing', m); continue
        t = time.monotonic(); rec = dict(full=grid_occupancy(np.asarray(Y[sub], np.float64)), rows=int(len(sub))); rows = []
        for c in pick:
            r = grid_occupancy(np.asarray(Y[np.flatnonzero(lab == c)], np.float64)); r['members'] = int(sz[c]); rows.append(r)
        rec['containers'] = dict(share_in_leaves_over_300=float(np.mean([r['share_in_leaves_over_300'] for r in rows])), largest_leaf_median=float(np.median([r['largest_leaf'] for r in rows])),
                                 largest_leaf_max=int(max(r['largest_leaf'] for r in rows)), per_container=rows)
        p.write_text(json.dumps(rec, indent=1)); print('occupancy', m, rec['full'], {k: v for k, v in rec['containers'].items() if k != 'per_container'}, round(time.monotonic() - t), 's', flush=True)


def clip(*maps):
    """R1's CLIP second opinion at 69.7M (Q4's rule): CLIP similarity kept by each map's 15, paired against the 6M network."""
    import importlib.util
    from experiments.ruler_20261109 import r1
    spec = importlib.util.spec_from_file_location('mc', '/home/enjalot/code/latent-basemap/experiments/ruler_20261109/monet_clip.py')
    src = open(spec.origin).read().replace('\nmain()\n', '\n'); ns = {'__name__': 'mc'}; argv = sys.argv; sys.argv = sys.argv[:1]; exec(compile(src, spec.origin, 'exec'), ns); sys.argv = argv
    ctx = np.load(OUT / 'context' / f'context-{NTOT}.npz'); rrows = np.load(r1.UC / 'monet/roles/reference_clean.rows.u32.npy', mmap_mode='r'); qrows = r1.queries('monet')[2]
    maps = maps or sorted(m.name for m in (OUT / 'per-query').iterdir() if (m / f'{NTOT}.npz').exists())
    tops = {m: np.load(OUT / 'per-query' / m / f'{NTOT}.npz')['top15'] for m in maps}
    need = np.unique(np.concatenate([ctx['top_idx'][:, :15].ravel(), ctx['random_rows']] + [t.ravel() for t in tops.values()]))
    Cr = ns['read'](np.asarray(rrows[need]).astype(np.int64)); Cq = ns['read'](qrows); look = lambda idx: Cr[np.searchsorted(need, idx)]
    rand = (Cq @ look(ctx['random_rows']).T).mean(1); mc = lambda top: np.einsum('qd,qkd->qk', Cq, look(top)).mean(1)
    truth = mc(ctx['top_idx'][:, :15]); b = mc(tops['network']); rec = {}
    for m, t in tops.items():
        v = mc(t); ix = np.random.Generator(np.random.PCG64(20261111)).integers(0, len(v), size=(2000, len(v))); g = (v - b)[ix].mean(1) / (truth - rand)[ix].mean(1)
        rec[m] = dict(references=NTOT, clip_retention=float((v - rand).mean() / (truth - rand).mean()), gain_vs_network=float((v - b).mean() / (truth - rand).mean()),
                      gain_lo=float(np.quantile(g, .025)), gain_hi=float(np.quantile(g, .975))); print(m, rec[m], flush=True)
    (OUT / 'clip.json').write_text(json.dumps(rec, indent=1))


Q10D = OUT / 'q10'; PER = 500


def q10_fit():
    """env/emeans, GPU: Q10's rule on MONET at 69.7M: one centroid per 500 population rows, e-means 5 epochs spherical on 2M training rows."""
    import torch
    from faiss.contrib.e_means import Emeans
    d = Q10D / 'monet'; d.mkdir(parents=True, exist_ok=True)
    if (d / 'centroids.npy').exists():
        print('done'); return
    k = int(round(NTOT / PER)); x = np.load(OUT / 'train6m.f16.npy', mmap_mode='r'); X = np.asarray(x[:2000000], np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    g = _lease('q10-fit-monet69')
    try:
        Xt = torch.from_numpy(X).cuda(); del X; t = time.monotonic(); em = Emeans(Xt.shape[1], k, nepochs=5, seed=20261112, spherical=True); C, _ = em.train(Xt); wall = time.monotonic() - t
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); np.save(d / 'centroids.npy', C)
    (d / 'fit.json').write_text(json.dumps(dict(dataset='monet', population=NTOT, k=k, training_rows=2000000, wall_seconds=wall, peak_gib=peak), indent=1)); print('q10 fit', k, round(wall), 's', flush=True)


def q10_stream():
    """Pinned env, GPU: Q10's pass 2 over the 69.7M (nearest container centroid of every row, masses, per-(query, centroid) top 0.1% counts);
    the threshold and the true 15 come from Q4's context (same population, queries and order)."""
    import torch
    d = Q10D / 'monet'
    if (d / 'stream.npz').exists():
        print('done'); return
    C = np.load(d / 'centroids.npy'); k = len(C); ctx = np.load(OUT / 'context' / f'context-{NTOT}.npz'); t15 = ctx['top_idx'][:, :15]; Qv = queries_v(); nq = len(Qv)
    ntop = int(NTOT * 0.001); pop = Pop(); g = _lease('q10-stream-monet69'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Ct = torch.from_numpy(C).cuda(); Qt = torch.from_numpy(Qv.astype(np.float32)).cuda(); thr = torch.from_numpy(ctx['thr'][:, 0].astype(np.float32)).cuda()
        blk = max(256, (1 << 30) // k); CH = 1 << 20; lab = np.empty(NTOT, np.int32); counts = torch.zeros((nq, k), dtype=torch.int32, device='cuda')
        for a in range(0, NTOT, CH):
            x = torch.from_numpy(pop.read(a, min(a + CH, NTOT)).astype(np.float32)).cuda(); x /= x.norm(dim=1, keepdim=True)
            L = torch.cat([(x[c:c + blk] @ Ct.T).argmax(1) for c in range(0, len(x), blk)]); lab[a:a + len(x)] = L.int().cpu().numpy()
            for q0 in range(0, nq, 512):
                s = Qt[q0:q0 + 512] @ x.T; hit = s >= thr[q0:q0 + 512, None]; r, c = torch.nonzero(hit, as_tuple=True)
                counts[q0:q0 + 512].index_put_((r, L[c]), torch.ones_like(r, dtype=torch.int32), accumulate=True); del s, hit
            if (a // CH) % 10 == 0:
                print('q10 stream monet69', a, NTOT, round(time.monotonic() - t0), 's', flush=True)
        qc = torch.cat([torch.topk(Qt[c:c + 512] @ Ct.T, 2, dim=1).indices for c in range(0, nq, 512)]).cpu().numpy()
        G = torch.cat([torch.topk(Ct[c:c + blk] @ Ct.T, 16, dim=1).indices for c in range(0, k, blk)]).cpu().numpy()
        GS = torch.cat([torch.topk(Ct[c:c + blk] @ Ct.T, 16, dim=1).values for c in range(0, k, blk)]).cpu().numpy()
        counts = counts.cpu().numpy(); gpu_s = time.monotonic() - t0
    finally:
        g.release()
    self_ = G[:, 0] == np.arange(k); G = np.where(self_[:, None], G[:, 1:], G[:, :15]); GS = np.where(self_[:, None], GS[:, 1:], GS[:, :15])
    mass = np.bincount(lab, minlength=k); np.save(d / 'labels.npy', lab)
    np.savez_compressed(d / 'stream.npz', true15_centroid=lab[t15], query_centroids=qc, graph=G, graph_sim=GS, mass=mass, ntop=ntop, counts=counts)
    (d / 'stream.json').write_text(json.dumps(dict(population=NTOT, k=k, ntop=ntop, gpu_seconds=gpu_s, empty_centroids=int((mass == 0).sum()), top01_counted=int(counts.sum()), expected=ntop * nq,
                                                   threshold='Q4 context thr[:, 0]'), indent=1))


def q10_leiden():
    """env/cugraph: Q10's Leiden (and mass-weighted k-means) at 150, 512 and 2,048 containers, two seeds."""
    from experiments.ruler_20261109 import q10
    q10.OUT = Q10D; q10.leiden('monet')


def report():
    """Tables per tier, paired differences against the network and between counts, the pass line, flat vs parts at 2^20 (16M)."""
    K = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%'); rng = np.random.default_rng(20261115); out = dict(tables={}, paired={})
    maps = sorted(m.name for m in (OUT / 'per-query').iterdir() if m.is_dir())

    def pair(a, b, n):
        za, zb = np.load(OUT / 'per-query' / a / f'{n}.npz'), np.load(OUT / 'per-query' / b / f'{n}.npz'); r = {}
        for k in K:
            dd = 100 * (za[k] - zb[k]); dd = dd[~np.isnan(dd)]; ix = rng.integers(0, len(dd), size=(2000, len(dd))); r[k] = [float(dd.mean()), *map(float, np.quantile(dd[ix].mean(1), [.025, .975]))]
        return r
    for n in TIERS:
        z = {m: np.load(OUT / 'per-query' / m / f'{n}.npz') for m in maps if (OUT / 'per-query' / m / f'{n}.npz').exists()}
        out['tables'][str(n)] = {m: {k: 100 * float(np.nanmean(v[k])) for k in K} for m, v in z.items()}
        for m in z:
            if m != 'network':
                out['paired'][f'{n}|{m}-network'] = pair(m, 'network', n)
        for a, b in (('d50-k20', 'd50-k18'), ('d50-k21p', 'd50-k20'), ('d50-k21p', 'd50-k18'), ('exact-k20', 'exact-k18'), ('exact-k21p', 'exact-k20'), ('exact-k20', 'exact-k20p'), ('d50-k20', 'd50-k20p'),
                     ('d50-k21p@r200', 'd50-k21p'), ('d50-k18@r200', 'd50-k18'), ('exact-k21p@r200', 'exact-k21p'), ('exact-k18@r200', 'exact-k18')):
            if a in z and b in z:
                out['paired'][f'{n}|{a}-{b}'] = pair(a, b, n)
    T = out['tables'][str(NTOT)]; net = T['network']; line = {}
    for c in ('18', '20', '21p'):
        d, e = T.get(f'd50-k{c}'), T.get(f'exact-k{c}')
        if d and e:
            p = out['paired'][f'{NTOT}|d50-k{c}-network']
            line[c] = dict(top01_gain=p['in_top_0.1%'], kept_of_exact_gain=(d['in_top_0.1%'] - net['in_top_0.1%']) / (e['in_top_0.1%'] - net['in_top_0.1%']), r01_change=p['R0.1%'],
                           passes=bool(p['in_top_0.1%'][1] > 0 and (d['in_top_0.1%'] - net['in_top_0.1%']) >= .95 * (e['in_top_0.1%'] - net['in_top_0.1%']) and p['R0.1%'][0] >= -2))
    out['pass_line'] = line
    for f in ('masses', 'client', 'queries', 'clip', 'search', 'place-k21p', 'truth'):
        if (OUT / f'{f}.json').exists():
            out[f] = json.loads((OUT / f'{f}.json').read_text())
    out['occupancy'] = {p.stem: dict(full=json.loads(p.read_text())['full'], containers={k: v for k, v in json.loads(p.read_text())['containers'].items() if k != 'per_container'}) for p in sorted((OUT / 'occupancy').glob('*.json'))} if (OUT / 'occupancy').exists() else {}
    if (Q10D / 'monet' / 'leiden.json').exists():
        out['q10'] = json.loads((Q10D / 'monet' / 'leiden.json').read_text())
    (OUT / 'report.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out['pass_line'], indent=1))

if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
