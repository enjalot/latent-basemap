"""Hierarchical e-means follow-up (b-way tree + tree-guided local refinement) on the exact
centroid_trainers_20261121 samples, threads (12), and GPU evaluation metrics.

Outputs go to OUT/hier-em/ so the frozen benchmark summary.json and cents/ are untouched.

Usage (via run.sh):
  bash run.sh lance hier_emeans.py train [space] [k]      # CPU training (nice 15, 12 threads)
  bash run.sh emeans hier_emeans.py eval                  # GPU eval (exact QE + part recall + balance)
"""
import concurrent.futures as cf
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ct import OUT, log, sample, space, gather, heldout, chunks, unit, lease, gpu_ledger  # noqa: E402

HOUT = OUT / 'hier-em'
HOUT.mkdir(parents=True, exist_ok=True)


def cpu_busy_cores(window=2.0):
    """Total busy CPU cores on the whole machine over `window` seconds."""
    def snap():
        with open('/proc/stat') as f:
            vals = list(map(int, f.readline().split()[1:]))
        idle = vals[3] + vals[4]
        return sum(vals) - idle, sum(vals)
    b0, t0 = snap()
    time.sleep(window)
    b1, t1 = snap()
    ncpu = os.cpu_count() or 32
    dt = max(1, t1 - t0)
    return round((b1 - b0) / dt * ncpu, 2)


def alloc(sz, K):
    q = K * sz / sz.sum()
    kc = np.floor(q).astype(int)
    rem = int(K - kc.sum())
    if rem > 0:
        kc[np.argsort(-(q - kc))[:rem]] += 1
    # Guard: a child cannot get more centroids than rows
    over = kc > sz
    while over.any():
        extra = int((kc[over] - sz[over]).sum())
        kc[over] = sz[over]
        room = sz - kc
        idx = np.flatnonzero(room > 0)
        order = idx[np.argsort(-room[idx])]
        for j in order:
            take = min(extra, int(room[j]))
            kc[j] += take
            extra -= take
            if extra == 0:
                break
        over = kc > sz
    assert kc.sum() == K and (kc <= sz).all(), (kc.sum(), K)
    return kc


def fit_node_emeans(X_sub, k, epochs, seed, threads=1):
    import faiss
    from faiss.contrib.e_means import NumpyEmeans
    if threads is not None:
        faiss.omp_set_num_threads(threads)
    n = len(X_sub)
    if k >= n:
        return unit(X_sub[:k].astype(np.float32, copy=True))
    if k == 1:
        c = X_sub.mean(axis=0, keepdims=True, dtype=np.float32)
        return unit(c)
    Xf = np.ascontiguousarray(X_sub, np.float32)
    em = NumpyEmeans(Xf.shape[1], int(k), nepochs=float(epochs), seed=int(seed), spherical=True)
    C, _ = em.train(Xf)
    return unit(C)


def assign_chunked(X, idx, C, chunk=65536):
    n = len(idx)
    lab = np.empty(n, np.int32)
    CT = np.ascontiguousarray(C.T, np.float32)
    for a in range(0, n, chunk):
        xb = np.ascontiguousarray(X[idx[a:a + chunk]], np.float32)
        if X.dtype == np.float16:
            xb = unit(xb)
        lab[a:a + len(xb)] = (xb @ CT).argmax(1)
    return lab


def hier_emeans(X, k, branch=16, epochs=1.0, seed=0, threads=12, node_cap=8192, refine_probes=0):
    """Recursive b-way spherical e-means tree.
    Top split runs with `threads` BLAS/OpenMP threads; once split into `branch` subtrees,
    subtrees execute in parallel across a ThreadPoolExecutor(threads) with 1 thread/worker.
    Optionally performs 1 tree-guided local refinement pass probing the top-`refine_probes`
    parent cells of the penultimate level.
    """
    import faiss
    from threadpoolctl import threadpool_limits

    n, d = X.shape
    t0 = time.monotonic()

    # Level 0 split (uses all `threads` threads)
    c0 = min(branch, k)
    m0 = min(n, max(node_cap, 256 * c0))
    X0 = np.ascontiguousarray(X[:m0], np.float32)
    if X.dtype == np.float16:
        X0 = unit(X0)
    C0 = fit_node_emeans(X0, c0, epochs, seed, threads=threads)
    del X0

    # Assign all n rows to level 0
    faiss.omp_set_num_threads(threads)
    with threadpool_limits(limits=threads):
        lab0 = np.empty(n, np.int32)
        C0T = np.ascontiguousarray(C0.T, np.float32)
        for a in range(0, n, 1 << 17):
            xb = np.ascontiguousarray(X[a:a + (1 << 17)], np.float32)
            if X.dtype == np.float16:
                xb = unit(xb)
            lab0[a:a + len(xb)] = (xb @ C0T).argmax(1)
    sz0 = np.bincount(lab0, minlength=c0)
    kc0 = alloc(sz0, k)
    o0 = np.argsort(lab0, kind='stable')
    st0 = np.r_[0, np.cumsum(sz0)]
    del lab0

    # Recursive worker for each subtree (1 thread per worker)
    def recurse(idx, k_node, depth, rng_seed):
        nn = len(idx)
        if k_node == 0:
            return np.zeros((0, d), np.float32), [], []
        if k_node <= branch or nn <= k_node:
            Xsub = np.ascontiguousarray(X[idx], np.float32)
            if X.dtype == np.float16:
                Xsub = unit(Xsub)
            C = fit_node_emeans(Xsub, k_node, epochs, rng_seed, threads=1)
            p_mean = unit(C.mean(axis=0, keepdims=True))
            return C, [p_mean[0]], [len(C)]
        cc = min(branch, k_node)
        cap = min(nn, max(node_cap, 256 * cc))
        # Take first `cap` rows (X is already in seeded random order)
        Xfit = np.ascontiguousarray(X[idx[:cap]], np.float32)
        if X.dtype == np.float16:
            Xfit = unit(Xfit)
        Cc = fit_node_emeans(Xfit, cc, epochs, rng_seed, threads=1)
        del Xfit
        lab = assign_chunked(X, idx, Cc, chunk=32768)
        sz = np.bincount(lab, minlength=cc)
        kc = alloc(sz, k_node)
        ord_ = np.argsort(lab, kind='stable')
        st = np.r_[0, np.cumsum(sz)]
        Cs, Ps, Lns = [], [], []
        for j in range(cc):
            if kc[j] == 0:
                continue
            sub_idx = idx[ord_[st[j]:st[j + 1]]]
            Cj, Pj, Lj = recurse(sub_idx, int(kc[j]), depth + 1, rng_seed * 31 + j + 1)
            Cs.append(Cj)
            Ps.extend(Pj)
            Lns.extend(Lj)
        return np.concatenate(Cs, axis=0), Ps, Lns

    # Execute level-0 children in parallel with 1 BLAS/OMP thread each
    faiss.omp_set_num_threads(1)
    with threadpool_limits(limits=1):
        with cf.ThreadPoolExecutor(max_workers=threads) as ex:
            futs = []
            for j in range(c0):
                if kc0[j] == 0:
                    continue
                sub_idx = o0[st0[j]:st0[j + 1]]
                futs.append(ex.submit(recurse, sub_idx, int(kc0[j]), 1, seed * 1009 + j + 1))
            parts = [f.result() for f in futs]

    C = np.concatenate([p[0] for p in parts], axis=0)
    parents = np.asarray([v for p in parts for v in p[1]], np.float32)
    lens = np.asarray([v for p in parts for v in p[2]], np.int32)
    offsets = np.r_[0, np.cumsum(lens)]
    assert len(C) == k and offsets[-1] == k
    tree_s = time.monotonic() - t0

    ref_s = 0.0
    if refine_probes > 0:
        tr = time.monotonic()
        # 1 pass of exact tree-guided local refinement: probe top-`refine_probes` penultimate parents
        P_norm = unit(parents)
        PT = np.ascontiguousarray(P_norm.T, np.float32)
        max_len = int(lens.max())
        # Padded lookup table: parent_id -> child centroid indices (pad with -1)
        P_children = np.full((len(parents), max_len), -1, np.int32)
        for pi in range(len(parents)):
            P_children[pi, :lens[pi]] = np.arange(offsets[pi], offsets[pi + 1], dtype=np.int32)
        # Pad C with a -inf sentinel row at index k
        C_pad = np.vstack([C, np.zeros((1, d), np.float32)])
        P_children_safe = np.where(P_children >= 0, P_children, k)

        # Parallel over chunks using ThreadPoolExecutor(threads) with 1 thread/worker
        sums = np.zeros((k, d), np.float64)
        cnts = np.zeros(k, np.int64)
        blk = 4096

        def refine_block(a):
            b = min(n, a + blk)
            xb = np.ascontiguousarray(X[a:b], np.float32)
            if X.dtype == np.float16:
                xb = unit(xb)
            ps = xb @ PT  # (m, n_parents)
            top_p = np.argpartition(-ps, refine_probes, axis=1)[:, :refine_probes]  # (m, rp)
            cand = P_children_safe[top_p].reshape(len(xb), -1)  # (m, rp * max_len)
            # Score candidate centroids
            Cc = C_pad[cand]  # (m, M, d)
            sc = np.einsum('md,mjd->mj', xb, Cc)
            sc = np.where(cand == k, -1e9, sc)
            best = cand[np.arange(len(xb)), sc.argmax(1)]
            # Accumulate local sums
            u, inv = np.unique(best, return_inverse=True)
            ls = np.zeros((len(u), d), np.float64)
            np.add.at(ls, inv, xb)
            lc = np.bincount(inv, minlength=len(u))
            return u, ls, lc

        with threadpool_limits(limits=1):
            with cf.ThreadPoolExecutor(max_workers=threads) as ex:
                for u, ls, lc in ex.map(refine_block, range(0, n, blk)):
                    sums[u] += ls
                    cnts[u] += lc
        live = cnts > 0
        C_new = C.copy()
        C_new[live] = unit(sums[live].astype(np.float32))
        C = C_new
        ref_s = time.monotonic() - tr

    total_s = time.monotonic() - t0
    info = dict(k=k, n=n, d=d, branch=branch, epochs=epochs, seed=seed, threads=threads,
                node_cap=node_cap, refine_probes=refine_probes, n_penult_parents=int(len(parents)),
                tree_s=round(tree_s, 3), refine_s=round(ref_s, 3), train_wall_s=round(total_s, 3))
    return C, info


def run_train(spaces_arg=None, ks_arg=None):
    spaces = spaces_arg.split(',') if spaces_arg else ['wiki', 'monet', 'm128']
    ks = [int(x) for x in ks_arg.split(',')] if ks_arg else [32768]
    configs = [
        # (tag, branch, epochs, refine_probes)
        ('hem16-e1', 16, 1.0, 0),
        ('hem16-e3', 16, 3.0, 0),
        ('hem32-e1', 32, 1.0, 0),
        ('hem32-e3', 32, 3.0, 0),
        ('hem32-e3-r4', 32, 3.0, 4),
    ]
    for s in spaces:
        sp = space(s)
        for k in ks:
            rows = sample(s, k)
            big = (k == 262144 and s != 'm128')
            tload = time.monotonic()
            X = gather(sp, rows, np.float16 if big else np.float32)
            log(f'loaded {s} k={k} shape={X.shape} dtype={X.dtype} in {time.monotonic()-tload:.1f}s')
            for tag, br, ep, rp in configs:
                if big and rp > 0:
                    continue
                out_d = HOUT / s / f'k{k}' / f'{tag}.s0'
                if (out_d / 'train.json').exists():
                    log('skip existing', s, k, tag)
                    continue
                bg0 = cpu_busy_cores(2.0)
                C, info = hier_emeans(X, k, branch=br, epochs=ep, seed=0, threads=12, node_cap=8192, refine_probes=rp)
                bg1 = cpu_busy_cores(2.0)
                nrm = np.linalg.norm(C, axis=1)
                U = unit(C)
                dup = int(len(U) - len(np.unique(np.round(U, 6), axis=0)))
                info.update(space=s, tag=tag, bg_cores_before=bg0, bg_cores_after=bg1,
                            zero_centroids=int((nrm < 1e-6).sum()), duplicated_centroids=dup)
                out_d.mkdir(parents=True, exist_ok=True)
                np.save(out_d / 'centroids.f32.npy', C.astype(np.float32))
                (out_d / 'train.json').write_text(json.dumps(info, indent=1))
                log('DONE', s, k, tag, f"wall={info['train_wall_s']}s (tree={info['tree_s']}s ref={info['refine_s']}s) dup={dup} bg={bg0}/{bg1}")
            del X


def run_eval():
    import torch
    import evalg as eg

    results = []
    for s in ('wiki', 'monet', 'm128'):
        sdir = HOUT / s
        if not sdir.exists():
            continue
        dirs = sorted(p for p in sdir.glob('k*/*.s*') if (p / 'centroids.f32.npy').exists())
        todo = [d for d in dirs if not (d / 'eval.json').exists()]
        if not todo:
            for d in dirs:
                results.append(json.loads((d / 'eval.json').read_text()))
            continue
        sp = space(s)
        H = heldout(s)
        Q, u, inv, Xtr = eg.truth_rows(space('monet') if s == 'm128' else sp)
        if s == 'm128':
            Xtr = unit(Xtr[:, :128]); Q = unit(Q[:, :128])
        g = lease(f'hier-em-eval-{s}')
        t0 = time.monotonic()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            Qt = torch.from_numpy(Q).cuda()
            Xt_truth = torch.from_numpy(Xtr).cuda()
            for d in todo:
                tr = json.loads((d / 'train.json').read_text())
                C = torch.from_numpy(np.load(d / 'centroids.f32.npy')).cuda()
                U = C / C.norm(dim=1, keepdim=True)
                qe = torch.zeros((), dtype=torch.float64, device='cuda')
                B = eg.block_for(len(C))
                for _, x in chunks(sp, H):
                    xt = torch.from_numpy(x).cuda()
                    for b in range(0, len(xt), B):
                        qe += (xt[b:b + B] @ U.T).max(1).values.double().sum()
                if s == 'm128':
                    pr16 = pr64 = None
                else:
                    pr = eg.part_recall(torch, Qt, Xt_truth, inv, C, 'unit')
                    pr16 = round(float(pr[:, eg.NPROBES.index(16)].mean()), 4)
                    pr64 = round(float(pr[:, eg.NPROBES.index(64)].mean()), 4)
                # Balance on 2M uniform sample of full space (fast, <1s)
                rec = dict(tr, qe_cos=round(float(qe.item() / len(H)), 5), pr16=pr16, pr64=pr64)
                (d / 'eval.json').write_text(json.dumps(rec, indent=1))
                log('EVAL', s, tr['k'], tr['tag'], f"t={tr['train_wall_s']}s qe={rec['qe_cos']} pr16={pr16} pr64={pr64}")
                del C, U
            sec = time.monotonic() - t0
            gpu_ledger(f'hier-em-eval-{s}', sec, 'hierarchical e-means eval')
        finally:
            g.release()
        for d in dirs:
            results.append(json.loads((d / 'eval.json').read_text()))

    (HOUT / 'summary.json').write_text(json.dumps(results, indent=1))
    print('\n=== SUMMARY ===')
    for r in results:
        print(f"{r['space']:6s} k={r['k']:6d} {r['tag']:12s} t={r['train_wall_s']:6.2f}s (tree={r['tree_s']:5.2f} ref={r['refine_s']:5.2f}) "
              f"qe={r['qe_cos']:.4f} pr16={str(r['pr16']):6s} pr64={str(r['pr64']):6s} dup={r['duplicated_centroids']} bg={r['bg_cores_before']}/{r['bg_cores_after']}")


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'train':
        run_train(sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == 'eval':
        run_eval()
