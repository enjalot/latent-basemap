"""One training run of one arm (child of timed.py; one process per run).

  train.py <arm> <space> <k> <seed> [epochs] [threads]

Arms (all on the same sample, ct.sample(space, k), unit rows in the sample's order):
  lhrel   pylance 14.0.3 lance.util.KMeans(k, 'l2', max_iters=50).fit (release; hierarchical 16-way, no refinement,
          balance 0, unseeded)                                                       Lance env
  lh      lance-index (PR commit) train_kmeans, IVF build parameters: hierarchical 16-way, refine 0, balance 1.0,
          max_iters 50, seeded                                                       harness
  lhr     the same with refine_iters = 2 (the doc's "two iterations typically recover most of the gap")
  lflat   the same with hierarchical_k = 1 (flat Lloyd, max_iters 50)
  lem     native e-means of PR #11300 (EMeansParams { epochs }, default 5, FAISS 1.16 recipes)
  fem     faiss-cpu 1.16.0 contrib e_means NumpyEmeans, spherical, automatic recipe, default 5 epochs
  oemp    ours in parts (H2's rule on the CPU): sqrt(k) coarse spherical e-means cells (power of two) over the sample,
          exact assignment, then each cell's share of k (largest remainder) by spherical e-means on its own rows;
          3 epochs per level (the ruler's rule); faiss NumpyEmeans
  ogpu    ours flat on the GPU: faiss contrib Emeans (torch), spherical, 3 epochs, streamed from host memory  (emeans env)

Writes OUT/cents/<space>/k<k>/<arm>[-e<epochs>].s<seed>/centroids.f32.npy + train.json. Prints TRAIN_START / TRAIN_END
lines so the driver can confine its thread and load checks to the training itself.
"""
import json, os, resource, subprocess, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ct import OUT, log, sample, space, gather, chunks, save_centroids, unit  # noqa: E402

HARNESS = OUT / 'bin' / 'lance_harness'


def mark(what):
    print(f'{what} {time.time():.3f}', flush=True)


def cpu_now():
    t = os.times(); return t.user + t.system + t.children_user + t.children_system


def run_harness(X, k, mode, seed, threads, epochs=5.0, refine=0, dtype=np.float32, balance=1.0):
    tmp = OUT / 'tmp' / f'harness-{os.getpid()}.f32'
    args = [str(HARNESS), '--k', str(k), '--mode', mode, '--hk', '16', '--refine', str(refine), '--epochs', str(epochs), '--max-iters', '50',
            '--balance', '0' if mode == 'emeans' else str(balance), '--seed', str(seed), '--threads', str(threads), '--out', str(tmp)]
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    if isinstance(X, tuple):                       # (space, rows): gather and stream chunk by chunk (no copy held here)
        sp, rows = X; n, d = len(rows), sp.dim; p.stdin.write(np.array([n, d, 2 if dtype == np.float16 else 4], '<u8').tobytes())
        for a, x in chunks(sp, rows):
            p.stdin.write(np.ascontiguousarray(x, dtype).tobytes())
    else:
        n, d = X.shape; p.stdin.write(np.array([n, d, 2 if dtype == np.float16 else 4], '<u8').tobytes())
        for a in range(0, n, 1 << 18):
            p.stdin.write(np.ascontiguousarray(X[a:a + (1 << 18)], dtype).tobytes())
    p.stdin.close(); out = p.stdout.read().decode(); rc = p.wait()      # TRAIN_START / TRAIN_END come from inside the harness (stderr)
    assert rc == 0, f'harness exit {rc}'
    rec = json.loads(out.strip().splitlines()[-1]); C = np.fromfile(tmp, '<f4').reshape(k, d); tmp.unlink()
    assert rec['finite'] and rec['k'] == k and rec['n'] == n
    return C, rec


def emeans_cpu(X, k, epochs, seed, threads, spherical=True):
    import faiss
    from faiss.contrib.e_means import NumpyEmeans
    faiss.omp_set_num_threads(threads)
    assert X.dtype == np.float32 and X.flags.c_contiguous      # no upcast inside the timed call
    em = NumpyEmeans(X.shape[1], k, nepochs=epochs, seed=seed, spherical=spherical); C, lab = em.train(X)
    return C, lab, dict(batch_size=int(em.recipe['batch_size']), alpha0=float(em.recipe['alpha0']), epoch_rows=[int(r) for r in em.recipe['epoch_rows']],
                        batch_law=em.recipe.get('batch_law'), n_splits=int(em.n_splits))


def alloc(sz, K):
    q = K * sz / sz.sum(); kc = np.floor(q).astype(int); kc[np.argsort(-(q - kc))[:K - kc.sum()]] += 1; assert kc.sum() == K and (kc <= sz).all(); return kc


COARSE_PER = 2048   # coarse level fitted on the first 2,048 x cells rows of the (random-order) sample, as H2 fitted on 2M


def parts(X, k, epochs, seed, threads):
    """H2's in-parts fit on the CPU: coarse cells (sqrt k, power of two), exact assignment of every sample row, then each
    cell's share of k (largest remainder) fitted by spherical e-means on its own rows. X may be float16 (converted per
    chunk / per cell)."""
    import faiss
    faiss.omp_set_num_threads(threads); n = len(X)
    c = 1 << int(round(np.log2(np.sqrt(k)))); m = min(n, COARSE_PER * c)
    Cc, _, rc = emeans_cpu(unit(X[:m]), c, epochs, seed, threads); Cc = unit(Cc)
    ix = faiss.IndexFlatIP(X.shape[1]); ix.add(Cc); lab = np.empty(n, np.int64)
    for a in range(0, n, 1 << 18):
        lab[a:a + (1 << 18)] = ix.search(unit(X[a:a + (1 << 18)]), 1)[1][:, 0]
    sz = np.bincount(lab, minlength=c); kc = alloc(sz, k); o = np.argsort(lab, kind='stable'); st = np.r_[0, np.cumsum(sz)]; out = []
    for j in range(c):
        if kc[j] == 0:
            continue
        Xj = unit(X[np.sort(o[st[j]:st[j + 1]])])
        if kc[j] >= len(Xj):
            out.append(Xj[:kc[j]]); continue
        Cj, _, _ = emeans_cpu(Xj, int(kc[j]), epochs, seed + 1 + j, threads); out.append(Cj)
    C = unit(np.concatenate(out)); return C, dict(coarse_cells=c, coarse_fit_rows=m, coarse_recipe=rc, cell_rows_min=int(sz.min()), cell_rows_max=int(sz.max()),
                                                 cell_k_max=int(kc.max()), cell_k_min=int(kc.min()), per_level_epochs=epochs,
                                                 row_visits_per_row=epochs * m / n + 1 + epochs)


def ogpu(X, k, epochs, seed):
    import torch
    from faiss.contrib.e_means import Emeans
    from ct import lease
    rng = np.random.default_rng(seed); init = unit(X[np.sort(rng.choice(len(X), k, replace=False))])
    g = lease(f'ogpu-{k}'); t = time.monotonic()
    try:
        mark('TRAIN_START'); torch.cuda.reset_peak_memory_stats(); em = Emeans(X.shape[1], k, nepochs=epochs, seed=seed, spherical=True); em.begin(len(X), torch.from_numpy(init).cuda())
        B = int(em.recipe['batch_size']); P = 1 << 18 if k <= 1 << 18 else 1 << 16; n = len(X)
        for e, rows in enumerate(em.recipe['epoch_rows']):
            perm = np.random.default_rng(seed + 100 + e).permutation(n // 65536 + 1); fed = 0; inb = 0
            for j in perm:                       # 65,536-row blocks in a fresh random order (the ruler's D2 rule)
                a = int(j) * 65536; blk = X[a:min(n, a + 65536)]
                while len(blk) and fed < rows:
                    take = min(B - inb, rows - fed, len(blk), P); r = em.accumulate(torch.from_numpy(unit(blk[:take])).cuda()); blk = blk[take:]; inb += take; fed += take
                    if inb == B or fed == rows:
                        em.update(r); inb = 0
                if fed >= rows:
                    break
            em.end_epoch()
        C = em.finalize(); torch.cuda.synchronize(); sec = time.monotonic() - t; mark('TRAIN_END')
        info = dict(batch_size=B, backend=str(em.recipe.get('assignment_backend')), peak_gpu_bytes=int(torch.cuda.max_memory_allocated()), gpu_wall_s=sec)
    finally:
        g.release()
    from ct import gpu_ledger
    gpu_ledger(f'ogpu-{k}-s{seed}', sec, 'trainer arm O-gpu'); return unit(C.float().cpu().numpy()), info


LANCE_COMMIT = '0ff3c113471dd115621a17a87ac0083f093997f7 (PR #11300 head; base 30e038a05c8b, 15.0.0-beta.25)'


def parse(arm):
    """arm grammar: base[-b0][-l2]  (b0: balance penalty 0 for the Lance k-means arms; l2: Euclidean F-em)"""
    w = arm.split('-'); base = w[0]; assert base in ('lhrel', 'lh', 'lhr', 'lflat', 'lem', 'fem', 'oemp', 'ogpu'), arm
    # x: Lance's approximate (HNSW over centroids) assignment inside k-means switched off; must run in env lancex
    assert ('x' in w[1:]) == (os.environ.get('LANCE_USE_HNSW_SPEEDUP_INDEXING') == 'disabled'), 'arm suffix -x <=> run.sh lancex'
    return base, 'b0' in w[1:], 'l2' in w[1:]


def tag_of(arm, sweep):
    """sweep value: epochs for the e-means arms, refinement iterations for lhr (tag -r<n>)"""
    if sweep in (None, '', '-'):
        return arm
    return f'{arm}-r{int(float(sweep))}' if parse(arm)[0] == 'lhr' else f'{arm}-e{float(sweep):g}'


def main(arm, s, k, seed, sweep=None, threads=12):
    k = int(k); seed = int(seed); threads = int(threads); sp = space(s); rows = sample(s, k)
    base, b0, l2 = parse(arm); tag = tag_of(arm, sweep); sw = None if sweep in (None, '', '-') else float(sweep)
    ep = sw if base in ('lem', 'fem', 'oemp', 'ogpu') and sw is not None else {'lem': 5.0, 'fem': 5.0, 'oemp': 3.0, 'ogpu': 3.0}.get(base)
    refine = int(sw) if base == 'lhr' and sw is not None else (2 if base == 'lhr' else 0)
    big = k == 262144 and s != 'm128'           # 262,144 on Wikipedia and MONET: the float16 whole-corpus regime (only lh, lhr, oemp, ogpu); 65,536 stays float32
    assert not (big and base in ('lhrel', 'lflat', 'lem', 'fem')), 'flat / release arms do not run in the float16 regime'
    t0 = time.monotonic()
    X = (sp, rows) if base in ('lh', 'lhr', 'lflat', 'lem') else gather(sp, rows, np.float16 if big else np.float32); load_s = time.monotonic() - t0
    log('loaded', s, k, len(rows), 'streamed' if isinstance(X, tuple) else (X.shape, X.dtype), round(load_s), 's')
    lance_arm = base in ('lh', 'lhr', 'lflat', 'lem')
    rec = dict(arm=base, tag=tag, sample_rows=len(rows), dim=sp.dim, input_dtype='float16' if big else 'float32', threads=threads, epochs=ep, load_s=load_s,
               balance_factor=(0.0 if (b0 or base == 'lem') else 1.0) if lance_arm else (0.0 if base == 'lhrel' else None),
               seeded=base != 'lhrel', seed_used=None if base == 'lhrel' else seed,
               objective='spherical e-means' if base in ('fem', 'oemp', 'ogpu') and not l2 else ('Euclidean e-means on unit rows' if base in ('lem', 'fem') else 'Euclidean (L2) k-means on unit rows'),
               lance=('pylance 14.0.3 release' if base == 'lhrel' else LANCE_COMMIT) if base in ('lhrel', 'lh', 'lhr', 'lflat', 'lem') else None,
               refine_iters=refine if base in ('lh', 'lhr') else None, harness_version=2,
               lance_hnsw_speedup_in_kmeans='disabled' if os.environ.get('LANCE_USE_HNSW_SPEEDUP_INDEXING') == 'disabled' else 'auto (on when k x d >= 1e6)')
    if lance_arm:
        mode = {'lh': 'hier', 'lhr': 'hier', 'lflat': 'flat', 'lem': 'emeans'}[base]
        C, h = run_harness(X, k, mode, seed, threads, epochs=ep or 5.0, refine=refine, dtype=np.float16 if big else np.float32, balance=0.0 if b0 else 1.0)
        rec.update(harness=h, train_wall_s=h['train_wall_s'], train_cpu_s=h['train_cpu_s'], lloyd_iterations_total=h['progress_callbacks'] if base != 'lem' else None,
                   epochs_reported=h['progress_callbacks'] if base == 'lem' else None)
    elif base == 'lhrel':
        import lance
        from lance.util import KMeans
        assert X.dtype == np.float32
        km = KMeans(k, metric_type='l2', max_iters=50); c0 = cpu_now(); mark('TRAIN_START'); t = time.monotonic(); km.fit(X); w = time.monotonic() - t; mark('TRAIN_END'); cpu = cpu_now() - c0
        C = np.stack(km.centroids.to_numpy(zero_copy_only=False)).astype(np.float32); rec.update(train_wall_s=w, train_cpu_s=cpu, pylance=lance.__version__, lloyd_iterations_total='not exposed by lance.util.KMeans')
    elif base in ('fem', 'oemp'):
        c0 = cpu_now(); mark('TRAIN_START'); t = time.monotonic()
        if base == 'fem':
            C, _, info = emeans_cpu(X, k, ep, seed, threads, spherical=not l2)
        else:
            C, info = parts(X, k, ep, seed, threads)
        w = time.monotonic() - t; mark('TRAIN_END'); cpu = cpu_now() - c0; rec.update(info, train_wall_s=w, train_cpu_s=cpu)
        if base == 'oemp' and big:
            rec['note'] = 'float16 storage; each coarse chunk and each cell is converted to float32 inside the timed call (streaming design)'
    elif base == 'ogpu':
        C, info = ogpu(X, k, int(ep), seed); rec.update(info, train_wall_s=info['gpu_wall_s'], train_cpu_s=None)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; ruc = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    rec.update(peak_rss_gib=round(max(ru, ruc), 2), rss_note='ru_maxrss counts memmap pages of the source; the driver records anonymous memory')
    rec = save_centroids(s, k, tag, seed, C, rec); log('trained', json.dumps({x: rec[x] for x in ('tag', 'train_wall_s', 'train_cpu_s', 'returns', 'balance_factor', 'objective')}))


if __name__ == '__main__':
    main(*sys.argv[1:])
