"""Spherical e-means (faiss.contrib.e_means, GPU) streamed over a space, M1 / L2's rule (3 epochs, 65,536-row blocks in a
random block order, shuffled within blocks). Ruler e-means env (run.sh emeans).

  fit <space> <log2 k> [tag]     OUT/fits/<space>/<tag or k2^b>/centroids.npy + fit.json (wall, GPU seconds, passes 3)
"""
import json, os, queue, sys, threading, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, Cost, log, sd, space, unit, gpu_ledger, SEED  # noqa: E402

BLOCK = 65536


def fit(s, b, tag=None):
    import torch
    from faiss.contrib.e_means import Emeans
    b = int(b); k = 1 << b; d = sd('fits', s, tag or f'k2^{b}')
    if (d / 'centroids.npy').exists():
        print('done'); return
    sp = space(s); n = sp.n; S = SEED + b; rng = np.random.default_rng(S); init = np.sort(rng.choice(n, k, replace=False)); start = unit(sp.take(init))
    nblk = (n + BLOCK - 1) // BLOCK; rs = np.random.default_rng(S + 7); c = Cost(f'emeans-{s}-{b}')

    def blocks(order, depth=4):
        q = queue.Queue(depth); end = object()
        def work():
            for j in order:
                a = int(j) * BLOCK; x = unit(sp.take(np.arange(a, min(n, a + BLOCK)))); q.put(x[rs.permutation(len(x))])
            q.put(end)
        threading.Thread(target=work, daemon=True).start()
        while (x := q.get()) is not end:
            yield x
    from experiments.ruler_20261109.t2 import lease as Lz
    g = Lz(f'lance-fit-{s}-{b}'); t = time.monotonic(); rec = dict(space=s, k=k, rows=n, epochs=3, seed=S, spherical=True, streamed=True)
    try:
        torch.cuda.reset_peak_memory_stats(); em = Emeans(sp.dim, k, nepochs=3, seed=S, spherical=True); em.begin(n, torch.from_numpy(start).cuda()); del start
        B = int(em.recipe['batch_size']); P = 1 << 18; rec.update(batch_size=B, backend=str(em.recipe.get('assignment_backend')))
        for e, nrows in enumerate(em.recipe['epoch_rows']):
            fed = 0; inb = 0; buf = []
            for x in blocks(rng.permutation(nblk)):
                buf.append(x)
                while buf and fed < nrows:
                    cur = np.concatenate(buf) if len(buf) > 1 else buf[0]; buf = []
                    take = min(B - inb, nrows - fed, len(cur), P); piece, rest = cur[:take], cur[take:]
                    r = em.accumulate(torch.from_numpy(np.ascontiguousarray(piece)).cuda()); inb += take; fed += take
                    if inb == B or fed == nrows:
                        em.update(r); inb = 0
                    if len(rest):
                        buf = [rest]
                if fed >= nrows:
                    break
            em.end_epoch(); log('fit', s, b, 'epoch', e, round(time.monotonic() - t), 's')
        C = em.finalize(); torch.cuda.synchronize(); sec = time.monotonic() - t; rec.update(gpu_wall_s=sec, peak_bytes=int(torch.cuda.max_memory_allocated()))
    finally:
        g.release()
    C = unit(C.float().cpu().numpy()); assert np.isfinite(C).all() and len(C) == k; np.save(d / 'centroids.npy', C)
    gpu_ledger(f'emeans-{s}-2^{b}', sec, '3 epochs streamed (3 passes)'); rec.update(c.done(gpu_s=sec, passes=3)); (d / 'fit.json').write_text(json.dumps(rec, indent=1)); log('fit', rec)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
