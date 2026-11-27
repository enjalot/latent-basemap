"""Part D2: global spherical e-means on 100M MiniLM rows, streamed from the memmaps, 2^18 and 2^21 centroids, 3 epochs.

Rows: the first 33,333,334 of fineweb-edu and 33,333,333 each of RedPajama-V2 and the Pile, in that order
(the 150M benchmark corpora; raw float32 shards of 384 values, no header). Each pass visits every row once.
Order per pass: 65,536-row contiguous blocks in a fresh random order, rows shuffled within each batch
(a deviation from a per-row permutation, which would turn every batch into random single-row reads).
A reader thread fills a queue of pinned host batches; the GPU normalizes each batch and checks it is finite.

Forecast: after 10% of the first epoch of each fit, project 3 epochs; stop if the two fits together would
pass 3 GPU-stage hours. Outputs: d/d2-k<k>/{centroids.npy,fit.json}.
"""
import json, os, queue, sys, threading, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'd'
OVERFLOW = Path('/data/latent-basemap/ruler-20261109-overflow/d')  # used only if /data2 is under its 60 GiB floor at save time
E = '/data/embeddings/{}-chunked-120-all-MiniLM-L6-v2/train'
CORPORA = [('fineweb-edu-sample-10BT', 33333334), ('RedPajama-Data-V2-sample-10B', 33333333), ('pile-uncopyrighted', 33333333)]
D = 384; N = 100000000; BLOCK = 65536; PIECE = 1 << 20; SEED = 20261112; BUDGET_H = 3.0
SPENT_BEFORE_H = 0.13  # GPU time lost to the first 2^21 attempt (OOM in host memory) and the zero-row scan, charged to the budget


def zero_rows(rows):
    """Global ids of rows with zero norm (they cannot be put on the sphere); scanned once and saved."""
    p = OUT / 'd2-zero-rows.npy'
    if not p.exists():
        out = []; t = time.monotonic()
        for a in range(0, N, 1 << 20):
            x = rows.read(a, min(a + (1 << 20), N)); assert np.isfinite(x).all()
            out.append(a + np.flatnonzero(np.einsum('ij,ij->i', x, x) < 1e-12))
        z = np.concatenate(out).astype(np.int64); OUT.mkdir(parents=True, exist_ok=True); np.save(p, z)
        print('zero rows', len(z), 'scan', round(time.monotonic() - t), 's', flush=True)
    return np.load(p)


class Rows:
    """The 100M rows as one index space over lazily opened shard memmaps."""
    def __init__(self):
        self.parts = []  # (global start, memmap, local start)
        g = 0
        for name, want in CORPORA:
            got = 0
            for f in sorted(Path(E.format(name)).glob('data-*.npy')):
                if got >= want:
                    break
                m = np.memmap(f, dtype=np.float32, mode='r'); m = m.reshape(-1, D)
                take = min(len(m), want - got); self.parts.append((g, m[:take])); g += take; got += take
            assert got == want, (name, got)
        assert g == N
        self.starts = np.array([p[0] for p in self.parts])

    def read(self, a, b):
        out = []; i = int(np.searchsorted(self.starts, a, 'right') - 1)
        while a < b:
            s, m = self.parts[i]; e = min(b, s + len(m)); out.append(np.asarray(m[a - s:e - s])); a = e; i += 1
        return out[0] if len(out) == 1 else np.concatenate(out)


def batches(rows, B, rng, nrows, zero=None):
    """Yield float32 batches of exactly B rows (last one shorter) covering the first nrows of a block-permuted pass.
    Rows listed in `zero` are left out of every pass."""
    order = rng.permutation(-(-N // BLOCK)); buf = []; have = 0; sent = 0
    zero = np.empty(0, np.int64) if zero is None else zero
    for blk in order:
        a = int(blk) * BLOCK; b = min(a + BLOCK, N); x = rows.read(a, b)
        z = zero[(zero >= a) & (zero < b)]
        if len(z):
            x = np.delete(x, z - a, axis=0)
        buf.append(x); have += len(x)
        while have >= B and sent + B <= nrows:
            cat = np.concatenate(buf); out, rest = cat[:B], cat[B:]; buf = [rest]; have = len(rest)
            yield out[rng.permutation(B)]; sent += B
        if sent + B > nrows and have >= nrows - sent:
            break
    if nrows - sent > 0:
        cat = np.concatenate(buf)[:nrows - sent]; yield cat[rng.permutation(len(cat))]


def prefetch(gen, depth=4):
    q = queue.Queue(depth); done = object()
    def work():
        for x in gen:
            q.put(x)
        q.put(done)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not done:
        yield x


def fit(k, spent_h=0.0):
    import torch
    from faiss.contrib.e_means import Emeans
    k = int(k); name = f'd2-k{k}'; rows = Rows(); rng = np.random.default_rng(SEED + k)
    zero = zero_rows(rows); n_valid = N - len(zero)
    pick = rng.choice(N, k + 1000, replace=False); pick = np.sort(pick[~np.isin(pick, zero)][:k]); assert len(pick) == k
    t = time.monotonic()
    start = np.concatenate([rows.read(int(i), int(i) + 1) for i in pick]); init_read = time.monotonic() - t
    start /= np.linalg.norm(start, axis=1, keepdims=True); assert np.isfinite(start).all()
    em = Emeans(D, k, nepochs=3, seed=SEED, spherical=True)
    torch.cuda.reset_peak_memory_stats(); em.begin(n_valid, torch.from_numpy(start).cuda())
    B = em.recipe['batch_size']; rec = dict(k=k, rows=n_valid, zero_rows_excluded=int(len(zero)), corpora=CORPORA, block=BLOCK, batch_size=B, epoch_rows=em.recipe['epoch_rows'], init_read_seconds=init_read)
    print(name, 'batch', B, 'epoch_rows', em.recipe['epoch_rows'], flush=True)
    epochs = []; t0 = time.monotonic(); forecast = None
    for ep, nrows in enumerate(em.recipe['epoch_rows']):
        te = time.monotonic(); seen = 0; read_bytes = 0
        P = min(B, PIECE); per = B // P; it = prefetch(batches(rows, P, rng, nrows, zero), depth=3); nxt = next(it, None); j = 0
        while nxt is not None:  # a batch of B rows arrives as B/P pieces: accumulate each, update after the last
            x, nxt = nxt, next(it, None); j += 1
            xg = torch.from_numpy(x).cuda()
            nrm = xg.norm(dim=1, keepdim=True); assert bool(torch.isfinite(xg).all()) and bool((nrm > 0).all())
            r = em.accumulate(xg / nrm); seen += len(x); read_bytes += x.nbytes; del xg
            if j % per == 0 or nxt is None:
                em.update(r)
            if ep == 0 and forecast is None and seen >= 0.1 * nrows:
                torch.cuda.synchronize(); el = time.monotonic() - te
                forecast = el / (seen / nrows) * len(em.recipe['epoch_rows']) / 3600
                rec.update(forecast_hours_at_10pct=forecast, forecast_seconds_elapsed=el)
                print(name, f'forecast {forecast:.2f} h for 3 epochs (spent before this fit {spent_h:.2f} h)', flush=True)
                if forecast + spent_h > BUDGET_H:
                    rec.update(status='stopped at forecast'); _save(name, rec, None); print(name, 'STOPPED: forecast over budget', flush=True); return rec
        em.end_epoch(); torch.cuda.synchronize(); s = time.monotonic() - te
        epochs.append(dict(epoch=ep, rows=seen, seconds=s, read_gb_per_s=read_bytes / s / 1e9)); print(name, 'epoch', epochs[-1], flush=True)
    C = em.finalize(); torch.cuda.synchronize()
    C = C.float().cpu().numpy(); assert np.isfinite(C).all()
    rec.update(status='complete', epochs=epochs, fit_seconds=time.monotonic() - t0, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               assignment_backend=em.recipe['assignment_backend'], ivf_assisted=False, objective=[float(o) for o in getattr(em, 'obj', [])],
               rss_peak_kb=int(open('/proc/self/status').read().split('VmHWM:')[1].split()[0]), faiss=__import__('faiss').__version__, torch=torch.__version__)
    _save(name, rec, C); print(name, 'complete', round(rec['fit_seconds']), 's', flush=True)
    return rec


def _save(name, rec, C):
    free = os.statvfs('/data2'); free = free.f_bavail * free.f_frsize / 2**30
    base = OUT if free - (0 if C is None else C.nbytes / 2**30) >= 60 else OVERFLOW
    d = base / name; d.mkdir(parents=True, exist_ok=True); rec['saved_to'] = str(d)
    if C is not None:
        np.save(d / 'centroids.npy', C)
    (d / 'fit.json').write_text(json.dumps(rec, indent=1, default=str))


def main():
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id='ruler-d2'); g.acquire()
    try:
        spent = SPENT_BEFORE_H
        for k in (2**18, 2**21):
            done = [b / f'd2-k{k}' / 'fit.json' for b in (OUT, OVERFLOW) if (b / f'd2-k{k}' / 'fit.json').exists()]
            if done:
                spent += json.loads(done[0].read_text())['fit_seconds'] / 3600; continue
            r = fit(k, spent)
            if r.get('status') != 'complete':
                break
            spent += r['fit_seconds'] / 3600
    finally:
        g.release()


if __name__ == '__main__':
    main()
