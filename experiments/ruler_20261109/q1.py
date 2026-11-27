"""Queue Q1: the 100M MiniLM centroid file at 2^21, with assignments and masses.

D2 kept its 2^21 centroids (centroids.npy, fit.json) but not assignments or masses, so this reuses them and runs
one assignment pass over the same 100M rows (D2's Rows, zero rows excluded). Outputs, in f/q1/:
assign.u32.npy (100M, nearest centroid; zero rows = 2^32-1), cos.f16.npy (cosine to it), mass.npy,
and q1.json with the mass distribution. 2^23 is not fitted: F3 did not run.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import d2

OUT = Path('/data2/latent-basemap-research/ruler-20261109/f/q1')
CENT = Path('/data/latent-basemap/ruler-20261109-overflow/d/d2-k2097152/centroids.npy')


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def main():
    import torch
    from experiments.ruler_20261109.f4 import lease
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'q1.json').exists():
        print('done'); return
    rows = d2.Rows(); zero = np.load(d2.OUT / 'd2-zero-rows.npy'); C = np.load(CENT).astype(np.float32); K = len(C)
    lab = np.lib.format.open_memmap(OUT / 'assign.u32.npy', mode='w+', dtype=np.uint32, shape=(d2.N,))
    cos = np.lib.format.open_memmap(OUT / 'cos.f16.npy', mode='w+', dtype=np.float16, shape=(d2.N,))
    g = lease('q1'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True  # TF32 assignment, as D2's Triton e-means passes; ties may flip, masses are a distribution
        Ct = torch.from_numpy(C).cuda(); Ct /= Ct.norm(dim=1, keepdim=True); piece = 1 << 20
        for a in range(0, d2.N, piece):
            x = torch.from_numpy(rows.read(a, min(a + piece, d2.N))).cuda(); n = x.norm(dim=1, keepdim=True); ok = (n[:, 0] > 1e-6)
            x = x / n.clamp(min=1e-12); best = torch.empty(len(x), dtype=torch.int64, device='cuda'); val = torch.empty(len(x), device='cuda')
            for b in range(0, len(x), 512):  # 512 x 2^21 x 4 B = 4.3 GB score block
                s = x[b:b + 512] @ Ct.T; v, i = s.max(1); best[b:b + 512] = i; val[b:b + 512] = v
            best[~ok] = -1
            lab[a:a + len(x)] = best.cpu().numpy().astype(np.int64).astype(np.uint32); cos[a:a + len(x)] = val.cpu().numpy().astype(np.float16)
            if (a // piece) % 10 == 0:
                print('assigned', a + len(x), round(time.monotonic() - t0), 's', flush=True)
        gpu_s = time.monotonic() - t0
    finally:
        g.release()
    lab.flush(); cos.flush()
    L = np.load(OUT / 'assign.u32.npy', mmap_mode='r'); valid = np.asarray(L) != np.uint32(2**32 - 1)
    assert int((~valid).sum()) == len(zero), ((~valid).sum(), len(zero))
    mass = np.bincount(np.asarray(L)[valid].astype(np.int64), minlength=K); np.save(OUT / 'mass.npy', mass)
    occ = mass[mass > 0]
    rec = dict(centroids=K, rows=int(valid.sum()), zero_rows=int(len(zero)), empty_centroids=int((mass == 0).sum()), gpu_seconds=gpu_s,
               mass=dict(mean=float(occ.mean()), median=float(np.median(occ)), p1=float(np.quantile(occ, .01)), p99=float(np.quantile(occ, .99)), max=int(occ.max()), gini=gini(occ),
                         share_under_8=float((mass < 8).mean()), share_over_200=float((mass > 200).mean())),
               mean_cosine=float(np.asarray(np.load(OUT / 'cos.f16.npy', mmap_mode='r')[::97], np.float32)[valid[::97]].mean()),
               source=str(CENT), matmul='TF32', not_fitted='2^23: F3 did not run, so nothing favors more centroids')
    (OUT / 'q1.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1), flush=True)


if __name__ == '__main__':
    main()
