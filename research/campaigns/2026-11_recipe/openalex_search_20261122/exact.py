"""Exact cosine top-k of any query set within the 18,273,675 rows (float32 on unit rows, torch CPU, chunked).

  dev [k]          the 4,096 development queries -> exact/dev-top<k>.npz (idx = row index i, sim)
  file <npy> [k]   queries from a .npy of unit float32 vectors -> <npy stem>.top<k>.npz beside it
"""
import json, sys, time
from pathlib import Path

import numpy as np

from common import OUT, STORE, N, D, Cost, log, rows, qcache

EX = OUT / 'exact'; EX.mkdir(parents=True, exist_ok=True)


def topk(Q, k=100, B=1 << 18):
    import torch
    torch.set_num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', '12')))
    R = rows(); S = np.load(STORE, mmap_mode='r'); Qt = torch.from_numpy(np.ascontiguousarray(Q, np.float32)); nq = len(Q)
    bv = torch.full((nq, k), -9.0); bi = torch.zeros((nq, k), dtype=torch.int64); t = time.monotonic()
    for a in range(0, N, B):
        b = min(a + B, N); o = np.argsort(R[a:b]); x = np.empty((b - a, D), np.float32); x[o] = S[R[a:b][o]]; x /= np.linalg.norm(x, axis=1, keepdims=True)
        s = Qt @ torch.from_numpy(x).T; v, i = torch.topk(s, min(k, b - a), dim=1)
        v2, j = torch.topk(torch.cat([bv, v], 1), k, dim=1); bi = torch.gather(torch.cat([bi, i + a], 1), 1, j); bv = v2
        if a // B % 16 == 0:
            log('exact', b, N, f'{time.monotonic() - t:.0f}s')
    return bi.numpy().astype(np.int32), bv.numpy()


def dev(k=100):
    c = Cost('exact-dev'); Q, _ = qcache(); I, V = topk(Q, int(k)); np.savez(EX / f'dev-top{k}.npz', idx=I, sim=V)
    from common import truth
    ti, ts = truth(); agree = float((I[:, :15] == ti[:, :15]).mean()); log('agrees with Q19 truth top 15', agree); c.done(agree_q19_top15=agree)


def file(p, k=100):
    p = Path(p); c = Cost(f'exact-{p.stem}'); Q = np.load(p); I, V = topk(Q, int(k)); np.savez(p.with_suffix(f'.top{k}.npz'), idx=I, sim=V); c.done(n=len(Q))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
