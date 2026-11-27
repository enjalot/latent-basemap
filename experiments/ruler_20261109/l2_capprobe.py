"""Recovery check (2026-11-18) of the torch GPU cap (t2.cap_gpu, via t2.lease) before relaunching L2.

  search    l2fresh.search unchanged on the first 6M population rows of jina30m with its real 2^20 centroids, written
            to l/l2-capprobe/ (the step that reached 480 MiB free uncapped)
  overfill  under the lease, allocate 1 GiB blocks until torch refuses: must end in torch.OutOfMemoryError at the cap
Run with nvidia-smi sampled beside it; both take the GPU lease.
"""
import os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import l2fresh as L2

PROBE = Path('/data2/latent-basemap-research/ruler-20261109/l/l2-capprobe')


def search(n=6_000_000):
    src = L2.OUT / 'jina30m'; d = PROBE / 'jina30m'; d.mkdir(parents=True, exist_ok=True)
    for f in ('level15', 'level18', 'level20', 'out.npy', 'queries.f32.npy', 'check.f32.npy'):
        if not (d / f).exists():
            os.symlink(src / f, d / f)
    np.save(d / 'rows.npy', np.load(src / 'rows.npy', mmap_mode='r')[:n])
    L2.OUT = PROBE; L2.finest = lambda s: 20
    t = time.monotonic(); L2.search('jina30m'); print('probe search seconds', round(time.monotonic() - t), flush=True)


def overfill():
    import torch
    from experiments.ruler_20261109.t2 import lease
    g = lease('capprobe-overfill'); held = []
    try:
        while True:
            held.append(torch.empty(1 << 28, dtype=torch.float32, device='cuda'))  # 1 GiB
            print('held GiB', len(held), flush=True)
    except torch.OutOfMemoryError as e:
        print('OutOfMemoryError at', len(held), 'GiB:', str(e).split('\n')[0][:200], flush=True)
    finally:
        del held; torch.cuda.empty_cache(); g.release()


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
