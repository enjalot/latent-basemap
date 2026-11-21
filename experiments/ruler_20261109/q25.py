"""Q25: a network trained on the finest centroids, positioning them directly (no chain). Plan:
latent-labs/guides/plan-q25-finest-centroid-network-20261120.md (part A; the Lance arm is lance_maps_20261119/q25l.py).

T2's recipe (width 2048, 3D, seed 42, 650,874 updates; one seed) with the finest level's unit centroids as training rows and
their own exact 15-NN fuzzy graph; the level positioned by the network alone; every row placed from its saved 15 nearest
finest centroids (micro_source10, radius 0.45, j1.cell); queries through the build's lookup (d50 / pq64-d50).
Outputs under ruler-20261109/q25/ only; every other ruler path is read in place.

  prep <space>                 unit float32 training rows (the level's centroids) in q25/<space>/train.f32.npy
  graph <space>                GPU: exact 15-NN among them (t2.graph, blocks of <= 4 GB), fuzzy edges (CPU)
  fit <space> [updates]        GPU: t2.fit
  top <space> [updates]        CPU: the level's positions by the network (q25/<space>/tops/q25[-u..].npy)
  cell <space> [updates]       CPU: j1.cell for 'flat<b>@top=q25..' (rows from the build's saved ids)
  levels <space> [updates]     CPU: per-level error of the finest level (j1.levels)
  score <space> [arms]         GPU: l1.score (wider score, B15, shares 0.1% / 1%) on the Q25 maps
  pilot                        a 262,144-centroid MiniLM slice through graph / fit (2,000 updates) / top, to prove the path
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); Q = ROOT / 'q25'
FINEB = {'minilm': 21, 'monet': 20}; DIM = {'minilm': 384, 'monet': 768}; FULLU = 650874


def log(*a):
    print(time.strftime('%H:%M:%S', time.gmtime()), *a, flush=True)


def sd(s):
    p = Q / s; p.mkdir(parents=True, exist_ok=True); return p


def ledger(tag, sec, note=''):
    p = Q / 'gpu-ledger.md'
    if not p.exists():
        p.write_text('# Q25 GPU ledger\n\nEvery stage under the ruler lease (fail-closed wait, 26 GiB torch cap). Hours = lease-held wall time.\n\n| UTC | stage | GPU h | note |\n| --- | --- | ---: | --- |\n')
    with open(p, 'a') as f:
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} | {tag} | {sec / 3600:.3f} | {note} |\n")


def dsname(s, n=None):
    return f'{s}{FINEB[s]}' if n is None else f'{s}{FINEB[s]}p{n}'


def _t2(s, n=None):
    from experiments.ruler_20261109 import t2
    tp = sd(s) / ('train.f32.npy' if n is None else f'pilot{n}.f32.npy'); ds = dsname(s, n)
    t2.T2 = Q / 't2'; t2.WIDTH = 2048; t2.tpath = lambda d: tp; t2.DIM[ds] = DIM[s]
    return t2, ds, tp


def prep(s):
    from experiments.ruler_20261109 import j as J
    p = sd(s) / 'train.f32.npy'
    if p.exists():
        print('done'); return
    V = J.centroids(s, FINEB[s]).astype(np.float32); assert np.isfinite(V).all() and np.allclose(np.linalg.norm(V[:1000], axis=1), 1, atol=1e-4)
    np.save(p, V); (sd(s) / 'prep.json').write_text(json.dumps(dict(level=FINEB[s], rows=len(V), dim=V.shape[1], source=str(J.level_path(s, FINEB[s]))), indent=1)); log('prep', s, V.shape)


def graph(s, n=None):
    t2, ds, tp = _t2(s, n); N = len(np.load(tp, mmap_mode='r')); t = time.monotonic(); t2.graph(ds, N); sec = time.monotonic() - t
    fr = json.loads((t2.T2 / ds / f'graph-n{N}' / 'fuzzy.json').read_text()); ledger(f'graph-{ds}', fr.get('knn_gpu_seconds', 0), f'{N} rows, {fr["edge_count"]} edges; wall incl. CPU fuzzy {sec:.0f} s')


def fit(s, updates=FULLU, n=None):
    t2, ds, tp = _t2(s, n); N = len(np.load(tp, mmap_mode='r')); t = time.monotonic(); t2.fit(ds, N, updates=int(updates)); sec = time.monotonic() - t
    d = t2.T2 / ds / 'fits' / t2.fname(ds, N, int(updates)); rec = json.loads((d / 'fit.json').read_text()) if (d / 'fit.json').exists() else {}
    ledger(f'fit-{ds}-u{updates}', rec.get('elapsed_seconds', sec), f"lease-held (fit.json elapsed); lane wall incl. lease wait {sec:.0f} s")


def tag_of(updates):
    return 'q25' if int(updates) == FULLU else f'q25-u{int(updates)}'


def top(s, updates=FULLU, n=None):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    t2, ds, tp = _t2(s, n); X = np.load(tp, mmap_mode='r'); N = len(X); d = t2.T2 / ds / 'fits' / t2.fname(ds, N, int(updates))
    p = sd(s) / 'tops' / (f'{tag_of(updates)}.npy' if n is None else f'pilot{n}.npy'); p.parent.mkdir(exist_ok=True)
    torch.set_num_threads(12); m = global_checkpoint(d / f'model-u{int(updates)}.pt', 'cpu')[0]
    W = np.concatenate([forward_global(m, np.asarray(X[a:a + 65536], np.float32)) for a in range(0, N, 65536)]).astype(np.float64)
    assert W.shape == (N, 3) and np.isfinite(W).all() and W.std(0).min() > 0; np.save(p, W); log('top', s, p, W.std(0))


def _patch(s, updates=FULLU):
    from experiments.ruler_20261109 import j1
    W = np.load(sd(s) / 'tops' / f'{tag_of(updates)}.npy'); b = FINEB[s]
    j1.md = lambda s_, m: (lambda p: (p.mkdir(parents=True, exist_ok=True), p)[1])(sd(s_) / 'maps' / m)
    j1.world = lambda s_, m: (W, {b: W})
    return j1, f'flat{b}@top={tag_of(updates)}'


def cell(s, updates=FULLU):
    j1, m = _patch(s, updates); t = time.monotonic(); j1.cell(s, m); log('cell', s, m, time.monotonic() - t)


def levels(s, updates=FULLU):
    j1, m = _patch(s, updates); j1.levels(s, m)


def score(s, arms=None):
    """l1.score with its folders pointed at q25/ (MONET's truth is L1's, linked read-only) and map names as given."""
    from experiments.ruler_20261109 import l1
    l1.OUT = Q; l1.mapname = lambda s_, arm: arm
    if s == 'monet' and not (sd(s) / 'true-top.i32.npy').exists():
        os.symlink(ROOT / 'l' / 'l1' / 'monet' / 'true-top.i32.npy', sd(s) / 'true-top.i32.npy')
    arms = arms or f'flat{FINEB[s]}@top=q25'; t = time.monotonic(); l1.score(s, arms)
    z = np.load(sd(s) / 'scores' / f"{arms.split(',')[0]}.npz"); ledger(f'score-{s}', float(z['gpu_seconds']), f'{arms}; lease-held; lane wall {time.monotonic() - t:.0f} s')


def pilot():
    """Plumbing on a 262,144-centroid slice of MiniLM's 2^21 (not evaluated): graph, a 2,000-update fit, positions."""
    s = 'minilm'; n = 262144; tp = sd(s) / f'pilot{n}.f32.npy'
    if not tp.exists():
        np.save(tp, np.load(sd(s) / 'train.f32.npy', mmap_mode='r')[:n].copy())
    graph(s, n); fit(s, 2000, n); top(s, 2000, n)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
