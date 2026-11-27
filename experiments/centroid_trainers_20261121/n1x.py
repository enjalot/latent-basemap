"""Paired N1x test (amended measure 5): the Lance run's passing recipe built on two of this run's 32,768 centroid sets
(the best k-means set, lhr, and the best e-means set), on Wikipedia and MONET, with Leiden containers.

The Lance run's code is reused read-only and unchanged (experiments/lance_maps_20261119: inpart.run for N1/N1x/N2,
lmg.near and lmg.score, contain.stream / leiden / compare); only its output root (module global OUT) is pointed at a
mirror folder of this run, OUT/lm-mirror, laid out as that code expects:
  tables/<s>.lance -> the Lance run's table (symlink, read only)      truth/monet-thr1.npy -> the Lance run's (symlink)
  idx/<s>/ct-<tag>/centroids.f32.npy (as returned), assign.i32.npy (this run's exact Lance-rule partition, part-asis),
  top-umap.npy (this run's UMAP seed 0 of the unit centroids)

  setup <space> <tag>         any env      near <space> <tag>    oct env (GPU)     run <space> <tag>   Lance env (CPU)
  score <space> <tag>         oct env      stream / compare      Lance env          leiden <space> <tag>  cuGraph env
  clean <space> <tag>         drop the large intermediate files (N1 / N2 layers, N1x-near15, near15-vec) after scoring
"""
import json, os, shutil, sys
from pathlib import Path

import numpy as np

CT = Path(__file__).resolve().parent; LMD = Path('/home/enjalot/code/latent-basemap/experiments/lance_maps_20261119')
OUT = Path('/data2/latent-basemap-research/centroid-trainers-20261121'); MIR = OUT / 'lm-mirror'; LM = Path('/data2/latent-basemap-research/lance-maps-20261119')
sys.path.insert(0, str(LMD)); sys.path.insert(0, '/home/enjalot/code/latent-basemap')


def _mods(*names):
    import importlib
    import common
    common.OUT = MIR
    out = []
    for n in names:
        m = importlib.import_module(n); m.OUT = MIR; out.append(m)
    return out


def idx(tag):
    return f'ct-{tag}'


def setup(s, tag):
    src = OUT / 'cents' / s / 'k32768' / f'{tag}.s0'; d = MIR / 'idx' / s / idx(tag); d.mkdir(parents=True, exist_ok=True)
    (MIR / 'tables').mkdir(parents=True, exist_ok=True); (MIR / 'truth').mkdir(exist_ok=True)
    for name in (f'{s}.lance', f'{s}.order.npy'):
        if not (MIR / 'tables' / name).exists():
            os.symlink(LM / 'tables' / name, MIR / 'tables' / name)
    if not (MIR / 'truth' / 'monet-thr1.npy').exists():
        os.symlink(LM / 'truth' / 'monet-thr1.npy', MIR / 'truth' / 'monet-thr1.npy')
    C = np.load(src / 'centroids.f32.npy'); A = np.load(src / 'part-asis.i32.npy'); W = np.load(src / 'top-umap-s0.npy')
    assert C.shape[0] == 32768 and A.max() < 32768 and np.isfinite(W).all()
    np.save(d / 'centroids.f32.npy', C); np.save(d / 'assign.i32.npy', A); np.save(d / 'top-umap.npy', W)
    (d / 'source.json').write_text(json.dumps(dict(centroids=str(src / 'centroids.f32.npy'), assign=str(src / 'part-asis.i32.npy'), top=str(src / 'top-umap-s0.npy')), indent=1)); print('setup', s, tag)


def near(s, tag):
    lmg, = _mods('lmg'); lmg.near(s, idx(tag))


def run(s, tag):
    inpart, = _mods('inpart'); inpart.run(s, idx(tag), 'umap')


def score(s, tag):
    lmg, = _mods('lmg'); lmg.score(s, f'{idx(tag)}.umap.N1x.s0')


def stream(s, tag):
    contain, = _mods('contain'); contain.stream(s, idx(tag))


def leiden(s, tag):
    contain, = _mods('contain'); contain.leiden(s, idx(tag))


def compare(s, tag):
    contain, = _mods('contain'); contain.compare(s, idx(tag), f'{idx(tag)}.umap.s0')


def clean(s, tag):
    p2 = MIR / 'p2' / s / f'{idx(tag)}.umap.s0'; freed = 0
    for f in ('N1-layer.f32.npy', 'N2-layer.f32.npy', 'N1x-near15.i32.npy', 'fine.f32.npy', 'mid.f32.npy'):   # by-products (the scored arm is N1x; disk ceiling)
        if (p2 / f).exists():
            freed += (p2 / f).stat().st_size; (p2 / f).unlink()
    nv = MIR / 'idx' / s / idx(tag) / 'near15-vec.u16.npy'
    if nv.exists():
        freed += nv.stat().st_size; nv.unlink()
    print('clean', s, tag, round(freed / 2**30, 2), 'GiB freed')


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
