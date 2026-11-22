"""Centroid trainers benchmark (plan-centroid-trainers-benchmark-20261121): shared paths, spaces, samples, ledgers.

Needs only numpy and the standard library, so every environment used here (the Lance env, the ruler's emeans / oct / cuML
envs, the PR build env) can import it.

Spaces (read only):
  wiki   Wikipedia MiniLM, 41,963,755 x 384 float16 (L2's population order, rows.npy into the source shards)
  monet  MONET pool, 19,334,153 x 768 float16 (M1's kept rows, PCA-768, unit)
  m128   MONET's first 128 PCA components, renormalized (timing and quantization only; no index, no map)

Samples (OUT/samples/<space>/): heldout.i64.npy = 1,000,000 seeded rows (sorted) kept out of every training sample;
k<k>.i64.npy = the training sample for k centroids: min(256 k, n - 1M) rows drawn without replacement from the rest, in
a seeded random order (the order every trainer sees). m128 uses MONET's rows.
"""
import json, os, resource, sys, time
from pathlib import Path

import numpy as np

OUT = Path('/data2/latent-basemap-research/centroid-trainers-20261121')
CODE = Path('/home/enjalot/code/latent-basemap/experiments/centroid_trainers_20261121')
LM = Path('/data2/latent-basemap-research/lance-maps-20261119')          # the Lance run's outputs (read only)
RULER = Path('/data2/latent-basemap-research/ruler-20261109')
WIKI = RULER / 'l' / 'l2' / 'wiki-minilm'
MONET = RULER / 'm' / 'hunt-monet'
WIKI_SRC = Path('/data/embeddings/wikipedia-en-chunked-120-all-MiniLM-L6-v2/train')
SEED = 20261121
KS = (4096, 32768, 262144)
PER = 256
NHELD = 1_000_000
CHUNK = 1 << 20


def log(*a):
    print(time.strftime('%H:%M:%S', time.gmtime()), *a, flush=True)


def sd(*parts):
    p = OUT.joinpath(*map(str, parts)); p.mkdir(parents=True, exist_ok=True); return p


def unit(x):
    x = np.asarray(x, np.float32); return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class Wiki:
    name = 'wiki'; dim = 384; base = 'wiki'

    def __init__(self):
        self.rows = np.load(WIKI / 'rows.npy', mmap_mode='r'); self.n = len(self.rows)
        files = sorted(WIKI_SRC.glob('*.npy')); self.arr = [np.load(f, mmap_mode='r') for f in files]
        self.start = np.r_[0, np.cumsum([len(a) for a in self.arr])]

    def take(self, pos):
        """float16 rows at population positions `pos` (any order; returned in that order)."""
        pos = np.asarray(pos); o = np.argsort(pos, kind='stable'); raw = np.asarray(self.rows[pos[o]]); out = np.empty((len(raw), self.dim), np.float16)
        fi = np.searchsorted(self.start, raw, side='right') - 1
        for f in np.unique(fi):
            m = fi == f; out[m] = self.arr[f][raw[m] - self.start[f]]
        res = np.empty_like(out); res[o] = out; return res

    def queries(self):
        return np.load(WIKI / 'queries.f32.npy')

    def truth(self):
        return np.load(WIKI / 'true-top.i32.npy', mmap_mode='r')

    def query_rows(self):
        return None


class Monet:
    name = 'monet'; dim = 768; base = 'monet'

    def __init__(self):
        self.X = np.load(MONET / 'pca768.f16.npy', mmap_mode='r'); self.n = len(self.X)

    def take(self, pos):
        pos = np.asarray(pos); o = np.argsort(pos, kind='stable'); out = np.asarray(self.X[pos[o]]); res = np.empty_like(out); res[o] = out; return res

    def queries(self):
        q = np.asarray(self.X[np.load(MONET / 'queries-pos.npy')], np.float32); return unit(q)

    def truth(self):
        return np.load(MONET / 'true-top.i32.npy', mmap_mode='r')

    def query_rows(self):
        return np.load(MONET / 'queries-pos.npy')


class M128(Monet):
    """MONET's first 128 PCA components (the columns are in component order), renormalized; float16 like the table."""
    name = 'm128'; dim = 128; base = 'monet'

    def take(self, pos):
        return unit(Monet.take(self, pos)[:, :128]).astype(np.float16)


def space(s):
    return {'wiki': Wiki, 'monet': Monet, 'm128': M128}[s]()


def heldout(s):
    b = 'monet' if s == 'm128' else s; p = sd('samples', b) / 'heldout.i64.npy'
    if not p.exists():
        n = space(b).n; h = np.sort(np.random.default_rng(SEED).choice(n, NHELD, replace=False)); np.save(p, h)
    return np.load(p)


def sample(s, k):
    """Training rows for k centroids (seeded random order); the same rows for every trainer."""
    b = 'monet' if s == 'm128' else s; k = int(k); p = sd('samples', b) / f'k{k}.i64.npy'
    if not p.exists():
        n = space(b).n; keep = np.ones(n, bool); keep[heldout(b)] = False; free = np.flatnonzero(keep)
        m = min(PER * k, len(free)); rng = np.random.default_rng(SEED + k); r = free[rng.permutation(len(free))[:m]] if m < len(free) else free[rng.permutation(len(free))]
        assert len(np.unique(r)) == len(r) and not np.isin(r, heldout(b)).any(); np.save(p, r.astype(np.int64))
        (p.parent / f'k{k}.json').write_text(json.dumps(dict(space=b, k=k, rows=int(m), per_centroid=m / k, every_non_heldout_row=bool(m == len(free)),
                                                            seed=SEED + k, heldout_rows=NHELD, order='seeded random permutation (training order)'), indent=1))
    return np.load(p, mmap_mode='r')


def gather(sp, rows, dtype=np.float32, chunk=CHUNK):
    """Unit rows of `rows` in the given order, as one array (float32 or float16)."""
    out = np.empty((len(rows), sp.dim), dtype)
    for a in range(0, len(rows), chunk):
        x = sp.take(np.asarray(rows[a:a + chunk])); out[a:a + len(x)] = unit(x) if dtype == np.float32 else unit(x).astype(np.float16)
    return out


def chunks(sp, rows, chunk=CHUNK):
    for a in range(0, len(rows), chunk):
        yield a, unit(sp.take(np.asarray(rows[a:a + chunk])))


# ---------------------------------------------------------------- centroid sets
def cdir(s, k, arm, seed):
    return OUT / 'cents' / s / f'k{int(k)}' / f'{arm}.s{int(seed)}'


def save_centroids(s, k, arm, seed, C, rec):
    """Assert on the output before persisting: shape, finite, no zero and no duplicated centroids."""
    k = int(k); C = np.asarray(C, np.float32); d = cdir(s, k, arm, seed); d.mkdir(parents=True, exist_ok=True)
    assert C.shape == (k, space(s).dim), (C.shape, k)
    assert np.isfinite(C).all(), 'non-finite centroid'
    nrm = np.linalg.norm(C, axis=1); zero = int((nrm < 1e-6).sum())
    U = unit(C); dup = int(len(U) - len(np.unique(np.round(U, 6), axis=0)))
    rec = dict(rec, space=s, k=k, arm=arm, seed=int(seed), norm_min=float(nrm.min()), norm_median=float(np.median(nrm)), norm_max=float(nrm.max()),
               returns='unit' if abs(float(np.median(nrm)) - 1) < 1e-3 and float(nrm.min()) > 0.999 else 'member-mean (not unit)', zero_centroids=zero, duplicated_centroids=dup)
    for f in list(d.glob('eval*.json')) + list(d.glob('part-*')) + list(d.glob('sizes*')) + list(d.glob('centroids-mean*')) + list(d.glob('near15*')) + list(d.glob('top-umap*')):
        f.unlink()                                       # a re-timed run replaces its centroids: drop measures of the old ones
    np.save(d / 'centroids.f32.npy', C); (d / 'train.json').write_text(json.dumps(rec, indent=1))
    assert zero == 0, f'{zero} zero centroids'
    if dup:
        log('WARNING duplicated centroids', s, k, arm, seed, dup)
    return rec


# ---------------------------------------------------------------- ledgers
def ledger(name, rec):
    with open(OUT / name, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def gpu_ledger(tag, seconds, note=''):
    ledger('gpu-ledger.jsonl', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), tag=tag, gpu_stage_h=round(seconds / 3600, 4), note=note))


class Cost:
    def __init__(self, tag):
        self.tag = tag; self.t0 = time.monotonic(); self.utc0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.r0 = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]; self.load0 = os.getloadavg()[0]

    def done(self, write=True, **extra):
        r1 = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        cpu = sum((b.ru_utime - a.ru_utime) + (b.ru_stime - a.ru_stime) for a, b in zip(self.r0, r1))
        rec = dict(tag=self.tag, start_utc=self.utc0, end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), wall_s=round(time.monotonic() - self.t0, 1),
                   cpu_core_h=round(cpu / 3600, 4), peak_rss_gib=round(max(r.ru_maxrss for r in r1) / 2**20, 2), load1_start=round(self.load0, 1), load1_end=round(os.getloadavg()[0], 1), **extra)
        if write:
            ledger('cpu-ledger.jsonl', rec)
        return rec


def lease(tag):
    """The ruler's GPU lease, the fail-closed wait for free memory, and the 26 GiB torch cap (ruler t2.lease)."""
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from experiments.ruler_20261109.t2 import lease as Lz
    return Lz(f'trainers-{tag}')
