"""Shared paths, space readers and cost accounting for the Lance index maps plan (plan-lance-index-maps-20261119).

Imported from every environment used here (the Lance env, the October env, the e-means / cuML / cuGraph envs), so it
needs only numpy and the standard library.
"""
import json, os, resource, sys, time
from pathlib import Path

import numpy as np

OUT = Path('/data2/latent-basemap-research/lance-maps-20261119')
RULER = Path('/data2/latent-basemap-research/ruler-20261109')
WIKI = RULER / 'l' / 'l2' / 'wiki-minilm'        # read only
MONET = RULER / 'm' / 'hunt-monet'               # read only
WIKI_SRC = Path('/data/embeddings/wikipedia-en-chunked-120-all-MiniLM-L6-v2/train')
LAION_H5 = Path('/data/embeddings/laion2b-en-clip768v2-sisap')
SEED = 20261120
KS = (15, 100, 400, 2000, 10000)
NQ = 4096


def log(*a):
    print(time.strftime('%H:%M:%S', time.gmtime()), *a, flush=True)


def sd(*parts):
    p = OUT.joinpath(*map(str, parts)); p.mkdir(parents=True, exist_ok=True); return p


# ---------------------------------------------------------------- spaces (population rows, our row order)
class Wiki:
    """wiki-minilm population (L2's rows.npy order) as stored float16 rows; queries are outside the population."""
    name = 'wiki'; dim = 384

    def __init__(self, sub=None):
        self.rows = np.load(WIKI / 'rows.npy', mmap_mode='r'); self.n = len(self.rows) if sub is None else int(sub)
        files = sorted(WIKI_SRC.glob('*.npy')); self.arr = [np.load(f, mmap_mode='r') for f in files]
        self.start = np.r_[0, np.cumsum([len(a) for a in self.arr])]

    def take(self, pos):
        """float16 rows at sorted population positions `pos`."""
        raw = np.asarray(self.rows[pos]); out = np.empty((len(raw), self.dim), np.float16)
        fi = np.searchsorted(self.start, raw, side='right') - 1
        for f in np.unique(fi):
            m = fi == f; out[m] = self.arr[f][raw[m] - self.start[f]]
        return out

    def queries(self):
        return np.load(WIKI / 'queries.f32.npy')          # unit float32, 4,096 development queries

    def truth(self):
        return np.load(WIKI / 'true-top.i32.npy', mmap_mode='r')   # population positions, descending cosine

    def query_rows(self):
        return None                                         # outside the table


class Monet:
    """MONET pool, M1's kept rows (rows.npy order), PCA-768 float16 (unit); the 4,096 queries are rows of the table."""
    name = 'monet'; dim = 768

    def __init__(self, sub=None):
        self.X = np.load(MONET / 'pca768.f16.npy', mmap_mode='r'); self.n = len(self.X) if sub is None else int(sub)

    def take(self, pos):
        return np.asarray(self.X[pos])

    def queries(self):
        q = np.asarray(self.X[np.load(MONET / 'queries-pos.npy')], np.float32); return q / np.linalg.norm(q, axis=1, keepdims=True)

    def truth(self):
        return np.load(MONET / 'true-top.i32.npy', mmap_mode='r')  # own row excluded

    def query_rows(self):
        return np.load(MONET / 'queries-pos.npy')


class Laion:
    """SISAP LAION2B-en CLIP-768 30M (float16, stored order), read by np.memmap of the HDF5 file's contiguous dataset
    (offset 647, checked with h5py in the Lance env), so every env can read it. Queries = the first 4,096 public queries
    (outside the table); truth = our exact top 0.1% (OUT/truth/laion-*); the SISAP gold standard is for search recall."""
    name = 'laion'; dim = 768; N = 30369256; OFF = 647

    def __init__(self, sub=None):
        self.X = np.memmap(LAION_H5 / 'laion2B-en-clip768v2-n=30M.h5', '<f2', 'r', offset=self.OFF, shape=(self.N, self.dim)); self.n = self.N if sub is None else int(sub)

    def take(self, pos):
        return np.asarray(self.X[np.asarray(pos)])

    def queries(self):
        return np.load(OUT / 'truth' / 'laion-queries.f32.npy')

    def gold(self):
        return np.load(OUT / 'truth' / 'laion-gold.i64.npy')

    def truth(self):
        return np.load(OUT / 'truth' / 'laion-top.i32.npy', mmap_mode='r')

    def query_rows(self):
        return None


def laion_prep():
    """Lance env (h5py): check the memmap offset against h5py, write the 4,096 unit queries and the 0-based gold ids."""
    import h5py
    D = LAION_H5; h = h5py.File(D / 'laion2B-en-clip768v2-n=30M.h5', 'r')['emb']; assert h.id.get_offset() == Laion.OFF and h.shape == (Laion.N, 768) and h.chunks is None
    L = Laion(); rng = np.random.default_rng(1); r = np.sort(rng.choice(L.N, 50, replace=False)); assert np.array_equal(np.asarray(h[r]), L.take(r))
    (OUT / 'truth').mkdir(exist_ok=True); np.save(OUT / 'truth' / 'laion-queries.f32.npy', unit(h5py.File(D / 'public-queries-10k-clip768v2.h5', 'r')['emb'][:NQ]))
    np.save(OUT / 'truth' / 'laion-gold.i64.npy', np.asarray(h5py.File(D / 'laion2B-en-public-gold-standard-v2-30M.h5', 'r')['knns'][:NQ], np.int64) - 1); print('laion_prep ok')


def space(s):
    if s.startswith('wiki'):
        return Wiki(None if s == 'wiki' else int(s[4:].rstrip('m')) * 1048576)
    if s == 'laion':
        return Laion()
    if s.startswith('monet'):
        return Monet(None if s == 'monet' else int(s[5:].rstrip('m')) * 1048576)
    raise KeyError(s)


def unit(x):
    x = np.asarray(x, np.float32); return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def halves(n):
    """The growth split: a seeded random half A and the rest B (each sorted). The Lance table stores A then B."""
    rng = np.random.default_rng(SEED); p = rng.permutation(n); A = np.sort(p[:n // 2]); B = np.sort(p[n // 2:]); return A, B


# ---------------------------------------------------------------- cost accounting
def _io():
    try:
        d = dict(l.split(': ') for l in Path('/proc/self/io').read_text().strip().splitlines()); return int(d['read_bytes']), int(d['write_bytes'])
    except Exception:
        return 0, 0


class Cost:
    """Wall time, CPU core-hours (this process and its waited-for children), peak RSS, disk bytes read / written by this
    process (/proc/self/io), thread settings and machine load. Append to the CPU ledger with done()."""
    def __init__(self, tag):
        self.tag = tag; self.t0 = time.monotonic(); self.utc0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.r0 = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]; self.io0 = _io(); self.load0 = os.getloadavg()[0]

    def done(self, ledger=True, **extra):
        r1 = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        cpu = sum((b.ru_utime - a.ru_utime) + (b.ru_stime - a.ru_stime) for a, b in zip(self.r0, r1)); io = _io()
        rec = dict(tag=self.tag, start_utc=self.utc0, end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), wall_s=round(time.monotonic() - self.t0, 1),
                   cpu_core_h=round(cpu / 3600, 3), peak_rss_gib=round(max(r.ru_maxrss for r in r1) / 2**20, 2), read_gib=round((io[0] - self.io0[0]) / 2**30, 2),
                   written_gib=round((io[1] - self.io0[1]) / 2**30, 2), threads={k: os.environ.get(k) for k in ('LANCE_CPU_THREADS', 'RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'RULER_THREADS')},
                   load1_start=round(self.load0, 1), load1_end=round(os.getloadavg()[0], 1), **extra)
        if ledger:
            with open(OUT / 'cpu-ledger.jsonl', 'a') as f:
                f.write(json.dumps(rec) + '\n')
        return rec


def gpu_ledger(tag, seconds, note=''):
    with open(OUT / 'gpu-ledger.md', 'a') as f:
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC | {tag} | {seconds / 3600:.3f} | {note} |\n")


def lease(tag):
    """The ruler's GPU lease with the fail-closed wait and the 26 GiB torch cap (t2.lease)."""
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from experiments.ruler_20261109.t2 import lease as Lz
    return Lz(f'lance-{tag}')
