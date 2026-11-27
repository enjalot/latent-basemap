"""Reference representations for the placement lookup (L0 exact, L1 compressed).

Each lookup answers three things the placement chain needs, all from its own stored bytes:
  anchors(c)          the query's 15 nearest references inside its tile
  anchor_vectors(i)   reference vectors as the lookup can reconstruct them (for the source Gram)
  query_vectors(sel)  the query vectors (always exact: the query's embedding arrives with the request)
Compressed arms are fitted on benchmark train_4m rows only (a fixed 500K prefix), never on
references or queries. Decoded reference vectors are used everywhere a reference vector is needed.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

L0 = Path('/data2/latent-basemap-research/ruler-20261109/l0')
L1 = Path('/data2/latent-basemap-research/ruler-20261109/l1')
SCR = Path('/data2/latent-basemap-research/ruler-20261109/scratch')
N = 4000000
TRAIN = 500000


@lru_cache(None)
def queries():
    return np.load(L0 / 'queries.f32.npy')


@lru_cache(None)
def raw():
    return np.load(SCR / 'proj8m.f16.npy', mmap_mode='r')


def unit(idx):
    idx = np.asarray(idx)
    order = np.argsort(idx, kind='stable')
    v = np.empty((len(idx), 768), np.float32)
    v[order] = np.asarray(raw()[idx[order]], np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def train_rows():
    from experiments.openalex_scale48_20261024.public_source import Source
    p = L1 / 'train-sample.f32.npy'
    if not p.exists():
        L1.mkdir(parents=True, exist_ok=True)
        src = Source('openalex-denseon')
        np.save(p, src.vectors('train_4m', slice(0, TRAIN), normalize=True).astype(np.float32)); src.close()
    return np.load(p)


class Exact:
    name = 'exact'

    def anchor_vectors(self, idx):
        return unit(idx)

    def query_vectors(self, sel):
        return queries()[sel]

    def anchors(self, c):
        from experiments.ruler_20261109.l0_chain import anchors_exact
        return anchors_exact(c, queries(), unit)

    def bytes(self):
        return dict(reference_vectors=N * 768 * 2)

    def describe(self):
        return dict(name=self.name, representation='768-number float16 store rows, normalized to float32', bytes=self.bytes())


class October(Exact):
    """October's saved GPU-built anchors, exact vectors: a pure replay of the saved chain."""
    name = 'october'

    def anchors(self, c):
        return np.asarray(c['saved_anchors'])

    def describe(self):
        return dict(name=self.name, representation='October saved query_source15 anchors (GPU float32 top-15), exact vectors', bytes=self.bytes())


class PCA(Exact):
    def __init__(self, dims=96, int8=False):
        self.dims, self.int8 = dims, int8
        self.name = f'pca{dims}-' + ('int8' if int8 else 'f32')
        self.folder = L1 / self.name; self.folder.mkdir(parents=True, exist_ok=True)

    @lru_cache(None)
    def model(self):
        p = L1 / f'pca{self.dims}.npz'
        if not p.exists():
            x = train_rows().astype(np.float64)
            mu = x.mean(axis=0); cov = (x - mu).T @ (x - mu) / len(x)
            w, v = np.linalg.eigh(cov); v = v[:, ::-1][:, :self.dims]
            v *= np.sign(v[np.abs(v).argmax(axis=0), np.arange(self.dims)])  # deterministic signs
            explained = float(w[::-1][:self.dims].sum() / w.sum())
            np.savez(p, mean=mu.astype(np.float32), components=v.T.astype(np.float32), explained=explained)
        z = np.load(p)
        return z['mean'], z['components'], float(z['explained'])

    @lru_cache(None)
    def codes(self):
        p = self.folder / 'codes.npy'
        mu, W, _ = self.model()
        if not p.exists():
            out = np.empty((N, self.dims), np.int8 if self.int8 else np.float32)
            scale = self.scale()
            for a in range(0, N, 262144):
                y = (unit(np.arange(a, min(a + 262144, N))) - mu) @ W.T
                out[a:a + len(y)] = np.clip(np.rint(y / scale), -127, 127).astype(np.int8) if self.int8 else y
            np.save(p, out)
        return np.load(p, mmap_mode='r')

    @lru_cache(None)
    def scale(self):
        if not self.int8:
            return np.float32(1)
        mu, W, _ = self.model()
        y = (train_rows() - mu) @ W.T
        return (np.abs(y).max(axis=0) / 127).astype(np.float32)

    def decode(self, idx):
        mu, W, _ = self.model()
        y = np.asarray(self.codes()[np.asarray(idx)], np.float32) * self.scale()
        return (y @ W + mu).astype(np.float32)

    def anchor_vectors(self, idx):
        return self.decode(idx)

    def anchors(self, c):
        from experiments.ruler_20261109.l0_chain import anchors_exact
        return anchors_exact(c, queries(), self.decode)

    def bytes(self):
        per = self.dims * (1 if self.int8 else 4)
        return dict(codes=N * per, basis=(self.dims + 1) * 768 * 4, scale=self.dims * 4 if self.int8 else 0)

    def describe(self):
        return dict(name=self.name, representation=f'PCA to {self.dims} numbers fitted on {TRAIN} train_4m rows' + (', int8 per-dimension scale' if self.int8 else ', float32'),
                    explained_variance=self.model()[2], bytes=self.bytes())


class PQ(Exact):
    name = 'pq32'
    M = 32

    def __init__(self):
        self.folder = L1 / self.name; self.folder.mkdir(parents=True, exist_ok=True)

    @lru_cache(None)
    def index(self):
        import faiss
        p = self.folder / 'pq.faiss'
        if not p.exists():
            faiss.omp_set_num_threads(8)
            pq = faiss.IndexPQ(768, self.M, 8, faiss.METRIC_INNER_PRODUCT)
            pq.train(train_rows()); faiss.write_index(pq, str(p))
        return faiss.read_index(str(p))

    @lru_cache(None)
    def codes(self):
        p = self.folder / 'codes.npy'
        if not p.exists():
            pq = self.index(); out = np.empty((N, self.M), np.uint8)
            for a in range(0, N, 262144):
                out[a:a + 262144] = pq.sa_encode(unit(np.arange(a, min(a + 262144, N))))
            np.save(p, out)
        return np.load(p, mmap_mode='r')

    def decode(self, idx):
        return self.index().sa_decode(np.ascontiguousarray(self.codes()[np.asarray(idx)])).astype(np.float32)

    def anchor_vectors(self, idx):
        return self.decode(idx)

    def anchors(self, c):
        from experiments.ruler_20261109.l0_chain import anchors_exact
        return anchors_exact(c, queries(), self.decode)

    def bytes(self):
        return dict(codes=N * self.M, codebook=self.M * 256 * (768 // self.M) * 4)

    def describe(self):
        return dict(name=self.name, representation=f'faiss product quantization, {self.M} bytes per reference, trained on {TRAIN} train_4m rows', bytes=self.bytes())


def lookup(name):
    return {'exact': Exact, 'october': October, 'pca96-f32': lambda: PCA(96, False), 'pca96-int8': lambda: PCA(96, True), 'pq32': PQ}[name]()
