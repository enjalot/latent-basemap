"""The original guarded reader, with one numerical-library thread per worker.

The fixed MONET GEMM shape and row digest gate are unchanged. Qualification
must pass before this operational adaptation is used for production.
"""
from experiments.universality_capacity_20261028.sources import Source as OriginalSource
from .common import *
import numpy as np
import time
from threadpoolctl import threadpool_limits


class Source(OriginalSource):
    def raw_rows(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        assert rows.ndim == 1
        start = time.monotonic()
        raw = self.store.read_rows(rows, dtype=np.float32)
        self.read_seconds += time.monotonic()-start
        if self.ds == 'openalex':
            return raw.astype(np.float16)
        result = np.empty((len(rows), 768), np.float16)
        start = time.monotonic()
        with threadpool_limits(limits=1):
            for begin in range(0, len(rows), 20000):
                end = min(begin+20000, len(rows))
                m = end-begin
                padded = np.zeros((20000,1536), np.float32)
                padded[:m] = raw[begin:end]
                y = (padded-self.mean)@self.components
                y /= np.linalg.norm(y, axis=1, keepdims=True)+np.float32(1e-12)
                values = np.ascontiguousarray(y[:m].astype(np.float16))
                hashes = np.array([np.void(hashlib.blake2b(memoryview(v).cast('B'),digest_size=16).digest())
                                   for v in values], dtype='V16')
                bad = np.flatnonzero(hashes != self.expected[rows[begin:end]])
                if len(bad):
                    raise ValueError(f'Frozen PCA byte mismatch {len(bad)}/{m}; first row {rows[begin+bad[0]]}')
                result[begin:end] = values
                self.verified_rows += m
        self.pca_seconds += time.monotonic()-start
        return result
