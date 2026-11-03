"""Bounded raw-source prefetch; normalization and numerical query batches unchanged."""
import numpy as np


class SourceReadCache:
    def __init__(self, store, rows, order, *, prefetch_rows=8192):
        self.store, self.rows, self.order = store, rows, order
        self.prefetch_rows = int(prefetch_rows)
        assert self.prefetch_rows > 0
        self.first = self.last = 0
        self.raw = None
        self.reads = self.raw_rows_read = self.peak_cache_bytes = 0

    def read(self, begin, end):
        assert 0 <= begin < end <= len(self.order)
        if self.raw is None or begin < self.first or end > self.last:
            self.first = (begin//self.prefetch_rows)*self.prefetch_rows
            self.last = min(len(self.order), max(end, self.first+self.prefetch_rows))
            role_rows = self.order[self.first:self.last]
            indices = self.rows[role_rows] if self.rows is not None else role_rows
            if hasattr(self.store, 'read_rows'):
                self.raw = np.asarray(self.store.read_rows(indices, dtype=np.float32), np.float32)
                self.store.release()
            else:
                self.raw = np.asarray(self.store[indices], np.float32)
            mapped = getattr(self.store, '_mmap', None)
            if mapped is not None:
                try:
                    import mmap
                    mapped.madvise(mmap.MADV_DONTNEED)
                except (AttributeError, OSError):
                    pass
            self.reads += 1
            self.raw_rows_read += len(self.raw)
            self.peak_cache_bytes = max(self.peak_cache_bytes, self.raw.nbytes)
        # Deliberately normalize the original128-row slice, not the prefetch
        # block. Shape, arithmetic and order match projection_search._read_block.
        x = self.raw[begin-self.first:end-self.first]
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norm == 0) or not np.isfinite(norm).all():
            raise ValueError('projection source rows must have finite nonzero norm')
        return x/norm

    def receipt(self):
        return dict(prefetch_rows=self.prefetch_rows, raw_source_reads=self.reads,
                    raw_rows_read=self.raw_rows_read, peak_cache_bytes=self.peak_cache_bytes,
                    numerical_query_batches_unchanged=True,
                    normalization='Original query-batch slice normalized with unchanged NumPy FP32 row norm.')
