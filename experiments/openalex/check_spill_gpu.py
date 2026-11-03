"""Exercise real CuPy row sorting and graph merging before a new spill attempt."""
import json
from pathlib import Path
import numpy as np

from build_spill_graph import merge_topk, row_lexsort
from common import ROOT, sha256, write_json
from gpu import GpuLease


def run():
    output = ROOT / 'spill-gpu-compatibility-v2.json'
    if output.exists():
        raise ValueError('Preserve the existing GPU compatibility receipt')
    with GpuLease('openalex-spill-gpu-compatibility-v2') as lease:
        import cupy as cp
        rng = np.random.default_rng(2026101504)
        rows, total = np.arange(512), 2000000
        candidate_ids = rng.integers(0, 200, (512, 128))
        candidate_ids[:, 0] = rows
        candidate_ids[:, 1] = -1
        candidate_ids[:, 2] = total
        scores = rng.integers(-10, 11, candidate_ids.shape).astype(np.float32) / 10
        scores[:, 3] = np.nan
        empty = np.full((512, 15), total, dtype=np.uint32)
        empty_scores = np.full(empty.shape, -np.inf, dtype=np.float32)
        args = [empty, empty_scores, candidate_ids, scores, rows]
        expected = merge_topk(*args, total)
        got = merge_topk(*[cp.asarray(a) for a in args], total, cp)
        for a, b in zip(expected, got):
            np.testing.assert_array_equal(a, cp.asnumpy(b))
        primary, secondary = rng.integers(-4, 5, (2, 512, 143))
        actual_order = row_lexsort(cp.asarray(primary), cp.asarray(secondary), cp)
        np.testing.assert_array_equal(cp.asnumpy(actual_order), np.lexsort((secondary, primary), axis=1))
        lease.check(force=True)
    receipt = {'status': 'passed', 'cupy_version': cp.__version__, 'rows': 512,
               'sorting': 'GPU row ordering equals numpy.lexsort, including repeated keys',
               'merging': 'CPU and GPU identical including duplicate IDs, self IDs, invalid IDs, nonfinite scores and exact ties',
               'builder_sha256': sha256(Path(__file__).with_name('build_spill_graph.py')),
               'check_sha256': sha256(Path(__file__)), 'observed_device_peak_bytes': lease.peak_bytes}
    write_json(output, receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    run()
