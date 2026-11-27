"""Prepare a reusable FP64 conditional CDF; this does not admit a GPU fit."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from openTSNE import _tsne, affinity

from common import ROOT, disk_guard, sha256, write_json
from campaign_affinity_diagnostic import gaussian

C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'affinity-sampler-prep-v2'


def read(path):
    return json.loads(path.read_text())


def guard(started, stage, **details):
    disk_guard(ROOT, additional=5 * 2**30)
    rss = psutil.Process().memory_info().rss
    if rss > 8 * 2**30 or psutil.virtual_memory().available < 16 * 2**30:
        raise MemoryError('CPU preparation resource limit')
    if time.time() >= read(STUDY / 'contract.json')['preparation_deadline_timestamp'] or time.time() >= datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp():
        raise TimeoutError('Preparation cap or campaign deadline')
    write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(),
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'seconds': time.monotonic()-started,
        'rss_bytes': rss, **details})


def run():
    started = time.monotonic()
    guard(started, 'qualifying')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only preparation')
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    manifest_path = Path(__file__).with_name('manifest.json')
    if sha256(STUDY / 'contract.json') != execution['contract_sha256'] or sha256(manifest_path) != execution['manifest_sha256']:
        raise ValueError('Changed preparation binding')
    for name, digest in read(manifest_path).items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed frozen code')
    for name, digest in plan['input_sha256'].items():
        if sha256(Path(name)) != digest:
            raise ValueError('Changed input: ' + name)
    if sha256(Path(_tsne.__file__)) != plan['compiled_tsne_sha256'] or sha256(Path(affinity.__file__)) != plan['affinity_module_sha256']:
        raise ValueError('Changed probability implementation')
    old = C / 'affinity-native2m-v1'
    diagnostic = read(old / 'summary.json')
    audit = read(old / 'result-audit.json')
    if audit['status'] != 'passed' or audit['summary_sha256'] != sha256(old / 'summary.json'):
        raise ValueError('Unqualified source diagnostic')
    distances = np.load(C / 'large-tsne-2m-v1/graph/cosine-distance.f32.npy', mmap_mode='r')
    metrics = np.load(old / 'metrics.f64.npy', mmap_mode='r')
    if distances.shape != (2000000, 300) or metrics.shape != (2000000, 18):
        raise ValueError('Wrong training support')
    path = STUDY / 'conditional-cdf.f64.npy'
    if path.exists():
        raise FileExistsError('No partial table overwrite')
    table = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=distances.shape)
    max_tv, sum_tv, max_last_correction = 0., 0., 0.
    prefix_probability_min = 1.
    for begin in range(0, len(table), 2048):
        end = min(begin+2048, len(table))
        if begin % 32768 == 0:
            guard(started, 'building_cdf', rows=begin, total=len(table))
        probabilities = gaussian(distances[begin:end], 100)
        cdf = probabilities.cumsum(axis=1)
        max_last_correction = max(max_last_correction, float(np.max(np.abs(cdf[:, -1]-1))))
        # Bound cumulative roundoff before fixing the terminal mass.
        # This preserves monotonicity when the penultimate sum rounds above1.
        cdf = np.minimum(cdf, 1.)
        cdf[:, -1] = 1.
        if not np.isfinite(cdf).all() or np.any(cdf[:, 0] < 0) or np.any(np.diff(cdf, axis=1) < 0):
            raise ValueError('Invalid CDF')
        recovered = np.diff(cdf, axis=1, prepend=0.)
        tv = np.abs(recovered-probabilities).sum(axis=1)/2
        max_tv, sum_tv = max(max_tv, float(tv.max())), sum_tv+float(tv.sum())
        prefix_probability_min = min(prefix_probability_min, float(cdf[:, 14].min()))
        np.testing.assert_allclose(cdf[:, np.array([1, 5, 15, 30, 50, 90, 150, 300])-1],
            metrics[begin:end, :8], rtol=0, atol=1e-14)
        table[begin:end] = cdf
    if max_tv > 1e-12 or prefix_probability_min <= 0:
        raise ValueError('Probability rounding or prefix mass gate failed')
    table.flush()
    guard(started, 'scalar_inverse_cdf_witnesses')
    rng = np.random.default_rng(2026101724)
    selected = np.unique(np.r_[0, 1, 271, 1999999,
        audit['entropy_outlier_rows_over1percent'], rng.choice(len(table), 128, replace=False)])
    maximum_index = {}
    for width in [15, 300]:
        for weighted in [False, True]:
            arm_max = 0
            for row in selected:
                cdf = np.asarray(table[row, :width])
                u = np.r_[0., np.nextafter(1., 0.), rng.random(512)]
                if weighted:
                    threshold = np.minimum(u*cdf[-1], np.nextafter(cdf[-1], 0.))
                    indices = np.searchsorted(cdf, threshold, side='right')
                    expected = np.array([sum(boundary <= value for boundary in cdf) for value in threshold])
                else:
                    indices = np.minimum((u*width).astype(np.int64), width-1)
                    expected = np.array([min(int(float(value)*width), width-1) for value in u])
                np.testing.assert_array_equal(indices, expected)
                if indices.min() < 0 or indices.max() >= width:
                    raise ValueError('Inverse CDF escaped the declared support')
                arm_max = max(arm_max, int(indices.max()))
            maximum_index[f'{width}/{weighted}'] = arm_max
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    if stored > 5 * 2**30:
        raise RuntimeError('Preparation storage cap')
    guard(started, 'hashing')
    write_json(STUDY / 'complete.json', {'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'manifest_sha256': sha256(manifest_path),
        'cdf_sha256': sha256(path), 'shape': list(table.shape), 'dtype': str(table.dtype),
        'source_diagnostic_sha256': sha256(old / 'summary.json'),
        'source_diagnostic_audit_sha256': sha256(old / 'result-audit.json'),
        'original_preparation_deadline_timestamp': plan['preparation_deadline_timestamp'],
        'cdf_rounding_policy': 'clip cumulative sums above1, then terminal1; all-row probability-TV gate unchanged',
        'all_rows_match_diagnostic_prefix_probabilities': True,
        'max_probability_TV_due_to_cdf_rounding': max_tv,
        'mean_probability_TV_due_to_cdf_rounding': sum_tv/len(table),
        'max_terminal_cdf_correction': max_last_correction,
        'minimum_first15_mass': prefix_probability_min,
        'inverse_cdf_scalar_witness_rows': selected.tolist(), 'largest_sampled_rank_index': maximum_index,
        'seconds': time.monotonic()-started, 'stored_bytes_before_receipt': stored,
        'gpu_used': False, 'final_test_queries_used': False, 'gpu_training_registered': False,
        'scope': 'Reusable same2M p100 conditional CDF. Potential widths15/300 and uniform/weighted laws; no training outcome or selection.'})
    guard(started, 'complete')


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('Preparation stopped; partial table retained')
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception as exc:
        write_json(STUDY / 'error.json', {'status': 'failed', 'error': repr(exc),
            'updated_utc': datetime.now(timezone.utc).isoformat()})
        raise
