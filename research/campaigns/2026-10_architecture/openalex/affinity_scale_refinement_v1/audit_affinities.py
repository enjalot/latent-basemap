"""Independent saved-array audit; read-only inputs, no coordinate optimization."""
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import pickle
import resource
import shutil
import time
import numpy as np
from scipy.sparse import csr_matrix

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S = C / 'affinity-scale-build-v1'
STARTED = time.monotonic()


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def guard():
    assert time.monotonic() - STARTED < 240
    assert shutil.disk_usage(C).free > 150 * 2**30
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    assert available >= 16 * 2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 48 * 2**30


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    destination = S / 'independent-array-audit.json'
    assert not destination.exists()
    terminal, receipt = read(S / 'terminal.json'), read(S / 'complete.json')
    assert terminal['status'] == receipt['status'] == 'complete'
    assert terminal['complete_sha256'] == sha(S / 'complete.json')
    for name in ['launch.json', 'worker-launch.json']:
        launch = read(S / name)
        p = Path('/proc', str(launch['pid']), 'stat')
        assert not p.exists() or p.read_text().rsplit(')', 1)[1].split()[19] != str(launch['start_ticks'])
    for name, digest in receipt['files'].items():
        guard()
        assert sha(S / name) == digest
    parent = C / 'large-tsne-2m-v1/fits/p100-2d-s0/state.pkl'
    assert sha(parent) == 'd9a8df9ff42aa7a291fcc6a304e767afcbc218f975c34b92f740a340f21b50e7'
    with parent.open('rb') as stream:
        state = pickle.load(stream)
    p100 = state['embedding'].affinities.P
    assert p100.shape == (2000000, 2000000) and p100.nnz == 924809226
    for name in ['data', 'indices', 'indptr']:
        a = getattr(p100, name)
        assert hashlib.sha256(memoryview(a).cast('B')).hexdigest() == receipt['p100_fingerprints'][name]
        a.flags.writeable = False
    guard()
    matrices, arrays = {}, []
    for case in ['p30', 'mean30_100']:
        matrix = csr_matrix((2000000, 2000000), dtype=np.float64)
        for name, file in [('data', 'data.f64.npy'), ('indices', 'indices.i32.npy'), ('indptr', 'indptr.i32.npy')]:
            a = np.load(S / case / file, mmap_mode='r')
            setattr(matrix, name, a)
            arrays.append(a)
        assert matrix.nnz == receipt['matrices'][case]['nnz']
        assert matrix.data.dtype == np.float64
        assert matrix.indices.dtype == matrix.indptr.dtype == np.int32
        matrices[case] = matrix
    conditional = np.load(S / 'p30-conditional.f64.npy', mmap_mode='r')
    nn = np.load(C / 'large-tsne-2m-v1/graph/neighbors.u32.npy', mmap_mode='r')
    mass = np.load(S / 'p30-row-mass.f64.npy', mmap_mode='r')
    perplexity = np.load(S / 'p30-realized-perplexity.f64.npy', mmap_mode='r')
    norm = math.fsum(float(x) for x in mass)
    assert abs(norm - receipt['matrices']['p30']['normalizer']) < 1e-8
    outliers = np.flatnonzero((perplexity < 29.7) | (perplexity > 30.3))
    assert len(outliers) == receipt['p30_rows_outside1percent']
    rows = np.unique(np.r_[[0, 127, 65535, 999999, 1000000, 1245789, 1999999], outliers])
    max_mass = max_perplexity = max_pair = max_mixture = 0.
    witnesses = []
    for position, row in enumerate(rows):
        if position % 64 == 0:
            guard()
        cp = conditional[row]
        row_mass = math.fsum(float(x) for x in cp)
        max_mass = max(max_mass, abs(row_mass - float(mass[row])))
        normalized = [float(x) / row_mass for x in cp]
        realized = math.exp(-math.fsum(x * math.log(x) for x in normalized if x > 0))
        max_perplexity = max(max_perplexity, abs(realized - float(perplexity[row])))
        # Check every flagged row, including both directed contributions and reverse pairs.
        for col in [int(row), int(nn[row, 0]), int(nn[row, 149]), int(nn[row, 299]), (int(row) + 104729) % 2000000]:
            a = math.fsum(float(x) for j, x in zip(nn[row], cp) if j == col)
            b = math.fsum(float(x) for j, x in zip(nn[col], conditional[col]) if j == row)
            expected = (a + b) / (2 * norm)
            left, right = float(matrices['p30'][row, col]), float(matrices['p30'][col, row])
            max_pair = max(max_pair, abs(left - right), abs(left - expected))
            expected_mix = (expected + float(p100[row, col])) / receipt['matrices']['mean30_100']['normalizer']
            mixed = float(matrices['mean30_100'][row, col])
            reverse = float(matrices['mean30_100'][col, row])
            max_mixture = max(max_mixture, abs(mixed - reverse), abs(mixed - expected_mix))
            if position < 12:
                witnesses.append([int(row), col, left, expected, mixed, expected_mix])
    assert max_mass < 1e-13 and max_perplexity < 1e-10
    assert max_pair < 1e-20 and max_mixture < 1e-20
    for a in [*arrays, conditional, nn, mass, perplexity]:
        a._mmap.madvise(mmap.MADV_DONTNEED)
    guard()
    record = {'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'complete_sha256': sha(S / 'complete.json'), 'all_array_hashes_passed': True,
        'both_original_processes_exited': True, 'p100_original_hashes_passed': True,
        'independent_conditional_total_mass': norm, 'pair_witnesses': witnesses,
        'maximum_pair_error': max_pair, 'maximum_mixture_pair_error': max_mixture,
        'maximum_scalar_row_mass_error': max_mass, 'maximum_scalar_perplexity_error': max_perplexity,
        'all_flagged_perplexity_rows_checked': outliers.tolist(), 'checked_rows': len(rows),
        'scope': 'All saved array hashes; original p100 hash and raw fingerprints; independent scalar entropy and forward/reverse joint and mixture witnesses on every flagged row plus fixed rows. Structural checks and official implementation fixture inherited from builder.',
        'seconds': time.monotonic() - STARTED, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'worker_sha256': sha(Path(__file__)), 'GPU_used': False,
        'coordinate_fit_admitted': False, 'final_test_queries_used': False}
    destination.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    print({k: v for k, v in record.items() if k not in ['pair_witnesses', 'all_flagged_perplexity_rows_checked']})


if __name__ == '__main__':
    run()
