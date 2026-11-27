"""Independent saved joint-affinity arithmetic and binding checks after worker exit."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.sparse import csr_matrix

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S = C / 'support4m-affinity-v1'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run():
    started = time.monotonic()
    assert not (S / 'independent-array-audit.json').exists()
    terminal, receipt = read(S / 'terminal.json'), read(S / 'complete.json')
    assert terminal['status'] == receipt['status'] == 'complete'
    assert terminal['complete_sha256'] == sha(S / 'complete.json')
    for name in ['launch.json', 'worker-launch.json']:
        assert not Path('/proc', str(read(S / name)['pid'])).exists()
    for name, digest in receipt['files'].items():
        assert sha(S / name) == digest
    arrays = {name: np.load(S / file, mmap_mode='r') for name, file in
        [('data', 'data.f64.npy'), ('indices', 'indices.i64.npy'), ('indptr', 'indptr.i64.npy')]}
    joint = csr_matrix((4000000, 4000000))
    for name, array in arrays.items():
        setattr(joint, name, array)
    assert joint.nnz == 1875521824 and joint.indptr[-1] == len(joint.data)
    assert joint.indices.dtype == joint.indptr.dtype == np.dtype('int64')
    conditional = np.load(S / 'conditional.f64.npy', mmap_mode='r')
    nn = np.load(C / 'support4m-graph-v1/graph/neighbors.u32.npy', mmap_mode='r')
    row_mass = np.load(S / 'conditional-row-mass.f64.npy', mmap_mode='r')
    norm = math.fsum(float(x) for x in row_mass)
    assert abs(norm - receipt['normalizer_before_pair_normalization']) <= 1e-8
    perplexity = np.load(S / 'conditional-perplexity.f64.npy', mmap_mode='r')
    outliers = np.flatnonzero((perplexity < 95) | (perplexity > 105))
    rows = np.unique(np.r_[[0, 127, 65535, 1245789, 1999999, 2000000, 3987654, 3999999], outliers])
    max_pair = max_perplexity = max_mass = 0.
    witnesses = []
    for row in rows:
        cp = conditional[row]
        mass = math.fsum(float(x) for x in cp)
        max_mass = max(max_mass, abs(mass - float(row_mass[row])))
        normalized = [float(x) / mass for x in cp]
        realized = math.exp(-math.fsum(x * math.log(x) for x in normalized if x > 0))
        max_perplexity = max(max_perplexity, abs(realized - float(perplexity[row])))
        for column in [int(row), int(nn[row, 0]), int(nn[row, 149]), int(nn[row, 299]), (int(row) + 104729) % 4000000]:
            a = math.fsum(float(x) for j, x in zip(nn[row], cp) if j == column)
            b = math.fsum(float(x) for j, x in zip(nn[column], conditional[column]) if j == row)
            expected = (a + b) / (2 * norm)
            left, right = float(joint[row, column]), float(joint[column, row])
            error = max(abs(left - right), abs(left - expected))
            assert error < 1e-20
            max_pair = max(max_pair, error)
            witnesses.append([int(row), column, left, expected, right])
    assert max_mass < 1e-13 and max_perplexity < 1e-10
    assert len(outliers) == receipt['conditional_perplexity_outside95_105_rows'] == 12
    record = {'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'complete_sha256': sha(S / 'complete.json'), 'all_array_hashes_passed': True,
        'both_original_processes_exited': True, 'independent_conditional_total_mass': norm,
        'pair_witnesses': witnesses, 'maximum_pair_error': max_pair,
        'maximum_scalar_row_mass_error': max_mass, 'maximum_scalar_perplexity_error': max_perplexity,
        'all12_realized_perplexity_outlier_rows_checked': outliers.tolist(),
        'nnz': joint.nnz, 'actual_nnz_fits_int32_but_saved_indices_int64': True,
        'scope': 'Complete file hashes; independent scalar row/perplexity and forward/reverse joint witnesses. Full structural checks and installed solver fixture inherited from completed builder.',
        'seconds': time.monotonic() - started, 'worker_sha256': sha(Path(__file__)),
        'GPU_used': False, 'coordinate_fit_admitted': False, 'final_test_queries_used': False}
    (S / 'independent-array-audit.json').write_text(json.dumps(record, indent=2) + '\n')
    print({k: v for k, v in record.items() if k != 'pair_witnesses'})


if __name__ == '__main__':
    run()
