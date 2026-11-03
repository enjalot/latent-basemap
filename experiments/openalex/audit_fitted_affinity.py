"""Check the reconstructed attraction law against the completed 2D fitted P."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time

import numpy as np
import psutil
from scipy import sparse
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C / 'priority-code-v1'))
from common import ROOT, sha256, write_json, disk_guard

STUDY = C / 'affinity-fittedP-audit-v1'


def read(path):
    return json.loads(path.read_text())


def run():
    started = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or psutil.virtual_memory().available < 64*2**30:
        raise RuntimeError('CPU-only audit needs64GiB available before loading stable checkpoint')
    STUDY.mkdir(exist_ok=False)
    fit = C / 'large-tsne-2m-v1/fits/p100-2d-s0'
    receipt = read(fit / 'complete.json')
    if receipt['status'] != 'complete' or receipt['completed_iterations'] != 2250 or receipt['final_test_queries_used']:
        raise ValueError('The fitted checkpoint is not terminal')
    controller = read(C / 'large-tsne-2m-v1/progress.json')
    if controller['children']['fit-2d']['returncode'] != 0:
        raise ValueError('Fitter has not exited successfully')
    source = C / 'affinity-native2m-v1'
    diagnostic = read(source / 'summary.json')
    source_audit = read(source / 'result-audit.json')
    if source_audit['status'] != 'passed' or source_audit['summary_sha256'] != sha256(source / 'summary.json'):
        raise ValueError('Unqualified reconstructed law')
    prep = C / 'affinity-sampler-prep-v2'
    cdf_receipt = read(prep / 'complete.json')
    inputs = {str(fit / 'complete.json'): sha256(fit / 'complete.json'),
        str(fit / 'state.pkl'): receipt['checkpoint_sha256'],
        str(source / 'summary.json'): sha256(source / 'summary.json'),
        str(source / 'metrics.f64.npy'): diagnostic['per_row_sha256'],
        str(prep / 'complete.json'): sha256(prep / 'complete.json'),
        str(prep / 'conditional-cdf.f64.npy'): cdf_receipt['cdf_sha256']}
    graph = C / 'large-tsne-2m-v1/graph/neighbors.u32.npy'
    native_path = ROOT / 'training/uniform-2000000/graph/neighbors.u32.npy'
    old_plan = read(source / 'contract.json')
    for p in [graph, native_path]:
        inputs[str(p)] = old_plan['input_sha256'][str(p)]
    write_json(STUDY / 'contract.json', {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Stable completed2D training-affinity matrix only; no live3D state or evaluation queries',
        'checks': ['All fitted joint-row exposures', 'Fitted joint mass on actual native symmetric support',
                   'Selected forward/reverse pair probabilities from bound CDF', 'Total mass and diagonal'],
        'input_sha256': inputs, 'worker_sha256': sha256(Path(__file__)),
        'maximum_seconds': 600, 'rss_cap_gib': 32, 'available_host_floor_gib': 16,
        'additional_storage_plan_gib': .05, 'gpu_used': False, 'final_test_queries_used': False})
    shutil.copyfile(Path(__file__), STUDY / 'worker.py')
    def guard(stage):
        disk_guard(ROOT)
        rss = psutil.Process().memory_info().rss
        if rss > 32*2**30 or psutil.virtual_memory().available < 16*2**30:
            raise MemoryError('Audit memory limit')
        if time.monotonic()-started > 600:
            raise TimeoutError('Audit elapsed cap')
        write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'rss_bytes': rss,
            'seconds': time.monotonic()-started})
    guard('checking_bindings')
    for name, expected in inputs.items():
        if sha256(Path(name)) != expected:
            raise ValueError('Changed bound input: '+name)
    before = (fit / 'state.pkl').stat()
    guard('loading_completed_checkpoint')
    with (fit / 'state.pkl').open('rb') as f:
        saved = pickle.load(f)
    if saved['completed_iterations'] != 2250 or saved['binding'] != read(fit / 'contract.json'):
        raise ValueError('Wrong fitted state binding')
    P = saved['embedding'].affinities.P
    n = 2000000
    if P.shape != (n, n) or not sparse.isspmatrix_csr(P) or P.nnz > 1200000000:
        raise ValueError('Unexpected fitted joint matrix')
    guard('joint_marginals')
    for start in range(0, P.nnz, 2000000):
        values = P.data[start:start+2000000]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Invalid fitted probabilities')
    total = float(P.sum())
    np.testing.assert_allclose(total, 1, rtol=0, atol=1e-12)
    if np.any(P.diagonal() != 0):
        raise ValueError('Self attraction in fitted matrix')
    metrics = np.load(source / 'metrics.f64.npy', mmap_mode='r')
    exposure = np.asarray(P.sum(axis=1)).ravel()*n
    np.testing.assert_allclose(exposure, metrics[:, 16], rtol=0, atol=1e-10)
    error = float(np.max(np.abs(exposure-metrics[:, 16])))
    native = np.load(native_path, mmap_mode='r')
    directed = sparse.csr_matrix((np.ones(n*15, dtype=np.uint8), native.ravel(),
        np.arange(0, (n+1)*15, 15)), shape=(n, n))
    union = ((directed+directed.T) > 0).astype(np.uint8)
    guard('fitted_native_support_mass')
    mass = float(P.multiply(union).sum())
    expected_mass = diagnostic['columns']['mass_in_native_symmetric15']['mean']
    np.testing.assert_allclose(mass, expected_mass, rtol=0, atol=1e-12)
    neighbors = np.load(graph, mmap_mode='r')
    cdf = np.load(prep / 'conditional-cdf.f64.npy', mmap_mode='r')
    selected = np.unique(np.r_[0, 1, 271, n-1, source_audit['entropy_outlier_rows_over1percent']])
    witnesses = []
    for i in selected:
        for rank in [0, 14, 299]:
            j = int(neighbors[i, rank])
            forward = cdf[i, rank]-(cdf[i, rank-1] if rank else 0)
            reverse_rank = np.flatnonzero(neighbors[j] == i)
            reverse = 0.
            if len(reverse_rank):
                r = int(reverse_rank[0]); reverse = cdf[j, r]-(cdf[j, r-1] if r else 0)
            expected = (forward+reverse)/(2*n)
            np.testing.assert_allclose([P[i, j], P[j, i]], expected, rtol=1e-9, atol=1e-20)
            witnesses.append({'source': int(i), 'target': j, 'probability': float(P[i, j])})
    after = (fit / 'state.pkl').stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Completed state changed during audit')
    guard('complete')
    write_json(STUDY / 'complete.json', {'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'checkpoint_sha256': receipt['checkpoint_sha256'],
        'fitted_P_nnz': int(P.nnz), 'total_probability': total, 'diagonal_zero': True,
        'all_rows_joint_exposure_max_error': error, 'fitted_native_symmetric_support_mass': mass,
        'joint_mass_outside_native_support': 1-mass, 'pair_probability_witnesses': witnesses,
        'seconds': time.monotonic()-started, 'gpu_used': False, 'final_test_queries_used': False,
        'live_state_read': False, 'limitation': 'Full row marginals and support mass plus sampled pair identity; not a full elementwise matrix comparison or quality ablation.'})
    print(json.dumps({'status': 'passed', 'seconds': time.monotonic()-started, 'support_mass': mass, 'exposure_max_error': error}), flush=True)


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception as exc:
        if STUDY.exists() and not (STUDY / 'complete.json').exists():
            write_json(STUDY / 'error.json', {'status': 'failed', 'error': repr(exc)})
        raise
