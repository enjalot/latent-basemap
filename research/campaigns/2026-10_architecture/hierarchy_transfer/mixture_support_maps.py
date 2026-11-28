"""Original 100+150 fit on mixed supports, preceded by retained-fit replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, guard, read, write, sha, now, array_sha
from layout import graph_from_neighbors, fit
from scaled_math import bound, timing_gate
from support_dose_factorial_math import exclusion_check
from mixture_support_math import fixtures, bytes_guard


def fit_support(name, dimension, indices, source, selected_sha):
    guard()
    assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
    x = np.load(H/'training-panels-v1'/name/'vectors.f32.npy', mmap_mode='r')[indices]
    assert array_sha(x) == selected_sha
    x = x.astype(np.float64)
    centered = x-x.mean(0)
    _, basis = np.linalg.eigh(centered.T@centered)
    basis = basis[:, -dimension:][:, ::-1]
    for j in range(dimension):
        if basis[np.argmax(abs(basis[:, j])), j] < 0:
            basis[:, j] *= -1
    initial = centered@basis
    initial = (initial/np.max(abs(initial))*10).astype(np.float32)
    seed = 202610181420+dimension
    graph, _, _ = graph_from_neighbors(bound(source, 'neighbors.i32.npy'),
                                       bound(source, 'cosine.f64.npy'), seed)
    graph_hashes = {f: array_sha(getattr(graph, f)) for f in ['indptr', 'indices', 'data']}
    del x, centered
    parent, r0 = fit(initial, graph, 100, seed)
    whole, r1 = fit(parent, graph, 150, seed+10000)
    return {'initial': initial, 'parent100': parent, 'whole250': whole}, {
        'parent100': r0, 'restart150': r1}, graph_hashes


def preflight(out):
    tick = time.monotonic()
    checks = fixtures()
    # Import the complete downstream pipeline in its actual execution environment.
    import mixture_support_evaluation
    import mixture_support_report
    from report_policy_comparisons import specification
    from mixture_support_math import columns
    assert specification('mixture', read(H/'mixture-support-intent-v1.json')) == columns()
    name = 'monet-clip512'
    excluded = exclusion_check(name)
    source = H/'representative-source-v1'/name/'farthest_first'
    sr = read(source/'complete.json')
    selection = H/'representative-selection-v1'/name
    indices = bound(selection, 'farthest_first-indices.i32.npy')
    assert sha(selection/'farthest_first-indices.i32.npy') == sr['selected_positions_sha256']
    records = []
    for d in [2, 3]:
        old = H/'representative-maps-v1'/f'{name}-{d}d'/'farthest_first'
        oldr = read(old/'complete.json')
        assert oldr['source_receipt_sha256'] == sha(source/'complete.json')
        arrays, fits, graph = fit_support(name, d, indices, source, sr['selected_vectors_sha256'])
        for label, array in arrays.items():
            np.testing.assert_array_equal(array, bound(old, label+'.f32.npy', oldr))
        records.append({'name': name, 'dimension': d, 'initial_parent_whole_all_bitexact': True,
                        'original_fit_receipt_sha256': sha(old/'complete.json'),
                        'source_receipt_sha256': sha(source/'complete.json'), 'graph_hashes': graph,
                        'qualification_fits': fits})
    for filename, digest in read(C/'window-umap-source-v1/manifest.json').items():
        assert sha(C/'window-umap-source-v1'/filename) == digest
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'seconds': time.monotonic()-tick, 'fixtures': checks, 'fresh_exclusion': excluded,
        'actual_environment': 'UPY; numba2 and BLAS2 match retained representative fits',
        'new_quality_opened': False})


def one(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        tick = time.monotonic()
        folder = Path(output)/f'{name}-{dimension}d'
        folder.mkdir()
        excluded = exclusion_check(name)
        source = H/'mixture-support-source-v1'/name
        sr = read(source/'complete.json')
        arrays, fits, graph = fit_support(name, dimension, bound(source, 'indices.i32.npy', sr),
                                          source, sr['selected_vectors_sha256'])
        for label, value in arrays.items():
            np.save(folder/(label+'.f32.npy'), value)
        record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
            'fits': fits, 'graph_hashes': graph, 'fresh_exclusion': excluded,
            'source_receipt_sha256': sha(source/'complete.json'),
            'files': {p.name: sha(p) for p in folder.glob('*.npy')},
            'seconds': time.monotonic()-tick, 'quality_scored': False}
        write(folder/'complete.json', record)
        bytes_guard()
        return {'name': name, 'dimension': dimension, 'seconds': record['seconds'],
                'receipt_sha256': sha(folder/'complete.json')}


def run(only_preflight):
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'mixture-support-intent-v1.json')
    write(out/'intent.json', intent)
    numba.set_num_threads(2)
    if only_preflight:
        preflight(out)
        return
    for stage in ['mixture-support-preflight-v1', 'mixture-support-source-v1']:
        assert read(H/stage/'terminal.json')['summary_sha256'] == sha(H/stage/'summary.json')
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    results = [one(*cases[0], str(out))]
    gate = timing_gate(results[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 7200)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            results.append(future.result())
            write(out/'progress.json', {'status': 'mixed_support_fits', 'utc': now(), 'complete': len(results), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.preflight)
