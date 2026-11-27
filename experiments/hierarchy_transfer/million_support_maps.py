"""Frozen 1M-support, 200-epoch basemaps with measured admission gates."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from scipy.sparse import save_npz, load_npz
from threadpoolctl import threadpool_limits

from common import H, C, array_sha, guard, now, read, sha, write
from layout import fit, graph_from_neighbors
from scaled_math import bound, timing_gate
from million_support_pipeline_math import exclusion_check, incremental_bytes, fixture

SOURCE = 'million-support-source-v2'


def verified_source(name):
    root = H/SOURCE/name
    r = read(root/'complete.json')
    assert r['training_rows'] == r['reference_rows'] == 1048576 and r['query_rows'] == 2048
    assert r['all_role_digests_replayed_exactly'] and r['all_original262K_vectors_replayed_exactly']
    for field in ['source_graph_qualification', 'placement_source_qualification']:
        check = r[field]
        assert check['status'] == 'passed' and check['mean_recall'] >= .995 and check['minimum_recall'] >= .98
        assert check['max_cosine_discrepancy'] < 2e-13
    assert r['role_receipt_sha256'] == sha(H/'million-support-roles-v1'/name/'complete.json')
    return root, r


def preflight(out):
    tick = time.monotonic()
    checks = []
    for name in read(H/'million-support-intent-v1.json')['panels']:
        root, r = verified_source(name)
        for filename, digest in r['files'].items():
            assert sha(root/filename) == digest
        for path, digest in r['bindings'].items():
            assert sha(path) == digest
        excluded = exclusion_check(name)
        nn = np.load(root/'training-neighbors.i32.npy', mmap_mode='r')
        assert nn.shape == (1048576, 50)
        for start in range(0, len(nn), 8192):
            block = nn[start:start+8192]
            assert block.min() >= 0 and block.max() < len(nn)
            assert not np.any(block == np.arange(start, start+len(block))[:, None])
            assert np.isfinite(np.load(root/'training-cosine.f64.npy', mmap_mode='r')[start:start+8192]).all()
        for d in [2, 3]:
            initial = np.load(root/f'initial-{d}d.f32.npy')
            assert initial.shape == (1048576, d) and initial.dtype == np.float32
            assert np.isfinite(initial).all() and abs(float(abs(initial).max())-10) < 1e-6
        checks.append({'name': name, 'source_receipt_sha256': sha(root/'complete.json'), 'exclusions': excluded})
    for filename, digest in read(C/'window-umap-source-v1/manifest.json').items():
        assert sha(C/'window-umap-source-v1'/filename) == digest
    # Graph construction is replayed against an already completed real 262K
    # control before the first new 1M fit. No new map quality is opened here.
    old = H/'scale-profiles-v1/monet-clip512'
    oldr = read(old/'complete.json')
    graph, _, _ = graph_from_neighbors(bound(old, 'neighbors.i32.npy', oldr),
                                      bound(old, 'cosine.f64.npy', oldr), 202610181522)
    cached = H/'scaled-parents-v1/monet-clip512-2d'
    cr = read(cached/'complete.json')
    assert sha(cached/'graph.npz') == cr['files']['graph.npz']
    original = load_npz(cached/'graph.npz').tocsr()
    for field in ['indptr', 'indices', 'data']:
        np.testing.assert_array_equal(getattr(graph, field), getattr(original, field))
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': checks, 'fixture': fixture(), 'old_actual_262K_CSR_graph_bitexact': True,
        'old_graph_receipt_sha256': sha(cached/'complete.json'),
        'quality_opened': False, 'incremental_allocated_bytes': incremental_bytes()})


def one(name, d, output):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        tick = time.monotonic()
        assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
        guard()
        folder = Path(output)/f'{name}-{d}d'
        folder.mkdir()
        excluded = exclusion_check(name)
        root, receipt = verified_source(name)
        initial = bound(root, f'initial-{d}d.f32.npy', receipt)
        nn = bound(root, 'training-neighbors.i32.npy', receipt)
        cosine = bound(root, 'training-cosine.f64.npy', receipt)
        start = time.monotonic()
        graph, _, _ = graph_from_neighbors(nn, cosine, 202610181520+d)
        graph_seconds = time.monotonic()-start
        del nn, cosine
        save_npz(folder/'graph.npz', graph)
        graph_hashes = {k: array_sha(getattr(graph, k)) for k in ['indptr', 'indices', 'data']}
        write(folder/'progress.json', {'status': 'fitting_million200', 'utc': now(), 'directed_edges': graph.nnz})
        incremental_bytes()
        fitted, record = fit(initial, graph, 200, 202610181520+d)
        np.save(folder/'million200.f32.npy', fitted)
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
            'fit': record, 'source_receipt_sha256': sha(root/'complete.json'),
            'initial_coordinates_sha256': sha(root/f'initial-{d}d.f32.npy'),
            'unpruned_graph_hashes': graph_hashes, 'graph_construction_seconds': graph_seconds,
            'reserved_validation_exclusion': excluded,
            'files': {p.name: sha(p) for p in folder.iterdir() if p.suffix in ['.npy', '.npz']},
            'seconds': time.monotonic()-tick, 'map_quality_scored': False})
        incremental_bytes()
        return {'name': name, 'dimension': d, 'seconds': time.monotonic()-tick,
                'receipt_sha256': sha(folder/'complete.json')}


def run(only_preflight):
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'million-support-intent-v1.json')
    write(out/'intent.json', intent)
    if only_preflight:
        preflight(out)
        return
    gate = H/'million-support-pipeline-preflight-v2'
    terminal = read(gate/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(gate/'summary.json')
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*cases[0], str(out))]
    timing = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 4, 4*3600)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **timing})
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'million_fits', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': timing,
        'preflight_summary_sha256': sha(gate/'summary.json'), 'incremental_allocated_bytes': incremental_bytes(),
        'map_quality_scored': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.preflight)
