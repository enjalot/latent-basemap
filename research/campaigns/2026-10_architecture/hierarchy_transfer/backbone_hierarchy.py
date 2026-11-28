"""Training-only partitions, source qualification, and fixed stronger-parent fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from layout import partition, graph_from_neighbors, fit
from scaled_math import bound, timing_gate
from scaled_local_maps import inner as local_fit
from support_dose_factorial_math import exclusion_check
from backbone_hierarchy_math import PART, PREFIX, bytes_guard


def terminal(stage):
    t = read(H/stage/'terminal.json'); assert t['status'] == 'complete'
    assert t['summary_sha256'] == sha(H/stage/'summary.json')
    return read(H/stage/'summary.json')


def parent_case(name, d, out):
    tick = time.monotonic(); key = f'{name}-{d}d'; root = out/key; root.mkdir()
    excluded = exclusion_check(name)
    large = H/'large-maps-v1'/key; lr = read(large/'complete.json')
    points = bound(large, 'flat263-long.f32.npy', lr)
    assert points.shape == (262144, d) and lr['fits']['flat263long']['epochs'] == 263
    os.link(large/'flat263-long.f32.npy', root/'parent263.f32.npy')
    owner, pieces = partition(points); part = root/PART; part.mkdir()
    np.save(part/'owner.i16.npy', owner); seen = np.zeros(262144, np.uint8)
    for w, piece in enumerate(pieces):
        core, ids = piece['core'], piece['ids']
        assert len(core) == 16384 and len(ids) == len(np.unique(ids)) == 24576
        np.testing.assert_array_equal(ids[:len(core)], core)
        assert np.all(owner[core] == w); seen[core] += 1
        np.save(part/f'window{w:02d}-core.i32.npy', core)
        np.save(part/f'window{w:02d}-ids.i32.npy', ids)
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    write(part/'complete.json', {'status': 'complete', 'utc': now(), 'allocation': PART, 'rows': 262144,
        'windows': 16, 'core_rows': 16384, 'halo_rows': 8192,
        'parent_coordinates_sha256': sha(root/'parent263.f32.npy'),
        'files': {p.name: sha(p) for p in part.glob('*.npy')}})
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'training_rows': 262144,
        'large_fit_receipt_sha256': sha(large/'complete.json'), 'parent263_reused_fit': lr['fits']['flat263long'],
        'window_receipts': {PART: sha(part/'complete.json')}, 'fresh_exclusion': excluded,
        'files': {'parent263.f32.npy': sha(root/'parent263.f32.npy')},
        'new_parent_fit_rows': 0, 'quality_scored': False, 'seconds': time.monotonic()-tick}
    write(root/'complete.json', record); return record


def partition_replay(out):
    checks = []
    for d in [2, 3]:
        root = H/'scaled-parents-v1'/f'monet-clip512-{d}d'
        owner, pieces = partition(bound(root, 'parent200.f32.npy'))
        old = root/'parent200_local33'
        np.testing.assert_array_equal(owner, bound(old, 'owner.i16.npy'))
        for w, piece in enumerate(pieces):
            np.testing.assert_array_equal(piece['core'], bound(old, f'window{w:02d}-core.i32.npy'))
            np.testing.assert_array_equal(piece['ids'], bound(old, f'window{w:02d}-ids.i32.npy'))
        checks.append({'dimension': d, 'all16windows_and_owner_bitexact': True, 'receipt_sha256': sha(old/'complete.json')})
    write(out/'partition-replay.json', {'status': 'passed', 'checks': checks})


def fit_case(name, d, output, mode):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        guard(); tick = time.monotonic(); out = Path(output); key = f'{name}-{d}d'
        assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
        excluded = exclusion_check(name)
        if mode == 'maps':
            r = local_fit(name, d, out, parent_stage=PREFIX+'parents-v1', source_stage=PREFIX+'source-v1',
                allocations=[PART], allocation_specs={PART: (100, 263)})
            assert read(out/key/PART/'complete.json')['total_row_epochs'] == 413*262144
            r['fresh_exclusion'] = excluded; write(out/key/'complete.json', r)
        else:
            root = out/key; root.mkdir(); old = H/'large-maps-v1'/key
            oldr = read(old/'complete.json'); profile = H/'scale-profiles-v1'/name
            assert oldr['profile_receipt_sha256'] == sha(profile/'complete.json')
            initial = bound(old, 'initial.f32.npy', oldr)
            nn, cos = bound(profile, 'neighbors.i32.npy'), bound(profile, 'cosine.f64.npy')
            seed = 202610181520+d
            graph, _, _ = graph_from_neighbors(nn, cos, seed)
            assert oldr['fits']['flat263long']['requested_seed'] == seed
            assert np.sum(graph.data >= graph.data.max()/263) == oldr['fits']['flat263long']['directed_edges_after_pruning']
            result, fr = fit(initial, graph, 413, seed)
            assert fr['row_epochs'] == 413*262144
            np.save(root/'flat413-long.f32.npy', result)
            r = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                'fit': fr, 'fresh_exclusion': excluded, 'source_profile_receipt_sha256': sha(profile/'complete.json'),
                'initial_coordinates_sha256': sha(old/'initial.f32.npy'),
                'files': {'flat413-long.f32.npy': sha(root/'flat413-long.f32.npy')},
                'bindings': {str(old/'complete.json'): sha(old/'complete.json'), str(profile/'complete.json'): sha(profile/'complete.json')},
                'seconds': time.monotonic()-tick, 'heldout_used': False}
            write(root/'complete.json', r)
        bytes_guard()
        return {'name': name, 'dimension': d, 'seconds': time.monotonic()-tick,
            'receipt_sha256': sha(out/key/'complete.json')}


def run(mode):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'backbone-hierarchy-intent-v1.json'); write(out/'intent.json', intent)
    for p, digest in intent['unchanged_kernel_bindings'].items(): assert sha(p) == digest
    for stage in intent['evidence_stages']: terminal(stage)
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]; records = []
    gate = None
    if mode == 'parents':
        partition_replay(out)
        for n, d in cases:
            r = parent_case(n, d, out); records.append({'name': n, 'dimension': d,
                'seconds': r['seconds'], 'receipt_sha256': sha(out/f'{n}-{d}d'/'complete.json')}); bytes_guard()
    elif mode == 'source':
        import torch
        from scaled_local_source import one
        terminal(PREFIX+'parents-v1')
        torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        widths = {n: read(H/'scale-profiles-v1'/n/'complete.json')['dimension'] for n in intent['panels']}
        for n, d in cases:
            r = one(n, d, out, parent_stage=PREFIX+'parents-v1', allocations=[PART])
            records.append({'name': n, 'dimension': d, 'seconds': r['seconds'],
                'receipt_sha256': sha(out/f'{n}-{d}d'/'complete.json')}); bytes_guard()
            if len(records) == 1:
                gate = timing_gate(r['seconds'], sum(widths[nn]/widths[n] for nn, _ in cases[1:]), 1, 21600)
                write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    else:
        terminal(PREFIX+'parents-v1')
        if mode == 'maps': terminal(PREFIX+'source-v1')
        records = [fit_case(*cases[0], str(out), mode)]
        gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 21600)
        write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(fit_case, n, d, str(out), mode) for n, d in cases[1:]]
            for future in as_completed(futures):
                records.append(future.result())
                write(out/'progress.json', {'status': 'backbone_'+mode, 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': mode, 'cases': records,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard(),
        'map_quality_scored': False, 'fresh_roles_closed': True})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['parents', 'source', 'flat', 'maps'], required=True)
    with threadpool_limits(limits=2): run(p.parse_args().mode)
