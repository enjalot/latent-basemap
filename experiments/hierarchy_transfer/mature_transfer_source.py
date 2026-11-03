"""Qualified source searches for the fixed mature hierarchy on four more spaces."""
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from gpu import Lease
from profiles import nearest
from source_search import support_neighbors
from scaled_math import bound, timing_gate
from scaled_local_source import one
from support_dose_factorial_math import exclusion_check
from mature_transfer_math import ALLOCATION, bytes_guard


def replay(out):
    name, key = 'monet-clip512', 'monet-clip512-2d'
    exclusion_check(name)
    windows = H/'scaled-parents-v1'/key/ALLOCATION
    ids = bound(windows, 'window00-ids.i32.npy')
    train = np.load(H/'training-panels-v1'/name/'vectors.f32.npy', mmap_mode='r')[ids]
    old = H/'scaled-local-source-v1'/key/ALLOCATION/'w00'
    with Lease('hierarchy-transfer-mature-replay') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        nn, cos, gc = nearest(train, 30, lease, out)
        np.testing.assert_array_equal(nn, bound(old, 'neighbors.i32.npy'))
        np.testing.assert_array_equal(cos, bound(old, 'cosine.f64.npy'))
        positions = bound(old, 'assigned-positions.i32.npy')
        witnesses = np.unique(np.r_[np.linspace(0, len(positions)-1, 48).astype(int), np.arange(len(positions)-16, len(positions))])
        role = H/'evaluation-panels-v1'/name
        vectors = np.concatenate([bound(role, 'reference-vectors.f32.npy'), bound(role, 'query-vectors.f32.npy')])
        pn, pc, qc = support_neighbors(train, vectors[positions[witnesses]], lease, out)
        np.testing.assert_array_equal(pn, bound(old, 'nearest.i32.npy')[witnesses])
        np.testing.assert_array_equal(pc, bound(old, 'support-cosine.f64.npy')[witnesses])
    write(out/'old-source-replay.json', {'status': 'passed', 'utc': now(), 'old_receipt_sha256': sha(old/'complete.json'),
        'all_graph_neighbors_and_cosines_bitexact': True, 'placement_witnesses_bitexact': len(witnesses),
        'graph_qualification': gc, 'placement_qualification': qc})


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'mature-transfer-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    replay(out)
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    results = []
    widths = {n: read(H/'scale-profiles-v1'/n/'complete.json')['dimension'] for n in intent['panels']}
    for name, d in cases:
        excluded = exclusion_check(name)
        result = one(name, d, out, parent_stage='mature-transfer-parents-v1', allocations=[ALLOCATION])
        root = out/f'{name}-{d}d'
        result['fresh_exclusion'] = excluded
        write(root/'complete.json', result)
        results.append({'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(root/'complete.json')})
        if len(results) == 1:
            gate = timing_gate(result['seconds'], sum(widths[n]/widths[name] for n, _ in cases[1:]), 1, 14400)
            write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
        bytes_guard()
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate,
        'source_replay_sha256': sha(out/'old-source-replay.json'), 'artifact_bytes': bytes_guard(), 'quality_scored': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
