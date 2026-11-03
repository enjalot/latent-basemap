"""Stream secondary-view reference placement into existing nested64 fits."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from depth_context_math import PREFIX, N, Q, Inputs, secondary_routes, bytes_guard
from depth_wide_math import completed, UPY
from depth_wide_place import placement_job
from scaled_math import timing_gate


def one(name, dimension, out, pool, lease):
    from source_search import support_neighbors
    tick = time.monotonic(); key = f'{name}-{dimension}d'; root = out/key; root.mkdir(); a = Inputs()
    parents = H/'depth-resolution-parents-v1'/key; pr = a.receipt(parents)
    maps = H/'depth-resolution-maps-v1'/key; mr = a.receipt(maps)
    main = H/'depth-resolution-evaluation-v1'/key; er = a.receipt(main)
    source = H/'depth-resolution-source-v1'/key; sr = a.receipt(source)
    training = H/'training-panels-v1'/name; tr = a.receipt(training)
    roles = H/'evaluation-panels-v1'/name; rr = a.receipt(roles)
    original = a.array(main, 'per-view64-raw.f32.npy', er)
    primary = a.array(source, 'route64.u8.npy', sr)
    votes = a.array(source, 'child-votes.i16.npy', sr)
    target, shuffled = secondary_routes(primary[:N], votes[:N], dimension)
    train = a.array(training, 'vectors.f32.npy', tr, mmap=True)
    refs = a.array(roles, 'reference-vectors.f32.npy', rr, mmap=True)
    for label, route in [('target', target), ('shuffled', shuffled)]: np.save(root/f'{label}-secondary.i16.npy', route)
    pending = deque(); records = []; source_seconds = 0.

    def collect():
        future, positions, record = pending.popleft()
        points, placement = future.result()
        window = record['window']; chosen = np.asarray(record['witness_relative_positions'], np.int32)
        np.save(root/f'w{window:02d}-positions.i32.npy', positions)
        np.save(root/f'w{window:02d}-coordinates.f32.npy', points)
        record.update(placement=placement, projected_array_sha256=array_sha(points), witness_projected_coordinates=points[chosen].tolist())
        records.append(record)
        write(root/'progress.json', dict(status='secondary_view_stream_placement', utc=now(), complete=len(records), total=64))

    for window in range(64):
        guard(); lease.check()
        if len(pending) >= 2: collect()
        ids = a.array(parents, f'w{window:02d}-ids.i32.npy', pr)
        positions = np.flatnonzero((target == window) | (shuffled == window)).astype(np.int32)
        part = source/f'w{window:02d}'; old = a.receipt(part)
        oldpositions = a.array(part, 'assigned-positions.i32.npy', old)
        oldnn = a.array(part, 'nearest.i32.npy', old, mmap=True)[:4]
        oldcos = a.array(part, 'support-cosine.f64.npy', old, mmap=True)[:4]
        fixed = a.array(maps, f'w{window:02d}-raw.f32.npy', mr)
        start = time.monotonic()
        if len(positions):
            padded = positions if len(positions) >= 16 else np.resize(positions, 16)
            nn, cos, check = support_neighbors(train[ids], refs[padded], lease, root)
            nn, cos = nn[:len(positions)], cos[:len(positions)]
            check['repeated_inputs_for_small_batch'] = len(padded)-len(positions)
        else:
            nn, cos, check = np.empty((0, 30), np.int32), np.empty((0, 30), np.float64), {'no_assigned_inputs': True}
        elapsed = time.monotonic()-start; source_seconds += elapsed
        chosen = np.unique(np.linspace(0, len(positions)-1, min(8, len(positions))).astype(int)) if len(positions) else np.empty(0, np.int32)
        record = dict(window=window, union_extra_references=len(positions), source_seconds=elapsed,
                      target_copies=int(np.sum(target == window)), shuffled_copies=int(np.sum(shuffled == window)),
                      ids_sha256=sha(parents/f'w{window:02d}-ids.i32.npy'), positions_array_sha256=array_sha(positions),
                      nearest_array_sha256=array_sha(nn), cosine_array_sha256=array_sha(cos),
                      source_qualification=check, witness_relative_positions=chosen.tolist(),
                      witness_global_positions=positions[chosen].tolist(), witness_nearest=nn[chosen].tolist(),
                      witness_cosine=cos[chosen].tolist(), source_arrays_persisted=False)
        assert record['target_copies'] == record['shuffled_copies']
        future = pool.submit(placement_job, fixed, nn, cos, oldnn, oldcos, original[oldpositions[:len(oldnn)]])
        pending.append((future, positions, record))
    while pending: collect()
    records.sort(key=lambda x: x['window']); assert len(records) == 64
    write(root/'window-receipts.json', records)
    count = int(np.sum(target >= 0))
    record = dict(status='complete', utc=now(), name=name, dimension=dimension, seconds=time.monotonic()-tick,
                  references=N, queries=Q, source_seconds=source_seconds,
                  sum_union_placement_call_seconds=sum(r['placement']['seconds'] for r in records),
                  extra_copies_per_arm=count, union_reference_view_pairs=sum(r['union_extra_references'] for r in records),
                  primary_and_query_coordinates_reused=True, main_evaluation_receipt_sha256=sha(main/'complete.json'),
                  source_arrays_persisted=False, maximum_inflight_windows=2, projection_worker_python=UPY,
                  new_fits=0, quality_scored=False, fresh_query_access=False, bindings=a.bindings,
                  files={p.name: sha(p) for p in root.iterdir() if p.suffix == '.npy' or p.name == 'window-receipts.json'},
                  scope='Shared union search/placement avoids duplicate work across controls. Arm-isolated times remain unknown. At most two CPU placement windows in flight; sampled source/placement witnesses, not exhaustive certification of every row.')
    write(root/'complete.json', record); bytes_guard()
    return dict(name=name, dimension=dimension, seconds=record['seconds'], receipt_sha256=sha(root/'complete.json'))


def run():
    import torch
    from gpu import Lease
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); write(out/'intent.json', intent)
    for stage in ['depth-resolution-audit-v1', 'depth-wide-local-v1']:
        completed(a, stage)
    write(out/'space-admission.json', bytes_guard(admission=True))
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']: os.environ[variable] = '2'
    mp.set_executable(UPY)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    with Lease('hierarchy-transfer-depth-context-stream') as lease, ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        torch.cuda.set_per_process_memory_fraction(.8)
        records = [one(*cases[0], out, pool, lease)]
        gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 1, 5400)
        write(out/'first-case-timing.json', dict(status='passed', utc=now(), **gate, case_parallelism='Two placement workers already included in case duration.'))
        for name, dimension in cases[1:]:
            records.append(one(name, dimension, out, pool, lease))
            write(out/'progress.json', dict(status='depth_context_placement', utc=now(), complete=len(records), total=8))
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, cases=records,
                                   stage_bindings=a.bindings, first_case_timing_gate=gate, artifact_bytes=bytes_guard(),
                                   new_fits=0, fresh_query_access=False, quality_scored=False))


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
