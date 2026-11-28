"""Stream local searches into bounded CPU placement workers; retain no NN cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import deque
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from depth_wide_math import PREFIX, OLD, NREF, Q, UPY, Inputs, nested_route, completed, bytes_guard
from scaled_math import placement_check, timing_gate, route_majority
from projection import project
from wide_evaluation import qualify_placement


def placement_job(fixed, nearest, cosine, old_nn, old_cos, old_expected):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        chosen, expected, canary = placement_check(fixed, nearest, cosine)
        k = min(4, len(nearest)); old = len(old_nn)
        mixed = qualify_placement(fixed, np.r_[old_nn, nearest[:k]], np.r_[old_cos, cosine[:k]], old_expected, old) if old+k else {'empty': True}
        tick = time.monotonic()
        points = project(fixed, nearest, cosine, batch=256, parallel=True) if len(nearest) else np.empty((0, fixed.shape[1]), np.float32)
        seconds = time.monotonic()-tick
        np.testing.assert_array_equal(points[chosen], expected)
        return points, dict(seconds=seconds, canary=canary, mixed_placement=mixed,
                            production_witnesses_bitexact=True, python=UPY)


def local_case(name, dimension, out, pool, lease):
    from source_search import support_neighbors
    tick = time.monotonic(); a = Inputs(); key = f'{name}-{dimension}d'; root = out/key; root.mkdir()
    parents = H/'depth-resolution-parents-v1'/key; pr = a.receipt(parents)
    maps = H/'depth-resolution-maps-v1'/key; mr = a.receipt(maps)
    old = H/'depth-resolution-evaluation-v1'/key; er = a.receipt(old)
    oldsource = H/'depth-resolution-source-v1'/key; osr = a.receipt(oldsource)
    training = H/'training-panels-v1'/name; tr = a.receipt(training)
    roles = H/'wide-roles-v2'/name; rr = a.receipt(roles)
    source = H/'wide-source-v2'/name; sr = a.receipt(source)
    old16 = H/'hierarchy-wide-extension-evaluation-v2'/key/'fine263long'; ar = a.receipt(old16)
    assert sr['extra_role_receipt_sha256'] == sha(roles/'complete.json')
    assert sr['training_receipt_sha256'] == sha(training/'complete.json')
    owner = a.array(parents, 'owner64.i16.npy', pr)
    global_nn = a.array(source, 'large-nearest.i32.npy', sr, mmap=True)
    ancestor = a.array(old16, 'route.u8.npy', ar)
    expected16, _ = route_majority(owner//4, global_nn); np.testing.assert_array_equal(expected16, ancestor)
    route, _ = nested_route(owner, global_nn, ancestor)
    original_route = a.array(oldsource, 'route64.u8.npy', osr)
    np.testing.assert_array_equal(route[:OLD], original_route[:OLD]); np.testing.assert_array_equal(route[NREF:], original_route[OLD:])
    original = a.array(old, 'per-view64-raw.f32.npy', er)
    points = np.empty((NREF+Q, dimension), np.float32); points[:OLD], points[NREF:] = original[:OLD], original[OLD:]
    train = a.array(training, 'vectors.f32.npy', tr, mmap=True)
    extra = a.array(roles, 'extra-vectors.f32.npy', rr, mmap=True)
    assert extra.shape == (NREF-OLD, train.shape[1])
    seen = np.zeros(NREF-OLD, np.uint8); records = []; pending = deque(); source_seconds = 0.

    def collect():
        future, positions, record = pending.popleft()
        value, placement = future.result(); points[positions] = value; seen[positions-OLD] += 1
        selected = np.asarray(record['witness_relative_positions'], np.int64)
        record.update(placement=placement, projected_array_sha256=array_sha(value), witness_projected_coordinates=value[selected].tolist())
        records.append(record)
        write(root/'progress.json', dict(status='streamed_local64_projection', utc=now(), complete=len(records), total=64))

    for window in range(64):
        guard(); lease.check()
        if len(pending) >= 2: collect()
        ids = a.array(parents, f'w{window:02d}-ids.i32.npy', pr)
        positions = np.flatnonzero(route[OLD:NREF] == window).astype(np.int32)+OLD
        part = oldsource/f'w{window:02d}'; os = a.receipt(part)
        oldpositions = a.array(part, 'assigned-positions.i32.npy', os)
        oldnn = a.array(part, 'nearest.i32.npy', os, mmap=True)[:4]
        oldcos = a.array(part, 'support-cosine.f64.npy', os, mmap=True)[:4]
        fixed = a.array(maps, f'w{window:02d}-raw.f32.npy', mr)
        start = time.monotonic()
        if len(positions):
            padded = positions if len(positions) >= 16 else np.resize(positions, 16)
            nn, cos, check = support_neighbors(train[ids], extra[padded-OLD], lease, root)
            nn, cos = nn[:len(positions)], cos[:len(positions)]
            check['repeated_inputs_for_small_batch'] = len(padded)-len(positions)
        else:
            nn, cos, check = np.empty((0, 30), np.int32), np.empty((0, 30), np.float64), {'no_assigned_inputs': True}
        elapsed = time.monotonic()-start; source_seconds += elapsed
        chosen = np.unique(np.linspace(0, len(positions)-1, min(8, len(positions))).astype(int)) if len(positions) else np.empty(0, np.int32)
        record = dict(window=window, extra_references=len(positions), source_seconds=elapsed,
                      ids_sha256=sha(parents/f'w{window:02d}-ids.i32.npy'), positions_array_sha256=array_sha(positions),
                      nearest_array_sha256=array_sha(nn), cosine_array_sha256=array_sha(cos),
                      source_qualification=check, witness_relative_positions=chosen.tolist(),
                      witness_global_positions=positions[chosen].tolist(), witness_nearest=nn[chosen].tolist(),
                      witness_cosine=cos[chosen].tolist(), transient_neighbor_bytes=nn.nbytes+cos.nbytes,
                      source_arrays_persisted=False)
        future = pool.submit(placement_job, fixed, nn, cos, oldnn, oldcos, original[oldpositions[:len(oldnn)]])
        pending.append((future, positions, record))
    while pending: collect()
    assert np.all(seen == 1) and len(records) == 64 and np.isfinite(points).all()
    np.testing.assert_array_equal(points[:OLD], original[:OLD]); np.testing.assert_array_equal(points[NREF:], original[OLD:])
    np.save(root/'per-view64-raw.f32.npy', points); np.save(root/'route64.u8.npy', route)
    records.sort(key=lambda x:x['window'])
    write(root/'window-receipts.json', records)
    record = dict(status='complete', utc=now(), name=name, dimension=dimension, seconds=time.monotonic()-tick,
                  references=NREF, queries=Q, extra_references=NREF-OLD, source_seconds=source_seconds,
                  sum_placement_call_seconds=sum(r['placement']['seconds'] for r in records),
                  old_prefix_and_query_coordinates_and_routes_bitexact=True,
                  main_evaluation_receipt_sha256=sha(old/'complete.json'), source_arrays_persisted=False,
                  maximum_inflight_windows=2, projection_worker_python=UPY, quality_scored=False, new_fits=0,
                  bindings=a.bindings, files={p.name:sha(p) for p in root.iterdir() if p.suffix=='.npy' or p.name=='window-receipts.json'},
                  scope='Fixed original fits, queries and prefix coordinates. GPU source search streams30neighbors through at most two CPU placement jobs; only8 source/placement witnesses per window and full-array digests are retained. Original source gate plus independent audit witnesses qualify search, not exhaustive certification of every source row.')
    write(root/'complete.json', record); bytes_guard()
    return dict(name=name, dimension=dimension, seconds=record['seconds'], receipt_sha256=sha(root/'complete.json'))


def flat_case(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        tick = time.monotonic(); a = Inputs(); key = f'{name}-{dimension}d'; root = Path(output)/key; root.mkdir()
        maps = H/'depth-resolution-flat-v1'/key; mr = a.receipt(maps)
        old = H/'depth-resolution-evaluation-v1'/key; er = a.receipt(old)
        source = H/'wide-source-v2'/name; sr = a.receipt(source)
        fixed = a.array(maps, 'flat563.f32.npy', mr)
        original = a.array(old, 'flat563-projected.f32.npy', er)
        nn = a.array(source, 'large-nearest.i32.npy', sr, mmap=True)
        cos = a.array(source, 'large-cosine.f64.npy', sr, mmap=True)
        chosen, expected, check = placement_check(fixed, nn[OLD:NREF], cos[OLD:NREF])
        mixedids = np.r_[np.arange(4), NREF+np.arange(4), OLD+np.arange(4)]
        mixed = qualify_placement(fixed, nn[mixedids], cos[mixedids], np.r_[original[:4], original[OLD:OLD+4]], 8)
        points = np.empty((NREF+Q, dimension), np.float32); points[:OLD], points[NREF:] = original[:OLD], original[OLD:]
        def progress(done, total):write(root/'progress.json', dict(status='flat563_extra_projection', utc=now(), complete=done, total=total))
        start = time.monotonic(); points[OLD:NREF] = project(fixed, nn[OLD:NREF], cos[OLD:NREF], batch=256, parallel=True, progress=progress)
        seconds = time.monotonic()-start; np.testing.assert_array_equal(points[OLD+chosen], expected)
        np.testing.assert_array_equal(points[:OLD], original[:OLD]); np.testing.assert_array_equal(points[NREF:], original[OLD:])
        np.save(root/'flat563-projected.f32.npy', points)
        record = dict(status='complete', utc=now(), name=name, dimension=dimension, seconds=time.monotonic()-tick,
                      references=NREF, queries=Q, extra_references=NREF-OLD, projection_seconds=seconds,
                      placement_canary=check, mixed_placement=mixed, production_witnesses_bitexact=True,
                      old_prefix_and_query_coordinates_bitexact=True, main_evaluation_receipt_sha256=sha(old/'complete.json'),
                      bindings=a.bindings, files={'flat563-projected.f32.npy':sha(root/'flat563-projected.f32.npy')},
                      new_fits=0, new_searches=0, quality_scored=False)
        write(root/'complete.json', record); bytes_guard()
        return dict(name=name, dimension=dimension, seconds=record['seconds'], receipt_sha256=sha(root/'complete.json'))


def run(mode):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); write(out/'intent.json', intent)
    for stage in ['depth-resolution-evaluation-v1', 'depth-resolution-maps-v1', 'depth-resolution-flat-v1', 'wide-source-v2', 'hierarchy-wide-extension-evaluation-v2']:
        completed(a, stage)
    write(out/'space-admission.json', bytes_guard(admission=True))
    cases = [(n,d) for n in intent['panels'] for d in intent['dimensions']]
    if mode == 'local':
        import torch
        from gpu import Lease
        torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        for variable in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[variable]='2'
        mp.set_executable(UPY)
        with Lease('hierarchy-transfer-depth-wide-stream') as lease, ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
            torch.cuda.set_per_process_memory_fraction(.8)
            records=[local_case(*cases[0],out,pool,lease)]
            gate=timing_gate(records[0]['seconds'],sum(d/2 for _,d in cases[1:]),1,5400)
            write(out/'first-case-timing.json',dict(status='passed',utc=now(),**gate,case_parallelism='Two CPU placement workers already included in each measured case.'))
            for n,d in cases[1:]:
                records.append(local_case(n,d,out,pool,lease));write(out/'progress.json',dict(status='wide_local_placement',utc=now(),complete=len(records),total=8))
    else:
        records=[flat_case(*cases[0],str(out))]
        gate=timing_gate(records[0]['seconds'],sum(d/2 for _,d in cases[1:]),2,5400)
        write(out/'first-case-timing.json',dict(status='passed',utc=now(),**gate))
        with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(flat_case,n,d,str(out)) for n,d in cases[1:]]
            for future in as_completed(futures):
                records.append(future.result());write(out/'progress.json',dict(status='wide_flat_placement',utc=now(),complete=len(records),total=8))
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,mode=mode,cases=records,
                                  stage_bindings=a.bindings,first_case_timing_gate=gate,artifact_bytes=bytes_guard(),
                                  new_fits=0,fresh_query_access=False,quality_scored=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['local','flat'],required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=2):run(args.mode)
