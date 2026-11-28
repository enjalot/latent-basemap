"""Nested partitions and matched-work maps; source/fit phases score no quality."""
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
from layout import partition, fit, graph_from_neighbors, similarity
from scaled_math import timing_gate, route_majority
from scaled_local_maps import fit_window
from support_dose_factorial_math import exclusion_check
from depth_resolution_math import PREFIX, PART16, N, Q, PANELS, Inputs, nested_route, bytes_guard, qualify


def parent_case(name, dimension, out):
    tick = time.monotonic(); a = Inputs(); key = f'{name}-{dimension}d'
    old = H/'backbone-hierarchy-parents-v1'/key
    pr = a.receipt(old); points = a.array(old, 'parent263.f32.npy', pr)
    oldwindows = old/PART16; wr = a.receipt(oldwindows)
    owner16, replay = partition(points, children=16)
    np.testing.assert_array_equal(owner16, a.array(oldwindows, 'owner.i16.npy', wr))
    for w, piece in enumerate(replay):
        for kind in ['core', 'ids']:
            np.testing.assert_array_equal(piece[kind], a.array(oldwindows, f'window{w:02d}-{kind}.i32.npy', wr))
    owner64, windows = partition(points, children=64)
    np.testing.assert_array_equal(owner64//4, owner16)
    root = out/key; root.mkdir(); np.save(root/'owner64.i16.npy', owner64)
    seen = np.zeros(N, np.uint8)
    for w, piece in enumerate(windows):
        assert len(piece['core']) == 4096 and len(piece['ids']) == 6144
        np.testing.assert_array_equal(piece['ids'][:4096], piece['core'])
        seen[piece['core']] += 1
        for kind in ['core', 'ids']: np.save(root/f'w{w:02d}-{kind}.i32.npy', piece[kind])
    assert np.all(seen == 1)
    record = dict(status='complete', utc=now(), name=name, dimension=dimension,
                  seconds=time.monotonic()-tick, training_rows=N, windows=64,
                  core_rows=4096, halo_rows=2048, source_parent_receipt_sha256=sha(old/'complete.json'),
                  parent_coordinates_sha256=sha(old/'parent263.f32.npy'), original16_partition_bitexact=True,
                  all64_cores_nested_in16=True, exclusions=exclusion_check(name), bindings=a.bindings,
                  files={p.name:sha(p) for p in root.glob('*.npy')}, no_new_parent_fit=True, quality_scored=False)
    write(root/'complete.json', record); return record


def source_case(name, dimension, out):
    import torch
    from profiles import nearest
    from source_search import support_neighbors
    from gpu import Lease
    tick = time.monotonic(); a = Inputs(); key = f'{name}-{dimension}d'; root = out/key; root.mkdir()
    parent = H/(PREFIX+'parents-v1')/key; pr = a.receipt(parent)
    training = H/'training-panels-v1'/name; tr = a.receipt(training)
    roles = H/'evaluation-panels-v1'/name; rr = a.receipt(roles)
    support = a.array(training, 'vectors.f32.npy', tr, mmap=True)
    vectors = np.concatenate([a.array(roles, 'reference-vectors.f32.npy', rr), a.array(roles, 'query-vectors.f32.npy', rr)])
    assert len(support) == N and len(vectors) == N+Q
    globalroot = H/'large-source-search-v1'/name; gr = a.receipt(globalroot)
    assert gr['role_receipt_sha256'] == sha(roles/'complete.json')
    assert gr['training_receipt_sha256'] == sha(training/'complete.json')
    nn = a.array(globalroot, 'nearest-support.i32.npy', gr)
    old = H/'backbone-hierarchy-source-v1'/key/PART16; oldr = a.receipt(old)
    route16 = a.array(old, 'route.u8.npy', oldr)
    owner64 = a.array(parent, 'owner64.i16.npy', pr)
    expected16, _ = route_majority(owner64//4, nn)
    np.testing.assert_array_equal(expected16, route16)
    route64, counts = nested_route(owner64, nn, route16)
    for f, x in [('route64.u8.npy', route64), ('child-votes.i16.npy', counts.astype(np.int16))]:np.save(root/f, x)
    windows = []
    with Lease('hierarchy-transfer-depth-resolution-source') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for window in range(64):
            lease.check(); start = time.monotonic(); part = root/f'w{window:02d}'; part.mkdir()
            ids = a.array(parent, f'w{window:02d}-ids.i32.npy', pr); local = support[ids]
            graph_nn, graph_cos, graph_check = nearest(local, 30, lease, part)
            positions = np.flatnonzero(route64 == window).astype(np.int32)
            if len(positions):
                padded = positions if len(positions) >= 16 else np.resize(positions, 16)
                pn, pc, placement_check = support_neighbors(local, vectors[padded], lease, part)
                pn, pc = pn[:len(positions)], pc[:len(positions)]
                placement_check['repeated_inputs_for_small_batch'] = len(padded)-len(positions)
            else:
                pn, pc = np.empty((0,30),np.int32), np.empty((0,30),np.float64)
                placement_check = {'no_assigned_inputs': True}
            for f, x in [('neighbors.i32.npy', graph_nn), ('cosine.f64.npy', graph_cos),
                         ('assigned-positions.i32.npy', positions), ('nearest.i32.npy', pn), ('support-cosine.f64.npy', pc)]:np.save(part/f,x)
            record = dict(status='complete', utc=now(), window=window, training_rows=len(ids),
                          references=int(np.sum(positions<N)), queries=int(np.sum(positions>=N)),
                          graph_qualification=graph_check, placement_qualification=placement_check,
                          window_ids_sha256=sha(parent/f'w{window:02d}-ids.i32.npy'),
                          seconds=time.monotonic()-start, files={p.name:sha(p) for p in part.glob('*.npy')})
            write(part/'complete.json', record); windows.append(record)
            write(out/'progress.json', dict(status='depth64_source', utc=now(), case=key, window_complete=window+1, total=64))
    result = dict(status='complete', utc=now(), name=name, dimension=dimension, seconds=time.monotonic()-tick,
                  windows=windows, parent_receipt_sha256=sha(parent/'complete.json'),
                  training_receipt_sha256=sha(training/'complete.json'), role_receipt_sha256=sha(roles/'complete.json'),
                  original_global_source_receipt_sha256=sha(globalroot/'complete.json'),
                  original16_source_receipt_sha256=sha(old/'complete.json'),
                  files={p.name:sha(p) for p in root.glob('*.npy')}, bindings=a.bindings,
                  nested_routes_preserve_original16_assignment=True, quality_scored=False)
    write(root/'complete.json', result); bytes_guard(); return result


def fit_case(name, dimension, output, mode):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        tick = time.monotonic(); guard()
        assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
        a=Inputs(); key=f'{name}-{dimension}d'; root=Path(output)/key; root.mkdir()
        old=H/'large-maps-v1'/key; oldr=a.receipt(old)
        if mode=='flat':
            initial=a.array(old,'initial.f32.npy',oldr); profile=H/'scale-profiles-v1'/name; prof=a.receipt(profile)
            assert oldr['profile_receipt_sha256']==sha(profile/'complete.json')
            nn=a.array(profile,'neighbors.i32.npy',prof); cos=a.array(profile,'cosine.f64.npy',prof)
            seed=202610181520+dimension; graph,_,_=graph_from_neighbors(nn,cos,seed)
            assert oldr['fits']['flat263long']['requested_seed']==seed
            points, fr=fit(initial,graph,563,seed); np.save(root/'flat563.f32.npy',points)
            result=dict(fit=fr, row_epochs=563*N, fits=1, initial_sha256=sha(old/'initial.f32.npy'))
        else:
            parent=H/(PREFIX+'parents-v1')/key; pr=a.receipt(parent)
            source=H/(PREFIX+'source-v1')/key; sr=a.receipt(source)
            assert sr['parent_receipt_sha256']==sha(parent/'complete.json')
            points=a.array(old,'flat263-long.f32.npy',oldr)
            assert sha(old/'flat263-long.f32.npy')==pr['parent_coordinates_sha256']
            stitched=np.empty((N,dimension),np.float64);seen=np.zeros(N,np.uint8); records=[]
            for window in range(64):
                guard(); ids=a.array(parent,f'w{window:02d}-ids.i32.npy',pr);core=a.array(parent,f'w{window:02d}-core.i32.npy',pr)
                part=source/f'w{window:02d}';wr=a.receipt(part);assert wr==sr['windows'][window]
                assert wr['window_ids_sha256']==sha(parent/f'w{window:02d}-ids.i32.npy')
                nn=a.array(part,'neighbors.i32.npy',wr);cos=a.array(part,'cosine.f64.npy',wr)
                raw, fr, aligned, transform=fit_window(points,ids,nn,cos,dimension,window,100)
                np.save(root/f'w{window:02d}-raw.f32.npy',raw)
                np.save(root/f'w{window:02d}-aligned.f64.npy',aligned)
                stitched[core]=aligned[:len(core)];seen[core]+=1
                records.append(dict(window=window, fit=fr, alignment=transform,core_rows=len(core),
                                    graph_receipt_sha256=sha(part/'complete.json')))
                write(root/'progress.json',dict(status='depth64_local_fit',utc=now(),window_complete=window+1,total=64))
            assert np.all(seen==1);np.save(root/'stitched.f64.npy',stitched)
            assert sum(r['fit']['row_epochs'] for r in records)==150*N
            result=dict(windows=records,local_row_epochs=150*N,total_parent_plus_local_row_epochs=413*N,
                        local_fit_calls=64,parent_receipt_sha256=sha(parent/'complete.json'),source_receipt_sha256=sha(source/'complete.json'))
        result.update(status='complete',utc=now(),name=name,dimension=dimension,mode=mode,
                      seconds=time.monotonic()-tick,exclusions=exclusion_check(name),bindings=a.bindings,
                      files={p.name:sha(p) for p in root.glob('*.npy')},heldout_used_for_fit=False,quality_scored=False)
        write(root/'complete.json',result);bytes_guard();return result


def run(mode):
    out=Path(os.environ['TRANSFER_OUT']);tick=time.monotonic()
    intent=read(H/(PREFIX+'intent-v1.json'));write(out/'intent.json',intent)
    for p,digest in intent['unchanged_kernel_bindings'].items():assert sha(p)==digest,p
    write(out/'math-qualification.json',qualify())
    cases=[(name,d) for name in intent['panels'] for d in intent['dimensions']];records=[];gate=None
    if mode=='parents':
        for name,d in cases:records.append(parent_case(name,d,out));bytes_guard()
    elif mode=='source':
        import torch
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        for name,d in cases:
            records.append(source_case(name,d,out))
            if len(records)==1:
                widths={n:read(H/'scale-profiles-v1'/n/'complete.json')['dimension'] for n in intent['panels']}
                gate=timing_gate(records[0]['seconds'],sum(widths[n]/widths[name] for n,_ in cases[1:]),1,5400)
                write(out/'first-case-timing.json',dict(status='passed',utc=now(),**gate))
    else:
        records=[fit_case(*cases[0],str(out),mode)]
        gate=timing_gate(records[0]['seconds'],sum(d/2 for _,d in cases[1:]),2,5400)
        write(out/'first-case-timing.json',dict(status='passed',utc=now(),**gate))
        with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(fit_case,n,d,str(out),mode) for n,d in cases[1:]]
            for future in as_completed(futures):
                records.append(future.result())
                write(out/'progress.json',dict(status='depth_'+mode,utc=now(),complete=len(records),total=len(cases)))
    write(out/'summary.json',dict(status='complete',utc=now(),mode=mode,seconds=time.monotonic()-tick,
        cases=[dict(name=r['name'],dimension=r['dimension'],seconds=r['seconds'],receipt_sha256=sha(out/f"{r['name']}-{r['dimension']}d"/'complete.json')) for r in records],
        first_case_timing_gate=gate,artifact_bytes=bytes_guard(),fresh_query_vectors_or_quality_read=False,quality_scored=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['parents','source','maps','flat'],required=True)
    with threadpool_limits(limits=2):run(p.parse_args().mode)
