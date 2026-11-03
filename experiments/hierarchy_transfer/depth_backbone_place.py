"""Stream qualified local graph/search arrays into bounded fit/placement workers."""
import argparse
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from depth_backbone_math import PREFIX, UPY, N, NREF, Q, PANELS, Inputs, original_inputs, nested_routes, bytes_guard
from depth_backbone_math import compact_write as write
from depth_wide_math import completed
from scaled_math import placement_check, timing_gate
from scaled_local_maps import fit_window
from layout import partition
from projection import project


def fit_place_job(parent_window, graph_nn, graph_cos, nearest, cosine, dimension, window):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
        raw,fit_record,aligned,transform=fit_window(parent_window,np.arange(len(parent_window)),graph_nn,graph_cos,dimension,window,100)
        if len(nearest):
            chosen,expected,check=placement_check(raw,nearest,cosine)
            tick=time.monotonic();points=project(raw,nearest,cosine,batch=256,parallel=True);seconds=time.monotonic()-tick
            np.testing.assert_array_equal(points[chosen],expected)
        else:
            points=np.empty((0,dimension),np.float32);seconds=0.;check=dict(empty=True)
        return raw,points,dict(fit=fit_record,alignment=transform,placement_seconds=seconds,placement_canary=check,
                               worker_environment=dict(executable=sys.executable,numpy=np.__version__,numba=numba.__version__),
                               production_witnesses_bitexact=True,raw_fit_array_sha256=array_sha(raw),projected_array_sha256=array_sha(points))


def main_case(name,dimension,out,pool,lease):
    from profiles import nearest
    from source_search import support_neighbors
    tick=time.monotonic();a=Inputs();key=f'{name}-{dimension}d';root=out/key;root.mkdir()
    data=original_inputs(a,name,dimension);parent=data['parent'];owner,windows=partition(parent,children=64)
    ancestor,_=partition(parent,children=16);np.testing.assert_array_equal(owner//4,ancestor)
    route,votes=nested_routes(owner,data['global_neighbors'])
    for filename,values in [('owner64.i16.npy',owner),('route64.u8.npy',route),('query-child-votes.i16.npy',votes[N:].astype(np.int16))]:np.save(root/filename,values)
    vectors=np.r_[data['references'],data['queries']];points=np.empty((N+Q,dimension),np.float32)
    aligned_queries=np.empty((Q,dimension),np.float64);seen=np.zeros(N+Q,np.uint8);core_seen=np.zeros(N,np.uint8)
    pending=deque();records=[]

    def collect():
        future,positions,record=pending.popleft();raw,projected,fit=future.result();window=record['window']
        np.save(root/f'w{window:02d}-raw.f32.npy',raw);points[positions]=projected;seen[positions]+=1
        mask=positions>=N;t=fit['alignment']
        aligned_queries[positions[mask]-N]=t['scale']*projected[mask].astype(np.float64)@np.asarray(t['rotation'])+np.asarray(t['offset'])
        selected=np.asarray(record['placement_witness_relative_positions'],np.int64)
        record.update(fit_and_placement=fit,placement_witness_coordinates=projected[selected].tolist())
        records.append(record);write(root/'progress.json',dict(status='strong_backbone_fit_and_place',utc=now(),complete=len(records),total=64))

    for window,piece in enumerate(windows):
        guard();lease.check();assert time.time()<read(H/'contract.json')['fit_cutoff_timestamp']
        if len(pending)>=2:collect()
        core,ids=piece['core'],piece['ids'];assert len(core)==4096 and len(ids)==len(np.unique(ids))==6144
        assert np.all(owner[core]==window);core_seen[core]+=1
        np.save(root/f'w{window:02d}-core.i32.npy',core);np.save(root/f'w{window:02d}-ids.i32.npy',ids)
        local=data['train'][ids];start=time.monotonic()
        graph_nn,graph_cos,graph_check=nearest(local,30,lease,root)
        assert graph_check['max_cosine_discrepancy']<=1e-12
        graph_seconds=time.monotonic()-start;positions=np.flatnonzero(route==window).astype(np.int32)
        start=time.monotonic()
        if len(positions):
            padded=positions if len(positions)>=16 else np.resize(positions,16)
            nn,cos,search_check=support_neighbors(local,vectors[padded],lease,root)
            nn,cos=nn[:len(positions)],cos[:len(positions)];assert search_check['max_score_error']<=1e-12
            search_check['repeated_inputs_for_small_batch']=len(padded)-len(positions)
        else:nn,cos,search_check=np.empty((0,30),np.int32),np.empty((0,30),np.float64),dict(empty=True)
        placement_source_seconds=time.monotonic()-start
        chosen_graph=np.unique(np.linspace(0,len(ids)-1,8).astype(int))
        chosen=np.unique(np.linspace(0,len(positions)-1,min(8,len(positions))).astype(int)) if len(positions) else np.empty(0,np.int32)
        if window==0:
            np.save(root/'w00-graph-neighbors.i32.npy',graph_nn);np.save(root/'w00-graph-cosine.f64.npy',graph_cos)
        record=dict(window=window,core_rows=len(core),training_rows=len(ids),assigned_rows=len(positions),
                    graph_source_seconds=graph_seconds,placement_source_seconds=placement_source_seconds,
                    graph_source_qualification=graph_check,placement_source_qualification=search_check,
                    core_array_sha256=array_sha(core),ids_array_sha256=array_sha(ids),assigned_positions_array_sha256=array_sha(positions),
                    graph_neighbors_array_sha256=array_sha(graph_nn),graph_cosine_array_sha256=array_sha(graph_cos),
                    placement_neighbors_array_sha256=array_sha(nn),placement_cosine_array_sha256=array_sha(cos),
                    graph_witness_local_rows=chosen_graph.tolist(),graph_witness_nearest=graph_nn[chosen_graph].tolist(),graph_witness_cosine=graph_cos[chosen_graph].tolist(),
                    placement_witness_relative_positions=chosen.tolist(),placement_witness_global_positions=positions[chosen].tolist(),
                    placement_witness_nearest=nn[chosen].tolist(),placement_witness_cosine=cos[chosen].tolist(),
                    full_graph_source_arrays_persisted=window==0,full_placement_source_arrays_persisted=False)
        future=pool.submit(fit_place_job,parent[ids],graph_nn,graph_cos,nn,cos,dimension,window)
        pending.append((future,positions,record))
    while pending:collect()
    assert np.all(seen==1) and np.all(core_seen==1) and len(records)==64
    assert np.isfinite(points).all() and np.isfinite(aligned_queries).all()
    records.sort(key=lambda r:r['window']);assert sum(r['fit_and_placement']['fit']['row_epochs'] for r in records)==150*N
    np.save(root/'per-view64-raw.f32.npy',points);np.save(root/'aligned-query64.f64.npy',aligned_queries)
    write(root/'window-receipts.json',records)
    record=dict(status='complete',utc=now(),name=name,dimension=dimension,seconds=time.monotonic()-tick,
                parent_fit=data['parent_fit'],parent_receipt_sha256=data['parent_receipt_sha256'],training_rows=N,references=N,queries=Q,
                local_row_epochs=150*N,total_recipe_row_epochs=563*N,total_recipe_fit_calls=65,
                sum_local_fit_seconds=sum(r['fit_and_placement']['fit']['seconds'] for r in records),
                sum_placement_seconds=sum(r['fit_and_placement']['placement_seconds'] for r in records),
                graph_source_seconds=sum(r['graph_source_seconds'] for r in records),placement_source_seconds=sum(r['placement_source_seconds'] for r in records),
                maximum_inflight_windows=2,source_graph_neighbors=30,fuzzy_graph_neighbors_including_self=15,
                inherited_parent_fit_counted_once=True,new_parent_fits=0,new_local_fits=64,quality_scored=False,fresh_query_access=False,
                bindings=a.bindings,files={p.name:sha(p) for p in root.iterdir() if p.name.endswith('.npy') or p.name=='window-receipts.json'},
                scope='New413parent partitions, routes, initialization and local maps. All64source gates; sampled independent witnesses, not exhaustive source certification. Full graphNN kept for window0fit replay. Other source arrays transient.')
    write(root/'complete.json',record);bytes_guard()
    return dict(name=name,dimension=dimension,seconds=record['seconds'],receipt_sha256=sha(root/'complete.json'))


def wide_case(name,dimension,out,pool,lease):
    from source_search import support_neighbors
    from depth_wide_place import placement_job
    tick=time.monotonic();a=Inputs();key=f'{name}-{dimension}d';root=out/key;root.mkdir()
    mainroot=H/(PREFIX+'main-placement-v1')/key;main=a.receipt(mainroot)
    owner=a.array(mainroot,'owner64.i16.npy',main);original_route=a.array(mainroot,'route64.u8.npy',main)
    original_points=a.array(mainroot,'per-view64-raw.f32.npy',main)
    main_windows=read(mainroot/'window-receipts.json');a.bind(mainroot/'window-receipts.json',main['files']['window-receipts.json'])
    source=H/'wide-source-v2'/name;sr=a.receipt(source)
    global_nn=a.array(source,'large-nearest.i32.npy',sr,mmap=True);route,_=nested_routes(owner,global_nn)
    np.testing.assert_array_equal(route[:N],original_route[:N]);np.testing.assert_array_equal(route[NREF:],original_route[N:])
    train=a.array(H/'training-panels-v1'/name,'vectors.f32.npy',mmap=True)
    roles=H/'wide-roles-v2'/name;rr=a.receipt(roles);extra=a.array(roles,'extra-vectors.f32.npy',rr,mmap=True)
    assert sr['extra_role_receipt_sha256']==a.bind(roles/'complete.json')
    assert sr['training_receipt_sha256']==a.bind(H/'training-panels-v1'/name/'complete.json')
    points=np.empty((NREF-N,dimension),np.float32);seen=np.zeros(NREF-N,np.uint8);pending=deque();records=[]

    def collect():
        future,positions,record=pending.popleft();values,placement=future.result();points[positions-N]=values;seen[positions-N]+=1
        selected=np.asarray(record['witness_relative_positions'],np.int64)
        record.update(placement=placement,projected_array_sha256=array_sha(values),witness_projected_coordinates=values[selected].tolist())
        records.append(record);write(root/'progress.json',dict(status='strong_backbone_wide_placement',utc=now(),complete=len(records),total=64))

    for window in range(64):
        guard();lease.check()
        if len(pending)>=2:collect()
        ids=a.array(mainroot,f'w{window:02d}-ids.i32.npy',main);raw=a.array(mainroot,f'w{window:02d}-raw.f32.npy',main)
        positions=np.flatnonzero(route[N:NREF]==window).astype(np.int32)+N;old=main_windows[window]
        start=time.monotonic()
        if len(positions):
            padded=positions if len(positions)>=16 else np.resize(positions,16)
            nn,cos,check=support_neighbors(train[ids],extra[padded-N],lease,root)
            nn,cos=nn[:len(positions)],cos[:len(positions)];assert check['max_score_error']<=1e-12
            check['repeated_inputs_for_small_batch']=len(padded)-len(positions)
        else:nn,cos,check=np.empty((0,30),np.int32),np.empty((0,30),np.float64),dict(empty=True)
        source_seconds=time.monotonic()-start
        chosen=np.unique(np.linspace(0,len(positions)-1,min(8,len(positions))).astype(int)) if len(positions) else np.empty(0,np.int32)
        old_nn=np.asarray(old['placement_witness_nearest'],np.int32).reshape(-1,30)[:4]
        old_cos=np.asarray(old['placement_witness_cosine'],np.float64).reshape(-1,30)[:4]
        old_coordinates=np.asarray(old['placement_witness_coordinates'],np.float32).reshape(-1,dimension)[:4]
        record=dict(window=window,extra_references=len(positions),source_seconds=source_seconds,source_qualification=check,
                    ids_sha256=a.bind(mainroot/f'w{window:02d}-ids.i32.npy'),positions_array_sha256=array_sha(positions),
                    nearest_array_sha256=array_sha(nn),cosine_array_sha256=array_sha(cos),witness_relative_positions=chosen.tolist(),
                    witness_global_positions=positions[chosen].tolist(),witness_nearest=nn[chosen].tolist(),witness_cosine=cos[chosen].tolist(),source_arrays_persisted=False)
        pending.append((pool.submit(placement_job,raw,nn,cos,old_nn,old_cos,old_coordinates),positions,record))
    while pending:collect()
    assert np.all(seen==1) and np.isfinite(points).all();records.sort(key=lambda r:r['window'])
    np.save(root/'extra-per-view64-raw.f32.npy',points);np.save(root/'extra-route64.u8.npy',route[N:NREF]);write(root/'window-receipts.json',records)
    record=dict(status='complete',utc=now(),name=name,dimension=dimension,seconds=time.monotonic()-tick,references=NREF,queries=Q,
                original_prefix_and_queries_reused_from_main=True,new_fits=0,quality_scored=False,fresh_query_access=False,
                main_receipt_sha256=a.bind(mainroot/'complete.json'),maximum_inflight_windows=2,
                source_seconds=sum(r['source_seconds'] for r in records),sum_placement_seconds=sum(r['placement']['seconds'] for r in records),
                bindings=a.bindings,files={p.name:sha(p) for p in root.iterdir() if p.name.endswith('.npy') or p.name=='window-receipts.json'})
    write(root/'complete.json',record);bytes_guard()
    return dict(name=name,dimension=dimension,seconds=record['seconds'],receipt_sha256=sha(root/'complete.json'))


def run(mode):
    import torch
    from gpu import Lease
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Inputs();intent=read(H/(PREFIX+'intent-v1.json'))
    if mode=='main':
        from datetime import datetime
        assert time.time()<datetime.fromisoformat(intent['admission']['latest_admission_utc'].replace('Z','+00:00')).timestamp(), 'Stronger-backbone latest admission time passed'
    write(out/'intent.json',intent);write(out/'space-admission.json',bytes_guard(admission=True))
    if mode=='wide':completed(a,PREFIX+'main-placement-v1')
    for variable in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[variable]='2'
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;mp.set_executable(UPY)
    cases=[(n,d) for n in PANELS for d in [2,3]];records=[]
    with Lease('hierarchy-transfer-depth-backbone-'+mode) as lease, ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name,dimension in cases:
            records.append((main_case if mode=='main' else wide_case)(name,dimension,out,pool,lease))
            if len(records)==1:
                gate=timing_gate(records[0]['seconds'],sum(d/2 for _,d in cases[1:]),1,7200 if mode=='main' else 2700)
                if mode=='main':assert time.time()+gate['estimated_remaining_seconds']+60<read(H/'contract.json')['fit_cutoff_timestamp']
                write(out/'first-case-timing.json',dict(status='passed',utc=now(),**gate))
            write(out/'progress.json',dict(status='strong_backbone_'+mode,utc=now(),complete=len(records),total=8))
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,mode=mode,cases=records,
                                  stage_bindings=a.bindings,artifact_bytes=bytes_guard(),quality_scored=False,fresh_query_access=False,
                                  new_parent_fits=0,new_local_fits=512 if mode=='main' else 0,
                                  scope='Execute frozen stronger-backbone design on original exposed query families. Complete fit ancestry and costs; no fresh confirmation or production promotion.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['main','wide'],required=True)
    with threadpool_limits(limits=2):run(parser.parse_args().mode)
