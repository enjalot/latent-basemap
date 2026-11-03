"""Qualified2D graph remainder, queued after the current MONET GPU probe."""
from dataclasses import asdict
import gc
import os
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked
from hierarchy_gpu import Lease
import openalex_4m_window_graphs as base

OUT = H / 'openalex-4m-window-graphs-full2d-v1'
PILOT = H / 'openalex-4m-window-graphs-pilot-v1'
base.OUT = OUT


def run():
    tick=time.monotonic();plan=read(H/'openalex-4m-graphs-full2d-intent-v1.json');write(OUT/'contract.json',plan)
    for path,digest in plan['input_sha256'].items():base.check();checked(path,digest)
    decision=read(H/'openalex-4m-window-pilot-v1/summary.json')['dimensions']
    assert decision['2']['training_only_gates']['hard']['admit_full_followup']
    assert not decision['2']['training_only_gates']['taper']['admit_full_followup']
    assert not any(r['admit_full_followup'] for r in decision['3']['training_only_gates'].values())
    records=[]
    for w in base.WINDOWS:
        old=PILOT/f'2d-w{w:03d}';record=read(old/'complete.json');assert record['graph_gate_passed']
        target=OUT/old.name;target.mkdir()
        for name,digest in record['files'].items():checked(old/name,digest);os.link(old/name,target/name)
        write(target/'complete.json',record);records.append(record)
    # This dependency allocates the shared device, not scientific evidence.
    predecessor=H/'monet-global-coverage-v1/terminal.json'
    while not predecessor.exists():
        base.check();write(OUT/'progress.json',{'status':'waiting_outside_GPU_leases','utc':now(),
            'predecessor_terminal':str(predecessor),'completed':8,'total':128,'pilot_graphs_reused':8})
        time.sleep(5)
    while True:
        base.check();lease=Lease('hierarchy-openalex-coherent4M-full2D-graphs')
        try:
            lease.__enter__();break
        except (BlockingIOError,RuntimeError) as error:
            write(OUT/'progress.json',{'status':'waiting_for_GPU_owner','utc':now(),'reason':str(error)});time.sleep(5)
        except AssertionError as error:
            if str(error)!='Unclaimed compute process on GPU':raise
            write(OUT/'progress.json',{'status':'waiting_for_GPU_process','utc':now()});time.sleep(5)
    try:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats=rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit=rmm.mr.LimitingResourceAdaptor(stats,8000000000);rmm.mr.set_current_device_resource(limit)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        vectors=np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')
        native=np.load(C/'support4m-projection-v1/native-2d.f32.npy')
        centers=np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
        gpu_start=time.monotonic()
        for w in range(128):
            if w in base.WINDOWS:continue
            record=base.build(2,w,vectors,native,centers,lease,cp,cagra);records.append(record)
            assert record['graph_gate_passed'],'Fixed local graph qualification failed;no downstream fit admission for that window'
            write(OUT/'progress.json',{'status':'building_coherent4M_full2D_graphs','utc':now(),
                'completed':len(records),'total':128,'pilot_graphs_reused':8,'GPU_stage_seconds':time.monotonic()-gpu_start})
        counts=asdict(stats.allocation_counts);gpu_seconds=time.monotonic()-gpu_start;lease.check()
    except BaseException:
        lease.__exit__(*sys.exc_info());raise
    else:
        lease.__exit__(None,None,None)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
        'regions':sorted(records,key=lambda r:r['window']),'all_graphs_qualified':True,'pilot_graphs_reused':8,
        'new_graphs':120,'RMM_allocations':counts,'GPU_stage_seconds_including_CPU_audits':gpu_seconds,
        'sampled_whole_device_peak_bytes':lease.peak,'no_embedding_cache_written':True,
        'candidate_query_quality_computed':False,'final_test_queries_used':False})
    gc.collect()


if __name__=='__main__':
    with threadpool_limits(limits=4):run()
