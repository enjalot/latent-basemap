"""P4 production fresh-process and warm serving on exact saved releases."""
from pathlib import Path
import resource
import subprocess
import sys
import time
from .durable_common import bind,checked,read,write,PYTHON,MODULE


def child(spec_path,projection_id,destination,launch_monotonic):
    started=time.monotonic();spec=read(spec_path);dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    from .owner_p4_worker_v1 import environment
    np,torch,guard=environment(spec)
    torch.cuda.reset_peak_memory_stats()
    from .sources import Source
    from . import p4_model_assets_v2 as assets
    from .p1_model_assets_v2 import load_exact_state
    from .p1_pipeline_v1 import clamp_known_import_effects
    scientific=read(checked(spec['scientific']));projected=read(spec['projection_result'])['result'];saved_map=projected['projections'][projection_id]
    source=Source('monet');guard2,_=clamp_known_import_effects()
    try:
        if bind(source.role_path)!=scientific['source_identity']['roles']:raise ValueError('Scientific source role differs')
        role=source.role('dev',4096);loading=time.monotonic()
        parent,parent_record=assets.parent(scientific['parent'],expected_roles=scientific['source_identity']['roles'],device='cuda:0');guard3,_=clamp_known_import_effects()
        residual=None
        if saved_map['arm']!='parent':
            saved=torch.load(checked(saved_map['model']),map_location='cpu',weights_only=False)
            if saved['arm']!=saved_map['arm'] or saved['successful_updates']!=saved_map['checkpoint'] or saved['mode']!='production':raise ValueError('Different production inference state')
            residual=assets.construct(saved['arm'],saved['radius']);load_exact_state(residual,saved['model']);residual.to('cuda:0').eval().requires_grad_(False)
        point=assets.PointMap(parent,residual);torch.cuda.synchronize();load_seconds=time.monotonic()-loading
        expected=np.load(checked(saved_map['maps']['query']['coordinates']),allow_pickle=False)
        parent_expected=np.load(checked(projected['projections']['P4-project-parent-u650874']['maps']['query']['coordinates']),allow_pickle=False)
        first=time.monotonic();raw=np.ascontiguousarray(role[:32]);actual=point.project(raw,state=1)['coordinates'];torch.cuda.synchronize();first_seconds=time.monotonic()-first
        if not np.array_equal(actual.view(np.uint32),expected[:32].view(np.uint32)):raise ValueError('Fresh-process saved projection differs')
        first_checked=time.monotonic();cold_launch_seconds=first_checked-float(launch_monotonic)
        switches=[]
        for repeat in range(5):
            for state in (1,0,1):
                begun=time.monotonic();values=point.project(raw,state=state)['coordinates'];torch.cuda.synchronize();seconds=time.monotonic()-begun
                target=parent_expected if state==0 else expected
                if not np.array_equal(values.view(np.uint32),target[:32].view(np.uint32)):raise ValueError('Timed state-switch coordinate differs')
                switches.append(dict(repeat=repeat,state=state,rows=32,seconds=seconds))
        for state in (0,1):
            values=point.project(raw,state=state)['coordinates'];target=parent_expected if state==0 else expected
            if not np.array_equal(values.view(np.uint32),target[:32].view(np.uint32)):raise ValueError('Fresh-process state-switch coordinate differs')
        warm={}
        for n in (1,32,256,1024):
            records=[]
            for repeat in range(5):
                begun=time.monotonic();raw=np.ascontiguousarray(role[:n]);source_seconds=time.monotonic()-begun;t=time.monotonic()
                values=point.project(raw,state=1)['coordinates'];torch.cuda.synchronize();model_seconds=time.monotonic()-t
                if not np.array_equal(values.view(np.uint32),expected[:n].view(np.uint32)):raise ValueError('Warm serving differs from saved coordinates')
                records.append(dict(source_seconds=source_seconds,model_seconds=model_seconds,total_seconds=source_seconds+model_seconds))
            warm[str(n)]=dict(repeats=records,median_seconds=float(np.median([v['total_seconds'] for v in records])),minimum_seconds=min(v['total_seconds'] for v in records))
        write(dest/'result.json',dict(status='complete',arm=saved_map['arm'],checkpoint=saved_map['checkpoint'],model=saved_map['model'],parent=parent_record,
            cold_process_launch_to_first_checked_output_seconds=cold_launch_seconds,
            launch_monotonic=float(launch_monotonic),child_entry_monotonic=started,first_checked_monotonic=first_checked,
            timed_state_switches=switches,
            peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            load_seconds=load_seconds,first32_source_and_projection_seconds=first_seconds,fresh_process_to_first_checked_output_seconds=first-started+first_seconds,
            warm=warm,pointwise_checks=dict(fresh_reload=True,state1_0_1=True,saved_full_projection=True,requested_batch_sizes=[1,32,256,1024]),
            scope='Parent monotonic clock before subprocess creation through first32 checked outputs includes interpreter/import/source/parent/residual/CUDA setup. Five timed32-row 1-to-0-to-1 sequences, no camera transform. Actual numerical child host high-water RSS and CUDA allocator peaks for this fresh-serving roster, not historical fit peaks. Fresh interpreter per saved model, OS page cache uncontrolled; same source-to-output boundary and dev prefix for native parent and all six residual maps. No model/state selection.',elapsed_seconds=time.monotonic()-started))
    finally:source.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    maps=read(spec['projection_result'])['result']['projections'];results={};started=time.monotonic()
    for name in maps:
        destination=out/'retained'/name
        with (out/'retained'/(name+'.log')).open('w') as log:
            launch=time.monotonic()
            subprocess.run([PYTHON,'-B','-m',MODULE+'.owner_p4_serving_v3',path,name,str(destination),repr(launch)],stdout=log,stderr=subprocess.STDOUT,check=True)
        results[name]=bind(destination/'result.json');write(out/'progress.json',dict(completed=list(results),required=list(maps)))
    write(out/'result.json',dict(status='complete',result=dict(maps=results,elapsed_seconds=time.monotonic()-started,scientific_comparison_complete=False)))

if __name__=='__main__':
    if len(sys.argv)==2:main(sys.argv[1])
    else:child(*sys.argv[1:])
