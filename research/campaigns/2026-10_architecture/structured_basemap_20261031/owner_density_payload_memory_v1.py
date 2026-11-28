"""Full-population density index, reload, six-budget search and payload cost."""
from pathlib import Path
import gc
import pickle
import resource
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_assets_v1 import save_array
from .architecture_rank_v1 import _expanded_radius

def memory():
    status={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:', 'VmSize:')):
            key,value,unit=line.split();status[key[:-1]+'_bytes']=int(value)*1024
    status['ru_maxrss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return status



def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    started=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(spec['source_result'])['result'];projection=read(spec['projection_result'])['result'];profiles=read(checked(spec['profiles_result']))['result']['profiles']
        def array(b):return np.load(checked(b),allow_pickle=False)
        qi=array(source['query']['ids']);qf=array(source['query']['families']);qc=array(projection['query']['charts'])
        records={}
        for tier in (1000000,4000000):
            for arm in ('H3','H4'):
                name=f'{arm}-{tier}'
                if name != spec['case_only']:continue
                memory_records={'before_reference_load':memory()}
                folder=out/'retained'/name;folder.mkdir()
                t=time.monotonic();ri=array(source['reference']['ids'])[:tier];rf=array(source['reference']['families'])[:tier]
                rc=array(projection['reference']['charts'])[:tier];reference=array(projection['reference'][arm])[:tier];query=array(projection['query'][arm]);load_seconds=time.monotonic()-t;memory_records['after_reference_load']=memory()
                budgets=[15,250,2000,int(np.ceil(.0001*tier)),int(np.ceil(.001*tier)),int(np.ceil(.01*tier))]
                t=time.monotonic();indices={};family_counts={}
                for chart in np.unique(rc):
                    positions=np.flatnonzero(rc==chart);indices[int(chart)]=(positions,cKDTree(reference[positions].astype(np.float64),leafsize=16,copy_data=True,balanced_tree=True,compact_nodes=True))
                    fam,count=np.unique(rf[positions],return_counts=True);family_counts[int(chart)]=dict(zip(fam.tolist(),count.tolist()))
                build_seconds=time.monotonic()-t;memory_records['after_index_build']=memory();temp=out/'scratch'/f'{name}-index.pkl';t=time.monotonic()
                with temp.open('wb') as f:pickle.dump(indices,f,protocol=5)
                serialization_seconds=time.monotonic()-t;memory_records['after_serialization']=memory();serialized=bind(temp);serialized['bytes']=temp.stat().st_size
                del indices;gc.collect();t=time.monotonic()
                with temp.open('rb') as f:indices=pickle.load(f)
                reload_seconds=time.monotonic()-t;memory_records['loaded_resident_index_metadata_family_dictionaries']=memory();memory_records['after_reference_load']=memory()
                expected=unbundle(profiles[f'{arm}-u81920--clean{tier}--current']['profile'])
                top=np.full((len(qi),15),-1,np.int64);payload=np.zeros(len(qi),np.int64)
                times=np.zeros((len(qi),6),np.float64);returned=np.zeros((len(qi),6),np.int64);boundary_rows=np.zeros((len(qi),6),np.int64)
                for row in range(len(qi)):
                    owner=int(qc[row]);positions,tree=indices[owner];excluded=family_counts[owner].get(int(qf[row]),0)
                    payload[row]=len(positions)-excluded
                    for column,budget in enumerate(budgets):
                        begin=time.monotonic();count=min(budget,int(payload[row]));k=min(count+excluded,len(positions))
                        if k:
                            distance,_=tree.query(query[row].astype(np.float64),k=k,workers=1)
                            radius=float(np.atleast_1d(distance)[-1]);candidates=tree.query_ball_point(query[row].astype(np.float64),_expanded_radius(radius,2),workers=1)
                            selected=positions[np.asarray(candidates,np.int64)];selected=selected[(ri[selected]!=qi[row])&(rf[selected]!=qf[row])]
                            delta=reference[selected].astype(np.float64)-query[row].astype(np.float64);squared=delta[:,0]*delta[:,0]+delta[:,1]*delta[:,1]
                            order=np.lexsort((ri[selected],squared));selected=selected[order];squared=squared[order]
                            if len(selected)<count:raise AssertionError('Index omitted a legal requested row')
                            if count:
                                cutoff=squared[count-1];boundary_rows[row,column]=int(np.sum(squared<=cutoff))
                                actual=selected[:count]
                                # Include output gather/copy in measured search boundary.
                                returned_ids=np.array(ri[actual],copy=True);returned_coordinates=np.array(reference[actual],copy=True)
                                returned[row,column]=len(returned_ids)
                                if column==0:top[row,:count]=returned_ids
                        times[row,column]=time.monotonic()-begin
                if not np.array_equal(top,expected['map_top15_reference_ids']):raise AssertionError('Density serialized index top15 differs from full profile')
                if not np.array_equal(payload,expected['eligible_reference_count']):raise AssertionError('Density payload differs from full profile')
                memory_records['after_full_six_budget_search']=memory()
                arrays={k:save_array(folder/(k+'.npy'),v) for k,v in [('seconds',times),('returned_rows',returned),('boundary_rows',boundary_rows),('payload',payload)]}
                records[name]=dict(memory=memory_records,observed_scratch_file_peak_bytes=temp.stat().st_size,
                    observed_retained_bytes_at_case_completion=sum(p.stat().st_size for p in (out/'retained').rglob('*') if p.is_file()),
                    device_bytes=0,device_scope='CPUindex consumer only; inherited CUDA model serving is separately scoped, historical device peaks are not reconstructed.',
                    tier=tier,arm=arm,queries=len(qi),budgets=budgets,arrays=arrays,
                    reference_load_seconds=load_seconds,index_build_seconds=build_seconds,index_serialization_seconds=serialization_seconds,index_reload_seconds=reload_seconds,
                    serialized_index=serialized,repeatable_index_retired=True,search_seconds_total=times.sum(0).tolist(),
                    search_seconds_quantiles={str(p):np.quantile(times,p,axis=0,method='higher').tolist() for p in (.5,.9,.95,.99,1)},
                    payload_mean=float(payload.mean()),payload_quantiles={str(p):int(np.quantile(payload,p,method='higher')) for p in (0,.5,.95,.99,1)},
                    payload_bytes_per_record=16,maximum_return_bytes_per_budget=(returned.max(0)*16).tolist(),
                    coordinate_bytes=reference.nbytes,ids_bytes=ri.nbytes,families_bytes=rf.nbytes,membership_bytes=rc.nbytes,
                    exact_top15_profile_parity=True,exact_payload_profile_parity=True,
                    scope='Same frozen2D coordinates/commonR3 membership at both full reference counts. Six independent exactFP64 searches with full cutoff-tie fetch followed by stableID output prefix; primaryquality retains its separate fractional tie law. Return gathers includeID+2DFP32coordinate bytes. Sourceinput placement is separately measured in original P1 serving. OS cache uncontrolled; first-load is not disk-cold. No browser rendering timing.')
                temp.unlink();del indices,reference,query,rc,expected;gc.collect()
                write(out/'progress.json',dict(completed=list(records),elapsed_seconds=time.monotonic()-started))
        write(out/'result.json',dict(status='complete',result=dict(cases=records,scientific=spec['scientific'],scope='One case per fresh process: remeasure actual numerical-worker RSS/high-water and loaded resident index+metadata+family dictionaries through the same full six-budget search. Current repeat scratch/retained peaks are not historical peaks. Complete1M/4M index/read/serialize/reload/six-budgetsearch andpayload cost. Same-function per-pointinput-serving inherited from explicit P1 result; deployment dependency union is reported separately.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
