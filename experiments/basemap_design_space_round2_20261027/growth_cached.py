"""Execution repair: stage exact sourceFP16 in bounded RAM, retaining truth arithmetic."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,setup,parent_model,normalized
import numpy as np
import sys,time,signal
REG=ROOT/'registrations/growth-cached-projection-v2.json'

def register():
    from .scheduler import admission_lock,alive,read as read0,write as write0
    from experiments.benchmark_20261019 import truth_gpu
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-growth-cached-projection-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),truth=bind(truth_gpu.__file__),original=bind(ROOT/'registrations/growth-preparation-v1.json'),
      observation='MONET source-truth stage passed600seconds with repeated wide-source reads, about2GiBjobRSS,~2.6GiBVRAM,~0GPUutilizationatobserved samples and~117GiBhostavailable. Staging exactsource rows once inRAM avoids repeated physicalsource gathers.',
      change='TemporaryRAMonlyFP16 cache ofthe exact2,065,536 existingreference rows, chunk131072, no retiredfullgatherrestorationornewdiskcache. Assert everyFP16->FP32 block equals originalsourcevalues exactly. Preserve querybatch128,referencechunk131072,maxresidentGPUreferencebytes2GiB,TF32off,allIDs/roles,completecutofftiesandfourfullreferenceFP64witnesses. Thusonlysourceaccesspathchanges; no newscientifichypothesis, gate, model, arrivalorderorscoreselection.',
      interruption='Owned currentoriginal may be terminated and charged byits scheduler. Unstartedoriginals getexplicit superseded_before_execution zerocharge receiptsunderadmissionlock; no fake scientificcompletion. Repaired jobs dependontheoriginalterminalreceipt. Originalsource/registration/receipt preserved.',
      forecast=dict(gpu_wall_each=600,threads=4,host_gib=28,ram_cache_max_gib=6,other_host_buffers_gib=10,new_disk_gib=.1,total_gpu_h_upper=.5),stopping='One source-accessrepair. Cacheparity orscalartruthfailure stopsinterpretation. No deadline/budgetextension.'))
    recovery={}
    for ds in DATASETS:
        if (ROOT/'data'/ds/'growth.json').exists():continue
        original_id='12-growth-project-'+ds;folder=ROOT/'jobs'/original_id;value=read(ROOT/'specs'/(original_id+'.job.json'));interrupt=None
        with admission_lock(ROOT):
            if (folder/'receipt.json').exists():pass
            else:
                state=read(folder/'state.json') if (folder/'state.json').exists() else None
                if state and state['status']=='running' and (alive(state['controller']) or alive(state.get('child',{}))):interrupt=state['child']
                else:
                    folder.mkdir(exist_ok=True);immutable(folder/'spec.json',value)
                    receipt=dict(id=original_id,status='superseded_before_execution',reason='RAM-cache access repair registered before execution',registration=bind(REG),wall_seconds=0,cpu_seconds=0,charged_cpu_seconds=0,gpu_stage_seconds=0,started_utc=None,ended_utc=now(),expected_outputs=value['expected_outputs'],numerical_execution_occurred=False)
                    write(folder/'receipt.json',receipt);write(folder/'state.json',dict(id=original_id,status='superseded_before_execution',spec=value,updated_utc=now(),controller={},child={}))
            recovery[ds]=dict(original_receipt=str(folder/'receipt.json'),interrupted_process=interrupt)
        if interrupt:
            assert alive(interrupt);os.killpg(interrupt['pgrp'],signal.SIGTERM)
        j=spec('12-growth-cached-'+ds+'-v2',MODULE+'.growth_cached',['run',ds],threads=4,memory=28,seconds=600,disk=.035,gpu=True,outputs=[ROOT/'data'/ds/'growth.json'],card='P6',experiment='BDS-R2-growth-cached-projection-v2',registration=REG,sources=[__file__,truth_gpu.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]);j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j,[dict(path=str(folder/'receipt.json')),dict(path=str(ROOT/'data'/ds/'growth-audit.json'),status='complete')])
    immutable(ROOT/'audits/growth-cache-recovery-v2.json',dict(created_utc=now(),registration=bind(REG),recovery=recovery))

def run(ds):
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.basemap_design_space_20261027.native_detail import fixed_forward
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019.truth import array_sha256
    started=time.monotonic();setup();folder=ROOT/'data'/ds;a=read(folder/'audit.json');g=read(folder/'growth-audit.json');roles=np.load(checked(g['roles']));source=Source(ds);model=parent_model(a);new=fixed_forward(model.model,normalized(np.load(checked(g['new_raw']))));oldpath=folder/'growth-new-native.npy'
    prior_parity=None
    if oldpath.exists():np.testing.assert_array_equal(new,np.load(oldpath));prior_parity=True
    np.save(folder/'growth-new-native-cached-v2.npy',new);rng=np.random.default_rng(2026102797);random=rng.permutation(65536);coherent=np.lexsort((roles['reference_ids'][2000000:],new[:,0]));ap=folder/'growth-arrivals-cached-v2.npz';np.savez(ap,random_order=random,coherent_order=coherent)
    if (folder/'growth-arrivals.npz').exists():
        prior=np.load(folder/'growth-arrivals.npz');np.testing.assert_array_equal(random,prior['random_order']);np.testing.assert_array_equal(coherent,prior['coherent_order'])
    cache=np.empty((len(roles['reference_ids']),source.store.shape[1]),np.float16);tick=time.monotonic()
    for begin in range(0,len(cache),131072):
        end=min(begin+131072,len(cache));x=source.vectors('train_4m',roles['full_reference_positions'][begin:end]);cache[begin:end]=x;np.testing.assert_array_equal(cache[begin:end].astype(np.float32),x)
        write(folder/'growth-cache-progress.json',dict(stage='RAMsourcecache',rows=end,total=len(cache),elapsed_seconds=time.monotonic()-tick,updated_utc=now()))
    staging=time.monotonic()-tick;cache_hash=array_sha256(cache);query=cache[roles['query_positions']].astype(np.float32);np.testing.assert_array_equal(query,source.vectors('train_4m',roles['full_reference_positions'][roles['query_positions']]))
    write(folder/'growth-cache-progress.json',dict(stage='exhaustivetruth',source_staging_seconds=staging,cache_bytes=cache.nbytes,updated_utc=now()))
    t=build_truth_gpu(query,cache,roles['query_ids'],roles['reference_ids'],'cosine',query_batch=128,reference_chunk_rows=131072,max_resident_reference_bytes=2*GIB,global_audit_query_count=4)
    tp=folder/'growth-truth-cached-v2.npz';np.savez(tp,**{k:v for k,v in t.items() if isinstance(v,np.ndarray)});meta={k:v for k,v in t.items() if not isinstance(v,np.ndarray)};source.close()
    immutable(folder/'growth.json',dict(status='complete',experiment_id='BDS-R2-growth-cached-projection-v2',registration=bind(REG),audit=bind(folder/'growth-audit.json'),new_native=bind(folder/'growth-new-native-cached-v2.npy'),arrival_orders=bind(ap),truth=bind(tp),truth_metadata=meta,old_coordinates_bitwise_reused=True,original_projection_parity=prior_parity,source_cache=dict(dtype=str(cache.dtype),shape=list(cache.shape),bytes=cache.nbytes,array_sha256=cache_hash,all_source_blocks_fp32_parity=True,query_source_parity=True,staging_seconds=staging,disk_cache_written=False),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
