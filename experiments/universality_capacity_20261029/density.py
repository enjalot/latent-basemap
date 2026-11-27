"""Frozen native3D corpus projection and paired current/fixed-target profiles."""
from .common import *
from .evaluate import forward
from experiments.universality_capacity_20261028 import sources,density_scores,profiles
from experiments.universality_capacity_20261028.density_scores import bind_truth
import numpy as np
import sys,time,math
REG=ROOT/'registrations/density-v1.json'

def project(name):
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    fp=SECONDARY/'fits'/name/'fit.json';fit=read(fp);c=fit['cell'];ds=c['dataset'];u=fit['successful_updates'];b=fit['inference_models'][str(u)]
    assert c['dimension']==3 and u==650874
    m=ParametricUMAP.load(str(checked({k:b[k] for k in ['path','sha256']})),device='cpu');m.model.eval()
    erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    panel=read(PREV/'data'/ds/'learning-panels-v2/complete.json');cal=np.load(checked(panel['panels']['calibration']['vectors']))
    out=SECONDARY/'density'/name;out.mkdir(parents=True,exist_ok=True)
    source=sources.Source(ds);role=source.role('reference_serving');N=len(role)
    mapping=read(PREV/'data'/ds/'density-mapping-v1.json');checked(mapping['clean_to_serving'])
    with threadpool_limits(limits=8):
        a=forward(m,cal[:64]);rev=forward(m,cal[:64][::-1].copy())[::-1];assert np.array_equal(a,rev)
        np.save(out/'queries.npy',forward(m,q['vectors']))
        arr=np.lib.format.open_memmap(out/'serving.npy',mode='w+',shape=(N,3),dtype=np.float32)
        order=np.argsort(role.rows,kind='stable');load_s=infer_s=0.;digest=hashlib.sha256()
        for begin in range(0,N,20000):
            pos=order[begin:begin+20000];a=time.monotonic();x=role[pos];load_s+=time.monotonic()-a;digest.update(pos.tobytes());digest.update(x.tobytes())
            a=time.monotonic();arr[pos]=forward(m,x);infer_s+=time.monotonic()-a
            if begin%1000000==0:write(out/'live.json',dict(status='running',rows_completed=begin+len(pos),total_rows=N,source_read_seconds=load_s,inference_seconds=infer_s,updated_utc=now()))
        arr.flush()
    immutable(out/'complete.json',dict(status='complete',registration=bind(REG),cell=c,dataset=ds,fit=bind(fp),model=b,queries=bind(out/'queries.npy'),serving_coordinates=bind(out/'serving.npy'),clean_to_serving=mapping['clean_to_serving'],evaluation=bind(erp),serving_rows=N,arithmetic='CPU FP32 fixed4096 padded inference, separate from primary CUDA path',source_read_seconds=load_s,inference_seconds=infer_s,source_chunk_sha256=digest.hexdigest(),calibration_reverse_parity_exact=True,source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()

def context(name):
    p=SECONDARY/'density'/name/'complete.json';v=read(p);ds=v['dataset'];erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    return p,v,erp,er,q,np.load(checked(v['queries'])),np.load(checked(v['serving_coordinates']),mmap_mode='r'),np.load(checked(v['clean_to_serving']),mmap_mode='r')

def pilot(name):
    t=time.monotonic();p,v,erp,er,q,qm,rm,mapping=context(name);ds=v['dataset'];source=sources.Source(ds);role=source.role('reference_clean',1000000)
    a=er['query_ranges']['calibration'][0];pos=np.arange(a,a+256);cost=read(PREV/'reports'/f'cpu-density-cost-{ds}-v1.json')
    tr=bind_truth(np.load(checked(cost['truth'])),q['ids'][pos],role.ids)
    a=time.monotonic();results,dispatch=density_scores.dual_scores(qm[pos],rm[mapping[:1000000]],q['ids'][pos],role.ids,tr,tr);seconds=time.monotonic()-a
    immutable(ROOT/'reports'/f'density-pilot-{name}.json',dict(status='complete',registration=bind(REG),projection=bind(p),calibration_only=True,quality_used_for_selection=False,rank_and_dual_score_seconds=seconds,dispatch=dispatch,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()

def map_density(rm,rank):
    count=len(rm);d=rm.shape[1];total=np.zeros(d,np.float64);squares=0.;keys=np.empty(count,dtype=f'V{d*4}')
    for a in range(0,count,1000000):
        x=np.asarray(rm[a:a+1000000],np.float32).copy();x[x==0]=0
        total+=x.sum(0,dtype=np.float64);squares+=np.square(x.astype(np.float64)).sum();keys[a:a+len(x)]=x.view(f'V{d*4}').reshape(-1)
    radius=math.sqrt(max(0,squares/count-float(np.square(total/count).sum())));_,counts=np.unique(keys,return_counts=True)
    return dict(references=count,rms_radius=radius,unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_exact_collision=int(counts.max()),query_map15_radius_over_reference_rms_quantiles=np.quantile(np.sqrt(rank['map_top15_distance_squared'][:,-1])/max(radius,1e-30),[0,.1,.5,.9,.99,1]).tolist())

def score(name,policy,refs):
    refs=int(refs);t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    prp,m,erp,er,q,qm,allmap,mapping=context(name);ds=m['dataset'];c=m['cell'];source=sources.Source(ds);role=source.role('reference_'+policy,refs)
    trp=PREV/'data'/ds/'density-truth-v1/complete.json';trr=read(trp);pos=np.asarray(trr['query_pack_positions'],np.int64);qi=q['ids'][pos];ri=role.ids
    currec=trr['records'][f'{policy}-{refs}'];base=trr['records'][f'{policy}-1000000']
    current=bind_truth(np.load(checked(currec['arrays'])),qi,ri,currec);fixed=bind_truth(np.load(checked(base['arrays'])),qi,ri[:1000000],base)
    original_hash=fixed['reference_ids_set_sha256'];fixed['reference_ids_set_sha256']=current['reference_ids_set_sha256']
    rm=allmap[:refs] if policy=='serving' else allmap[mapping[:refs]]
    a=time.monotonic();results,dispatch=density_scores.dual_scores(qm[pos],rm,qi,ri,current,fixed);rank_seconds=time.monotonic()-a
    top=results['current']['map_top15_reference_positions'];assert np.all(top>=0)
    unique,inv=np.unique(top,return_inverse=True);x=role[unique].astype(np.float64);lookup=inv.reshape(top.shape);distance=np.empty(top.shape,np.float64)
    for i in range(len(qi)):
        xx=x[lookup[i]];query=q['vectors'][pos[i]].astype(np.float64);distance[i]=1-np.clip(np.sum(xx*query,axis=1)/(np.linalg.norm(xx,axis=1)*np.linalg.norm(query)),-1,1)
    out=ROOT/'density-scores';out.mkdir(exist_ok=True);identity=f'{name}-{policy}-r{refs}';summaries={};artifacts={}
    cr=read(PREV/'data'/ds/'source-regions-v1/complete.json');labels=np.load(checked(cr['artifacts']))['query_labels'][pos]
    from experiments.benchmark_20261019 import metrics
    for label,tr in [('current',current),('fixed_1m_targets',fixed)]:
        result=results[label];result['top15_source_distance_excess']=np.maximum(distance-tr['cutoff'][:,None],0);result['query_ids']=qi;result['query_pack_positions']=pos
        summaries[label]=density_scores.summarize(result,q['families'][pos]);summaries[label]['source_regions']=metrics.score_cohorts(result,labels,min_queries=30)
        path=out/(identity+'-'+label+'.npz');np.savez_compressed(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)});artifacts[label]=bind(path)
    immutable(out/(identity+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,cell_id=name,dimension=3,reference_policy=policy,reference_rows=refs,projection=bind(prp),model=m['model'],fit=m['fit'],truth=bind(trp),evaluation=bind(erp),per_query=artifacts,readouts=summaries,density=map_density(rm,results['current']),map_rank_seconds=rank_seconds,dispatch=dispatch,fixed_targets=dict(source_reference_rows=1000000,source_reference_set_sha256=original_hash,competitor_reference_set_sha256=current['reference_ids_set_sha256']),validity='Qualified exact dual target ranks; canonical CPU FP32 map path and CPU FP64 truth. Inherited roles unchanged.',mechanism='Current-target changes separate from fixed-target crowding.',utility='Full map geometry profile and declared population, not query reranking.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
