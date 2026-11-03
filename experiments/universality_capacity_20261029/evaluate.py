"""Primary map projections and exact full-profile evaluation."""
from .common import *
from experiments.universality_capacity_20261028 import sources,observed_training,profiles
from experiments.universality_capacity_20261028.profiles import TARGETS,inverse_budgets,subset,mean_intervals
import numpy as np
import sys,time
REG=ROOT/'registrations/evaluation-v1.json'
BATCH=4096
def forward(model,x):
    import torch
    out=np.empty((len(x),int(model.n_components)),np.float32)
    with torch.inference_mode():
        padded=torch.zeros((BATCH,768),dtype=torch.float32,device=model.device)
        for begin in range(0,len(x),BATCH):
            m=min(BATCH,len(x)-begin);padded.zero_();padded[:m]=torch.as_tensor(x[begin:begin+m],device=model.device)
            out[begin:begin+m]=model.model(padded)[:m].cpu().numpy()
    assert np.isfinite(out).all()
    return out


def latency(model,x):
    import torch
    records={}
    with torch.inference_mode():
        for count in [1,256,4096]:
            a=torch.as_tensor(x[:count],device=model.device)
            for _ in range(10):model.model(a)
            torch.cuda.synchronize();times=[]
            for _ in range(50):
                t=time.perf_counter();model.model(a);torch.cuda.synchronize();times.append(time.perf_counter()-t)
            records[str(count)]=dict(batch=count,p50_seconds=float(np.quantile(times,.5)),p95_seconds=float(np.quantile(times,.95)),
                mean_rows_per_second=float(count/np.mean(times)),repetitions=50,scope='Warm FP32 model only, includes synchronization, excludes source preprocessing and transfer.')
    return records

def project(name):
    from basemap.run_controller import require_active_lease
    require_active_lease();t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    fp=SECONDARY/'fits'/name/'fit.json';fit=read(fp);assert fit['status']=='complete'
    c=fit['cell'];ds=c['dataset'];out=SECONDARY/'projections'/name;out.mkdir(parents=True,exist_ok=True)
    erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    panel=read(PREV/'data'/ds/'learning-panels-v2/complete.json');cal=np.load(checked(panel['panels']['calibration']['vectors']))
    models={};records={}
    for u in sorted(set([323102,fit['successful_updates']])):
        b=fit['inference_models'][str(u)];m=ParametricUMAP.load(str(checked({k:b[k] for k in ['path','sha256']})),device='cuda');m.model.eval()
        key=str(u);models[key]=m;folder=out/key;folder.mkdir(exist_ok=True)
        # Vary order, content and fill within the SAME declared padded arithmetic.
        a=forward(m,cal[:64]);rev=forward(m,cal[:64][::-1].copy())[::-1];assert np.array_equal(a,rev)
        mixed=np.concatenate([cal[64:128],cal[:64]],axis=0);assert np.array_equal(a,forward(m,mixed)[64:])
        alone=forward(m,cal[:1]);assert np.array_equal(alone,a[:1])
        coords={};np.save(folder/'queries.npy',forward(m,q['vectors']));coords['queries']=bind(folder/'queries.npy')
        for label,ab in er['alignment'].items():
            x=np.load(checked(ab))['vectors'];np.save(folder/(label+'.npy'),forward(m,x));coords[label]=bind(folder/(label+'.npy'))
        records[key]=dict(width=c['width'],dimension=c['dimension'],update=u,fit=bind(fp),model=b,coordinates=coords,
            fixed_frame_parity=dict(reverse_exact=True,unrelated_batch_members_exact=True,singleton_with_canonical_padding_exact=True,batch_size=4096),latency=latency(m,cal))
    source=sources.Source(ds);role=source.role('reference_clean',1000000);order=np.argsort(role.rows,kind='stable')
    arrays={key:np.lib.format.open_memmap(out/key/'reference-clean.npy',mode='w+',shape=(1000000,c['dimension']),dtype=np.float32) for key in models}
    load_s=0.;inference={key:0. for key in models}
    for begin in range(0,len(role),20000):
        pos=order[begin:begin+20000];a=time.monotonic();x=role[pos];load_s+=time.monotonic()-a
        for key,m in models.items():a=time.monotonic();arrays[key][pos]=forward(m,x);inference[key]+=time.monotonic()-a
    for key,arr in arrays.items():arr.flush();records[key]['coordinates']['reference_clean']=bind(out/key/'reference-clean.npy')
    immutable(out/'complete.json',dict(status='complete',registration=bind(REG),dataset=ds,cell=c,models=records,evaluation=bind(erp),reference_rows=1000000,source_loading_seconds=load_s,inference_seconds=inference,source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()

def score(name,u):
    t=time.monotonic();u=int(u);policy='clean';refs=1000000;r=read(REG)
    fp=SECONDARY/'fits'/name/'fit.json';fit=read(fp);c=fit['cell'];ds,n,w=c['dataset'],c['n'],c['width']
    for b in r['sources']:checked(b)
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    from experiments.benchmark_20261019.truth import source_distances
    cell_name=name;name=f'{name}-u{u}';out=ROOT/'scores';out.mkdir(exist_ok=True)
    erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    prp=SECONDARY/'projections'/cell_name/'complete.json';pr=read(prp);model=pr['models'][str(u)]
    tp=PREV/'data'/ds/f'truth-{policy}-v1/complete.json';trr=read(tp);pos=np.asarray(trr['query_pack_positions'],np.int64)
    tr=observed_training.load_truth(trr['records'][str(refs)]['directory'])
    qm=np.load(checked(model['coordinates']['queries']))[pos]
    rm=np.load(checked(model['coordinates']['reference_'+policy]),mmap_mode='r')[:refs]
    source=sources.Source(ds);role=source.role('reference_'+policy,refs);qi=q['ids'][pos];ri=role.ids
    rank_start=time.monotonic();rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,ri,tr)
    result=metrics.score_exact(qm,rm,qi,ri,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank)
    rank_seconds=time.monotonic()-rank_start
    top=result['map_top15_reference_positions'];assert np.all(top>=0)
    unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(qi)):
        d=source_distances(q['vectors'][pos[i]],x[lookup[i]],'cosine')
        excess[i]=np.maximum(d.astype(np.float64)-float(tr['cutoff'][i]),0)
    result['top15_source_distance_excess']=excess;result['inverse_budget']=inverse_budgets(result)
    result['inverse_targets']=TARGETS;result['query_ids']=qi;result['query_pack_positions']=pos
    arrpath=out/(name+'.npz');np.savez_compressed(arrpath,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    group_summaries={};groups={}
    for label,(a,b) in er['query_ranges'].items():
        ix=np.flatnonzero((pos>=a)&(pos<b))
        if len(ix):groups[label]=ix
    groups['dense_dev']=np.flatnonzero(np.isin(pos,q['dense_positions']))
    cohort_path=PREV/'data'/ds/'source-regions-v1/complete.json';cohort=None
    if cohort_path.exists():
        cr=read(cohort_path)
        if cr['status']=='complete':cohort=np.load(checked(cr['artifacts']))['query_labels'][pos]
    for label,ix in groups.items():
        if not len(ix):continue
        sub=subset(result,ix);rec=sub['recall'];iv=sub['inverse_budget'];summary=metrics._summary(sub)
        summary['zero_recovery_fraction']=(rec==0).mean(0).tolist()
        summary['recall_uncertainty']=mean_intervals(rec,q['families'][pos[ix]])
        summary['inverse_budget']=dict(targets=TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],
            quantiles=np.quantile(iv,[.1,.5,.9,.95,.99],axis=0).T.tolist(),unreachable_fraction=(iv<0).mean(0).tolist())
        if cohort is not None:
            summaries=metrics.score_cohorts(sub,cohort[ix],min_queries=30)
            summary['source_regions']=summaries
        group_summaries[label]=summary
    center=np.mean(rm,axis=0,dtype=np.float64);radius=float(np.sqrt(np.mean(np.sum((np.asarray(rm,dtype=np.float64)-center)**2,axis=1))))
    _,counts=np.unique(rm,axis=0,return_counts=True)
    density=dict(references=refs,rms_radius=radius,unique_coordinates=int(len(counts)),collision_rows=int(counts[counts>1].sum()),
        largest_exact_collision=int(counts.max()),query_map15_radius_over_reference_rms_quantiles=np.quantile(np.sqrt(result['map_top15_distance_squared'][:,-1])/max(radius,1e-30),[0,.1,.5,.9,.99,1]).tolist())
    immutable(out/(name+'.json'),dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        cell_id=cell_name,training_n=n,width=w,dimension=c['dimension'],update=u,reference_policy=policy,reference_rows=refs,model=model['model'],fit=model['fit'],
        projection=bind(prp),truth=bind(tp),evaluation=bind(erp),per_query=bind(arrpath),groups=group_summaries,density=density,
        selected_source_rows_for_false_neighbor_diagnostics=len(unique),source_excess_arithmetic='Inherited CPU FP32 rowwise cosine minus CUDA FP32 truth cutoff, clipped at zero; arithmetic recorded separately.',
        source_cohorts=bind(cohort_path) if cohort is not None else None,map_rank_seconds=rank_seconds,
        validity='Exact rank/tie and source identity gates passed; full fractional coverage retained.',
        mechanism='Individual endpoint only; matched contrasts and learning curves are analyzed separately.',
        utility='Full scoped profile retained without a single composite score.',promotion='Not assessed in this exploratory batch.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()





def qualify():
    from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
    from .density import map_density
    rng=np.random.default_rng(271029);x=rng.normal(size=(192,8)).astype(np.float32);ids=np.arange(len(x),dtype=np.int64)
    z=rng.normal(size=(192,3));z[40:60]=z[:20];q=z[:24]
    tr=truth.build_truth(x[:24],x,ids[:24],ids,'cosine',k=15,chunk_rows=31)
    oracle=metrics.score_exact(q,z,ids[:24],ids,tr,scaled_fractions=(.0001,.001,.01),chunk_rows=31)
    rank=map_rank_tree.exact_map_rank_tree(q,z,ids[:24],ids,tr)
    fast=metrics.score_exact(q,z,ids[:24],ids,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank)
    for k,v in oracle.items():
        if isinstance(v,np.ndarray) and v.dtype.kind in 'iufb' and k in fast:np.testing.assert_allclose(v,fast[k],rtol=0,atol=0,equal_nan=True)
    density=map_density(z.astype(np.float32),fast);assert density['unique_coordinates']==172 and density['collision_rows']==40 and density['largest_exact_collision']==2
    immutable(ROOT/'reports/evaluation-qualification-v1.json',dict(status='complete',registration=bind(REG),native3D_tree_matches_exhaustive=True,self_exclusion_and_collisions=True,dimension_general_collision_count=True,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
