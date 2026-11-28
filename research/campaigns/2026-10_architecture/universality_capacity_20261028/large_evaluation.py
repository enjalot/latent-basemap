"""Fixed Wshort evaluation for both prospectively admitted large-width probes."""
from .common import *
from .jobs import spec,enqueue
from . import sources,observed_training,profiles,projections_v2,main_fits,contrasts
from .projections_v2 import forward,latency
from .profiles import inverse_budgets,subset,mean_intervals,TARGETS
import numpy as np
import sys,time

REG=ROOT/'registrations/U2-large-evaluation-v1.json'


def register():
    from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
    inputs=[__file__,sources.__file__,observed_training.__file__,profiles.__file__,projections_v2.__file__,contrasts.__file__,metrics.__file__,map_rank_tree.__file__,truth.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U2-large-evaluation-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs],
        question='At matched Wshort, how much does width4096 change the fitted/unseen profile relative to width2048?',
        roster='Both already admitted A1M width4096 d2 seed42 probes; only323102 common-schedule checkpoint. All frozen query/alignment records and clean1M reference prefix. Wlong remains untested at this width.',
        numerical_contract='Same qualified fixed4096 GPUFP32 projection, exact truth/rank/tie profiles, calibration-only inference parity and timing, paired family intervals and heldout geometry as the initial widths. No quality-based checkpoint or dataset selection.',
        forecast=dict(each_projection_gpu_seconds_bound=1800,each_projection_host_gib=16,each_projection_disk_gib=.05,each_score_cpu_seconds_bound=1800),
        limits='Live time/GPU/CPU/disk admission remains authoritative. Incomplete evaluation is unresolved; no silent horizon change or confirmation.'))
    for ds in ['openalex','monet']:
        fit=SECONDARY/'fits'/main_fits.cell_id(ds,1000000,4096)/'fit.json';pr=ROOT/'data'/ds/'large-projections-v1/complete.json'
        j=spec('14c-large-project-'+ds,MODULE+'.large_evaluation',['project',ds],threads=4,memory=16,seconds=1800,gpu=True,disk=.05,outputs=[pr],card='U2',experiment='UC-U2-large-evaluation-v1',registration=REG,sources=inputs)
        j['disk_by_volume_gib']={'/data':.05};j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(j,[dict(path=str(fit),status='complete')])
        sp=ROOT/'large-scores'/f'{ds}-n1000000-w4096-u323102-clean-r1000000.json'
        enqueue(spec('16-large-score-'+ds,MODULE+'.large_evaluation',['score',ds,1000000,4096,323102,'clean',1000000],threads=4,memory=8,seconds=1800,disk=.03,outputs=[sp],card='U2',experiment='UC-U2-large-evaluation-v1',registration=REG,sources=inputs),
            [dict(path=str(pr),status='complete'),dict(path=str(ROOT/'data'/ds/'truth-clean-v1/complete.json'),status='complete')])
        enqueue(spec('19-large-contrast-'+ds,MODULE+'.large_evaluation',['contrast',ds],threads=2,memory=4,seconds=600,disk=.01,outputs=[ROOT/'contrasts'/(ds+'-large-minus-medium-Wshort.json')],card='U2',experiment='UC-U2-large-evaluation-v1',registration=REG,sources=inputs),
            [dict(path=str(sp),status='complete'),dict(path=str(contrasts.score_path(ds,1000000,2048,323102,'clean',1000000)),status='complete')])


def contrast(ds):
    paths=[contrasts.score_path(ds,1000000,2048,323102,'clean',1000000),ROOT/'large-scores'/f'{ds}-n1000000-w4096-u323102-clean-r1000000.json']
    result=contrasts.compare(ds,paths,{'large_minus_medium':[-1,1]})
    immutable(ROOT/'contrasts'/(ds+'-large-minus-medium-Wshort.json'),dict(status='complete',registration=bind(REG),dataset=ds,question='Width4096 minus2048 at matched1M support,2D output and323102 updates.',**result,scope='Conditional on these fixed fits. Both share the650874 cosine horizon; large-width Wlong remains unfinished.',completed_utc=now()))


def project(ds,n=1000000):
    from basemap.run_controller import require_active_lease
    require_active_lease();t=time.monotonic();n=int(n);r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/'data'/ds/'large-projections-v1';out.mkdir(exist_ok=True)
    coords=SECONDARY/'projections'/f'{ds}-large-v1';coords.mkdir(parents=True,exist_ok=True)
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));models={};records={}
    panel=read(ROOT/'data'/ds/'learning-panels-v2/complete.json')
    cal_panel=np.load(checked(panel['panels']['calibration']['vectors']))
    for w in [4096]:
        fp=SECONDARY/'fits'/f'{ds}-A1000000-w4096-d2-s42'/'fit.json';fit=read(fp);assert fit['status']=='complete'
        for u,b in [('323102',fit['inference_models']['323102'])]:
            key=f'w{w}-u{u}';m=ParametricUMAP.load(str(checked(dict(path=b['path'],sha256=b['sha256']))),device='cuda');m.model.eval()
            models[key]=m;folder=coords/key;folder.mkdir(exist_ok=True)
            a=forward(m,cal_panel[:32]);rev=forward(m,cal_panel[:32][::-1].copy())[::-1]
            assert np.array_equal(a,rev),'FP32 fixed-batch inference is not permutation invariant'
            np.save(folder/'queries.npy',forward(m,q['vectors']))
            records[key]=dict(width=w,update=int(u),fit=bind(fp),model=b,coordinates={'queries':bind(folder/'queries.npy')},
                inference_reverse_parity=True,inference_reverse_parity_role='calibration',latency=latency(m,cal_panel))
            for name,ab in er['alignment'].items():
                x=np.load(checked(ab))['vectors'];np.save(folder/(name+'.npy'),forward(m,x));records[key]['coordinates'][name]=bind(folder/(name+'.npy'))
    source=sources.Source(ds);timing={}
    for policy in ['clean']:
        role=source.role('reference_'+policy,1000000);order=np.argsort(role.rows,kind='stable')
        arrays={key:np.lib.format.open_memmap(coords/key/f'reference-{policy}.npy',mode='w+',shape=(1000000,2),dtype=np.float32) for key in models}
        load_seconds=0.;inference_seconds={key:0. for key in models};start=time.monotonic()
        digest=hashlib.sha256()
        # Bound identities and numerical input chunks without a new embedding cache.
        for begin in range(0,len(role),20000):
            pos=order[begin:begin+20000];a=time.monotonic();x=role[pos];load_seconds+=time.monotonic()-a
            digest.update(np.asarray(pos,dtype=np.int64).tobytes());digest.update(x.tobytes())
            for key,m in models.items():
                a=time.monotonic();arrays[key][pos]=forward(m,x);inference_seconds[key]+=time.monotonic()-a
        for key,arr in arrays.items():
            arr.flush();records[key]['coordinates']['reference_'+policy]=bind(coords/key/f'reference-{policy}.npy')
        timing[policy]=dict(source_loading_seconds=load_seconds,model_inference_and_scatter_seconds=inference_seconds,
            elapsed_seconds=time.monotonic()-start,ordered_source_chunk_sha256=digest.hexdigest(),reference_rows=1000000)
        del arrays
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,training_n=n,
        evaluation=bind(ROOT/'data'/ds/'evaluation-v1/complete.json'),models=records,reference_timing=timing,
        source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()



def score(ds,n,w,u,policy,refs):
    t=time.monotonic();n,w,u,refs=map(int,[n,w,u,refs]);r=read(REG)
    for b in r['sources']:checked(b)
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    from experiments.benchmark_20261019.truth import source_distances
    name=f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}';out=ROOT/'large-scores';out.mkdir(exist_ok=True)
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    prp=ROOT/'data'/ds/'large-projections-v1/complete.json';pr=read(prp);model=pr['models'][f'w{w}-u{u}']
    tp=ROOT/'data'/ds/f'truth-{policy}-v1/complete.json';trr=read(tp);pos=np.asarray(trr['query_pack_positions'],np.int64)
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
    cohort_path=ROOT/'data'/ds/'source-regions-v1/complete.json';cohort=None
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
        training_n=n,width=w,update=u,reference_policy=policy,reference_rows=refs,model=model['model'],fit=model['fit'],
        projection=bind(prp),truth=bind(tp),evaluation=bind(erp),per_query=bind(arrpath),groups=group_summaries,density=density,
        selected_source_rows_for_false_neighbor_diagnostics=len(unique),source_excess_arithmetic='Inherited CPU FP32 rowwise cosine minus CUDA FP32 truth cutoff, clipped at zero; arithmetic recorded separately.',
        source_cohorts=bind(cohort_path) if cohort is not None else None,map_rank_seconds=rank_seconds,
        validity='Exact rank/tie and source identity gates passed; full fractional coverage retained.',
        mechanism='Individual endpoint only; matched contrasts and learning curves are analyzed separately.',
        utility='Full scoped profile retained without a single composite score.',promotion='Not assessed in this exploratory batch.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()



if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
