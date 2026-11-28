"""Complete tail/density/cost profile for the retained query-conditioned teachers."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,normalized
import numpy as np
import sys,time
from collections import Counter
REG=ROOT/'registrations/teacher-profile-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-teacher-profile-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
      purpose='Complete the full profile of alreadyregistered teacher-targetsv2: tails/inverse budgets, source excess, full eligibility, source-density cohorts, radius agreement, collisions, native movement and fitcost. No new teacher, student or selection and no changedgate.',
      arithmetic='Reconstruct exact source cutoff/weights from originaldeclared normalizedFP32 cosine; verify retained rank/tie lengths and all six recallvalues. Use stored exact mapranks/top15. Full source ties remain complete. Old full-reference nativecoords plus onlythe context replacement reconstruct eachoracle map.',
      uncertainty='Fitted-anchor bootstrap units are anchorrows, not certified completefamilies. Dev128anchors use inherited identity-component labels. Separate panels and actualclippedbudgets. This is queryconditioned placement, notone globallyconsistent map or a servingmethod.',
      forecast=dict(cpu_wall_each=600,threads=2,host_gib=10,new_disk_gib=.03),stopping='Any recall reconstruction mismatch invalidates thisprofile pending a separatelyregisteredrepair. Historical teacher results remainimmutable.'))
    for ds in DATASETS:
        enqueue(spec('18-teacher-profile-'+ds,MODULE+'.teacher_profiles',['run',ds],threads=2,memory=10,seconds=600,disk=.01,outputs=[ROOT/'reports'/f'teacher-profile-{ds}.json'],card='P2A',experiment='BDS-R2-teacher-profile-v1',registration=REG,sources=[__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]),[dict(path=str(ROOT/'data'/ds/'teachers.json'),status='complete')])

def inverse(rank,ties,w,n):
    out=[]
    for threshold in [.5,.9,1.]:
        low,high=0,n
        while low+1<high:
            mid=(low+high)//2;credit=np.clip((mid-rank)/ties,0,1)@w/15
            if credit>=threshold-1e-12:high=mid
            else:low=mid
        out.append(high)
    return out

def run(ds):
    from experiments.benchmark_20261019.truth import source_distances
    from experiments.benchmark_20261019.metrics import _map_distance,_distance_excess_summary
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');n=read(folder/'native.json');teacher=read(folder/'teachers.json');x=normalized(np.load(checked(a['artifacts']['train_2m']['raw'])));q=normalized(np.load(checked(a['artifacts']['dev_queries']['raw'])));base=np.load(checked(n['maps']['train_2m']));qb=np.load(checked(n['maps']['dev_queries']));ids=np.load(checked(a['artifacts']['train_2m']['roles']))['ids'];qgroups=np.load(checked(a['artifacts']['dev_queries']['roles']))['components'];counter=Counter(row.tobytes() for row in base);basecoll=len(base)-len(counter);data={};maxerror=0
    with threadpool_limits(limits=2):
        for index,binding in enumerate(teacher['contexts']):
            v=np.load(checked(binding));rows=v['rows'];dev=bool(v['is_dev']);qp=int(v['query_position']);qx=q[qp] if dev else x[qp];nativeq=qb[qp] if dev else base[qp];d=source_distances(qx,x,'cosine');d[ids==int(v['query_id'][0])]=np.inf
            for key in ['local_native','local_teacher','global_native','global_teacher']:
                local=key.startswith('local');is_teacher=key.endswith('teacher');source_d=d[rows] if local else d;cut=float(np.partition(source_d,14)[14]);select=source_d<=cut;tie=source_d[select]==cut;w=np.ones(select.sum());w[tie]=(15-int((source_d<cut).sum()))/int(tie.sum());rank=v[key+'_rank_strictly_closer'];ties=v[key+'_rank_tie_count'];budget=v[key+'_actual_budget'][0];assert len(w)==len(rank);rec=np.clip((budget[:,None]-rank)/ties,0,1)@w/15;error=float(np.max(np.abs(rec-v[key+'_recall'][0])));assert error<1e-12;maxerror=max(maxerror,error)
                top=v[key+'_map_top15_reference_positions'][0];source_top=source_d[top];mapq=v['query_teacher'][0] if is_teacher else nativeq
                if local:refs=v['aligned_teacher'] if is_teacher else base[rows];maptop=refs[top];coll=len(refs)-len(np.unique(refs,axis=0))
                else:
                    maptop=base[top].copy();coll=basecoll
                    if is_teacher:
                        indexer={int(p):i for i,p in enumerate(rows)}
                        for j,p in enumerate(top):
                            if int(p) in indexer:maptop[j]=v['aligned_teacher'][indexer[int(p)]]
                        delta=Counter(z.tobytes() for z in v['aligned_teacher']);delta.subtract(z.tobytes() for z in base[rows]);unique_change=sum(int(counter[k]==0 and counter[k]+change>0)-int(counter[k]>0 and counter[k]+change==0) for k,change in delta.items());coll-=unique_change
                radius=float(np.sqrt(_map_distance(mapq,maptop).max()));group=int(qgroups[qp]) if dev else int(v['query_id'][0]);excess=np.maximum(source_top.astype(float)-cut,0);rec0=dict(recall=rec,inverse=np.asarray(inverse(rank,ties,w,len(source_d)-int(not dev))),excess=excess,cutoff=cut,radius=radius,collisions=coll,coverage=float(v[key+'_coverage'][0]),budget=budget,group=group,query_movement=float(np.linalg.norm(mapq-nativeq)),reference_move_max=float(v['target_displacement'].max()) if is_teacher else 0,fit_seconds=float(v['fit_seconds']))
                data.setdefault(('dev' if dev else 'fitted')+'-'+key,[]).append(rec0)
    summaries={};outarrays={}
    for name,records in data.items():
        rec=np.stack([v['recall'] for v in records]);inv=np.stack([v['inverse'] for v in records]);cut=np.array([v['cutoff'] for v in records]);radius=np.array([v['radius'] for v in records]);rho=float(spearmanr(cut,radius).statistic);groups=np.array([v['group'] for v in records]);ci=interval(rec,groups);ci['resample_units']=ci.pop('identity_families');density=np.digitize(cut,np.quantile(cut,[.25,.5,.75]));outarrays[name+'-recall']=rec;outarrays[name+'-inverse']=inv
        summaries[name]=dict(rows=len(records),means=rec.mean(0).tolist(),interval=ci,uncertainty_unit='publicdevidentityfamily' if name.startswith('dev') else 'fittedanchorrow_not_full_family_certified',zero_fraction=(rec==0).mean(0).tolist(),recall_quantiles=np.quantile(rec,[0,.05,.5,.95,1],axis=0).tolist(),inverse_quantiles=np.quantile(inv,[.5,.9,.95,1],axis=0).tolist(),coverage=float(np.mean([v['coverage'] for v in records])),actual_budgets=np.unique(np.stack([v['budget'] for v in records]),axis=0).tolist(),source_excess=_distance_excess_summary(np.stack([v['excess'] for v in records])),radius_spearman=rho if np.isfinite(rho) else None,collision_quantiles=np.quantile([v['collisions'] for v in records],[0,.5,.95,1]).tolist(),query_movement_quantiles=np.quantile([v['query_movement'] for v in records],[0,.5,.95,1]).tolist(),reference_movement_max_quantiles=np.quantile([v['reference_move_max'] for v in records],[0,.5,.95,1]).tolist(),source_density={str(k):dict(rows=int((density==k).sum()),means=rec[density==k].mean(0).tolist(),zero=(rec[density==k]==0).mean(0).tolist()) for k in np.unique(density)})
    path=ROOT/'reports'/f'teacher-profile-{ds}.npz';np.savez(path,**outarrays);immutable(ROOT/'reports'/f'teacher-profile-{ds}.json',dict(status='complete',experiment_id='BDS-R2-teacher-profile-v1',registration=bind(REG),teacher=bind(folder/'teachers.json'),arrays=bind(path),panels=summaries,recall_reconstruction_maxerror=maxerror,total_teacher_fit_cpu_seconds=sum(float(np.load(checked(b))['fit_seconds']) for b in teacher['contexts']),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
