"""Cross-domain local teacher quality, global outsider interference and overlap conflicts."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,normalized
import numpy as np
import sys,time
REG=ROOT/'registrations/teacher-targets-v2.json'
TEACHER_PYTHON='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'

def register():
    from experiments.openalex_scale48_20261024 import reference_core
    from experiments.benchmark_20261019 import metrics,truth
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-teacher-targets-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),teacher=bind(reference_core.__file__),
        repair='V1 correctly stopped on mismatched source-truth reference identities; no teacher result admitted. V2 builds complete source truth separately for local and full reference populations, including all cutoff ties. All failed costs retained. No change to teacher recipe, roster or model hypotheses.',
        hypothesis='Useful local teachers may lose utility through outside-reference intrusion and incompatible overlapping coordinate frames, before pointwise student generalization is involved.',
        roster='All512 fitted-training anchors plus128 exposed-development anchors, each256 nearest training references from frozen source-context roster. One cold1000 symmetric15-neighbor openTSNE teacher, seed42,dof.7. Dev anchors excluded from teacher fits; IDW15 insertion is separately labeled source-aware diagnostic.',
        frames='Align each teacher to its context native2 coordinates using orthogonal Procrustes including reflection, RMSscale matching and mean translation, all context training references. Retain raw and aligned teacher. For each anchor cross local256 references with full65,536 training references whose outsiders stay native. This is a query-conditioned oracle, not one globally consistent map.',
        overlap='Average aligned per-row teacher targets across only512 training contexts; leave uncovered rows native. Measure coordinate target variance and compare this single stitched map with context-specific teachers. Hold128devcontexts out of averaging/student targets. Record coverage; no teacher selected by outcomes.',
        evaluation='All six actual budgets, zero recovery, source excess, coverage, collisions and native motion. Primary localteacher-minusnativeB15 and fullreference-minuslocal loss on same anchor/source truth, separately fitted and devIDW. Paired context bootstrap95% exploratory; fitted row bootstrap is not a certified family estimate; public dev family intervals are separate. Neither source-aware insertion nor query-conditioned placement is a deployable pointwise baseline.',
        gates='Mechanism: local B15 gain>.05 and outside-reference loss>.05 are practical diagnostic thresholds, uncertainty reported; no promotion. A failed gate stops this recipe only. Global student comparisons separately registered after target quality is known.',
        forecast=dict(cpu_wall_each=2400,threads=4,memory_gib=18,new_disk_gib=.2),stopping='One recipe across three domains. Collapsed teachers retained in denominator. Resume exact context artifacts. No initialization sweep.'))
    for ds in DATASETS:
        job=spec('05-teachers-v2-'+ds,MODULE+'.teacher_targets_v2',['run',ds],threads=4,memory=18,seconds=2400,disk=.07,python=TEACHER_PYTHON,outputs=[ROOT/'data'/ds/'teachers.json'],card='P2A',experiment='BDS-R2-teacher-targets-v2',registration=REG,sources=[__file__,reference_core.__file__,truth.__file__,metrics.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')])
        enqueue(job,[dict(path=str(ROOT/'data'/ds/'relations.json'),status='complete'),dict(path=str(ROOT/'data'/ds/'native.json'),status='complete')])

def worker(task):
    ds,index=task
    from threadpoolctl import threadpool_limits
    from experiments.openalex_scale48_20261024.reference_core import cold_layout
    from experiments.benchmark_20261019 import truth,metrics
    from experiments.basemap_design_space_20261027.student_evaluation import aligned_target
    folder=ROOT/'data'/ds;out=folder/'teachers-v2'/f'{index:04d}.npz'
    if out.exists():return index,str(out)
    with threadpool_limits(limits=1):
        a=read(folder/'audit.json');n=read(folder/'native.json');rel=np.load(folder/'relations.npz');raw=np.load(a['artifacts']['train_2m']['raw']['path'],mmap_mode='r');base=np.load(n['maps']['train_2m']['path']);ids=np.load(a['artifacts']['train_2m']['roles']['path'])['ids']
        isdev=index>=512;rows=rel['dev_contexts' if isdev else 'fit_contexts'][index-512 if isdev else index];x=normalized(raw[rows]);ri=ids[rows];b=base[rows]
        dist=np.stack([truth.source_distances(v,x,'cosine') for v in x]);np.fill_diagonal(dist,np.inf);near=np.stack([np.lexsort((ri,d))[:15] for d in dist]);graph=np.column_stack((np.arange(256),near))
        start=time.monotonic();z=cold_layout(b,graph,42);fit_s=time.monotonic()-start
        zscale=float(np.sqrt(np.mean((z-z.mean(0))**2)));bscale=float(np.sqrt(np.mean((b-b.mean(0))**2)));aligned=aligned_target(z,b,max(zscale,1e-8),max(bscale,1e-8))
        if isdev:
            qp=rel['dev_anchors'][index-512];qx=normalized(np.load(a['artifacts']['dev_queries']['raw']['path'],mmap_mode='r')[qp:qp+1]);qid=np.load(a['artifacts']['dev_queries']['roles']['path'])['ids'][qp:qp+1];bq=np.load(n['maps']['dev_queries']['path'])[qp:qp+1]
            d=truth.source_distances(qx[0],x,'cosine');ix=np.lexsort((ri,d))[:15];weights=1/np.maximum(d[ix].astype(float),1e-6);tq=(aligned[ix]*weights[:,None]).sum(0,keepdims=True)/weights.sum()
        else:
            qp=rel['fit_anchors'][index];qx=normalized(raw[qp:qp+1]);qid=ids[qp:qp+1];bq=base[qp:qp+1];position=int(np.flatnonzero(rows==qp)[0]);tq=aligned[position:position+1]
        t=truth.build_truth(qx,x,qid,ri,'cosine');global_truth=truth.build_truth(qx,normalized(raw),qid,ids,'cosine');saved={};summary={}
        for key,query,reference,rids in [('local_native',bq,b,ri),('local_teacher',tq,aligned,ri),('global_native',bq,base,ids),('global_teacher',tq,None,ids)]:
            if reference is None:reference=base.copy();reference[rows]=aligned
            tt=dict(t)
            if key.startswith('global'):
                tt=global_truth
            score=metrics.score_exact(query,reference,qid,rids,tt,scaled_fractions=metrics.SCALED_FRACTIONS)
            for name in ['recall','coverage','actual_budget','rank_strictly_closer','rank_tie_count','map_top15_reference_positions']:
                saved[key+'_'+name]=score[name]
            if key=='global_teacher':saved['outsider_top15_fraction']=np.mean(~np.isin(score['map_top15_reference_positions'],rows))
        np.savez(out,rows=rows,raw_teacher=z,aligned_teacher=aligned,query_teacher=tq,query_id=qid,query_position=qp,is_dev=isdev,
          collapsed=np.linalg.norm(np.ptp(z,axis=0))<1e-6,target_displacement=np.linalg.norm(aligned-b,axis=1),fit_seconds=fit_s,**saved)
    return index,str(out)

def run(ds):
    from concurrent.futures import ProcessPoolExecutor
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    started=time.monotonic();folder=ROOT/'data'/ds;(folder/'teachers-v2').mkdir(exist_ok=True);a=read(folder/'audit.json');n=read(folder/'native.json')
    with ProcessPoolExecutor(max_workers=4) as pool:
        paths=list(pool.map(worker,[(ds,i) for i in range(640)]))
    coords=np.zeros((65536,2),np.float64);square=coords.copy();counts=np.zeros(65536,np.int32);records=[]
    for i,path in sorted(paths):
        v=np.load(path);rows=v['rows'];z=v['aligned_teacher'];records.append({k:np.asarray(v[k]) for k in v.files if not k in ['raw_teacher','aligned_teacher','rows']})
        if i<512:np.add.at(coords,rows,z);np.add.at(square,rows,z*z);np.add.at(counts,rows,1)
    base=np.load(n['maps']['train_2m']['path']);mean=np.divide(coords,counts[:,None],out=base.astype(float).copy(),where=counts[:,None]>0)
    variance=np.divide(square,counts[:,None],out=np.zeros_like(square),where=counts[:,None]>0)-np.where(counts[:,None]>0,mean*mean,0);variance=np.maximum(variance,0)
    p=folder/'teacher-stitch.npz';np.savez(p,coordinates=mean.astype(np.float32),counts=counts,coordinate_variance=variance.astype(np.float32))
    panels={}
    for name,sl in [('fitted',slice(0,512)),('dev_idw',slice(512,640))]:
        rec=records[sl];arrays={k:np.concatenate([np.atleast_1d(x[k]) for x in rec],axis=0) for k in ['local_native_recall','local_teacher_recall','global_native_recall','global_teacher_recall']};groups=np.arange(len(rec))
        panels[name]=dict(means={k:v.mean(0).tolist() for k,v in arrays.items()},teacher_minus_native=interval(arrays['local_teacher_recall']-arrays['local_native_recall'],groups),global_minus_local=interval(arrays['global_teacher_recall']-arrays['local_teacher_recall'],groups),global_teacher_minus_native=interval(arrays['global_teacher_recall']-arrays['global_native_recall'],groups),zero={k:(v==0).mean(0).tolist() for k,v in arrays.items()},outsider_top15_fraction=float(np.mean([v['outsider_top15_fraction'] for v in rec])),collapsed=int(sum(bool(v['collapsed']) for v in rec)),uncertainty='Context/anchor-row bootstrap; not fit-seed or certified full-family uncertainty. Exploratory mechanism only.')
    immutable(folder/'teachers.json',dict(status='complete',experiment_id='BDS-R2-teacher-targets-v2',registration=bind(REG),stitch=bind(p),contexts=[bind(p) for _,p in sorted(paths)],panels=panels,
      training_coverage=float((counts>0).mean()),overlap_rows=int((counts>1).sum()),overlap_coordinate_rms=float(np.sqrt(variance[counts>1].mean())),
      native_coordinate_rms=float(np.sqrt(np.mean((base-base.mean(0))**2))),coordinate_count_quantiles=np.quantile(counts,[0,.5,.9,.99,1]).tolist(),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
