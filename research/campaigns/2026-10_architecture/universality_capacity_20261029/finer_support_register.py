"""H24 draft: full-roster admission after consumed teacher caches close."""
from .common import *
from . import finer_support as study,finer_support_evaluate as evaluation,finer_support_performance as performance,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used,charged_cpu_seconds
from .operational import contract
import shutil,sys


def stages():
    jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def add(step,action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.004,gpu=False,fit=False,outputs=(),deps=()):
        name=f'58-finer-support-{step:02d}-{action}-{ds}'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=name,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/name/'receipt.json'
    add(0,'qualify',seconds=180,threads=4,memory=4,disk=.006,gpu=True,outputs=[study.QUAL])
    for ds in ('openalex','monet'):
        out=study.directory(ds)
        add(1,'prepare',ds,seconds=180,memory=10,disk=.010,outputs=[out/'prepare.json'],deps=[need(study.QUAL,'passed')])
        graph=add(2,'graphs',ds,seconds=600,threads=4,memory=10,disk=.035,gpu=True,outputs=[out/'graphs.json'],deps=[need(study.QUAL,'passed'),need(out/'prepare.json')])
        fit=add(3,'fit',ds,seconds=1800,memory=12,disk=.012,fit=True,outputs=[out/'fit-d3-attempt.json'],deps=[need(graph,None)])
        projection=add(4,'project',ds,seconds=3600,threads=4,memory=16,disk=.100,gpu=True,outputs=[out/'projection-attempt.json'],deps=[need(fit,None),need(study.QUAL,'passed')]);scores=[]
        for pop in study.POPULATIONS:
            these=[]
            for variant in study.VARIANTS:
                receipt=add(5,'attempt',ds,[pop,variant],seconds=600 if pop=='1000000' else 1800,memory=12,disk=.002,outputs=[out/(pop+'-'+variant+'-attempt.json')],deps=[need(projection,None)]);these.append(receipt);scores.append(receipt)
            add(6,'compare',ds,[pop],seconds=300,memory=6,disk=.004,outputs=[out/(pop+'-contrasts.json')],deps=[need(p,None) for p in these])
        add(7,'density',ds,seconds=300,memory=6,disk=.004,outputs=[out/'density-contrasts.json'],deps=[need(p,None) for p in scores])
        add(7,'movement',ds,seconds=180,memory=6,disk=.003,outputs=[out/'movement.json'],deps=[need(projection,None)])
        add(7,'performance',ds,seconds=600,threads=4,memory=12,disk=.004,gpu=True,outputs=[out/'performance.json'],deps=[need(projection,None),need(study.QUAL,'passed')])
    return jobs


def inputs():
    coarse=study.coarse.registry();fine=study.fine.registry();result={}
    for ds in ('openalex','monet'):
        old=coarse['inputs'][ds]
        value={k:old[k] for k in ('root_projection','cohort_projection','small_truth','current_truth','fixed_truth')}
        for k in value:assert value[k]==fine['inputs'][ds][k]
        value.update(small64_prepare=bind(study.fine.directory(ds)/'prepare.json'),large16_prepare=bind(study.coarse.directory(ds)/'prepare.json'),small64_fit=bind(study.fine.directory(ds)/'fit-d3.json'),small64_retained_arrays=bind(ROOT/f'retentions/closed-charts-h18-v1/{ds}-d3-clean1m-and-queries.npz'))
        value['baseline_profiles']={}
        for pop in study.POPULATIONS:
            value['baseline_profiles'][pop]=dict(small16=old['baseline_profiles'][pop]['d3'],small64=bind(study.fine.directory(ds)/(pop+'-d3_attraction.json')),large16_fixed=bind(study.coarse.directory(ds)/(pop+'-d3_fixed.json')),large16_dense=bind(study.coarse.directory(ds)/(pop+'-d3_dense.json')))
            assert value['baseline_profiles'][pop]['small16']==fine['inputs'][ds]['baseline_profiles'][pop]['d3_attraction']
            for b in value['baseline_profiles'][pop].values():assert read(checked(b))['status']=='complete'
        result[ds]=value
    paths=list(dict.fromkeys([str(__file__),study.__file__,evaluation.__file__,performance.__file__,*[b['path'] for b in coarse['sources']],*[b['path'] for b in fine['sources']]]))
    return coarse,fine,result,paths


def forecast():
    jobs=stages();terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        value=read(p);terminal.add(p.parent.name);cpu+=charged_cpu_seconds(value,p.parent);gpu+=value.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        value=read(p)
        if 'cpu_seconds' in value:assert 'category' in value and 'card' in value;cpu+=value['cpu_seconds'];gpu+=value.get('gpu_stage_seconds',0)
    pending=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:pending.append(j)
    nc=sum((j['seconds']+20)*(j['threads']+1) for j in jobs);ng=sum(j['seconds']+20 for j in jobs if j['gpu']);pc=sum((j['seconds']+20)*(j['threads']+1) for j in pending);pg=sum(j['seconds']+20 for j in pending if j['gpu'])
    f=dict(new_cpu_core_hours_bound=nc/3600,new_gpu_stage_hours_bound=ng/3600,campaign_cpu_core_hours_full_enrolled_bound=(cpu+pc+nc)/3600,campaign_gpu_stage_hours_full_enrolled_bound=(gpu+pg+ng)/3600,closed_cpu_core_hours=cpu/3600,closed_gpu_stage_hours=gpu/3600)
    actual=campaign_disk_used(ROOT)/GIB;disk=sum(j['disk'] for j in jobs)+.008;peak=actual+sum(j['disk_gib'] for j in pending)+disk+.2
    return dict(**f,actual_storage_gib=actual,new_retained_gib_bound=disk,prospective_storage_with_all_reservations_and_closeout_gib=peak,all_work_serial_seconds=sum(j['seconds']+20 for j in [*pending,*jobs]),fit_cutoff_conservative_seconds=sum(j['seconds']+20 for j in pending)+sum(j['seconds']+20 for j in jobs if j['action'] in ('qualify','prepare','graphs','fit')),free_primary_gib=shutil.disk_usage('/data').free/GIB,free_secondary_gib=shutil.disk_usage('/data2').free/GIB,free_root_gib=shutil.disk_usage('/').free/GIB,basis='Actual allocated bytes plus every full unfinished reservation, all new stage bounds and closeout. No prospective cleanup or materialized-reservation credit. Entire roster must fit even if all stages serialize.')


def register():
    assert not study.REG.exists();coarse,fine,inp,paths=inputs();jobs=stages()
    retirement=ROOT/'retentions/closed-support-charts-v1/complete.json';assert read(retirement)['status']=='complete'
    for p in (ROOT/'queue').glob('*.json'):
        if p.stem.startswith(('54-full-window-','57-chart-capacity-','07-chart-capacity-admit')):assert (ROOT/'jobs'/p.stem/'receipt.json').exists(),p.stem
    quals={**coarse['inherited_qualification'],**fine['inherited_qualification'],'fine_search':bind(study.fine.GPUQUAL),'dense_search':bind(study.coarse.QUAL)}
    for b in quals.values():assert read(checked(b))['status'] in ('passed','complete')
    with admission_lock(ROOT):
        f=forecast();assert f['campaign_cpu_core_hours_full_enrolled_bound']<232,('CPU full bounds',f);assert f['campaign_gpu_stage_hours_full_enrolled_bound']<24,('GPU full bounds',f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']<6,('Storage full bounds',f)
        assert f['free_primary_gib']-(f['prospective_storage_with_all_reservations_and_closeout_gib']-f['actual_storage_gib'])>=60 and f['free_secondary_gib']>=60 and f['free_root_gib']>=20,('Physical floors',f)
        clock=datetime.now(timezone.utc).timestamp();c=contract();assert clock+f['all_work_serial_seconds']<datetime.fromisoformat(c['new_work_cutoff_utc']).timestamp(),('Numerical cutoff',f);assert clock+f['fit_cutoff_conservative_seconds']<datetime.fromisoformat(c['new_fit_cutoff_utc']).timestamp(),('Fit cutoff',f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inp,qualifications=quals,kernel=coarse['kernel'],graph_seconds=600,projection_seconds=3600,source_roles={ds:study.atlas.registry()['datasets'][ds]['roles'] for ds in inp},completed_cache_retirement=bind(retirement),
            question='Does more training and insertion support change the value of a finer fixed atlas for unseen3D neighborhoods?',
            hypothesis='H18 held total65k support fixed while increasing16→64 charts. H20 increased support to262k at16 charts. Adding the missing64/262k native3D cell may resolve a support-by-partition interaction; persistent coverage exclusions may outweigh any local-detail gain.',
            fixed_roster='Both datasets, native3D only, existing depth-six64-window partition and nested262144 training support. Two new fitted atlas versions, each64 independently fitted charts. Exactly two insertion variants: original65536 anchors or all262144 in the same new geometry. No sweep or post-outcome narrowing.',
            architecture='Original65536-support2D overview, H18 tree, and H20 extra training root coordinates fixed exactly. Same200epochs/seed42 native3D, exact within-owner source15 graphs, full leaf negative pool and pinned UMAP. Source/fuzzy graph, local negative population, scale and work change with support/partition; not equal compute or pure parameter capacity. No learned sharing across scales.',
            controls='Reuse exact H14 small16, H18 small64, H20 large16 dense profiles at1M/4M/fixed-old1M. New large64 dense completes a specific2x2 support/partition endpoint comparison. Old-anchor variants at large16/64 provide sequential geometry/index decomposition; not every fitted-support/index combination.',
            roles='Same1024 exposed density families,5120 total query/calibration rows, fixed clean1M/4M identities and inherited FP32 source15 truth. No source arithmetic mixing with H22CPU64. Original coarse16 boundary cohorts fixed, fine-owner means descriptive. No new data/embedding/relationship type, draw/seed replication, confirmation or predecessor reserve.',
            qualification='Inherited qualified fit/search/FP64rank bytecode. New synthetic two-support64-owner source ties/self exclusion and independent singleton/reverse/duplicate placement. All true query/reference routes and parent-owner relations exact. Every scientific score uses full-reference calibration oracle across all64 owners; NumPy owner scalars explicitly serialized as int.',
            gates='Inherited usefulB15 lowerCI>.005, B2000 lowerCI>=-.005, zeroB15 upperCI<=.01 for main contrasts; interactions descriptive. No promotion. Full quality/tail/coverage/inverse/source-excess/density/cost profile is retained regardless of gate.',
            seams='Same64 sibling identities before/after added support. Both alignments use common original65536 training rows only, rootz0 gauge. Parent/sibling displacements, paired changes and version movement reported separately from independent-arrival invariance. Cross-depth sibling pairs not treated as identical seams.',
            performance='Source/PCA, fixed65koverview lookup,64routing, local search and32step attraction. Old64/new64old-anchors/new64dense,3alternating warm observations at1/32/256/1024; dense cold first. Minimal bytes distinct from prototype all-state RAM; no encoder/static index/render/network or latency-tail claim.',
            cost_gates='Graph:4*warm largest-training-leaf time*64+120 at600s. Projection:4*warm16384 both variants*(4M+5120)/16384+2*old4M sourceIO+180 at3600s. Score:4*calibration-pilot time*1024/pilotrows+60 at600/1800s. Fixed bounds, no automatic retry; failed stages charged.',
            stopping='Entire33-stage roster admitted together only after real resource closure, verified consumed-cache retirement and full caps/floors/serial-deadline checks. Independent datasets; failed fits yield unresolved projections and do not reject the family. Fits end by hour32, numerics35, closeout36.',
            uncertainty='Paired2000family intervals conditional on fixed fits/development roles, no fit/draw or simultaneous inference.',promotion='Not assessed',forecasts=f,stages=jobs))
        for d in jobs:
            if d['action']=='performance':module=MODULE+'.finer_support_performance';args=['run',d['dataset']]
            elif d['action'] in ('attempt','compare','density','movement'):module=MODULE+'.finer_support_evaluate';args=[d['action'],d['dataset'],*d['args']]
            else:module=MODULE+'.finer_support';args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths);j['research_phase']='larger_followup';j['priority']={'qualify':8,'graphs':12,'project':20,'performance':30}.get(d['action'],30);enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(f,indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
