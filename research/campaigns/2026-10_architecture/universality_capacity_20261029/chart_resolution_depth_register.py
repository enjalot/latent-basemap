"""Prospective whole-roster admission for independent H37 objective/depth controls."""
from .common import *
from . import chart_resolution_depth as study, chart_resolution_depth_performance as performance
from . import chart_capacity_work_register as budgets
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
import sys


def draft():
    prior=study.prior.registry();ledger=ROOT/'retentions/closed-student-state-v1/complete.json';retirement=read(ledger)
    assert retirement['status']=='complete' and retirement['final_inference_models_preserved']
    baseline_fits={};baseline_profiles={};targets={};retained={}
    for ds in ('openalex','monet'):
        d=ROOT/'hierarchy'/ds/'chart-supervision-v1';cell=d/'broad_supervision'
        baseline_fits[ds]=bind(cell/'fit-d3.json');baseline_profiles[ds]=bind(cell/'d3-profile.json');targets[ds]=bind(d/'targets.json')
        projection=read(cell/'projection.json')
        item=next(i for i in retirement['retired_artifacts'] if i['original']==projection['arrays'])
        assert item['manifest']==bind(cell/'projection.json')
        retained[ds]=item['retained_queries'];checked(retained[ds])
        for k in ('weights','normalization'):checked(read(checked(baseline_fits[ds]))[k])
        checked(read(checked(baseline_profiles[ds]))['per_query']);checked(read(checked(targets[ds]))['targets'])
        for b in prior['inputs'][ds].values():
            if isinstance(b,dict) and 'path' in b:checked(b)
    paths=list(dict.fromkeys([__file__,study.__file__,performance.__file__,budgets.__file__,
        *[str(RUNTIME/p) for p in ('jobs.py','scheduler_v3.py','operational.py')],*[b['path'] for b in prior['sources']]]))
    return prior,dict(baseline_fits=baseline_fits,baseline_profiles=baseline_profiles,targets=targets,
        retained_baseline_queries=retained,retirement=bind(ledger),components={ds:bind(PREV/'data'/ds/'components.u32.npy') for ds in targets}),paths


def stages():
    result=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def add(step,action,ds='shared',cell=None,seconds=180,threads=2,memory=6,disk=.003,gpu=False,fit=False,outputs=(),deps=()):
        jid=f'75-chart-resolution-depth-{step:02d}-{action}-{ds}'+('-'+cell if cell else '')
        result.append(dict(id=jid,action=action,dataset=ds,cell=cell,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,
            outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    add(0,'qualify',seconds=120,threads=4,memory=4,disk=.001,gpu=True,outputs=[study.QUAL])
    for ds in ('openalex','monet'):
        out=study.directory(ds);qual=need(study.QUAL,'passed')
        weights=add(1,'weights',ds,seconds=600,threads=2,memory=6,disk=.007,outputs=[out/'weights.json'])
        fits=[]
        for cell,config in study.CELLS.items():
            deps=[qual]+([need(weights,None)] if cell=='resolution' else [])
            fits.append(add(2,'fit',ds,cell,seconds=config['seconds'],threads=4,memory=20,disk=config['disk'],gpu=True,fit=True,
                outputs=[study.cell_dir(ds,cell)/'fit-attempt.json'],deps=deps))
        projection=add(3,'project',ds,seconds=600,threads=4,memory=12,disk=.023,gpu=True,
            outputs=[out/'projection-attempt.json'],deps=[qual,*[need(p,None) for p in fits]])
        scores=[]
        for cell in study.CELLS:
            folder=study.cell_dir(ds,cell)
            scores.append(add(4,'score',ds,cell,seconds=600,memory=12,disk=.004,outputs=[folder/'score-attempt.json'],deps=[need(projection,None)]))
            add(4,'movement',ds,cell,seconds=180,memory=6,disk=.002,outputs=[folder/'movement-attempt.json'],deps=[need(projection,None)])
        add(5,'compare',ds,seconds=300,memory=6,disk=.003,outputs=[out/'contrasts.json'],deps=[need(p,None) for p in scores])
        add(5,'performance',ds,seconds=450,threads=4,memory=12,disk=.004,gpu=True,outputs=[out/'performance.json'],deps=[need(projection,None),qual])
    return result


def forecast():
    jobs=stages();f=budgets.forecast(jobs)
    f['fit_cutoff_seconds']+=sum(j['seconds']+20 for j in jobs if j['action']=='weights')
    f['basis']+=' Conservatively add both CPU weight-construction prerequisites before fit cutoff; depth is scientifically independent of them.'
    f['largest_new_stage_disk_gib']=max(j['disk'] for j in jobs)
    f['prospective_storage_plus_one_largest_materializing_stage_gib']=f['prospective_storage_with_all_reservations_and_closeout_gib']+f['largest_new_stage_disk_gib']
    return f


def inspect():
    _,_,paths=draft();f=forecast()
    print(json.dumps(dict(sources=len(paths),stages=len(stages()),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();prior,meta,paths=draft();jobs=stages()
    review=ROOT/'audits/chart-resolution-depth-prospective-review-v1.json';v=read(review)
    assert v['status']=='passed' and v['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=forecast();assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_plus_one_largest_materializing_stage_gib']<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=prior['inputs'],source_roles=prior['source_roles'],
            **meta,parent=bind(study.prior.REG),cells=study.CELLS,kernel=prior['kernel'],stages=jobs,forecasts=f,prospective_review=bind(review),
            question='At fixed broader teacher supervision and work, do local-resolution loss weights or a nearly matched-parameter deeper function preserve more useful3D detail?',
            hypotheses=['H25 average coordinate error may underweight precision in dense teacher neighborhoods. Fixed training-only inverse-radius weights can improve dense-region teacher fidelity, at a possible sparse-region or broad-geometry cost.',
                'Independent of loss weighting, a deeper nonlinear function with nearly the same parameter count may approximate the fixed native placement function better. A failed resolution objective does not gate this architecture investigation.'],
            design='Both datasets and both interventions predeclared. Common H25 baseline:16 independent768→128→128→3 heads,737856existing extra-training teacher labels,16384updates. Resolution changes only fixed point weights in normalizedMSE at exactly the same initialization. Depth keeps originalMSE and uses768→115→115→115→3:1847408parameters versus1845296(+0.11445%). No combined arm, objective-depth interaction, shared scale parameters or parameter-perfect match is claimed.',
            resolution='Within each fixed training window, exact-eps cKDTree16th including-self radius equals self-excluded15th radius (zero ties explicitly qualified). Native teacher-coordinate radius2; medianpositive radius2/max(radius2,median*1e-6),clip[1/16,16],then per-window mean1,float32. Final normalized bounds can differ from clip endpoints. Fullfloat64 radius hashes,32dense witnesses perowner and retainedfloat32radii/weights. No input from query/reference coordinates or quality outcomes. One fixed recipe; no clipping/k sweep.',
            training='Same normalized targets, axis mean/scale, teacher/overview/router, source vectors, support and737856row order asH25. Balanced256samples/owner/update with replacement; RNG301021,seed42initialization rule,Adamdefault,.001→.00001 cosine16384,globalclip5. Resolutioninitialparameterhashes exactH25; deepershape uses same rule/seed but is not function-preserving. Equalupdates, not equalcompute. Baseline fulltrainingMSE must replay exactly onall737856rows.',
            roles='All labels from reservedA1M rows262144:1000000,disjointtraining/query/referencefamilies. Reuse same5120querypack,1024exposeddevelopmentfamilies, separate1024costcal and1Mcleanreferences. Original262kteacher fixed. No dataset/embedding/graph collection, newsemanticrelationship, seed/drawreplication, confirmation or predecessorreserve. Upstreamencoder/PCA exposure inherited.',
            independence='CPUtrainingweight construction independentofGPUqualification. Resolution fit requiresvalidweights; depthfit doesnot. Eachdataset andcell getsone boundedattempt. Projection/evaluation proceed withavailablevalidcells, preserving missingcomparisons asunresolved. No failed scientific utilitygate suppresses anothercell.',
            qualification='Synthetic duplicate/zero-radius denseoracle and permutation checks; weights at1 reproduce original coordinateMSE updates exactly. Bothactualarchitectures fullmodel/Adam/RNGexactresume, canonical16x256 singleton/reorder/duplicate/reload parity. Independent all16owner fullrankoracles inunchangedH21score; actualbaselineMSE andcalibrationproductioncoordinates exact. Trainingradius oracle tolerance2e-12relative/2e-14absolute coversFP64rounding only; scientificranking tolerancesunchanged.',
            evaluation='Sixbudgets,tails,zero,coverage,inverse reachability,sourceexcess,density/collisions,candidatecounts,source/overviewboundary andownergroups. Teacher-neighborretention, querynormalizedMSE/nativeerror/errorperteacher15radius, fixedteacher-radiusquartiles andtrainingerrors. Quartiles descriptive evaluationcohorts, no tuning. Full root/sibling/teacher movement andwhole source/PCA/root/route/localrequest costs.',
            gates=dict(primary_student_improvement='For each newcell versusH25: B15lowerCI>.005,B2000lowerCI>=-.005,zeroB15upperCI<=.01.',
                teacher_preservation='Eachcell minusnativeH20teacher: B15/B250/B2000lowerCI>=-.005,zeroB15upperCI<=.01. Utility andmechanismreportedseparately; failure notfamilyrejection.'),
            costs='Full new21stageroster reserves2.0GPU-stagehours includingcontrollerallowance. Allconstruction/evaluation/failurescharged; retainedH25labelconstruction andteachers remaininherited, notfree. Performanceuses explicit retained H25queryartifact, never retiredreferencecache. Retainnewfullcheckpoints/models and1Mreferencepredictions for independentCPUevaluation.',
            stopping='Weights600s:4*largestwindow complete radius/oracle time*15+30; fit1200s:4*first64actualupdate time*remainingupdates/64+90; project600s:4*warm16384bothmodels*(1M+5120)/16384+2*old4MIO/4+120; unchangedscore600s4xcal+60. Allwholebounds, actualstorage+fullreservations+.2GiBcloseout plusoneadditional.043GiBmaterializingstage mustfit beforeenrollment. Originalfit/numerical/closeoutcutoffsunchanged. No unchangedretry, automaticparameterchange, earlyqualityselection orsilentextension.',
            uncertainty='Conditional2000familyintervals onfixedfits/exposedroles, not fit/draw variation, simultaneousinference orconfirmation. Threeorderedhosttimings are notlatencytails. Budgetexhaustion leavescomparisonsunresolved.',promotion='Not assessed'))
        for d in jobs:
            if d['action']=='performance':module=MODULE+'.chart_resolution_depth_performance';args=['run',d['dataset']]
            elif d['action'] in ('score','movement'):module=MODULE+'.chart_resolution_depth';args=['evaluate',d['action'],d['dataset'],d['cell']]
            else:module=MODULE+'.chart_resolution_depth';args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+([] if d['cell'] is None else [d['cell']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],
                outputs=d['outputs'],card='U4',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']={'qualify':8,'weights':9,'fit':14,'project':20}.get(d['action'],30)
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
