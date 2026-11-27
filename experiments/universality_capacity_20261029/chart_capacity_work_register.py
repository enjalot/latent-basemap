"""Freeze H23 now; admit all cells only after real resource closure permits."""
from .common import *
from . import chart_capacity_work as study,chart_capacity_work_performance as performance,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used,charged_cpu_seconds
from .operational import contract
import shutil,sys


def stages():
    result=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def add(step,action,ds='shared',cell=None,seconds=180,threads=2,memory=8,disk=.004,gpu=False,fit=False,outputs=(),deps=()):
        name=f'57-chart-capacity-{step:02d}-{action}-{ds}'+('-'+cell if cell else '');result.append(dict(id=name,action=action,dataset=ds,cell=cell,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/name/'receipt.json'
    add(0,'qualify',seconds=180,threads=4,memory=4,disk=.006,gpu=True,outputs=[study.QUAL])
    for ds in ('openalex','monet'):
        out=study.directory(ds);fits=[]
        for cell,c in study.CELLS.items():fits.append(add(1,'fit',ds,cell,seconds=c['seconds'],threads=4,memory=10,disk=c['disk'],gpu=True,fit=True,outputs=[study.cell_dir(ds,cell)/'fit-attempt.json'],deps=[need(study.QUAL,'passed')]))
        projection=add(2,'project',ds,seconds=900,threads=4,memory=12,disk=.027,gpu=True,outputs=[out/'projection-attempt.json'],deps=[need(study.QUAL,'passed'),*[need(p,None) for p in fits]]);scores=[]
        for cell in study.CELLS:
            folder=study.cell_dir(ds,cell);scores.append(add(3,'score',ds,cell,seconds=600,memory=12,disk=.004,outputs=[folder/'score-attempt.json'],deps=[need(projection,None)]));add(3,'movement',ds,cell,seconds=180,memory=6,disk=.003,outputs=[folder/'movement-attempt.json'],deps=[need(projection,None)])
        add(4,'compare',ds,seconds=300,memory=6,disk=.005,outputs=[out/'contrasts.json'],deps=[*[need(p,None) for p in scores]])
        add(4,'performance',ds,seconds=600,threads=4,memory=12,disk=.004,gpu=True,outputs=[out/'performance.json'],deps=[need(projection,None),need(study.QUAL,'passed')])
    return result


def forecast(jobs):
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        r=read(p);terminal.add(p.parent.name);cpu+=charged_cpu_seconds(r,p.parent);gpu+=r.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        r=read(p)
        if 'cpu_seconds' in r:assert 'category' in r and 'card' in r;cpu+=r['cpu_seconds'];gpu+=r.get('gpu_stage_seconds',0)
    pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if p.stem not in terminal]
    nc=sum((j['seconds']+20)*(j['threads']+1) for j in jobs);ng=sum(j['seconds']+20 for j in jobs if j['gpu']);pc=sum((j['seconds']+20)*(j['threads']+1) for j in pending);pg=sum(j['seconds']+20 for j in pending if j['gpu']);actual=campaign_disk_used(ROOT)/GIB;newdisk=sum(j['disk'] for j in jobs)+.008;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2
    return dict(new_cpu_core_hours_bound=nc/3600,new_gpu_stage_hours_bound=ng/3600,closed_cpu_core_hours=cpu/3600,closed_gpu_stage_hours=gpu/3600,campaign_cpu_core_hours_full_enrolled_bound=(cpu+pc+nc)/3600,campaign_gpu_stage_hours_full_enrolled_bound=(gpu+pg+ng)/3600,actual_storage_gib=actual,new_retained_gib_bound=newdisk,prospective_storage_with_all_reservations_and_closeout_gib=peak,serial_all_stage_seconds=sum(j['seconds']+20 for j in [*pending,*jobs]),fit_cutoff_seconds=sum(j['seconds']+20 for j in pending if j['gpu'])+sum(j['seconds']+20 for j in jobs if j['action'] in ('qualify','fit')),free_primary_gib=shutil.disk_usage('/data').free/GIB,free_secondary_gib=shutil.disk_usage('/data2').free/GIB,free_root_gib=shutil.disk_usage('/').free/GIB,basis='Actualclosedcharges plus everyunfinishedfullstagebound, proposedfullroster, actualallocatedstorage plus everyfullreservation and.2GiBcloseout. Notmaterializedcredit. No scientificworkadmitted untilall checks pass.')


def failures(f):
    clock=datetime.now(timezone.utc).timestamp();c=contract();reasons=[]
    checks=[(f['campaign_cpu_core_hours_full_enrolled_bound']<232,'CPUfullbounds'),(f['campaign_gpu_stage_hours_full_enrolled_bound']<24,'GPUfullbounds'),(f['prospective_storage_with_all_reservations_and_closeout_gib']<6,'storagefullbounds'),(f['free_primary_gib']-(f['prospective_storage_with_all_reservations_and_closeout_gib']-f['actual_storage_gib'])>=60,'primaryfloor'),(f['free_secondary_gib']>=60,'secondaryfloor'),(f['free_root_gib']>=20,'rootfloor'),(clock+f['serial_all_stage_seconds']<datetime.fromisoformat(c['new_work_cutoff_utc']).timestamp(),'numericalcutoff'),(clock+f['fit_cutoff_seconds']<datetime.fromisoformat(c['new_fit_cutoff_utc']).timestamp(),'fitcutoff')]
    return [name for ok,name in checks if not ok]


def register():
    assert not study.REG.exists();pr=study.parent.registry();jobs=stages();paths=list(dict.fromkeys([str(__file__),study.__file__,performance.__file__,*[b['path'] for b in pr['sources']]]));inputs=pr['inputs'];targets={ds:bind(study.parent.directory(ds)/'targets.json') for ds in inputs};fits={ds:bind(study.parent.directory(ds)/'fit-d3.json') for ds in inputs};profiles={ds:bind(study.parent.directory(ds)/'d3-profile.json') for ds in inputs};projections={ds:bind(study.parent.directory(ds)/'projection.json') for ds in inputs};diagnostics={ds:bind(ROOT/'hierarchy'/ds/'chart-projector-diagnostic-v2/diagnostic.json') for ds in inputs};retirements=[bind(ROOT/f'retentions/closed-charts-{phase}-v1/complete.json') for phase in ('h14','h18')]
    for b in [*targets.values(),*fits.values(),*profiles.values(),*projections.values(),*diagnostics.values(),*retirements]:assert read(checked(b))['status']=='complete'
    admission_job=dict(id='07-chart-capacity-admit-v1',threads=2,gpu=False,seconds=60)
    with admission_lock(ROOT):
        admission_bounds=capacity_dimension.forecast([admission_job]);current=forecast(jobs);ownpeak=current['actual_storage_gib']+sum(read(checked(read(p)['spec']))['disk_gib'] for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists())+.004+.2;assert ownpeak<6 and shutil.disk_usage('/data').free/GIB-(ownpeak-current['actual_storage_gib'])>=60
        immutable(study.REG,dict(status='registered_pending_admission',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],parent=bind(study.parent.REG),inputs=inputs,source_roles=pr['source_roles'],target_inputs=targets,baseline_fits=fits,baseline_profiles=profiles,baseline_projections=projections,trigger_diagnostics=diagnostics,completed_cache_retirements=retirements,cells=study.CELLS,kernel=pr['kernel'],stages=jobs,
            question='Does greaterwidth or a largeroptimization budget reduce persistent3D chartapproximation error enough to improve unseen localdetail?',
            hypotheses='Width128→256 at4096updates may reduceapproximationlimits;4096→16384updates atwidth128 mayreduceoptimizationlimits. Either may leave/reversequerygeneralization orfine-detail error. Both aretestedindependentlyagainsttheoldsmall-shortstudent, acrossbothdatasets.',
            scope_revision='Earlier unregisteredproposal includedwide-long andfullinteraction. BeforeanyH23numericaloutcome, initialscopefixedtofournewfits:small-long/wide-short inbothdatasets. Wide-long explicitlydeferred tolearnwhether eitherintervention helpsbeforeaddingitscost; no interaction identified. Native3Donly; not a2Dcapacity orsharedscale claim.',
            architecture='Same16independent exactGELU768→width→width→3 heads, fixedseed42 initializationrule. Small-longinitialweightshashes mustequaloldsmall-short. Wideinitializationiswidth-specific, notfunction-preservingwidening. No sharedlearnedparameters acrosscharts/scales.',
            training='Samefrozen196608extra reservedinputs andH20dense262kteacherfunction labels; totalexposure458752, no newtargets. Sameperchart/axisnorm exactly, Adamdefaults,256replacementrowsperowner perupdate withRNG301021, sumownerMSE andglobalgradientclip5. Cosine.001→.00001 overdeclaredhorizon. HorizonchangesLRschedule, notpureextrasteps; equalupdatesnot equalcompute.',
            qualification='Actualwidth128/256 full768inputsynthetic fixture, exactmodel/Adam/RNGresume throughshared8-stephorizon, canonical16x256 singleton/reverse/duplicate/reload equality. SameH21 qualifiedFP64rank/evaluation bytecode clonedprivately withcellnamespace; movementstatus reflectsdeclared3Donlyscope. Fullreference16owner calibrationoracles unchanged.',
            roles='Same1024exposed densityfamilies,5120dev/calqueries and1Mcleanrefs, exactoldoverview/owners/teachertruth. No newdata/embedding/graph/draw/seedreplication, confirmation orreserve. H22outcomes not usedforselection; onlyterminalGPUstage receipt releasesactualresource accounting.',
            controls='Exactoldsmall-shortfit/profiles anddenseH20teacher. Fournewcellsroster fixedbeforeoutcomes. Fullquality/tails/zero/coverage/inverse/sourceexcess/density/cohorts, training/queryMSE, teacher-neighborfidelity, sampledparent/siblingdisagreement andcomplete source-to-coordinatecost.',
            gates=dict(teacher_preservation=pr['gates']['amortization'],student_improvement='InheritedusefulB15lowerCI>.005;B2000lowerCI>=-.005;zeroB15upperCI<=.01. No promotion.',wide_short_vs_small_long='Descriptive; capacity/work differ, no interaction identified.'),
            performance='Native3Dteacher,oldsmall-short andvalidnewcells; threealternatingorderedwarm1/32/256/1024requests including source/PCA, old65krootlookup,routingandlocaloperation. Coldwide-shortifvalidelse small-long, validity-onlyroster. Rootindexstillneeded. Prototypeallmodelsresident,minimalstate reportedseparately. Encoder/staticindex/render/networkexcluded.',
            checkpoint='Atomicmodel/Adam/RNGcheckpointat64andevery1024updates,finalcheckpoint+weightsretained. Perfitdisk includesbothold/newatomiccheckpoints: .043GiBsmall,.100GiBwide. Syntheticresumequalified; realcontinuationrequiresnewboundedidentity.',
            cost_gates='Fit4*actualfirst64trainingupdate mean*remainingupdates+90 at1800s;pilotupdatescountinhorizon. Jointprojection4*warm16384allmodels*(1M+5120)/16384+2*old4MsourceIO/4+120 at900s. OriginalH21calibrationscore4xpilot+60 at600s. No gate/bound/role changes afteroutcomes.',
            stopping='All19numericalstages admittedtogether onlyafteractualH22MONETreceipt andcompleteforecast fitcaps/floors/deadlines. An admissionfailure remainsunresolvedwithconcreteforecast,no partialrosters/automaticretry. Fitsbeforehour32,numerics35,closure36. Failedfits independent,onlyvalidmodelsprojected.',
            uncertainty='Conditional2000family intervals onfixedfits/developmentroles; no fit/draw or simultaneous inference.',promotion='Not assessed',planned_unadmitted_forecast=current,current_admission_failures=failures(current),admission_job_bounds=admission_bounds))
        j=spec(admission_job['id'],MODULE+'.chart_capacity_work_register',['admit'],threads=2,memory=2,seconds=60,disk=.004,outputs=[study.ADMISSION],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='preparation');enqueue(j,[dict(path=str(ROOT/'jobs/54-full-window-02-run-monet/receipt.json'))])
    print(json.dumps(dict(status='registered_pending_admission',planned_full_bounds=current,currently_failing=failures(current),admission_dependency='TerminalMONET H22GPUstage receipt, notitsqualityoutcomes'),indent=2))


def admit():
    r=study.registry();assert r['status']=='registered_pending_admission';jobs=r['stages'];assert jobs==stages()
    with admission_lock(ROOT):
        f=forecast(jobs);reasons=failures(f)
        if reasons:immutable(study.ADMISSION,dict(status='complete',admitted=False,scientific_status='unresolved',registration=bind(study.REG),reasons=reasons,forecast=f,scope='No H23numericaljobs enqueued. Ceilings are notscientific rejection;noautomaticretry.',created_utc=now()));return
        paths=[b['path'] for b in r['sources']]
        for d in jobs:
            if d['action']=='performance':module=MODULE+'.chart_capacity_work_performance';args=['run',d['dataset']]
            elif d['action'] in ('score','movement'):module=MODULE+'.chart_capacity_work';args=['evaluate',d['action'],d['dataset'],d['cell']]
            else:module=MODULE+'.chart_capacity_work';args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+([] if d['cell'] is None else [d['cell']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths);j['priority']={'qualify':8,'fit':12,'project':20,'performance':30}.get(d['action'],30);j['research_phase']='larger_followup';enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ADMISSION,dict(status='complete',admitted=True,registration=bind(study.REG),forecast=f,jobs=[d['id'] for d in jobs],created_utc=now()));immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),admission=bind(study.ADMISSION),created_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
