"""Prospective full-roster H31 registration."""
from .common import *
from . import local_affine_v2 as study, local_affine_evaluate_v2 as evaluation, local_affine_performance_v2 as performance
from . import chart_capacity_work_register as budgets
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import resource,sys


def draft():
    parent=study.teacher.registry();inputs={}
    for ds in ('openalex','monet'):
        out=study.teacher.directory(ds);base=parent['inputs'][ds]
        inp=dict(prepare=bind(out/'prepare.json'),fit=bind(out/'fit-d3.json'),coordinates=read(out/'fit-d3.json')['coordinates'],
            root_projection=base['root_projection'],cohort_projection=base['cohort_projection'],
            teacher_projection=bind(out/'projection-d3.json'),teacher_movement=bind(out/'movement-d3.json'),
            teacher_retention=bind(ROOT/'retentions/closed-support-charts-v1/complete.json'),
            teacher_arrays=bind(ROOT/'retentions/closed-support-charts-v1'/f'{ds}-d3-clean1m-and-queries.npz'),
            baseline_profiles={pop:bind(out/(pop+'-d3_dense.json')) for pop in study.POPULATIONS},
            small_truth=base['small_truth'],current_truth=base['current_truth'],fixed_truth=base['fixed_truth'])
        for key,b in inp.items():
            if key=='baseline_profiles':
                for binding in b.values():assert read(checked(binding))['status']=='complete'
            else:checked(b)
        inputs[ds]=inp
    inherited=read(ROOT/'registrations/hierarchy-cross-parent-seams-v1.json')
    paths=list(dict.fromkeys([__file__,study.__file__,evaluation.__file__,performance.__file__,budgets.__file__,
        *[str(RUNTIME/p) for p in ('jobs.py','scheduler_v3.py','operational.py')],*[b['path'] for b in inherited['sources']]]))
    jobs=[]
    def add(step,action,ds='shared',seconds=180,threads=2,memory=8,disk=.004,gpu=False,outputs=(),deps=()):
        jid=f'67-local-affine-v2-{step:02d}-{action}-{ds}'
        jobs.append(dict(id=jid,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,
            gpu=gpu,fit=False,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    def terminal(path):return dict(path=str(path))
    qual=add(0,'qualify',threads=4,memory=6,gpu=True,outputs=[study.QUAL])
    for ds in inputs:
        out=study.directory(ds)
        small=add(1,'project_small',ds,seconds=1200,threads=4,memory=12,disk=.024,gpu=True,outputs=[out/'small-attempt.json'],deps=[terminal(qual)])
        score=add(2,'score_small',ds,seconds=600,memory=8,disk=.004,outputs=[out/'small-score-attempt.json'],deps=[terminal(small)])
        large=add(2,'project_large',ds,seconds=2400,threads=4,memory=12,disk=.006,gpu=True,outputs=[out/'large-attempt.json'],deps=[terminal(small)])
        add(3,'compare',ds,seconds=300,memory=6,disk=.004,outputs=[out/'contrasts.json'],deps=[terminal(score),terminal(large)])
        add(2,'movement',ds,seconds=180,memory=4,disk=.003,outputs=[out/'movement.json'],deps=[terminal(small)])
        add(3,'performance',ds,seconds=600,threads=4,memory=10,disk=.003,gpu=True,outputs=[out/'performance.json'],deps=[terminal(small)])
    return parent,inputs,paths,jobs


def inspect():
    _,_,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecasts=f,failures=budgets.failures(f)),indent=2))


def register():
    start=resource.getrusage(resource.RUSAGE_SELF)
    assert not study.REG.exists()
    parent,inputs,paths,jobs=draft()
    previous=ROOT/'registrations/hierarchy-local-affine-v1.json'
    prior=read(previous)
    assert prior['inputs']==inputs and prior['kernel']==parent['kernel']
    prior_receipts=[]
    for stage in prior['stages']:
        p=ROOT/'jobs'/stage['id']/'receipt.json'
        v=read(p)
        assert v['status']==('failed' if stage['action']=='qualify' else 'complete')
        prior_receipts.append(bind(p))
    for ds in inputs:
        old=ROOT/'hierarchy'/ds/'local-affine-v1'
        assert not (old/'small-projection.json').exists() and not (old/'large-projection.json').exists()
    role_parent=ROOT/'registrations/hierarchy-finer-support-v1.json'
    source_roles=read(role_parent)['source_roles']
    for b in source_roles.values():checked(b)
    quals=[bind(study.teacher.QUAL),bind(ROOT/'reports/hierarchy-finer-full-population-qualification-v1.json')]
    assert all(read(checked(b))['status']=='passed' for b in quals)
    prospective=ROOT/'audits/local-affine-prospective-review-v2.json'
    assert read(checked(bind(prospective)))['status']=='passed'
    assert read(prospective)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(study.teacher.REG),sources=[bind(p) for p in paths],
            previous_attempt=bind(previous),previous_terminal_receipts=prior_receipts,
            qualification_repair='The original syntheticidentical case used zero sourcevectors, invalid for cosine search. Replace only thatfixture with identicalunitfirstaxis vectors, preserving exactlyzero localreconstruction variance. Mappingequation, solver, controls, roles, bounds andqualitygates unchanged; new qualification, output namespace and experimentidentity. No datasetoutcome was obtained in v1; failed and dependency-unresolved attempts remain charged. This is one bounded numerical repair, not scientific replication.',
            inputs=inputs,source_roles=source_roles,source_role_parent=bind(role_parent),kernel=parent['kernel'],inherited_qualifications=quals,
            prospective_review=bind(prospective),stages=jobs,forecasts=f,
            question='Can a fixed source-local affine arrival function preserve useful detail in the same native3D atlas?',
            hypothesis='Local source reconstruction weights may transfer nativechart geometry better than positive barycentric interpolation or iterative attraction; negative weights may instead cause extrapolation, crowding or seams. Both datasets and all planned population readouts remain fixed regardless of sign.',
            mapping='Native3D16windows/262144support/old65536support2Doverview, nativegeometry, memberships, source15neighbors and full-source targets frozen. Sourcevectors are the existingFP32values, converted exactly toFP64. For D=X_neighbors−q and C=DD^T, solve(C+.001*trace(C)*I)u=1 and normalize w=u/sum(u); zero trace gives uniformweights. Output=sum(w*nativecoordinates), FP64 thenFP32. Negativeweights permitted; no clipping, tuned ridge, neighbor-count sweep or refitting. This is an arrival function for unseenIDs; fitted anchor coordinates stayfixed.',
            controls='Exact original geometry.interpolation exponential positive weights on the identical15neighbors; existing H20dense32-step attraction profiles. Recompute oldteacher querycoords exactly to validate anchors. No newgraph, traininglabels, nativefit, modelcapacity or learned scale sharing. New insertion versions may move coordinates relative to the oldmethod; each newversion is frozen as referencepopulation grows.',
            roles='Same existing embeddings/source training support,1M/4Mclean referenceprefixes,5120development/calibration queries and1024exposed family readouts. OriginalFP32source truth matches H20 in all threepopulations; fixedold1Mtargets at4M separate competition from targetreplacement. No datasetcollection, originalDINO extension, confirmation, freshpredecessor outcome, sealedreserve or seed/drawreplication.',
            qualification='Canonical padded256FP64BMM/solve, CPUFP64independent solver oracle at2e-6coordinate/1e-10weight tolerances, random/identical/rankdeficient23/768input fixtures, exact barycontrol, singleton/reverse/duplicate/reload invariance. Everyactual solver checks normalization,finite outputs,relative residual<1e-12 and regularizedobjective no worse than bary within1e-10*(1+objective). Everyqualityprofile uses all16owner fullreference dense rank oracles.',
            mechanics='Retain per-query weights and source reconstruction/solver statistics; referencecounts/sums/extrema and fixedL1weight histograms, negativeweightfraction and coordinatebox extrapolation. Trace-scaledridge gives a bounded regularizedGram condition in exactarithmetic; this is not a universalquality guarantee.',
            evaluation='Allsixbudgets, tails, zero recovery, coverage, density/collisions, inverse budgets, source excess, original boundary cohorts and conditional2000family intervals. Paired affine-minus-bary, affine-minus-attraction and bary-minus-attraction at1M/4M/fixedold1M. Exactoldprefix and fixedtarget rankmonotonicity checked. Sampled root/sibling/versionmovement use unchangednativeframes; no continuityclaim.',
            gates=dict(useful_B15='lower conditionalCI >.005',B2000_guard='lowerCI >=−.005',zero_B15_guard='upperCI <=.01',promotion='Not assessed'),
            storage='Retain explicit1Mcoordinates for bothnewfunctions and allqueries. The4Mcontinuation loads thisexactprefix and maps only theadditional3M; full4Marrays remain ordinaryRAM and are notexported. Persist fullarrayhashes/prefixreplay checks and completeperquery evidence. No missingcache aliases, futurecleanup credit or unaccounted source/targetconstruction.',
            execution='Independent CPU1Mscoring/movement and GPU4Mcontinuation. To fitstorage, dependent4Mcurrent/fixed scoring occurs inside theprojection worker with its wholeGPUlease charged; CPUcontrast jobs remain independent. No blanket CPU-scoring GPU pause.',
            costs='Qualification180GPU seconds; eachdataset1Mprojection1200GPU,1Mscore600CPU,4Mcontinuation2400GPU includingdependentCPUscore,compare300CPU,movement180CPU,performance600GPU. Forecast4*warm16384placement*newrows/16384+2*old4MsourceIO*(newrows/4M)+90small/600large mustfitremainingstage. Eachscore additionally4*calpilot*1024/pilotrows+45. Allfailedattempts,pilots,source/PCA anddependentCPUtimecharged.',
            serving='Threeordered alternatingrequests for eachmethod at1/32/256/1024calibrationarrivals, actualsource/PCA,65krootlookup,routing,15sourceanchorlookup andlocaloperation. Affine implementationalso computesbarycontrol andsolverdiagnostics; its cost is a prototypeupperbound, not optimizedspeed. Encoder, staticcoordinateindex, rendering/network excluded; no latencytail claim.',
            stopping='All13stages admitted together beforeoutcomes underfullCPU/GPU/diskreservations andexistingcutoffs. No fit, allnumericsbyhour35,closeouthour36. Qualification/costfailure leaves affectedpopulation/function unresolved; no unchangedautomaticretry, parameter sweep or silentextension. Otherdataset/CPUworkindependent.',
            uncertainty='Fixed maps and exposed1024families, notfit/drawvariability or simultaneous inference; source geometry is not semantic truth.',promotion='Not assessed'))
        for d in jobs:
            module=MODULE+'.local_affine_v2'
            if d['action'] in ('score_small','compare','movement'):module=MODULE+'.local_affine_evaluate_v2'
            elif d['action']=='performance':module=MODULE+'.local_affine_performance_v2'
            args=[('run' if d['action']=='performance' else d['action'])]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],
                outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['priority']={'qualify':10,'project_small':12,'project_large':20,'performance':30}.get(d['action'],20)
            j['research_phase']='larger_followup';enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/local-affine-preparation-v2.json',dict(card='U8',category='preparation',cpu_seconds=max(30.,u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1),
        gpu_stage_seconds=0.,scope='Prospective implementation/identity/resource review and registration; numerical qualification queued separately.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecasts=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
