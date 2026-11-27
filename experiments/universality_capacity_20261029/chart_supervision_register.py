"""H25 prospective full-roster admission; no scientific execution before checks."""
from .common import *
from . import chart_supervision as study,chart_supervision_performance as performance,chart_capacity_work as prior,chart_capacity_work_register as accounting
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import numpy as np
import copy,sys,resource


def prepare_inputs():
    """Metadata-only explicit view of the already verified retained teacher prefix."""
    started=resource.getrusage(resource.RUSAGE_SELF);ledger=ROOT/'retentions/closed-support-charts-v1/complete.json';closed=read(ledger);assert closed['status']=='complete'
    for ds in ('openalex','monet'):
        out=study.directory(ds);out.mkdir(parents=True,exist_ok=True);p=out/'teacher-retained-input.json'
        if p.exists():
            v=read(p);checked(v['arrays']);checked(v['retention']);continue
        original=ROOT/'hierarchy'/ds/'local-support-v1/projection-d3.json';pr=read(original);item=next(i for i in closed['retired_artifacts'] if i['original']==pr['arrays']);arrays=item['retained_exact_prefix_and_queries'];a=np.load(checked(arrays))
        for member in item['members']:
            v=a[member['name']];assert list(v.shape)==member['retained_shape'] and str(v.dtype)==member['dtype'] and hashlib.sha256(v.tobytes()).hexdigest()==member['retained_array_sha256']
        assert a['reference_dense'].shape==(1000000,3) and a['queries_dense'].shape==(5120,3)
        immutable(p,dict(status='complete',arrays=arrays,retention=bind(ledger),original_projection=bind(original),reference_rows=1000000,queries=5120,scope='Explicit exact retained1M reference prefix plus all query/alignment members. Original4M payload retired; this manifest doesnotalias orclaimthatmissingpayload. Numerical H21 movement/serving code needs onlythe retainedqueries.',created_utc=now()))
    end=resource.getrusage(resource.RUSAGE_SELF);charge=ROOT/'accounting/chart-supervision-input-preparation-v1.json'
    if not charge.exists():immutable(charge,dict(card='U8',category='preparation',cpu_seconds=max(10.,end.ru_utime+end.ru_stime-started.ru_utime-started.ru_stime+1),gpu_stage_seconds=0.,created_utc=now(),scope='Verify completedretention hashes and create explicitteacher1M/query inputmanifests; no new scientificcoordinates or outcomes.'))


def inputs():
    pr=study.parent.registry();earlier=prior.registry();inp={};meta={k:{} for k in ('old_targets','baseline_fits','baseline_profiles','baseline_projections','short_profiles')}
    for ds in ('openalex','monet'):
        old=pr['inputs'][ds];inp[ds]={k:copy.deepcopy(old[k]) for k in ('support_prepare','root_projection','cohort_projection','truth','teacher_fit_d3')}
        inp[ds].update(teacher_projection_d3=bind(study.directory(ds)/'teacher-retained-input.json'),baseline_profiles={'d3':old['baseline_profiles']['d3']})
        out=prior.cell_dir(ds,'small_long');meta['old_targets'][ds]=bind(study.parent.directory(ds)/'targets.json');meta['baseline_fits'][ds]=bind(out/'fit-d3.json');meta['baseline_profiles'][ds]=bind(out/'d3-profile.json');meta['baseline_projections'][ds]=bind(out/'projection.json');meta['short_profiles'][ds]=bind(study.parent.directory(ds)/'d3-profile.json')
        for name,items in meta.items():assert read(checked(items[ds]))['status']=='complete'
        oldtarget=np.load(checked(read(checked(meta['old_targets'][ds]))['targets']));norm=np.load(checked(read(checked(meta['baseline_fits'][ds]))['normalization']));assert len(oldtarget['owner'])==study.OLD_STUDENT_COUNT
        groups=[np.flatnonzero(oldtarget['owner']==i) for i in range(16)];mean=np.stack([oldtarget['d3'][g].astype(np.float64).mean(0) for g in groups]);scale=np.stack([np.maximum(oldtarget['d3'][g].astype(np.float64).std(0),1e-6) for g in groups]);assert np.array_equal(mean,norm['mean']) and np.array_equal(scale,norm['scale'])
        checked(read(checked(inp[ds]['teacher_projection_d3']))['arrays'])
    paths=list(dict.fromkeys([__file__,study.__file__,performance.__file__,*[b['path'] for b in earlier['sources']]]))
    return pr,inp,meta,paths


def stages():
    result=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def add(step,action,ds='shared',cell=None,seconds=180,threads=2,memory=8,disk=.004,gpu=False,fit=False,outputs=(),deps=()):
        jid=f'60-chart-supervision-{step:02d}-{action}-{ds}'+('-'+cell if cell else '');result.append(dict(id=jid,action=action,dataset=ds,cell=cell,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/jid/'receipt.json'
    add(0,'qualify',threads=4,memory=4,disk=.006,gpu=True,outputs=[study.QUAL])
    for ds in ('openalex','monet'):
        out=study.directory(ds);cell='broad_supervision';folder=study.cell_dir(ds,cell);qual=need(study.QUAL,'passed')
        target=add(1,'targets',ds,seconds=900,threads=4,memory=20,disk=.024,gpu=True,outputs=[out/'targets.json'],deps=[qual])
        fit=add(2,'fit',ds,cell,seconds=1800,threads=4,memory=20,disk=.043,gpu=True,fit=True,outputs=[folder/'fit-attempt.json'],deps=[qual,need(out/'targets.json')])
        projection=add(3,'project',ds,seconds=900,threads=4,memory=12,disk=.014,gpu=True,outputs=[out/'projection-attempt.json'],deps=[qual,need(fit,None)])
        score=add(4,'score',ds,cell,seconds=600,memory=12,outputs=[folder/'score-attempt.json'],deps=[need(projection,None)])
        add(4,'movement',ds,cell,seconds=180,memory=6,disk=.003,outputs=[folder/'movement-attempt.json'],deps=[need(projection,None)])
        add(5,'compare',ds,seconds=300,memory=6,disk=.005,outputs=[out/'contrasts.json'],deps=[need(score,None)])
        add(5,'performance',ds,seconds=600,threads=4,memory=12,gpu=True,outputs=[out/'performance.json'],deps=[need(projection,None),qual])
    return result


def forecast():
    jobs=stages();f=accounting.forecast(jobs)
    # H23 had no target-construction prerequisites. Both new target stages
    # must finish before these fits, so include their full bounds explicitly.
    f['fit_cutoff_seconds']+=sum(j['seconds']+20 for j in jobs if j['action']=='targets')
    f['basis']+=' H25 fit cutoff also includes both prerequisite target-construction stages.'
    return f


def inspect():print(json.dumps(dict(forecast=forecast(),failures=accounting.failures(forecast())),indent=2))


def register():
    assert not study.REG.exists();pr,inp,meta,paths=inputs();jobs=stages()
    with admission_lock(ROOT):
        f=forecast();reasons=accounting.failures(f);assert not reasons,reasons
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],parent=bind(study.parent.REG),capacity_work_parent=bind(prior.REG),inputs=inp,source_roles=pr['source_roles'],**meta,cells=study.CELLS,kernel=pr['kernel'],stages=jobs,forecasts=f,
            question='Does broader supervised exposure improve the same fixed3D chart function at the same training-update budget?',
            hypothesis='H23 small-long lowers fittederror11x/17x butdoesnotresolve tightunseenutility. More distinctteacher-supervisedinputs mayreduce generalization error; coordinateobjective orfunctionfamily maystilllimit neighborhoodrecovery. Bothdatasets fixed before newtargets/outcomes.',
            intervention='Studenttargets196608→737856, native262144teacher unchanged, totaltrainingexposure exactly1000000. Preserve everyoldtarget/root/owner/ID as exactprefix; construct only541248 addedlabels fromexistingreservedA1Mrows458752:1000000. Neverrequest1048576rows fromthe1Mrole. No newgraph orrelationships.',
            training='Same H23small-long width128,16independent768→128→128→3 exactGELUheads, initializationseed42/hash,16384updates,Adamdefaults,balanced256replacementrowsperowner,RNG301021,globalclip5,cosine.001→.00001 over16384. FreezeoriginalH21/H23perchartaxismean/scale exactly. No recomputation ofnormalization. More distinctrowsmeansfewerexpectedrevisits andchanged samplingidentities, notsameepochs/equalcompute.',
            controls='Primarycontrol exactH23small-long inbothdatasets, regardlessofquality. Native3Dteacher andoldsmall-short arefixedcontext. TrainingMSE oncommonold196608 andadded541248 rowsseparate, evaluatedforbothold/newstudents; oldstudent/commonprefixMSE mustreproduceitsoriginalsummaryexactly. Trainingresubstitution isnotunseenqueryquality.',
            roles='Same5120dev/calquerycoordinates,1024exposedqueryfamilies,1Mcleanreferences andoldFP32full-source truth. A1Mtrainingfamiliesdisjointfrom4Mreferencesandqueries. Upstreamsource/PCA exposureinherited. No newdataset,embedding,draw/seedreplication,confirmation orsealedreserve.',
            qualification='Actualwidth128/768input syntheticexactmodel/Adam/RNGresume fixture andcanonical16x256permutation/singleton/duplicate/reload inference. Targetprefix/functionwitness, addedtargetrequestinvariance andteacherimmutability. SamequalifiedH21ranking/evaluation code inprivate3Dnamespace; fullreference16owner calibrationoracle.',
            evaluation='Sixbudgets,tails,zero,coverage,inverse,sourceexcess,density/collisions,candidatecounts,originalboundary/ownercohorts andconditional2000familyintervals. Teacher15neighborretention, commonold/newtrainingerrors, queryMSE, root/siblings/teacher-coordinate movement andwholearrivalcost reportedseparately.',
            gates=dict(primary_student_improvement='Same inheritedB15lowerCI>.005;B2000lowerCI>=-.005;zeroB15upperCI<=.01.',teacher_preservation=pr['gates']['amortization'],short_control='Contextonly: supervision andupdatebudgetbothdiffer.'),
            performance='Teacher,matchedsmall-long,newbroadstudent atnative3D. Coldnewstudent requestfirst;prototypeallweights/teacherlayoutloaded butonly65ksourceuntilcoldcomplete. Thenload262kteachersupport. Threealternatingorderedwarm1/32/256/1024requests includesource/PCA,65koverviewlookup,routeandlocaloperation. Minimalrequiredbytes separatefromprototypeRAM; encoder/staticindex/network/renderexcluded. No latencytailclaim.',
            checkpoint='Atomicmodel/Adam/RNGat64/every1024updates; finalstate andweights retained. .043GiBfitreservation includesold/newatomiccheckpoints. Anyrealcontinuation needsseparateboundedidentity; noautomaticrestart.',
            cost_gates='Targets900s:4*warm16384complete root+route+teacher insertion*541248/16384+120 fitsremaining. Fit1800s:4*actualfirst64updatetime*remainingupdates/64+90;pilotcountsinhorizon. Projection900s:4*warm16384newmodel*(1M+5120)/16384+2*old4MsourceIO/4+120. Score600s inherited4xpilot+60. No post-outcome gate/boundchange.',
            stopping='Whole15stage roster onlyafteractualclosedbounds andcompletedcache-retirement permitallcaps/floors/fitcutoff/numericalcutoff. No futurecleanupcredit. Oneattemptperstage, independentdatasets. Resource-limited/inconclusive staysunresolved. No qualitygatefromH26/H27, no automaticretry orsilentextension.',promotion='Not assessed',uncertainty='Conditionalfixedmap/exposedfamilies; nofit/draw orsimultaneousconfirmation. No learnedscale sharing claim.'))
        for d in jobs:
            if d['action']=='performance':module=MODULE+'.chart_supervision_performance';args=['run',d['dataset']]
            elif d['action'] in ('score','movement'):module=MODULE+'.chart_supervision';args=['evaluate',d['action'],d['dataset'],d['cell']]
            else:module=MODULE+'.chart_supervision';args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+([] if d['cell'] is None else [d['cell']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths);j['research_phase']='larger_followup';j['priority']={'qualify':8,'targets':12,'fit':14,'project':20,'performance':30}.get(d['action'],30);enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(f,indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
