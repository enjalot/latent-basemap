"""Prospective one-recipe direct teacher-neighbor objective, both datasets."""
from .common import *
from . import chart_neighbor_objective as study,chart_neighbor_objective_performance as performance
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    result=[]
    def add(step,action,ds='shared',seconds=180,threads=2,memory=6,disk=.002,gpu=False,fit=False,output=None,deps=()):
        name=f'79-chart-neighbor-{step:02d}-{action}-{ds}'
        result.append(dict(id=name,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    q=add(0,'qualify',seconds=120,threads=4,memory=4,disk=.001,gpu=True,output=study.QUAL)
    targets={}
    for ds in ('openalex','monet'):
        targets[ds]=add(1,'targets',ds,seconds=300,memory=8,disk=.022,output=study.directory(ds)/'target-attempt.json',deps=[q])
    for ds in ('openalex','monet'):
        out=study.directory(ds);cell=study.cell_dir(ds)
        fit=add(2,'fit',ds,seconds=1200,threads=4,memory=20,disk=.043,gpu=True,fit=True,output=cell/'fit-attempt.json',deps=[*targets.values(),q])
        project=add(3,'project',ds,seconds=600,threads=4,memory=12,disk=.014,gpu=True,output=out/'projection-attempt.json',deps=[fit])
        score=add(4,'score',ds,seconds=600,memory=12,disk=.003,output=cell/'score-attempt.json',deps=[project])
        add(4,'movement',ds,seconds=180,disk=.002,output=cell/'movement-attempt.json',deps=[project])
        add(5,'compare',ds,seconds=300,disk=.003,output=out/'contrasts.json',deps=[score])
        add(5,'performance',ds,seconds=300,threads=4,memory=12,disk=.002,gpu=True,output=out/'performance.json',deps=[project])
    return result


def draft():
    p=read(ROOT/'registrations/hierarchy-chart-resolution-depth-v1.json')
    data={key:p[key] for key in ('inputs','source_roles','targets','baseline_fits','baseline_profiles','retained_baseline_queries','components','kernel')}
    for key in ('source_roles','targets','baseline_fits','baseline_profiles','retained_baseline_queries','components'):
        for b in data[key].values():checked(b)
    for inp in data['inputs'].values():
        for b in inp.values():
            if isinstance(b,dict) and set(b)=={'path','sha256'}:checked(b)
    paths=list(dict.fromkeys([__file__,study.__file__,performance.__file__,budgets.__file__,*[b['path'] for b in p['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return data,paths,stages()


def forecast():
    data,paths,jobs=draft();f=budgets.forecast(jobs)
    f['prospective_storage_plus_simultaneous_materialization_gib']=f['prospective_storage_with_all_reservations_and_closeout_gib']+.051
    return f


def inspect():
    data,paths,jobs=draft();f=forecast();print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();data,paths,jobs=draft();review=ROOT/'audits/chart-neighbor-objective-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    retirement=ROOT/'retentions/closed-chart-controls-v1/complete.json';assert read(retirement)['status']=='complete'
    with admission_lock(ROOT):
        f=forecast();assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_plus_simultaneous_materialization_gib']<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],cells=study.CELLS,coefficient=study.COEFFICIENT,
            **data,stages=jobs,forecasts=f,prospective_review=bind(review),completed_retirement=bind(retirement),
            question='Does direct supervision oflocalteacherneighbor ordering preserve detail thataveragecoordinateMSE andradiusweighting miss?',
            hypothesis='A model canreducecoordinateerror without learningwhich nearbyteacherpoints shouldrankfirst. Directnear-positive/near-negativeordering mayimprovequeryteacherfidelity/sourcequality; itmayalso hurtcoarsegeometry, sparse regions orgeneralization. Bothdatasets testonefixedrecipe.',
            controls='OriginalH25 16independent768→128→128→3heads,1845296parameters,exactinitialtensors/normalization/737856teacherlabels/parentgroups/Adam/schedule/clip5/16384updates. Originalquery sampling RNG301021 and256queries/parent/update exact. Same16visiblewindows/native262kteacher/65kroot/sourceexposure1M. PairRNG301041separate; additional768rows/head compute,not equalFLOP. No depth/piecewisecombination.',
            target_recipe='Native3Dtrainingteacher64NN withinoriginalparent, selfexcluded andstableIDties; exactFP64distance/radius witnesses32perparent. TwofixedID-deterministicpairs perrow: positive ranks1..15 andnegative16..64. No newlymeasuredsource relationship orsourcegraph; derivedgeometryconstraints fromexistingteacherlabels. 64neighborcacheRAMonly; retainselectedpairbanks andhashes.',
            loss='OriginalnormalizedMSE +.01*BCEWithLogits ofstudent[(negative squared native distance-positive squared native distance)/temperature] againstteacher sigmoid ofthesamequantity. Temperature=max(native teacher15 squaredradius,positiveparentmedian*1e-6),castfloat32; all-zero parent usesmedian1andties target.5. Pairbanks/probabilities/temperatures constructionFP64 thenstoredfloat32; studenttraining arithmeticFP32. Perparentmeans summed16. Coefficient.01fixedbeforeanyoutcome, no sweep/adaptiveweight.',
            identifiability='Testsoneobjective/supervision intervention withadditionaltrainingcomputations atsamequerydraws/updates,not a pure equalcompute comparison. Candidatepositive/negativeconstraintselection andloss arecoupled. No learnedscalesharing,contextsupervision/consistencyclaim,GraphMAE,newsource relationships ortransfer.',
            qualification='Adversarialrandom/duplicate/alltied64NN fixtures withfull denseID/radius oracles andpermutationidentity. Actualarchitecture model/Adam/bothRNGresumeexact; originalqueryRNGmatch despitepairchoices. Zero-coefficient objective exactlyoriginalMSE andzeroauxpredictiongradient. Canonicalsingleton/reverse/duplicate/reload. RealfitreplaysfullH25trainingMSE andexactinitialtensors.',
            roles='Sameexistingtrainingrole andteacherlabels; same1Mcleanrefs/5120querypack/1024exposed densityfamilies/disjoint1024calibrationrows. No newdataset/embedding/sourcegraph,confirmation,reserve,newquerydraw orseedreplication.',
            gates=dict(primary='Neighborhood-minus-H25 usefulB15lowerCI>.005,B2000lowerCI>=-.005,zeroB15upperCI<=.01.',teacher_preservation='AllB15/B250/B2000lowerCI>=-.005 andzeroB15upperCI<=.01, separately reported.'),
            diagnostics='CompleteoldH21FP64rank/full16owneroracle/profile reusedunchanged; sixbudgets/tails/zero/coverage/inverse/sourceexcess/density/cohorts. TrainingMSE andfulltwo-pair BCE/ordering forbaseline/candidate,learningcurves,queryteacherMSE/fidelity/radiuscohorts,overview/parentmovement andwholearrivalcost. Trainingpairagreement isnotfulltrainingtop15retention. No extraqueryboundary/combinedobjectivegate.',
            stopping='One120sGPUqualification; eachdataset300sCPUtargets,1200sGPUfit,600sGPUproject,600sCPUscore,180sCPUmovement,300sCPUcompare,300sGPUperformance. Fit4*first64update time*remainingupdates/64+90 mustfitremaining1200; originalprojection/scoregates600 unchanged. Failedfixture/target/fit/cost leavesdependentcomparison unresolved, no unchangedretry,lambda/sampling sweep,partialoutcome-selectedroster ordeadlineextension.',
            accounting='Newpairconstruction/qualification/extraquerypositive-negativeforwardwork/failedattempts/evaluation fullycharged. Inheritedlabels/teacher/sourceconstruction distinct. Finalmodel/optimizer/bothRNG andpairtargets retained; atomicfitdisk.043,targets.022/dataset (20.66MBuncompressedarraypayload plusoverhead). Fullunfinishedreservations plusactualblocks+.2GiBcloseout andextra.051 simultaneousmaterialization checked aftercompletedretirement.',
            storage_order='Both CPUtargetattempts mustreachterminalreceipts beforeeitherfit: two.022targetmaterializations fit, whereas.043atomicfit plus.022other-targetmaterialization wouldexceed thisfull-reservation peak. Thelaterworstcase is.043fit plusotherdatasets.003score/.002movement/.003comparison=.051GiB. Thisis an explicitstorageconstraint, not aqualitydependency: failedtargetinonedataset doesnot preventtheotherfit. CPUevaluationandGPU remainindependentaftertargetbarrier.',
            uncertainty='Conditional2000family intervals onfixedfit/exposedroles, notfit/draw/simultaneous inference. Failedgate doesnot rejectdirectneighborlossfamily. No coefficient tuning fromthisbatch.',promotion='Not assessed'))
        for d in jobs:
            module=MODULE+'.chart_neighbor_objective_performance' if d['action']=='performance' else MODULE+'.chart_neighbor_objective'
            args=['run',d['dataset']] if d['action']=='performance' else ['evaluate',d['action'],d['dataset']] if d['action'] in ('score','movement') else [d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U4',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']={'qualify':8,'targets':10,'fit':14,'project':20,'performance':30}.get(d['action'],30)
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
