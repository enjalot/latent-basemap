"""Register the bounded H33 fitted/insertion diagnostic before new profiles."""
from .common import *
from . import locality_roundtrip as study, locality_roundtrip_evaluate as evaluation
from . import chart_capacity_work_register as budgets
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
import sys


def draft():
    parent=study.targets.registry();old=study.baseline.registry();execution=read(study.baseline.REG)
    inputs={}
    for ds in old['inputs']:
        inp=dict(old['inputs'][ds]);native=study.targets.directory(ds)
        assert read(native/'run-attempt.json')['scientific_status']=='complete'
        inp.update(native_fit=bind(native/'fit.json'),native_arrays=read(native/'fit.json')['arrays'],
            target_result=bind(native/'contrasts.json'),old_coordinates=inp['coordinates_d3'])
        p=study.baseline.original_directory(ds)/'projection.json';projection=read(p)
        inp.update(old_projection=bind(p),roster=projection['roster'],old_query_arrays=projection['arrays'],truth_manifest=projection['truth_manifest'])
        inp['baseline_profiles']={m:bind(study.baseline.directory(ds)/('d3_'+m+'.json')) for m in study.METHODS}
        for k,b in inp.items():
            if k=='baseline_profiles':
                for value in b.values():checked(value)
            else:checked(b)
        inputs[ds]=inp
    paths=list(dict.fromkeys([__file__,study.__file__,evaluation.__file__,budgets.__file__,
        *[str(RUNTIME/p) for p in ('jobs.py','scheduler_v3.py','operational.py')],
        *[b['path'] for b in parent['sources']],*[b['path'] for b in execution['sources']]]))
    jobs=[]
    def add(step,action,ds='shared',seconds=60,memory=4,disk=.001,gpu=False,output=''):
        jobs.append(dict(id=f'73-locality-roundtrip-{step:02d}-{action}-{ds}',action=action,dataset=ds,
            seconds=seconds,threads=2,memory=memory,disk=disk,gpu=gpu,fit=False,
            outputs=[str(output if ds=='shared' else study.directory(ds)/output)]))
    add(0,'qualify',output=study.QUAL)
    for ds in inputs:
        add(1,'project',ds,seconds=180,memory=4,gpu=True,output='projection-attempt.json')
        add(2,'score',ds,seconds=600,memory=8,disk=.004,output='score-attempt.json')
        add(3,'compare',ds,seconds=300,disk=.002,output='contrasts.json')
    return inputs,paths,jobs,old


def inspect():
    _,paths,jobs,_=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();inputs,paths,jobs,old=draft()
    review=ROOT/'audits/locality-roundtrip-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    quals=[bind(study.targets.QUAL),bind(study.baseline.QUAL),bind(study.baseline.science.QUAL)]
    assert all(read(checked(b))['status']=='passed' for b in quals)
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']+.004<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,
            source_roles=old['source_roles'],kernel=old['kernel'],parent=bind(study.targets.REG),
            baseline_science=bind(study.baseline.science.REG),baseline_execution=bind(study.baseline.REG),
            inherited_qualifications=quals,prospective_review=bind(review),stages=jobs,forecasts=f,
            question='Did broader native training targets weaken fitted geometry, alter compatibility with the unchanged attraction function, or both?',
            trigger='Completed H33 fixed64/radius64 fail to establish tight-detail gains at4M and reduceB250 inboth datasets. H32 supplies an existing matched training-roster diagnostic with fixed15 fitted andattraction profiles. No newhyperparameter or targetselected fromthese outcomes.',
            hypotheses='A fitted-coordinate decline with little placement interaction is consistent with weaker native geometry onthese probes. A positive fitted change butnegative insertion interaction is consistent with an arrival/geometry mismatch. Both may contribute orremain unresolved; these are conditionaldiagnostic signatures, not exclusivecausal proof.',
            roles='Exactly H32frozen512training probes,32per16owner,plus32cost-only probes;all544familiesdistinct. Same262144fitted references, sameglobal source15truth with allcutoff ties andfull source denominator. Stable queryID excluded fromsource/map ranks; otherfamilymembers mayremaincandidates. No newroster, confirmation, freshdraw, seedreplication or withheldtest.',
            intervention='Reuse completedH33fixed64/radius64 native3Dfits. Querycoordinates aredirectnative fitted orsame15-anchor32step attraction. Reuse exactH32source-neighbor indices/distances, verifiedagainstH20savedgraph andIDs. References staynative fittedwithin eachmodel. Oldfixed15 profiles reused, notrescored.',
            controls='Bothnewtargets anddatasets, regardlessdirection. Per-method new-minus-fixed15, within-model attraction-minus-fitted, target-by-placement difference-in-differences, andradius-minus-fixed64 forbothmethods. No newfit, targetconstruction, source search, MLP, scale sharing orchanged visibility.',
            qualification='Actualrole/family/selectedposition/canonicaltargetID equality; graph-neighbor/self-ID replay; allinheritedgraph/UMAP/insertion/score qualifications. GPUoldattraction andfitted arrays mustreplayexact. Newplacements singleton/reverse/duplicate/reloadexact. Eachnewprofile checksall16owner dense calibrationranks withselfexcluded.',
            evaluation='Eightnewprofiles total, allsixbudgets, tails, zero, coverage, inversebudgets, sourceexcess anddensity. Twenty matchedcontrasts withconditional2000family intervals andownercohorts>=30. Native insertiondisplacement, displacement/windowRMS/fitted15radius andstable-ID-selected fittedtop15retention; zeroradiusrows explicit.',
            scope='Equal-window trainingdiagnostic. Queries influenced eachnativefit; no heldoutgeneralization, population-weighted estimate, causal fittedadvantage, fitrobustness or technique-family rejection. Changingtarget also changesfuzzyweights/work, as inH33.',
            utility='No newuseful-detail orpromotiongate ontrainingprobes. H33unseenquality profiles remain theutility evidence; this diagnostic explains plausiblefailure mechanisms.',
            costs='One60sCPUqualification; perdataset180sGPUplacement,600sCPUscore,300sCPUcompare,2threads. Placement4*warm32bothmaps*544/32+30mustfitremaining180s; allloading/oldreplay/pilotscount. Profile4*32calrank*512/32+30mustfitremaining600s. CPUscore rereads source/PCA support forsourceexcess andcharges it. No duplicate referencecache.',
            stopping='Full7-stage roster admitted withactualclosedcharges+allpendingfullbounds, actualallocatedstorage+reservations+.2GiBcloseout and.004GiBpartialmaterialization. No futurecleanupcredit. Existingfit/numerical/closeoutcutoffs unchanged. Failure leaves dependentcellsunresolved; no automaticunchangedretry.',promotion='Not assessed'))
        previous={}
        for d in jobs:
            module=MODULE+('.locality_roundtrip_evaluate' if d['action'] in ('score','compare') else '.locality_roundtrip')
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],
                outputs=d['outputs'],card='U3',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['priority'],j['research_phase']=16,'larger_followup'
            deps=[dict(path=str(study.ENROLLED),status='complete')]
            if d['action']=='project':deps.append(dict(path=str(ROOT/'jobs/73-locality-roundtrip-00-qualify-shared/receipt.json')))
            elif d['action']!='qualify':deps.append(dict(path=str(previous[d['dataset']])))
            enqueue(j,deps);previous[d['dataset']]=ROOT/'jobs'/d['id']/'receipt.json'
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    immutable(ROOT/'accounting/locality-roundtrip-preparation-v1.json',dict(card='U3',category='preparation',cpu_seconds=180.,gpu_stage_seconds=0.,
        scope='Bounded diagnostic design, implementation and exact role/source/profile review; queued numerical work charged separately.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
