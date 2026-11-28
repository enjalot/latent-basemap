"""ProspectiveH29 enrollment after the explicit retained-query cache exists."""
from .common import *
from . import hierarchical_frames as study, chart_capacity_work_register as budgets
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import resource
import sys


def draft():
    h24 = read(ROOT/'registrations/hierarchy-finer-support-v1.json')
    inputs = {}
    retention = ROOT/'retentions/closed-finer-support-v1/complete.json'
    assert read(retention)['status'] == 'complete', 'Waitfor actualH24retirement; no hidden cacheconsumer'
    for ds in ('openalex','monet'):
        fine = ROOT/'hierarchy'/ds/'finer-support-v1'
        coarse = ROOT/'hierarchy'/ds/'local-support-v1'
        fp, cp = read(fine/'prepare.json'), read(coarse/'prepare.json')
        assert fp['roles'] == cp['roles'] and fp['support_sha256'] == cp['support_sha256']
        root_manifest = h24['inputs'][ds]['root_projection']
        profile = bind(fine/'1000000-dense.json')
        inputs[ds] = dict(fine_prepare=bind(fine/'prepare.json'), coarse_prepare=bind(coarse/'prepare.json'),
            fine_state=fp['state'], coarse_state=cp['state'], roles=fp['roles'],
            fine_coordinates=read(fine/'fit-d3.json')['coordinates'], coarse_coordinates=read(coarse/'fit-d3.json')['coordinates'],
            fine_fit=bind(fine/'fit-d3.json'), coarse_fit=bind(coarse/'fit-d3.json'),
            fine_movement=bind(fine/'movement.json'),
            fine_retention=bind(retention), coarse_retention=bind(ROOT/'retentions/closed-support-charts-v1/complete.json'),
            fine_arrays=bind(ROOT/'retentions/closed-finer-support-v1'/f'{ds}-d3-clean1m-and-queries.npz'),
            coarse_arrays=bind(ROOT/'retentions/closed-support-charts-v1'/f'{ds}-d3-clean1m-and-queries.npz'),
            root_manifest=root_manifest, root_arrays=read(checked(root_manifest))['arrays'],
            fine_profile=profile, fine_profile_arrays=read(checked(profile))['per_query'])
        for b in inputs[ds].values():
            checked(b)
    paths = list(dict.fromkeys([__file__,study.__file__,budgets.__file__,
        *[str(RUNTIME/p) for p in ('jobs.py','scheduler_v3.py','operational.py')], *[b['path'] for b in h24['sources']]]))
    jobs = [dict(id='64-parent-frames-00-qualify',action='qualify',dataset='shared',seconds=90,threads=2,memory=3,disk=.003,gpu=False,fit=False,outputs=[str(study.QUAL)])]
    jobs += [dict(id='64-parent-frames-01-run-'+ds,action='run',dataset=ds,seconds=600,threads=2,memory=6,disk=.005,gpu=False,fit=True,outputs=[str(study.directory(ds)/'frames.json')]) for ds in inputs]
    return inputs,paths,jobs


def forecast(jobs):
    f=budgets.forecast(jobs)
    # These CPU workers solve display-frame parameters; honor the earlier fit
    # cutoff even though no native chart or neural network is fitted.
    f['fit_cutoff_seconds'] += sum(d['seconds']+20 for d in jobs if d['action']=='run')
    return f


def inspect():
    inputs,paths,jobs=draft()
    f=forecast(jobs)
    print(json.dumps(dict(sources=len(paths),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    start=resource.getrusage(resource.RUSAGE_SELF)
    assert not study.REG.exists()
    inputs,paths,jobs=draft()
    with admission_lock(ROOT):
        f=forecast(jobs)
        assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,stages=jobs,forecasts=f,
            question='Does aligningfine3D charts totheactual3Dparent improveview transitions relative todirectalignment withtheflat overview?',
            hypothesis='Parent/child discrepancy maycontain a removableframe component. Aproperrigidframe couldimprove itwithoutshrinkinginternal geometry; similaritymayhelpfurther byrescaling buttradeoffsoverview/siblingmovement orvisiblechartsize. Botharms andbothdatasets fixedbeforeoutcomes.',
            serving_contract='Frame/displaylayer only: keepraw H24native64chart coordinates, H20native16parentcoordinates, old2Doverview, router, memberships,insertion andrawowner-windowretrieval byteexact. Newtransforms applytoexistingstoredalignedFP32positions inFP64. No inversionofrounded siblingcoordinates, no newplacement orcross-windowrankclaim.',
            fit_roles='Commonold65536reservedtrainingpoints only, exactlysame correspondenceidentities thatfixedoldframes. Newframe targetisthe existingproperlyidentifiedparent3D displayedcoordinate; extra196608nativefittedsupports arediagnostics, notalignmentfitrows. All1024exposedunseenfamilies andoriginalcohorts retained; no newdata/embedding/replication/confirmation.',
            controls='Baselineold directoverview alignment; properrotation+translation withscale1; sameproperProcrustes withonepositiveisotropicscale perchild. Reflectiondisallowedinbothnewarms. Positiveuniformscale preservesidealwithinchart ranks; rigidarmadditionallypreservesabsolutewithinchartdistances. Retrievalactuallyusesunchangedrawcoordinates, avoidingdisplayroundingchanges.',
            measurements='Pairedparent/child,root/child,siblingandframe-versionmovement inoldrootRMS, fullquantiles/cohorts/conditional2000familyintervals, similarity-minus-rigid, perchildscales/orthogonality, nativefittedversusunseenprofiles,64chartshapechecks andorderedframearithmetic1/32/256/1024timings. ExistingH24fullqualityprofiles remainlinkedandunchanged.',
            qualification='64ownerknownproperrigid/similarity recovery,reflectioncontrol, pairdistancealgebra, singleton/reorder/duplicate/reload invariance; exactexistingquerydisplay reconstruction fromboundtransforms. Hashesvalidatedbeforeandafter.',
            gates='Mechanism/tradeoff profile; no newperceptual/promotion threshold. RegisteredH24retrievalguardsunchanged. Anegativeorinconclusiveframeeffect doesnotrejecthierarchy, sharing orseamconstraints.',
            scope='Same-pointcross-view movements only, notcontinuousseams oractualnavigationtrajectory. Fine siblingisownerXOR1,32pairswithincoarseparents; notalladjacencies orcross-parentseams. Posthocframealignmentisnotgenuinelearnedparametersharing andnotatrivial same-outputtrainingobjective. No newGPUwork.',
            stopping='One90sCPUqualification andtwo600sCPUdatasetworkers; qualificationfailurecreatesunresolvedterminaldatasetrecord. CPUframeparameterworkers countasfits andfinishbyhour32; allothernumericsby35. Noautomaticretry, repeatedunchangedfit orsweep. Fullbounds/floors/cutoffs enforced; nofuturecleanupcredit. Usesexplicitcompletedretentionprefix, neveraliasesmissing4Marrays.',
            uncertainty='Fixednativefits and1024exposedfamilies, notfit/drawreplication. Orderedtimingsnotlatencytails; inheritednativefits andteacherconstruction remainchargedtoearlierstages.',promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.hierarchical_frames',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['research_phase']='larger_followup'
            deps=[dict(path=str(study.ENROLLED),status='complete')]
            if d['action']=='run':deps.append(dict(path=str(ROOT/'jobs'/jobs[0]['id']/'receipt.json')))
            enqueue(j,deps)
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/parent-frames-preparation-v1.json',dict(card='U8',category='preparation',cpu_seconds=max(15.,u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1),gpu_stage_seconds=0.,scope='Prospectivemetadata/source/input review; framefitandnumericalqualification separatelycharged.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecasts=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
