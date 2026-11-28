"""Admit the same-visibility, nearly fixed-parameter local function comparison."""
from .common import *
from . import chart_piecewise as study,chart_piecewise_performance as performance
from . import chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    jobs=[]
    def add(step,action,ds='shared',seconds=180,threads=2,memory=6,disk=.002,gpu=False,fit=False,output=None,deps=()):
        name=f'77-chart-piecewise-{step:02d}-{action}-{ds}'
        jobs.append(dict(id=name,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,
            gpu=gpu,fit=fit,outputs=[str(output)],dependencies=[dict(path=str(p)) for p in deps]))
        return ROOT/'jobs'/name/'receipt.json'
    qual=add(0,'qualify',seconds=120,threads=4,memory=4,disk=.001,gpu=True,output=study.QUAL)
    for ds in ('openalex','monet'):
        out=study.directory(ds);cell=study.cell_dir(ds)
        fit=add(1,'fit',ds,seconds=2100,threads=4,memory=20,disk=.043,gpu=True,fit=True,output=cell/'fit-attempt.json',deps=[qual])
        project=add(2,'project',ds,seconds=600,threads=4,memory=12,disk=.014,gpu=True,output=out/'projection-attempt.json',deps=[fit])
        score=add(3,'score',ds,seconds=600,memory=12,disk=.003,output=cell/'score-attempt.json',deps=[project])
        add(3,'movement',ds,seconds=180,disk=.002,output=cell/'movement-attempt.json',deps=[project])
        add(3,'internal_seams',ds,seconds=180,disk=.002,output=out/'internal-seams.json',deps=[project])
        add(4,'compare',ds,seconds=300,disk=.003,output=out/'contrasts.json',deps=[score])
        add(4,'performance',ds,seconds=450,threads=4,memory=12,disk=.002,gpu=True,output=out/'performance.json',deps=[project])
    return jobs


def draft():
    parent_path=ROOT/'registrations/hierarchy-chart-resolution-depth-v1.json';parent=read(parent_path)
    data={key:parent[key] for key in ('inputs','source_roles','targets','baseline_fits','baseline_profiles','retained_baseline_queries','components','kernel')}
    data['fine_states']={ds:read(ROOT/'hierarchy'/ds/'finer-support-v1/prepare.json')['state'] for ds in ('openalex','monet')}
    for key in ('source_roles','targets','baseline_fits','baseline_profiles','retained_baseline_queries','components','fine_states'):
        for b in data[key].values():checked(b)
    for inp in data['inputs'].values():
        for key,b in inp.items():
            if isinstance(b,dict) and set(b)=={'path','sha256'}:checked(b)
    paths=list(dict.fromkeys([__file__,study.__file__,performance.__file__,budgets.__file__,*[b['path'] for b in parent['sources']]]))
    for p in paths:ast.parse(Path(p).read_text())
    return data,paths,stages()


def forecast():
    data,paths,jobs=draft();f=budgets.forecast(jobs)
    f['prospective_storage_plus_one_largest_materializing_stage_gib']=f['prospective_storage_with_all_reservations_and_closeout_gib']+.043
    return f


def inspect():
    data,paths,jobs=draft();f=forecast()
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,admission_failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();data,paths,jobs=draft()
    review=ROOT/'audits/chart-piecewise-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    retirement=ROOT/'retentions/closed-resolution-cache-v1/complete.json'
    assert read(retirement)['status']=='complete'
    with admission_lock(ROOT):
        f=forecast();assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_plus_one_largest_materializing_stage_gib']<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],cells=study.CELLS,
            **data,stages=jobs,forecasts=f,prospective_review=bind(review),completed_cache_retirement=bind(retirement),
            question='Does routing to smaller learned pieces within each unchangedvisiblechart improve newpointprecision atnearlyfixedtotalparameters, without thevisibilityloss ofdisplayingmorewindows?',
            hypothesis='The originalparent may contain functions tooheterogeneous forone128-widehead. Four36-wideheads perparent mayapproximate it moreusefully, butintroduceinternaldiscontinuities orpoorerdataefficiency. Bothdatasetsinvestigated; no assumptionofimprovement.',
            controls='H25original16heads128/128 versus64heads36/36. Candidate1864128 versus1845296parameters,+1.02054%. Same737856labels/IDs,16parentnorms,native262kteacher,visible16referenceowners/root/geometry,16384updates,Adamdefaults,cosine.001→.00001,clip5,RNG301021 and256samplesperoriginalparent. Onlyfunctionallocation/routing/width changes; paddingchangescomputation. Seed42sameinitrule,differentshapes,notfunctionpreserving. No new64teachermaps orcandidateexclusion.',
            identifiability='This isone near-fixed-parameter function-allocation intervention, not puredepth/width/partitionfactorial or exactparameter/equalFLOPmatch. Internalfunctions independent; neither one switchedresidual nor64pieces establishesgenuinelearnedsharingacrossscales. No combinedH37loss/depth treatment.',
            sampling='ExistingH25parent-rowgroups sortedexactly; same16 torch.randint calls/update and RNGseed/order. Gatherpredictionsback to original16x256order beforeoriginalperparentMSEmean/sum. No subheadbalancing orselectionweightchange. Qualifier verifiesdrawstate, pack/unpackuniqueindices andzero padded-outputlossgradients; original H25recorded recipe, not a storedoldfullsample trace.',
            routing='FrozenH24depth6tree, same65koverview. Trainingroots already inH25labels. Standarddepth6heads mustdivideby4 intoexactold16owners. Forcedparentcounterfactual startsatnode16+parent andtakesitstwofrozencutsusing>=right. Internalsibling=leafxor1,sameparent. Alloldquery/refroots andvisibleownersunchanged.',
            qualification='Actual64x36architecture,canonical64x256x768inference, exactmodel/Adam/RNGresume andsingleton/reorder/duplicate/reload. Packrowidentity/uniqueindices, all256inonechild, unusedoutputgradientzero. Routing fixtures atcuts/outsideextent. Eachrealfit replaysall737856 H25baselineerrors exactly; projectionprefix/query/reload parityrequired.',
            roles='Same1McleanreferenceIDs,1024exposed densityqueryfamilies,5120querypack and1024calibrationpositions4096:5120. ExistingtrainA1Mexposure only; no newdataset/embeddings/relationships/sourcegraph/confirmation/reserve/seedordrawreplication. Teacher/cache/sourceconstruction inherited and linked, not zero-cost claims.',
            gates=dict(primary='Candidate-minus-H25: B15lowerCI>.005, B2000lowerCI>=-.005, zeroB15upperCI<=.01.',teacher_preservation='AllB15/B250/B2000lowerCI>=-.005 andzeroB15upperCI<=.01. Separate from positive primary utility.'),
            evaluation='OriginalH21 fullFP64quality/dense16owneroracles andpairedH37contrastmath reused inprivatenamespaces; complete6budgets/tails/zero/coverage/inversereachability/sourceexcess/density/cohorts. Teacherfidelity/nativeerror/teacher15radius, trainingerrorperparentandsubhead, parent/overview/siblingmovement, separateinternal-siblingdisplacement withfamilyintervals/tails andzero-radiuscounts. No internal-seamqualitygate introduced.',
            performance='Wholeexisting source/PCA+65krootlookup+parent andcandidatechildrouting+localoperation. Teacher/H25/candidatealternatingthreewarmobservationsat1/32/256/1024, coldcandidate, exactstoredcoordinateparity. Modelsresident/prototypeRAM distinctminimalstate. Noencoder/staticindex/render/network/productiontailclaim.',
            stopping='One120sGPUqualification,2100sGPUperfit,600sGPUprojection,450sGPUperformance;CPU600score/180movement/180internalseam/300compareperdataset. Full15stageforecast beforeenrollment. Fitgate4*first64updatetime*(16384-64)/64+90mustfitremaining2100. Projection4*warm16384*(1M+5120)/16384+2*old4MsourceIO/4+120mustfit600. Original600scoregateunchanged. Qual/fitsinvalid propagatedasboundedunresolved, noautomaticretry/partialoutcome-drivenroster ordeadlineextension.',
            accounting='Allfailedattempts,sourceverification,pack/padding,qualification,fullprofiles andservingcost charged. Finalmodel/Adam/RNG,query and1M referencepredictions retained. CPU/GPUqueuesindependentwithinaggregate limits. Allunfinishedfullreservations,actualallocateddisk,.2GiBcloseout andoneadditional.043GiBmaterialization checked. H37cache retirement complete beforecredit.',
            uncertainty='Conditional2000family intervals onfixedexposedqueries/fits, notfit/drawvariability/simultaneousintervals oruniversality. Internalcounterfactualjumps notobservedcontinuousnavigation.',promotion='Not assessed'))
        for d in jobs:
            module=MODULE+'.chart_piecewise_performance' if d['action']=='performance' else MODULE+'.chart_piecewise'
            args=['run',d['dataset']] if d['action']=='performance' else ['evaluate',d['action'],d['dataset']] if d['action'] in ('score','movement') else [d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U4',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']={'qualify':8,'fit':14,'project':20,'performance':30}.get(d['action'],30)
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
