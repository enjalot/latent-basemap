"""Prospective admission of the fixed-order window mechanism controls."""
from .common import *
from . import window_mechanism as study, finer_support as parent, finer_exclusion, finer_full_population, capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,sys


def draft():
    old=parent.registry();inputs={}
    for ds in ('openalex','monet'):
        base=old['inputs'][ds];out=parent.directory(ds)
        inputs[ds]=dict(prepare=bind(out/'prepare.json'),root_projection=base['root_projection'],cohort_projection=base['cohort_projection'],small_truth=base['small_truth'],coarse_prepare=base['large16_prepare'],coarse_fit=bind(study.coarse.directory(ds)/'fit-d3.json'),coarse_retention=bind(ROOT/'retentions/closed-support-charts-v1/complete.json'),coarse_arrays=bind(ROOT/'retentions/closed-support-charts-v1'/f'{ds}-d3-clean1m-and-queries.npz'),coarse_profile=base['baseline_profiles']['1000000']['large16_dense'],fine_profile=bind(out/'1000000-dense.json'))
        for key,b in inputs[ds].items():
            p=checked(b)
            if p.suffix=='.json':
                v=read(p)
                if key=='small_truth':assert v['k']==15 and v['metric']=='cosine'
                else:assert v['status']=='complete'
    quals=dict(insertion=bind(parent.QUAL),ranking=bind(finer_full_population.QUAL),accounting=bind(finer_exclusion.QUAL))
    for b in quals.values():assert read(checked(b))['status']=='passed'
    paths=list(dict.fromkeys([__file__,study.__file__,finer_exclusion.__file__,*[b['path'] for b in old['sources']]]));jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def add(step,action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.003,gpu=False,outputs=(),deps=()):
        jid=f'61-window-mechanism-{step:02d}-{action}-{ds}'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=False,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/jid/'receipt.json'
    add(0,'qualify',threads=4,memory=4,gpu=True,outputs=[study.QUAL])
    for ds in inputs:
        out=study.directory(ds);qual=need(study.QUAL,'passed')
        projection=add(1,'project',ds,seconds=900,threads=4,memory=12,disk=.018,gpu=True,outputs=[out/'projection-attempt.json'],deps=[qual])
        scores=[]
        for variant in study.VARIANTS:
            scores.append(add(2,'attempt',ds,['1000000',variant],seconds=600,memory=8,outputs=[out/('1000000-'+variant+'-attempt.json')],deps=[qual,*([need(projection,None)] if variant=='restricted_anchors' else [])]))
        add(3,'compare',ds,seconds=300,memory=8,disk=.004,outputs=[out/'contrasts.json'],deps=[need(s,None) for s in scores])
    return old,inputs,quals,paths,jobs


def forecast():
    old,inputs,quals,paths,jobs=draft();f=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB
    pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()]
    disk=sum(j['disk'] for j in jobs)+.01;peak=actual+sum(j['disk_gib'] for j in pending)+disk+.2;serial=sum(j['seconds']+20 for j in [*pending,*jobs])
    f.update(actual_storage_gib=actual,new_retained_gib_bound=disk,prospective_storage_with_all_reservations_and_closeout_gib=peak,conservative_all_serial_seconds=serial,free_primary_gib=shutil.disk_usage('/data').free/GIB,free_secondary_gib=shutil.disk_usage('/data2').free/GIB,free_root_gib=shutil.disk_usage('/').free/GIB)
    return old,inputs,quals,paths,jobs,f


def inspect():print(json.dumps(forecast()[-1],indent=2))


def register():
    assert not study.REG.exists()
    with admission_lock(ROOT):
        old,inputs,quals,paths,jobs,f=forecast();assert f['prospective_storage_with_all_reservations_and_closeout_gib']<6
        assert f['free_primary_gib']-(f['prospective_storage_with_all_reservations_and_closeout_gib']-f['actual_storage_gib'])>=60 and f['free_secondary_gib']>=60 and f['free_root_gib']>=20
        assert datetime.now(timezone.utc).timestamp()+f['conservative_all_serial_seconds']<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),diagnostic_parent=bind(finer_exclusion.REG),sources=[bind(p) for p in paths],inputs=inputs,inherited_qualifications=quals,kernel=old['kernel'],gates=old['gates'],stages=jobs,forecasts=f,
            question='Which part of the finer-window retained-target change comes from fewer competitors, restricted anchors, or fitted local geometry?',
            hypothesis='H24D shared-target gains combine competition and construction. With unchanged coordinates, finer visibility can only improve retained-target ranks; anchor restriction and fittedgeometry may add gains or undo them. Bothdatasets and allfixedsequencecontrasts areadmitted irrespectiveofsign.',
            cells=dict(A='ExistingH20dense16 native3D coordinates,16visibility',B='ExactsameA coordinates,64visibility',C='Existing16fittedcoordinates butrestrictanchors to64membership;64visibility',D='ExistingH24dense64 fittedcoordinates,same64anchors+64visibility'),
            controls='Same262144support/source/root65koverview/nesteddepth6tree/32stepattraction/zero negativecoefficient. C versusD differsinexistingfittedlayout only; sourceanchors,sourceNNdistances,placementrule andvisibility fixed. Geometryincludestraininggraph/negativepopulation/coordinateconfiguration, notpurecapacity. Sequentialorder fixed, notfullfactorial.',
            roles='Bothdatasets,1Mclean references, all5120querycoordinates and1024exposedfamily readouts. SameoldGPUFP32source targets andfull-source denominators asH20/H24. No newdataset/embedding/graph/fit/replication/confirmation/reserve.',
            qualification='Inheritedpassed64-owner exhaustive map-rank andfractional-tie accountingfixtures; newarbitrarycoarse/finegeometry atidentical64anchors, per-point/reorder/duplicates andimmutablefit. Eachscore full1Mcalibrationoracle for64owners. Visibilityretainedtarget ranks cannotworsen; finalperqueryeffects telescopeexactly.',
            evaluation='Two newscoreprofiles perds: Bvisibility andCrestrictedanchors. InheritA/Dprofiles. Sixbudgets/zero/tails/coverage/inverse/sourceexcess/density/candidates/cohorts andconditional2000familyintervals. AllA→B,B→C,C→D,B→D,A→D pairedcontrasts, exactshared-targetgain/loss/exclusion accounting. Utilityguards unchangedB15lower>.005,B2000lower>=-.005,zeroB15upper<=.01.',
            cost_gates='Two900sGPUconstruction bounds. Forecast4*warm16384placement*(1M+5120)/16384+2*inherited4MsourceIO/4+120 mustfitremainingbeforeprojection. Four600sCPUscorebounds:4*calibrationtime*1024/pilotrows+60 mustfitremainingbeforeoutcomes. One180sGPUqualification andtwo300sCPUcontrasts. Everyfailedattemptcharged.',
            limits='One-million mechanism scope only. No fullpopulation scaling claim from this experiment. Construction inheritsreference rootcoordinates/owners; timingisnotwholepoint-serving. No newseam-continuity orstatic-index measurements; H24seams/costs remainseparatecontext. No promotion.',
            stopping='Oneattemptperstage; invalid/costlimitedcell unresolved, retainindependentvisibility controls. No automaticrepeat orboundincrease. Fullboundsbeforehour35; same36hdeadlineandcaps. ResourceindependentofH27quality.'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'];j=spec(d['id'],MODULE+'.window_mechanism',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic');j['research_phase']='larger_followup';j['priority']=11;enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    print(json.dumps(f,indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
