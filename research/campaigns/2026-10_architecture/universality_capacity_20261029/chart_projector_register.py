"""Prospective old-teacher function regression and complete serving comparison."""
from .common import *
from . import chart_projector as study,chart_projector_evaluate as evaluation,chart_projector_performance as performance
from . import local_support,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,math,sys


def draft_registration():
    old=local_support.registry();inputs={}
    for ds in ('openalex','monet'):
        inp=old['inputs'][ds];pre=local_support.directory(ds)/'prepare.json';assert read(pre)['status']=='complete'
        out=local_support.directory(ds)
        inputs[ds]=dict(support_prepare=bind(pre),root_projection=inp['root_projection'],cohort_projection=inp['cohort_projection'],truth=inp['small_truth'],baseline_profiles={f'd{d}':bind(out/f'1000000-d{d}_dense.json') for d in (2,3)},**{f'teacher_fit_d{d}':bind(out/f'fit-d{d}.json') for d in (2,3)},**{f'teacher_projection_d{d}':bind(out/f'projection-d{d}.json') for d in (2,3)})
        for b in [*inputs[ds]['baseline_profiles'].values(),*[inputs[ds][f'teacher_fit_d{d}'] for d in (2,3)]]:assert read(checked(b))['status']=='complete'
    paths=list(dict.fromkeys([str(__file__),study.__file__,evaluation.__file__,performance.__file__,*[b['path'] for b in old['sources']]]));jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def draft(step,action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.004,gpu=False,fit=False,outputs=(),deps=()):
        jid=f'53-chart-projector-{step:02d}-{action}-{ds}'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/jid/'receipt.json'
    draft(0,'qualify',seconds=180,threads=4,memory=4,disk=.006,gpu=True,outputs=[study.QUAL])
    for ds in inputs:
        out=study.directory(ds);target=draft(1,'targets',ds,seconds=600,threads=4,memory=10,disk=.009,gpu=True,outputs=[out/'targets.json'],deps=[need(study.QUAL,'passed')]);fits=[]
        for dim in (2,3):fits.append(draft(2,'fit',ds,[str(dim)],seconds=1200,threads=4,memory=10,disk=.043,gpu=True,fit=True,outputs=[out/f'fit-d{dim}-attempt.json'],deps=[need(target,None),need(study.QUAL,'passed')]))
        project=draft(3,'project',ds,seconds=600,threads=4,memory=12,disk=.025,gpu=True,outputs=[out/'projection-attempt.json'],deps=[*[need(p,None) for p in fits],need(study.QUAL,'passed')]);scores=[]
        for dim in (2,3):scores.append(draft(4,'score',ds,[str(dim)],seconds=600,memory=12,disk=.004,outputs=[out/f'd{dim}-attempt.json'],deps=[need(project,None)]))
        draft(5,'compare',ds,seconds=300,memory=6,disk=.004,outputs=[out/'contrasts.json'],deps=[*[need(p,None) for p in scores]])
        draft(5,'movement',ds,seconds=180,memory=6,disk=.003,outputs=[out/'movement.json'],deps=[need(project,None)])
        draft(5,'performance',ds,seconds=600,threads=4,memory=12,disk=.004,gpu=True,outputs=[out/'performance.json'],deps=[need(project,None),need(study.QUAL,'passed')])
    return old,inputs,paths,jobs


def forecast():
    old,inputs,paths,jobs=draft_registration();bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
    newdisk=sum(j['disk'] for j in jobs)+.012;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2
    newscore=[j for j in jobs if j['action']=='score'];oldscore=[j for j in pending if j['id'].startswith('52-local-support-05-attempt-')];assert all(j['threads']==2 and not j['gpu'] and j.get('memory_gib',j.get('memory'))==12 for j in [*newscore,*oldscore]);scores=[*newscore,*oldscore]
    serial=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in scores);schedule=serial+sum(math.ceil(sum(j['seconds']==b for j in scores)/4)*(b+20) for b in sorted({j['seconds'] for j in scores}));prefit=sum(j['seconds']+20 for j in [*pending,*jobs] if j['gpu'] or j.get('fit',False))
    result=dict(**bounds,actual_storage_gib=actual,new_retained_gib_bound=newdisk,prospective_storage_with_all_reservations_and_closeout_gib=peak,serial_non_score_and_four_worker_score_phases_seconds=schedule,fit_cutoff_conservative_seconds=prefit,free_primary_gib=shutil.disk_usage('/data').free/GIB,free_secondary_gib=shutil.disk_usage('/data2').free/GIB,free_root_gib=shutil.disk_usage('/').free/GIB,
        basis='Actual allocatedbytes plus everyfullunfinishedreservation, newstagebounds and.2GiBcloseout. Perfit.043GiBincludes twoatomic fulloptimizer checkpoints whilewriting (2*3*4*1845296=44287104tensorbytes) plus serializationmargin; finalweights+onecheckpoint use less. Allnon-scorework serialized; fourCPU2/12GiBscorewaves. Prospectivecosts, notspendtargets; no futurecleanupcredit.')
    return old,inputs,paths,jobs,result


def inspect():print(json.dumps(forecast()[-1],indent=2))


def register():
    assert not study.REG.exists()
    with admission_lock(ROOT):
        old,inputs,paths,jobs,f=forecast();assert f['prospective_storage_with_all_reservations_and_closeout_gib']<6
        assert f['free_primary_gib']-(f['prospective_storage_with_all_reservations_and_closeout_gib']-f['actual_storage_gib'])>=60 and f['free_secondary_gib']>=60 and f['free_root_gib']>=20
        clock=datetime.now(timezone.utc).timestamp();assert clock+f['serial_non_score_and_four_worker_score_phases_seconds']<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp();assert clock+f['fit_cutoff_conservative_seconds']<datetime.fromisoformat(contract()['new_fit_cutoff_utc']).timestamp()
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,source_roles={ds:study.atlas.registry()['datasets'][ds]['roles'] for ds in inputs},
            question='Can small learned chart functions retain useful unseen quality while amortizing local source lookup and iterative insertion?',
            hypothesis='Regressing the actual frozen16window attraction insertion function on additional reserved training inputs may preserve/smooth/distort native2D/3D detail and reduce local operation cost. Whole-system gains may remain small because source/PCA and rootlookup are unchanged.',
            teacher='H20dense262144support/anchors local2D/3Dattraction under unchanged original65k2Doverview and16windows. Bothdatasets/dimensions fixedroster, no per-cellwinner selection. Teacherstaticstate andindependentfunction alreadyqualified; no query layout/refit.',
            pre_registration_revision='Earlier H21proposal targeted old65klocalteachers; it was neverregistered/executed. DenseH20teachers nowshow strongerMONETquality andincreasedlocalindexcost. New UC-B2-H21-dense-chart-projector-v1 identity tests amortizationof thatlargerindex; OpenAlex outcome neednotbe positive. No H21candidate outcomes exist at registration.',
            targets='ExistingAtrainrows262144:458752,196608extra inputs outside262kteacherrows. Recheckfull458752training-family exclusions fromallreference/queryroles. Frozen65kroot positions/routes computedfornewtraininginputs, thenexact262kanchor source15lookup/32stepdense teacher placement. Totaluniqueinputexposure458752; not information-matched compression.',
            architecture='16 separate heads,768→128→128→D, exactGELU. Commonfixedseed42 hiddeninitialization; no shared learnedparameters acrosswindows/scales. Coordinate targets standardizedperchart/axis using only training targets; decode into originalteacher gauge.',
            optimizer='Adam defaultbetas/eps,4096successfulupdates,256rowswithreplacement perowner perupdate, trainingRNG301021. Sumof16perownerMSE; globalgradientnormclip5. Cosine1e-3→1e-5 fixed horizon. No earlyselection/sweep/repeat. Balancedperowner exposure andglobalclipping disclosed; equalupdates not equalcompute.',
            checkpoint='Atomic model/Adam/RNG checkpoints at64and every1024updates; finalcheckpoint andinferenceweights retained. No automaticretry or continuation; exactresume notseparatelyqualified.',
            roles='Same1024exposed densitydevelopmentfamilies/all5120queries+1024cal,clean1Mprefix/fullcurrent source15truth. Bothdatasets/2D/3D independentfits. No fresh/sealedreserve/confirmation/seed/drawreplication/newdata/embeddings.',
            qualification='Trainedsmall synthetic16head2D/3D fixture; fixed16x256 inference and exactsingleton/reverse/mixedduplicate/reload. Actual source/teacher/root IDs andextra-trainingroot witnesses. Everyqualityprofile fullreferencecalibration rank/top15oracles for all16owners. Originalwindowcoverage/payload exact.',
            controls='H20dense2D/3Dattraction qualityprofiles reusedexact. Teacher andstudent localoperations timed together withsamefreshsource/PCA/root/routing. Dimension andamortization interaction; chartfunction fidelity is not source-neighbor usefulness.',
            gates=dict(amortization='Paired95%lower bounds atB15/B250/B2000 >=-.005 andzeroB15upper<=.01, prospectivelynewquality-preservation guards. Costsdescriptive withfullprofile; notpromotion.',dimension=old['gates'],interaction='Descriptive; no promotion.'),kernel=old['kernel'],target_seconds=600,fit_seconds=1200,projection_seconds=600,
            evaluation='Fullsixbudgets/tails/zero/coverage/inverse/source-excess/density/payload/boundaryprofiles; paired2000conditionalfamilybootstrap. TrainingMSE+queryteachererror separatefromsourcequality. No simultaneous/fit/drawinference. One-milliononly; largerpopulationtest needs newadmission.',
            seams='Useexistingteacher commonoriginal65536training-onlysimilaritytransforms unchanged, no studentalignmentrefit. Parent/sibling disagreement andteachercoordinateerror; siblingmaybeoutsidetrainingowner. No continuousseamguarantee; independentarrivalinvariance distinct.',
            performance='Source/PCA+old65koverviewlookup+route+dense262kteacherlocalNN/32steps or learnedhead. Canonical16x256forward includesallzero padding. Coldstudent loads onlyroot65ksource beforefirstrequest; dense262kteachersupport loadedafterward. Freshworkerfirststudent +3alternatingorderedwarmobservations at1/32/256/1024. Minimalbundlebytes versusprototypepeak; rootindex stillrequired. Encoder/staticmapneighborlookup/render/networkexcluded; no causal latency-tailclaim.',
            stopping='Oneattemptperstage;4xtraining-onlyteacher/fit pilots andcalibrationprojection/score pilots plusoverhead mustfit. Failedfitdoesnotblockotherdimension projection. No gate/bound/role/recipechanges. Capacity/optimization ambiguity remains unresolved pendingseparatelyregistereddiagnostic. Fitsbeforehour32,numericsbefore35,closure36.',
            identifiability='Teacherfunction distillation versus directlocalfit is a differenttrainingtarget/servingcontract from priorflat-map residualexperts. No learnedscale sharing or trivialcontextconsistency. Additionalstudentinputs and changed capacity/objective/exposure fullycount; not pureparameter count or informationmatched teacher comparison.',
            promotion='Not assessed',forecasts=f,stages=jobs))
        for d in jobs:
            action=d['action'];module=MODULE+'.chart_projector_performance' if action=='performance' else MODULE+'.chart_projector';args=['run',d['dataset']] if action=='performance' else (['dispatch',action,d['dataset'],*d['args']] if action in ('score','compare','movement') else [action]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths);j['research_phase']='larger_followup';j['priority']=90 if action in ('targets','fit') else 80;enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[j['id'] for j in jobs],forecast=f,created_utc=now()))
    print(json.dumps(f,indent=2))

if __name__=='__main__':globals()[sys.argv[1]]()
