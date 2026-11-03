"""Freeze original-DINO target panel, map roster, data roles and resource gates."""
from .common import *
from . import pca_source as study,finer_atlas as fine,finer_atlas_output_execution as fine_execution
from . import window_population_four_million as parent,window_reference_cache_execution as parent_execution,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
from experiments.universality_capacity_20261028 import sources
import math,shutil,sys


def register():
    assert not study.REG.exists();h14=parent.registry();h18=fine.registry();source=sources.Source('monet');bindings=source.source_bindings;rolebinding=bind(source.role_path);source.close();out=parent.directory('monet');cache=ROOT/'hierarchy/monet/window-four-million-reference-cache-v2';inp=h14['inputs']['monet'];maps={}
    maps['overview']=dict(projection_path=str(out/'projection-d2.json'),scientific_registration=bind(parent.REG),key='global',owners='none',pca_profiles={str(n):str(cache/f'{n}-global_d2.json') for n in (1000000,4000000)})
    for owners in (16,64):
        for dim in (2,3):
            name=f'owner{owners}_d{dim}';root=out if owners==16 else fine.directory('monet');projection=root/f'projection-d{dim}.json';model='local_attraction' if dim==2 else 'd3_attraction'
            maps[name]=dict(projection_path=str(projection),scientific_registration=bind(parent.REG if owners==16 else fine.REG),key='attraction',owners='projection' if owners==16 else 'fine_state',owner_prepare=str(root/'prepare.json'),pca_profiles={str(n):str((cache if owners==16 else root)/(str(n)+'-'+model+'.json')) for n in (1000000,4000000)})
            if owners==16:maps[name]['existing_projection_binding']=bind(projection)
    inputs=dict(roles_prepare=bind(out/'prepare.json'),source_roles=rolebinding,cohort_projection=inp['old_overview_projection'],small_truth=inp['small_truth'],current_truth=inp['current_truth'])
    paths=[str(__file__),study.__file__]
    for p in (parent_execution.REG,fine_execution.REG):paths.extend(b['path'] for b in read(p)['sources'])
    paths=list(dict.fromkeys(map(str,paths)));jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def draft(action,args=(),seconds=180,threads=2,memory=8,disk=.004,gpu=False,outputs=(),deps=()):
        jid='51-original-source-'+action+('-'+'-'.join(map(str,args)) if args else '')
        jobs.append(dict(id=jid,action=action,args=list(map(str,args)),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify',seconds=180,threads=4,memory=4,gpu=True,outputs=[study.QUAL])
    draft('prepare',seconds=120,memory=3,disk=.012,outputs=[study.OUT/'prepare.json'],deps=[need(study.QUAL,'passed')])
    for n in (1000000,4000000):
        sr=draft('source_truth',[n],seconds=2700,threads=4,memory=40 if n==4000000 else 16,disk=.012,gpu=True,outputs=[study.OUT/f'{n}-source.json'],deps=[need(study.OUT/'prepare.json')]);attempts=[];pcadeps=[]
        for model in study.MODELS:
            deps=[need(study.OUT/'prepare.json'),need(sr,None)]
            if model.startswith('owner64'):
                dim=int(model[-1]);pr=ROOT/'jobs'/f'49-finer-04-project-monet-d{dim}'/'receipt.json';deps.append(need(pr,None));pcm='local_attraction' if dim==2 else 'd3_attraction';pcadeps.append(need(ROOT/'jobs'/f'50-finer-output-attempt-monet-{n}-{pcm}'/'receipt.json',None))
            attempts.append(draft('score',[n,model],seconds=600 if n==1000000 else 1800,memory=12,disk=.004,outputs=[study.OUT/f'{n}-{model}-attempt.json'],deps=deps))
        draft('compare',[n],seconds=300,memory=6,disk=.006,outputs=[study.OUT/f'{n}-contrasts.json'],deps=[need(study.OUT/'prepare.json'),*[need(p,None) for p in attempts],*pcadeps])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        newdisk=sum(j['disk'] for j in jobs)+.015;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60;assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        parallel=[j for j in pending if j['id'].startswith('50-finer-output-attempt-')]+[j for j in jobs if j['action']=='score'];assert all(not j['gpu'] and j['threads']==2 and j.get('memory_gib',j.get('memory'))==12 for j in parallel)
        serial=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in parallel);schedule=serial+sum(math.ceil(sum(j['seconds']==b for j in parallel)/4)*(b+20) for b in sorted({j['seconds'] for j in parallel}))
        assert datetime.now(timezone.utc).timestamp()+schedule<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,maps=maps,source_bindings=bindings,
            original_plan_requirement='MONETboundedoriginalDINO1536truth panel alongsidefrozenPCA768, originaluniversalityplansection4. Existingrawembeddings; nonewdata/encoder/PCAfit.',
            hypothesis='Source15neighborstructureandthe apparent2D/3D/partitionbenefits maydependonPCA768targets. Compareunchangedmapcoordinates underoriginal1536targets; isolate representation/targetdefinitionfromnewmaptraining.',
            roster='Native2Doverviewallcandidates plus16/64owner local2D/3Dattraction,1Mand4Mcurrentreferences. Allfive mapsfixedbyidentity; fineprojections maystillbe pending, neverselectedbyquality. Missingfinebranchdoesnotblockothers.',
            roles='ExactlyexistingH14density1024exposedfamilies +1024calibration, sameclean1M/4Mprefixes. Originalquerysource rows/IDs andallfamilyexclusions retained; no sealedreserve/confirmation/newfamilyselection. MONETonly becauseoriginalPCAclause isrepresentation-specific, not cross-datasetreplication.',
            source_protocol='OriginalDINO1536rawFP32readsfromverifiedfullstore; exhaustiveCUDAFP32cosine,TF32off,fullfractionalcutoffties,querybatch32/referencechunk262144,forcedstreaming,independentfullreferenceelementwiseaudit4queries andsampledCPUFP64witnesses. ExactlyinheritedPCAtruthsubset reused. No relaxedprecision/auditfailure.',
            qualification='Synthetic1536-dimensionalduplicate/selfsourcefixture withfullindependentwitnesses. Canonicalraw rowreverse/singleton reads andexactcurrentPCAquerybytes on32cal. Everyprofile usesqualified64-owner exactFP64rank kernel anddensefullreferencecalibrationoracle. Rawstore/PCA/source-rolebindings mustexactmatchadmission.',
            source_shift='Sharedfractional source15targetmass=summin(rawweight,pcaweight)/15. A neighborchange, not proof ofirrecoverableinformationloss or upperboundonallmaps. Bothspaces areembeddingfidelitytargets, notsemanticgroundtruth.',
            controls='No maprefit/reprojection. Sameeligibility,coordinates,query/referenceIDs. Withinraw/PCAspaces compare2D→3D and16→64; target-space differenceofdifferences. Exclude source-distance-excessfromcross-spacearithmetic becauseunits/scalesdiffer.',
            evaluation='Fullquality/tail/zero/coverage/excess/inverse/density/payloadprofiles,1024families/2000pairedconditionalbootstrap. Original16/sourceboundarycohorts retained. Currenttargets only; rawfixed-old-targetcrowdingdecompositionexplicitlydeferred.',
            gates=h14['gates'],truth_seconds=2700,score_seconds=dict(one_million=600,four_million=1800),promotion='Not assessed',
            stopping='Oneattemptperstage. Sourcepilot262144references/cal256 twiceforwarmexecutionparity;2xrawloading+4xwarmtruthextrapolation+180mustfitremaining2700. Score4xcalibrationforecast+60and600/1800bounds. Failedsourceprecision/identity/cost leavesdependentcomparisonsunresolved; noauto retry,relaxationorparameterchange.',
            accounting='Allrawreads,PCAqueryvalidation,sourceconstruction,audits,scoring/failuresnewcharged. Existingfits/PCA/provenance remaininherited. RawvectorsRAM-only; max40GiBjobmemory, verifiedstoreboundedreads releasepages.',
            forecasts=dict(**bounds,actual_storage_gib=actual,new_retained_gib_bound=newdisk,prospective_storage_with_all_reservations_and_closeout_gib=peak,serial_other_plus_four_worker_score_phases_seconds=schedule,policy='Actualphysicalbytes+everyunfinishedfullreservation+newbounds+.2GiBcloseout. Serializeallnon-scorestages andfourCPU2/12GiBscorewaves. Deadlineandaggregate guardsunchanged.'),stages=jobs))
        for d in jobs:
            j=spec(d['id'],MODULE+'.pca_source',[d['action'],*d['args']],threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=50;enqueue(j,[need(study.ENROLLED),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(study.REG)['forecasts'],indent=2))

if __name__=='__main__':globals()[sys.argv[1]]()
