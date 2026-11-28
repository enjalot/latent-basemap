"""Admission of complete fixed-chart population contrasts at matched arithmetic."""
from .common import *
from . import full_window_population as study,local_support as teacher,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,sys,math


def draft():
    old=teacher.registry();inputs={}
    for ds in study.COUNTS:
        inp=old['inputs'][ds];out=teacher.directory(ds)
        inputs[ds]=dict(support_prepare=bind(out/'prepare.json'),root_projection=inp['root_projection'],cohort_projection=inp['cohort_projection'],calibration_truth=inp['current_truth'],cpu_truth=bind(PREV/'data'/ds/'density-truth-v1/complete.json'),full_source_io=bind(SECONDARY/'density'/f'{ds}-A4000000-w2048-d3-s42/complete.json'),**{f'fit_d{d}':bind(out/f'fit-d{d}.json') for d in (2,3)},**{f'projection_d{d}':bind(out/f'projection-d{d}.json') for d in (2,3)},**{f'old_profile_d{d}':bind(out/f'4000000-d{d}_dense.json') for d in (2,3)})
        for key,b in inputs[ds].items():
            value=read(checked(b))
            if key=='calibration_truth':assert value['k']==15 and value['metric']=='cosine'
            else:assert value['status'] in ('complete','passed')
        meta=read(checked(inputs[ds]['cpu_truth']))
        for n in (study.SMALL,study.COUNTS[ds]):checked(meta['records'][f'clean-{n}']['arrays'])
    paths=list(dict.fromkeys([str(__file__),study.__file__,study.exact.__file__,study.density_scores.__file__,*[b['path'] for b in old['sources']]]));jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def add(step,action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.003,gpu=False,outputs=(),deps=()):
        jid=f'54-full-window-{step:02d}-{action}-{ds}'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=False,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/jid/'receipt.json'
    add(0,'qualify',threads=4,memory=4,gpu=True,outputs=[study.QUAL])
    for ds in study.COUNTS:
        out=study.directory(ds);bridges=[]
        for d in (2,3):bridges.append(add(1,'bridge',ds,[str(d)],seconds=1800,memory=12,disk=.004,outputs=[out/f'bridge-d{d}.json'],deps=[need(study.QUAL,'passed')]))
        run=add(2,'run',ds,seconds=study.BOUNDS[ds],threads=8,memory=32,disk=.014,gpu=True,outputs=[out/'full-attempt.json'],deps=[need(study.QUAL,'passed')])
        add(3,'compare',ds,seconds=300,memory=12,disk=.004,outputs=[out/'contrasts.json'],deps=[*[need(p,None) for p in bridges],need(run,None)])
    return old,inputs,paths,jobs


def forecast():
    old,inputs,paths,jobs=draft();bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
    newdisk=sum(j['disk'] for j in jobs)+.01;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2;serial=sum(j['seconds']+20 for j in [*pending,*jobs])
    f=dict(**bounds,actual_storage_gib=actual,new_retained_gib_bound=newdisk,prospective_storage_with_all_reservations_and_closeout_gib=peak,conservative_all_serial_seconds=serial,free_primary_gib=shutil.disk_usage('/data').free/GIB,free_secondary_gib=shutil.disk_usage('/data2').free/GIB,free_root_gib=shutil.disk_usage('/').free/GIB,
        basis='All unfinished full CPU/GPU/disk bounds plus actual allocatedbytes, new full stage bounds andcloseout. Deadline serializes all stages conservatively. Full referencecoordinates resideinordinaryRAM only;32GiB perintegratedworker includes IDcache/order/trees/sourcechunks. GPUoccupancy includes dependentCPUscoring.')
    return old,inputs,paths,jobs,f


def inspect():print(json.dumps(forecast()[-1],indent=2))


def register():
    assert not study.REG.exists()
    with admission_lock(ROOT):
        old,inputs,paths,jobs,f=forecast();assert f['prospective_storage_with_all_reservations_and_closeout_gib']<6
        assert f['free_primary_gib']-(f['prospective_storage_with_all_reservations_and_closeout_gib']-f['actual_storage_gib'])>=60 and f['free_secondary_gib']>=60 and f['free_root_gib']>=20
        assert datetime.now(timezone.utc).timestamp()+f['conservative_all_serial_seconds']<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,parent=bind(teacher.REG),kernel=old['kernel'],gates=old['gates'],counts=study.COUNTS,
            question='Do fixed stronger16window charts retain useful detail atfullclean unseenpopulations, andhowmuch loss is addedcompetition versus changing source targets?',
            hypothesis='Denseanchors improve4Mquality withoutsolvingcrowding. Persistent2D/3D charts may lose detail atfullpopulation, while3Dmayretainrelativebenefit. Coverage and source-targetreplacement may alter the apparent densityresponse.',
            roster='Bothdatasets/bothnative2D3D H20dense262144support maps. Fullclean6,275,644OpenAlex and69,722,800MONET. No H21studentoutcome gate orpercellselection. No newfit/graph/data/embeddings/draw/confirmation/reserve.',
            roles='Exactlysame1024exposed densityfamilies/all5120dev+calqueries. Allfullreference familyexclusions recheckedwhileprojecting againstteachertraining andqueries. ExistingCPUFP64current4M/fulltruth reused; fixed4Mfullpopulation truthrebinding preserves everytarget/weight/cutoff.',
            arithmetic='FourCPU-only4Mbridges recomputeH20densequalityagainstCPUFP64sourcetargets. Allpopulationcontrasts use this arithmetic. OldGPUFP32sourceprofile difference isseparate sensitivitycontrast. Mapfunction unchangedCUDAFP32 nearest/placement andFP64 mapranks.',
            identity='Bothdimensions sharelocalnearestlookup but preserve originalperdimensionplacement exactly. All4Mexistingroot/owner/localcoordinates andallquerycoordinates matchbyteexactly; source/PCAidentity, fullfinitecoords, singleton/reverse/duplicates andfixedfitchecks. Stream andcoordinates hashed; original role ordering restored after sortedphysicalreads.',
            qualification='Synthetic sharedlookupversusseparateplacement, canonicalroot/routing/requestinvariance, current/fixed targets withself/fullties/16owners andindependent denseoracles, fixedtargetmonotonicity/scatter. Eachscientificprofile usesfullreference calibration rank/top15oracle across16owners.',
            cost_gates='Beforefullscan:2*(max(inheritedfullsourceIO,worstwarm early/middle/late20k physicalsegment IO scaledtoN)+warm16384calibrationroot+route+bothdimensionkernel scaledtoN)+600+600OA/5400MONETscore reserve mustfit remaining2400/21600s stage. Coldsetupchargedbutnotmultiplied. Afterfullprojection:4*fullreferencecalibration rankingtime*numberof1024queryreadouts/pilotrows+300 per dimension mustfitremainingstage.4Mbridge uses+60 and1800sbound. Timing-onlycalibrationtargets arefixedold4MFP32; scientifictruth CPUFP64.',
            execution='SeparateCPU4Mbridges; fullRAMprojection anddependentCPUscoringwithinoneboundedGPUlease. EntirestageGPUoccupancycountedincludingCPUwork, utilizationdistinct. LowprioritybehindalreadyadmittedGPUwork; unrelatedCPUcontinues. FullRAMcoordsneverpersistedtofilesystem/tmpfs. Completedprofilesdurable; interruptedfullprojectionrequiresseparatenewreplayadmission, noautomaticretry.',
            storage='No fullcoordinatecache; retain frozenmaps/source/roles,querycoords,hashes,completeprofiles/tails andcostreceipts. Not a fullcoordinateexport orstaticmapindexbenchmark. Peak ordinaryworkerRAM32GiB, aggregateguard unchanged.',
            evaluation='Sixbudgets/tails/zero/coverage/inverse/sourceexcess/collisiondensity/candidatecounts/boundarycohorts. Paired2000conditionalfamily intervals. fixed4Mtargetcoverageexactandfixedbudgetrankmonotonicity; currenttargetreplacement separate. Dimensionanddensityinteraction, no fit/draw/simultaneousconfirmation.',
            stopping='Oneattemptperstage. Costlimiteddim/population staysunresolvedindependently; source/qualificationfailure stopsinvalidwork. No automaticboundincrease, recipechangeorunchangedretry. No newfit; ordinarynumerics beforehour35 andcloseout36.',
            promotion='Not assessed; scopedqualityloss doesnotrejectalllocalmaps.',forecasts=f,stages=jobs))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'];j=spec(d['id'],MODULE+'.full_window_population',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths);j['research_phase']='larger_followup';j['priority']=10 if d['dataset']=='openalex' else 9;enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[j['id'] for j in jobs],forecasts=f,created_utc=now()))
    print(json.dumps(f,indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
