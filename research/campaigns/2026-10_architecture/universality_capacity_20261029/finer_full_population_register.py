"""H27 admission: fixed64-window native3D at full populations."""
from .common import *
from . import finer_full_population as study,finer_support as fine,full_window_population as coarse,local_support as teacher,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,sys,math


def draft():
    old=fine.registry();inputs={};prior=coarse.registry()
    for ds in study.COUNTS:
        inp=old['inputs'][ds];out=fine.directory(ds);parent=coarse.directory(ds)
        inputs[ds]=dict(support_prepare=bind(out/'prepare.json'),root_projection=inp['root_projection'],cohort_projection=inp['cohort_projection'],calibration_truth=inp['current_truth'],cpu_truth=prior['inputs'][ds]['cpu_truth'],full_source_io=prior['inputs'][ds]['full_source_io'],fit_d3=bind(out/'fit-d3.json'),projection_d3=bind(out/'projection.json'),old_profile_d3=bind(out/'4000000-dense.json'),coarse_small=bind(parent/'4000000-d3-current.json'),coarse_current=bind(parent/f'{study.COUNTS[ds]}-d3-current.json'),coarse_fixed=bind(parent/f'{study.COUNTS[ds]}-d3-fixed4000000.json'))
        for key,b in inputs[ds].items():
            value=read(checked(b))
            if key=='calibration_truth':assert value['k']==15 and value['metric']=='cosine'
            else:assert value['status'] in ('complete','passed')
        meta=read(checked(inputs[ds]['cpu_truth']))
        for n in (study.SMALL,study.COUNTS[ds]):checked(meta['records'][f'clean-{n}']['arrays'])
    paths=list(dict.fromkeys([str(__file__),study.__file__,study.exact.__file__,study.density_scores.__file__,*[b['path'] for b in old['sources']],*[b['path'] for b in prior['sources']]]));jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def add(step,action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.003,gpu=False,outputs=(),deps=()):
        jid=f'62-finer-full-{step:02d}-{action}-{ds}'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=False,outputs=list(map(str,outputs)),dependencies=list(deps)));return ROOT/'jobs'/jid/'receipt.json'
    add(0,'qualify',threads=4,memory=4,gpu=True,outputs=[study.QUAL])
    for ds in study.COUNTS:
        out=study.directory(ds);bridges=[]
        for d in (3,):bridges.append(add(1,'bridge',ds,[str(d)],seconds=1800,memory=12,disk=.004,outputs=[out/f'bridge-d{d}.json'],deps=[need(study.QUAL,'passed')]))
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
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,parent=bind(fine.REG),coarse_population_parent=bind(coarse.REG),kernel=old['kernel'],gates=old['gates'],counts=study.COUNTS,
            question='Does the64window competition/exclusion tradeoff change at fullclean unseen populations, compared with fixed16window charts?',
            hypothesis='At4M64windows lose broadrecovery despite sharedeligible-target gains. Atfullpopulation16window recovery isfarbelowitscoverageceiling, so reducedcompetition mayoutweigh moreexclusion. A4Mnegativecannotestablishthis interaction.',
            roster='Bothdatasets, native3D only, all262144support H24dense64 versus completedH22dense16. Fullclean6,275,644OpenAlex and69,722,800MONET; fourmillion bridges. No newfit/graph/data/embeddings/draw/confirmation/reserve. No outcome-selectedcell orparameter.',
            roles='Same1024exposed densityfamilies/all5120queries. ExistingCPUFP64current4M/fulltruth reused; fixed4Mfullpopulation targets/weights/cutoffs remainexact. Fullreference familyexclusions checked againsttraining andqueries duringprojection.',
            arithmetic='TwoCPU4Mbridges recompute H24dense3D againstCPUFP64targets. Partition andpopulation contrasts matchH22CPUFP64. OldFP32bridge isseparate sensitivitycontrast. CUDAFP32pointplacement unchanged; FP64mapranks.',
            identity='Frozen H18depth6tree/65koverview, H24native3D262ksupport, within64owner nearestanchors,32attractionsteps. Every4Mroot/owner/localcoordinate andeveryquery coordinate exact. Fineowner//4 matchescoarseowner. Source/PCA, finitecoords, singleton/reverse/duplicate, unchangedfit androle-order scatter verified.',
            qualification='Synthetic64-owner denseoracles withcurrent/fixed targets/self/fullties, local-placement equivalence, requestinvariance, fixedtarget monotonicity andscatter. Actualfullreference calibration oracle forfirstqueryineachrepresentedfineowner; missingcalibrationowners disclosed, no outcome-dependent replacement.',
            cost_gates='Beforefullscan:2*(max(inheritedfullsourceIO,worstwarmphysicalsegmentIOscaledtoN)+warm16384calibrationroot+route+3Dkernel scaledtoN)+600+600OA/2700MONETscorereserve mustfit remaining2400/14400s. SourceIOandkernelbounds justifiedfromH22/H24, notquality. Before eachscore:4*fullreferencecalibrationtime*readouts*1024/pilotrows+60bridge/300full mustfitremaining. One dimension only; no newcostgate afteroutcomes.',
            execution='IndependentCPU4Mbridges. FullRAMprojection plusdependentCPUscoring withinboundedGPUlease, alloccupancycharged. Entirefunction frozen; no automaticreplay. Oneattemptperstage. MONETprioritybeforeOA independentofquality.',
            storage='OrdinaryRAMcoordinates only,32GiBworkerbound. KeepH24full4Mpayloads untilallH27consumers close. Retainquerycoordinates, fullarray/sourcehashes andcompleteprofiles. No fullcoordinateexport/staticindex/productionlatencyclaim.',
            evaluation='Sixbudgets/tails/zero/coverage/inverse/sourceexcess/collisiondensity/candidatecounts/boundarycohorts. Paired2000conditionalfamily intervals. Originalcoarse16cohorts fixed,fine64means descriptive. Fixed4Mcompetition, targetreplacement, partition-at4M/full andpartition-by-densityinteraction. Sameutilityguard: B15lower>.005,B2000lower>=-.005,zeroB15upper<=.01. No fit/draw/simultaneousinference.',
            stopping='Costlimitedorinvalidpopulation remainsunresolved; independentotherdataset proceeds. No automaticboundincrease orunchangedretry. Nofits; everyfullbound beforehour35, finalcloseout36. FullGPUbounds temporarily constrain otheradmissions; thisisresource notqualitydependency.',
            promotion='Not assessed; scopedqualityloss doesnotrejectalllocalmaps.',forecasts=f,stages=jobs))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'];j=spec(d['id'],MODULE+'.finer_full_population',args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths);j['research_phase']='larger_followup';j['priority']=10 if d['dataset']=='openalex' else 9;enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[j['id'] for j in jobs],forecasts=f,created_utc=now()))
    print(json.dumps(f,indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
