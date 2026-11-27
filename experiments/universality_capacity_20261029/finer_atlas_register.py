"""Prospective full-bound admission for the one finer fixed-atlas intervention."""
from .common import *
from . import finer_atlas as study,finer_atlas_evaluate as evaluation,finer_atlas_performance as performance
from . import window_population_four_million as parent,window_reference_cache_execution as execution,capacity_dimension
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import shutil,math,sys


def register():
    assert not study.REG.exists();old=parent.registry();inputs={}
    for ds in ('openalex','monet'):
        inp=old['inputs'][ds];out=parent.directory(ds);cached=ROOT/'hierarchy'/ds/'window-four-million-reference-cache-v2'
        baseline={p:{m:bind(cached/(p+'-'+m+'.json')) for m in study.MODELS} for p in study.POPULATIONS}
        for records in baseline.values():
            for b in records.values():assert read(checked(b))['status']=='complete'
        inputs[ds]=dict(global_fit=inp['global_fit'],overview_prepare=inp['overview_prepare'],cohort_projection=inp['old_overview_projection'],roles_prepare=bind(out/'prepare.json'),root_projection=bind(out/'projection-d2.json'),
            old_projection_d2=bind(out/'projection-d2.json'),old_projection_d3=bind(out/'projection-d3.json'),old_fit_d2=inp['local_fit_d2'],old_fit_d3=inp['local_fit_d3'],baseline_profiles=baseline,
            **{k:inp[k] for k in ('small_truth','current_truth','fixed_truth')})
    paths=[str(__file__),study.__file__,evaluation.__file__,performance.__file__]
    for p in (parent.REG,execution.REG):paths.extend(b['path'] for b in read(p)['sources'])
    paths=list(dict.fromkeys(map(str,paths)));jobs=[]
    def need(p,status='complete'):return dict(path=str(p),**({} if status is None else dict(status=status)))
    def draft(step,action,ds='shared',args=(),seconds=180,threads=2,memory=8,disk=.003,gpu=False,fit=False,outputs=(),deps=()):
        jid=f'49-finer-{step:02d}-{action}-{ds}'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,dataset=ds,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft(0,'qualify',seconds=240,memory=4,outputs=[study.QUAL])
    draft(0,'qualify_gpu',seconds=180,threads=4,memory=4,gpu=True,outputs=[study.GPUQUAL])
    for ds in inputs:
        out=study.directory(ds);prep=out/'prepare.json'
        draft(1,'prepare',ds,seconds=180,disk=.012,outputs=[prep],deps=[need(study.QUAL,'passed')])
        gr=draft(2,'graphs',ds,seconds=600,threads=4,memory=8,disk=.018,gpu=True,outputs=[out/'graphs.json'],deps=[need(prep),need(study.GPUQUAL,'passed')])
        projections={}
        projections['controls']=draft(4,'project',ds,['controls'],seconds=2700,threads=4,memory=14,disk=.045,gpu=True,outputs=[out/'projection-controls-attempt.json'],deps=[need(prep),need(study.GPUQUAL,'passed')])
        for dim in (2,3):
            fr=draft(3,'fit',ds,[str(dim)],seconds=900,threads=2,memory=8,disk=.012,fit=True,outputs=[out/f'fit-d{dim}-attempt.json'],deps=[need(prep),need(gr,None)])
            projections[f'd{dim}']=draft(4,'project',ds,[f'd{dim}'],seconds=2700,threads=4,memory=14,disk=.075 if dim==2 else .105,gpu=True,outputs=[out/f'projection-d{dim}-attempt.json'],deps=[need(prep),need(fr,None),need(study.GPUQUAL,'passed')])
            draft(6,'movement',ds,[str(dim)],seconds=180,memory=6,disk=.004,outputs=[out/f'movement-d{dim}.json'],deps=[need(prep),need(projections[f'd{dim}'],None)])
        for pop in study.POPULATIONS:
            attempts=[]
            for model in study.MODELS:
                kind=study.branch(model);deps=[need(prep)] if kind=='root' else [need(prep),need(projections[kind],None)]
                attempts.append(draft(5,'attempt',ds,[pop,model],seconds=study.score_seconds(pop),memory=12,disk=.004,outputs=[out/(pop+'-'+model+'-attempt.json')],deps=deps))
            draft(7,'compare',ds,[pop],seconds=300,memory=6,disk=.006,outputs=[out/(pop+'-contrasts.json')],deps=[need(prep),*[need(p,None) for p in attempts]])
        draft(8,'density',ds,seconds=300,memory=6,disk=.004,outputs=[out/'density-contrasts.json'],deps=[need(out/(p+'-contrasts.json')) for p in study.POPULATIONS])
        draft(6,'performance',ds,seconds=600,threads=4,memory=10,disk=.004,gpu=True,outputs=[out/'performance.json'],deps=[need(prep),*[need(p,None) for p in projections.values()]])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        newdisk=sum(j['disk'] for j in jobs)+.025;peak=actual+sum(j['disk_gib'] for j in pending)+newdisk+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        scores=[j for j in jobs if j['action']=='attempt'];serial=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in scores)
        schedule=serial+sum(math.ceil(sum(j['seconds']==bound for j in scores)/4)*(bound+20) for bound in (600,1800))
        assert datetime.now(timezone.utc).timestamp()+schedule<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        prefit=sum(j['seconds']+20 for j in [*pending,*jobs] if j not in scores and j['action'] not in ('compare','density','movement','performance'))
        assert datetime.now(timezone.utc).timestamp()+prefit<datetime.fromisoformat(contract()['new_fit_cutoff_utc']).timestamp()
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),parent_execution=bind(execution.REG),sources=[bind(p) for p in paths],inputs=inputs,
            hypothesis='Atfixedunique65536support andpersistent2Doverview, one64-owner nestedpartition may trade source-neighbor exclusion for lesscompetition and improvedlocalresolution. Test bothlocaldimensions andarrivalrules; nochartcountsweep.',
            controls='Rootwindow64 has nofitdependency. Rootthroughlocalanchors has a separateprojection independentofgraphs/fits. Native2D/3Dshare newwithin64leaf source15graphs butindependentfits/projections. Allsix16window baselines reusedexactly. Same200epoch/fullleafnegativepool/seed42recipe and32steparrival.',
            hypotheses=['H18a narrowerwindows reducecoverage/payload atfixedtruth','H18b fineranchors/localgeometry canoffsetexclusion atfinebudgets','H18c dimension andarrival interactwithgranularity','H18d densitycrowding persistsorweakens underfinepartition','H18e fixednewversion preservesindependentarrivals whilechangingversion/seam/costtradeoffs'],
            identifiability='Partitionchangesvisibility,anchorpool,graph/negativepopulation,coordinatescale/fuzzywork. Sameunique support andtotalcoordinatecount, not equalcompute. Independentlocalfits are not learned scale sharing or contextsupervision. 3Drootz0frame only a gauge.',
            roles='Exactly existingH14/1024exposeddensityfamilies/all5120queryIDs/cal1024/reference1M/4M. Original16owner/source/overviewboundarycohorts fixed. Newfineowner descriptivecounts; no noisy64leafCIclaim. No confirmation/reserve/newdata/embeddings.',
            qualification='64ownerassembly uses unchangedexacttree/metricbytecode andownedreferenceidentitycache. Synthetic2D/3D random/duplicate/alltie,current/fixed/self/zero/reorder checks againstCSR andindependentdenseoracles. All64source-search/placementfixture. Everyrealprofile firstcalqueryperrepresentedleaf densecheck of fullreferencetargetranks/top15; missingcalleaves disclosed. Parent treeprefix/fulloldowners exact.',
            inherited_qualification=dict(search=bind(study.fast.QUAL),placement=bind(ROOT/'reports/hierarchy-anchor-dimension-qualification-v1.json')),
            calibration='Pilotfirst256cal plusfirstcalqueryperrepresented64owner; identity/routeonly. Projectiontiming repeats1024cal16times toamortizecalls. No scientificreplication.',
            kernel=old['kernel'],gates=old['gates'],graph_seconds=600,projection_seconds=2700,score_seconds=dict(one_million=600,four_million=1800),
            uncertainty='Paired2000familyconditionalintervals onfixedfits; no simultaneousorfit/drawinference. Failedpromotionmargin limitsnamedcontrast only.',promotion='Not assessed',
            stopping='Oneattemptperstage; noauto retry/bound/gate/role/parameterchanges. Costforecasts use4x timings plusdeclaredoverheads. Anyfailedfit leavesindependentcontrols/dimension eligible; unresolvedartifactsremainexplicit. Fitsbeforehour32,numericsbeforehour35; closebyhour36.',
            performance='Fullsource/PCA+globalrootlookup+depth6route+localinsertion; freshfirstrequest and3orderedwarmobservations at1/32/256/1024. Encoder/index/render/networkexcluded. Static64ownercoordinate-indexbenchmarkdeferred; prior16ownerindexcostdoesnottransfer.',
            seams='Training-only similarityalignment ofnewcharts tofixedoverview, samepointroot/siblingdisagreement andold16→new64versionmovement. Siblingregionsdifferwithdepth; no continuous/semanticseamclaim.',
            forecasts=dict(**bounds,actual_storage_gib=actual,new_retained_gib_bound=newdisk,prospective_storage_with_all_reservations_and_closeout_gib=peak,
                serial_non_score_and_four_worker_score_phases_seconds=schedule,fit_cutoff_conservative_seconds=prefit,
                policy='Allphysicalbytes plusfullnew/unfinishedreservations and.2GiBcloseout; fullstagebounds. Serializeallnon-score work thenfourCPU2/12GiBscoreworkers, separate600/1800waves. Runtimeaggregateguards stillapply. No creditforfuturedeletions.'),stages=jobs))
        for d in jobs:
            action=d['action'];module=MODULE+'.finer_atlas_performance' if action=='performance' else MODULE+'.finer_atlas'
            args=(['run',d['dataset']] if action=='performance' else ['dispatch',action]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'] if action in ('qualify','attempt','compare','density','movement') else [action]+([] if d['dataset']=='shared' else [d['dataset']])+d['args'])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],outputs=d['outputs'],card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths)
            j['research_phase']='larger_followup';j['priority']=100 if action=='graphs' else 80 if action=='project' else 70
            enqueue(j,[need(study.ENROLLED),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(study.REG)['forecasts'],indent=2))

if __name__=='__main__':globals()[sys.argv[1]]()
