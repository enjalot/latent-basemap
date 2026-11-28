"""Admit full population serving measurements with charged coordinate reconstruction."""
from .common import *
from . import full_window_lookup as study, chart_capacity_work_register as budgets
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
import sys


def draft():
    parent=study.mapping.registry();old_index=study.prior.registry()
    retained=read(ROOT/'registrations/hierarchy-cross-parent-seams-v1.json');inputs={}
    names=('fine_prepare','fine_state','fine_coordinates','fine_fit','fine_arrays','fine_retention','roles','root_arrays','root_manifest')
    for ds in ('openalex','monet'):
        inp={k:retained['inputs'][ds][k] for k in names}
        folder=study.mapping.directory(ds)
        p=folder/'projection.json';v=read(p)
        assert read(folder/'full-attempt.json')['scientific_status']=='complete'
        inp.update(full_projection=bind(p),queries=v['queries'],full_quality=bind(folder/f'{study.COUNTS[ds]}-d3-current.json'),
            old_lookup=bind(study.prior.directory(ds)/'lookup.json'))
        for b in inp.values():
            checked(b)
        inputs[ds]=inp
    paths=list(dict.fromkeys([__file__,study.__file__,budgets.__file__,
        *[str(RUNTIME/p) for p in ('jobs.py','scheduler_v3.py','operational.py')],
        *[b['path'] for b in parent['sources']],*[b['path'] for b in old_index['sources']]]))
    jobs=[dict(id='74-full-window-lookup-00-qualify-shared',action='qualify',dataset='shared',seconds=60,
        threads=2,memory=4,disk=.001,gpu=False,fit=False,outputs=[str(study.QUAL)])]
    for ds in inputs:
        jobs.append(dict(id='74-full-window-lookup-01-run-'+ds,action='run',dataset=ds,seconds=study.BOUNDS[ds],
            threads=4,memory=32 if ds=='monet' else 16,disk=.003,gpu=True,fit=False,
            outputs=[str(study.directory(ds)/'lookup.json')]))
    return parent,inputs,paths,jobs


def inspect():
    _,_,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();parent,inputs,paths,jobs=draft()
    source_roles=read(ROOT/'registrations/hierarchy-finer-support-v1.json')['source_roles']
    components={ds:bind(PREV/'data'/ds/'components.u32.npy') for ds in inputs}
    qual=[bind(study.mapping.QUAL),bind(study.prior.QUAL)]
    assert all(read(checked(b))['status']=='passed' for b in qual)
    review=ROOT/'audits/full-window-lookup-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        assert f['prospective_storage_with_all_reservations_and_closeout_gib']+.003<6
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,
            source_roles=source_roles,components=components,kernel=parent['kernel'],
            parent_projection=bind(study.mapping.REG),parent_index=bind(study.prior.REG),
            inherited_qualifications=qual,prospective_review=bind(review),stages=jobs,forecasts=f,
            question='What are actual static coordinate-index construction, query and memory costs at the complete clean6.28M/69.72M populations?',
            hypothesis='The4M index results may not predict fullpopulation index/memory orcutoff-candidate costs. Fullsize coordinate lookup can remain cheap even when source-space placement and fine-detail quality are difficult; direction is not an acceptancegate.',
            roles='SamefixedH24native3D64windows/262ksupport andH27fullclean referenceIDs, samecalibration positions4096:5120 inexisting5120querypack. Queriesdisjointfromreferences byexistingfamily roles andexplicitchecks. Bothdatasets included regardlesstiming. No newdata, fits, graph, source-neighbor targetevaluation, confirmation, newdraw orseedreplication.',
            dependency_reconstruction='H27fullcoordinates wereordinaryRAMonly. Thisnewexperiment explicitlyauthorizes onebounded reconstruction per dataset ofthat exactfrozenfunction. Use unchangedH27project_vectors andsame source/PCA/roles/physicalreadorder. Require fullcoordinate,owner,referenceID andsource-streamhashes equalH27, exactretained1Mcoordinates, exactold4Mroots/owners, allquerycoordinates, canonicalrequestchecks and unchangednativefits. No serializedcache orstandalone scientificreplication is claimed.',
            index_contract='SamequalifiedWindowIndex/cKDTree implementation: assignedwindowEuclidean neighbors, explicitFP64 distances, stable-IDtiehandling. Full64owner denseoracles at15/250/2000 beforetiming. Rawcoordinates fixed; no reranking, dynamiclayout, clicked-reference selfexclusion orincrementalupdate.',
            qualification='ReuseexactboundH27mapping andH28syntheticindexqualification; actualquery/retentionidentities andNumPy/SciPyversions mustmatch. Allfullpopulationcoordinate hashes verifiedbeforeindex. Everyrepresentedowner mustbeall64 andpass independentcomplete dense oracle; outputhashes repeated exactly inorderedtimings.',
            measurement='Separate identityhashing, chargedsource/PCA/fullprojection components, indexbuild, denseoracles and36ordered warmrequest observations:1/32/256/1024 queries times15/250/2000 outputs times3. Recordcandidatecounts, outputhashes, ownervoxelcounts, currentRSSbefore/afterindex, cumulativepeakRSS andexplicitcoordinate/partition/tree-data/tree-index payloads.',
            cost_gates='Wholebounds2100sOpenAlex/9300sMONET,4threads,16/32GiBhostRAM. Beforefullmapping:2*max(previouscompletedH27source+kernelcomponents,max(previousH27sourceIO,worstwarm20kphysicalsegment*N/rows)+warm16384calibrationkernel*N/16384)+1200 mustfitremainingbound. Reserve900s beforeindexstart. Afterfull denseoracles, timingforecast3*1024B2000pilot*35remainingobservations+60mustfitremainingbound. Pilotcounts asfirstordered observation. OriginalH27gates/bounds areunchanged; this is a newservingquestion withcompleteddependencycost evidence.',
            accounting='Allreconstruction, source/PCA, checks, oracles, index andtiming inoneGPUstage per dataset toretainfullcoordinatesonly inordinaryRAM. EntireleaseincludingCPU intervals charged. ExistingH27quality/source-targetconstruction cost remainsinherited; newreconstruction isnewspending. No temporaryfilesystemcache, cloud orpaidservice.',
            uncertainty='Three ordered shared-host timing observations, not independentreplications, latencyconfidenceintervals, productiontails orcausalspeedups. Full cleanpopulation,onefixedmapversion and1024calibrationqueries. Originalquality profileslinkedseparately.',
            memory='RSSdelta isnotisolated indexallocation; cumulativepeak includes earlierreconstruction. Explicitarraypayloads includeindexcopies butomit treenodes/Python/allocatoroverhead andcanalias otherinputs. Encoder/newpointinsertion/network/rendering excludedfromwarmlookup.',
            stopping='All3stages jointly admitted againstactualcharges+allunfinishedfullbounds andactualstorage+allreservations+.2GiBcloseout+.003GiBpartialmaterialization. Originalnumericalhour35cutoff andhour36closeoutunchanged. No automaticreplay afterhash/cost/memory failure; preservepartial reconstructionreceipt ifcomplete, failedservingcomparisonunresolved. No scientificrejection frombudget exhaustion.',
            promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.full_window_lookup',args,threads=d['threads'],memory=d['memory'],
                seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],outputs=d['outputs'],card='U8',
                experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['priority'],j['research_phase']=20,'larger_followup'
            deps=[dict(path=str(study.ENROLLED),status='complete')]
            if d['action']=='run':deps.append(dict(path=str(ROOT/'jobs/74-full-window-lookup-00-qualify-shared/receipt.json')))
            enqueue(j,deps)
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    immutable(ROOT/'accounting/full-window-lookup-preparation-v1.json',dict(card='U8',category='preparation',cpu_seconds=180.,gpu_stage_seconds=0.,
        scope='Prospective fullsize serving/reconstruction design, implementation, source/identity/cost review andregistration. No numerical qualification orsource replay beforeadmission.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
