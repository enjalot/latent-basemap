"""Prospective H33 local-target pilot, distinct from original million-row U3."""
from .common import *
from . import locality_target as study,locality_target_kernel as kernel,locality_target_evaluate as evaluation
from . import chart_capacity_work_register as budgets
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import sys,resource


def draft():
    parent=read(study.context_parent.REG);inputs={};native=None
    for ds in ('openalex','monet'):
        inp=dict(parent['inputs'][ds]);old=study.teacher.directory(ds);g=read(old/'graphs.json')
        inp.update(graph_receipt=bind(old/'graphs.json'),graph_arrays=g['graphs'],initializations={},native_fit_receipts={})
        for label in range(16):
            p=old/'fits/d3'/str(label)/'fit.json';v=read(p)
            assert len(v['initialization'])==1
            inp['initializations'][str(label)]=v['initialization'][0];inp['native_fit_receipts'][str(label)]=bind(p)
            if native is None:native=v['source_identity']
            assert native==v['source_identity']
        inputs[ds]=inp
    inherited=read(ROOT/'registrations/hierarchy-fitted-roundtrip-evaluation-v2.json')
    pinned=Path('/data/latent-basemap/parametric-umap06-site/umap')
    paths=list(dict.fromkeys([__file__,study.__file__,kernel.__file__,evaluation.__file__,budgets.__file__,
        *[b['path'] for b in inherited['sources']],*[str(p) for p in sorted(pinned.rglob('*.py'))]]))
    jobs=[]
    def add(step,action,ds='shared',seconds=300,threads=2,memory=4,disk=.002,gpu=False,fit=False,outputs=(),deps=()):
        jid=f'70-locality-target-{step:02d}-{action}-{ds}'
        jobs.append(dict(id=jid,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,
            gpu=gpu,fit=fit,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return dict(path=str(ROOT/'jobs'/jid/'receipt.json'))
    qual=add(0,'qualify',threads=4,memory=8,gpu=True,outputs=[study.QUAL])
    for ds in inputs:
        out=study.directory(ds)
        run=add(1,'run',ds,seconds=3600,threads=4,memory=16,disk=.012,gpu=True,fit=True,outputs=[out/'run-attempt.json'],deps=[qual])
        add(2,'analyze',ds,seconds=300,memory=4,disk=.002,outputs=[out/'contrasts.json',out/'movement.json'],deps=[run])
    return parent,inputs,native,paths,jobs


def forecast(jobs):
    f=budgets.forecast(jobs)
    f['fit_cutoff_seconds']+=sum(d['seconds']+20 for d in jobs if d['fit'] and d['action'] not in ('qualify','fit'))
    f['fit_cutoff_basis']='Every pending GPU bound plus new qualification and both complete3600s integrated native-fit stages must finish before fit cutoff.'
    return f


def inspect():
    _,_,_,paths,jobs=draft();f=forecast(jobs)
    print(json.dumps(dict(stages=len(jobs),sources=len(paths),forecasts=f,failures=budgets.failures(f)),indent=2))


def register():
    start=resource.getrusage(resource.RUSAGE_SELF);assert not study.REG.exists()
    parent,inputs,native,paths,jobs=draft()
    quals=[bind(study.teacher.QUAL),bind(study.context_parent.QUAL),bind(ROOT/'reports/hierarchy-finer-full-population-qualification-v1.json')]
    for b in quals:assert read(checked(b))['status']=='passed'
    review=ROOT/'audits/locality-target-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            sources=[bind(p) for p in paths],parent=bind(study.teacher.REG),context_parent=bind(study.context_parent.REG),inputs=inputs,
            source_roles=parent['source_roles'],kernel=parent['kernel'],native_source_identity=native,inherited_qualifications=quals,
            prospective_review=bind(review),stages=jobs,forecasts=f,
            question='At fixed native3D chart support and insertion, does a broader or reference-radius neighborhood target improve the useful detail of new points?',
            hypothesis='A fixed15 graph becomes more local as support grows. A fixed64 graph or bounded degree preserving an older-support radius may recover useful structure, or sacrifice tight detail, alter density and worsen chart seams. Full profiles in both datasets distinguish these tradeoffs.',
            original_plan_scope='A bounded native-chart pilot motivated by U3, using262144 support and old65536 anchors behind16fixedwindows. It does not complete the original medium2M/4M neural variable-radius controls or isolate the cause of historical scaling. No support/draw/seed replication, new source data or embedding.',
            roster='OpenAlex and MONET; native3D16windows,262144 reserved training support. Three fixed-target conditions: inherited H20 fixed15, new fixed64 and new radius64. Both new targets fit all16charts in each dataset with identical original seed42 initialization,200epochs,minimum distance.1,spread1,full-leaf negative pool andnegative sampling5. Matched updates are not equal fuzzy-edge work.',
            radius_rule='For each reserved training point, find its15th source neighbor among the original65536 support points in its fixedowner window, excluding self-ID. This old-support distance defines its radius. Among the exact64 nearest current-support neighbors, retain all distances<=radius, clipped to a degree of15..64; stable-ID ties pick the exact64-neighbor cap. All source neighborhoods,radii anddegrees in eachdataset are frozen in RAM andhashed before its firstnativefit. Report cap/floor counts, complete degree distributions and old/current radii. This target uses no development query or reference point.',
            fuzzy_target='Explicit self at column0. Standard pinned UMAP smooth_knn_dist is applied to each equal-degree row group using only its retained degree+1 distances and k=degree+1, local_connectivity1; standard membership strengths and full fuzzy union follow. Per-degree grouping also defines its zero-rho minimum-sigma reference mean. Fixed64 uses ordinary UMAP; a custom graph installed immediately before the same native embedding kernel implements variable degree. Uniform15/64 qualification must match standard graph, sigma/rho, initialization and final synthetic coordinates exactly.',
            controls='Source64 top-k first15 indices/distances must exactly replay the existing H20 graph; full stable-ID sort witnesses in everyactualwindow. All new native initial coordinates must exactly equal the corresponding saved H20 initialization. Support,overview/owners,candidatevisibility,15-neighbor arrival search,original32-step attraction,kernel parameters anddevelopment/source target identities remain fixed. Newgraph degree changes nativegeometry,positive weighting andoptimization work, not pure data size or model capacity.',
            roles='Same5120development/calibration queries and1024exposed density families; clean1M/4Mprefixes andfixedold1Mtargets. Original inherited CUDAFP32source truth and full-source denominator match H20. No confirmation, predecessor fresh outcomes, sealedreserve,new dataset or GraphMAE relationships.',
            qualification='Canonical256 source64 selection against exhaustive stable-ID full sort on random/duplicate/identicalnonzero fixtures, self-exclusion and singleton/reordered/duplicate requests. Uniformdegree fuzzy graph/standardnative optimizer exact equivalence; variabledegree explicit directed-weight oracle3e-7. Actualfirst15 graph replay,originalteacher query replay andall16owner fullreference dense coordinate-rank oracles.',
            evaluation='Two newfunctions at1M/4M/fixedold1M: allsixbudgets, tails,zero recovery,coverage,inverse reachability,source excess,density/collisions and originalcohorts. Paired fixed64-minus-fixed15,radius64-minus-fixed15,radius64-minus-fixed64. Fixedtarget competition monotonicity and exact1Mprefix invariance checked. Native target degree/radius/weight/connectivity profiles retained.',
            gates=dict(useful_B15='lower conditionalCI >.005',B2000_guard='lowerCI >=−.005',zero_B15_guard='upperCI <=.01',promotion='Not assessed'),
            movement='Same original65536training-only alignment correspondences and oldoverview RMS. New similarity frames report scales/reflections,overview-child,sibling andversion disagreement; no continuous seam guarantee or learned scale sharing.',
            storage='Keep both complete new nativefits, allquery/sibling/frame arrays and full per-query scientific evidence. Reuse explicit retained oldinitialization arrays after exact equality checks, with allbindings preserved; do notduplicate theirbytes or claimnew initializationdata. Complete new64-neighbor/fuzzygraphs and1M/4Mreferencecoordinate arrays remain boundedRAM only. Preserve graph/fullcoordinate hashes, exactprefix checks, full degree distributions, radius/weight/connectivity profiles and source-sort witnesses; no full newgraph/referencecache archive or futurecleanupcredit claimed.',
            cost_gates='Qualification300s GPU. Each dataset3600s integrated sourcegraph/nativeCPUfit/GPUprojection/dependentCPUscore stage, fullychargedGPUlease. After the first largestleaf target construction,4*pilot*15remainingleaves+1800fit/projection/scoring reserve mustfit remainingstage. Alltargets frozen before anyfit. After the first largestleaf two nativefits,4*fitpilot*15remainingleaves+1200projection/scoring reserve mustfit remainingstage. Pilotfits retained, no repeatedscientificpilot. Beforeprojection,4*warm16384bothfunctions*4M/16384+2*old4MsourceIO+600 mustfit remainingstage. Eachquality profile retains inherited4*calpilot*1024/pilotrows+45 gate. Partialfirstleaf fit saved if cost gate stops.',
            execution='RAM-only graph construction requires nativefit in the same boundedworker; RAM-onlyreferenceprojection requires dependentCPUscore inthatworker. WholeGPUlease counts, includingCPUintervals. Independentdatasetcontrast/movement jobs remainCPU; no unrelated GPU job waits for theircompletion. Actualactivecompute andwhole-stageoccupancy remain distinct. No new whole-serving latency extrapolation.',
            stopping='All5stages andbothdatasets admittedtogether. Wholeintegratedfitstages mustfinish beforeoriginalfitcutoff; allnumericsbeforehour35,closeouthour36. Validity/cost failures stayunresolved, no unchangedautomaticretry or sweep. Failedgraph/teacher doesnotblock unrelatedcompletedarchitecture evidence.',
            uncertainty='Conditional2000family bootstrap onfixedmaps and1024 exposedfamilies; nofit/draw or simultaneous inference. Embedding neighbors arenotsemantictruth.',promotion='Not assessed'))
        for d in jobs:
            module=MODULE+('.locality_target_evaluate' if d['action']=='analyze' else '.locality_target')
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=d['fit'],
                outputs=d['outputs'],card='U3',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='experiment')
            j['priority']=10 if d['action']=='qualify' else 20;j['research_phase']='larger_followup'
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/locality-target-preparation-v1.json',dict(card='U3',category='preparation',cpu_seconds=max(45.,u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1),
        gpu_stage_seconds=0.,scope='Native target implementation and prospective source/role/control/resource review; numerical qualification queued separately.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecasts=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
