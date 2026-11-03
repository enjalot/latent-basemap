"""Register the cross-parent boundary diagnostic before new placements."""
from .common import *
from . import cross_parent_seams as study, chart_capacity_work_register as budgets
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import resource
import sys


def draft():
    parent = read(study.frames.REG)
    inputs = {}
    for ds in ('openalex','monet'):
        inp = dict(parent['inputs'][ds])
        path = study.frames.directory(ds)/'frames.json'
        v = read(path)
        assert v['scientific_status']=='complete'
        inp['parent_frame_result'] = bind(path)
        for arm in v['arms']:
            inp[arm['arm']+'_frames'] = arm['frames']
        for b in inp.values():
            checked(b)
        inputs[ds] = inp
    paths = list(dict.fromkeys([__file__,study.__file__,budgets.__file__,
        *[str(RUNTIME/p) for p in ('jobs.py','scheduler_v3.py','operational.py')],
        *[b['path'] for b in parent['sources']]]))
    jobs = [dict(id='65-cross-parent-seams-00-qualify',action='qualify',dataset='shared',
        seconds=60,threads=2,memory=3,disk=.003,gpu=False,fit=False,outputs=[str(study.QUAL)])]
    for ds in inputs:
        jobs += [dict(id='65-cross-parent-seams-01-project-'+ds,action='project',dataset=ds,
            seconds=300,threads=2,memory=8,disk=.004,gpu=True,fit=False,outputs=[str(study.directory(ds)/'projection-attempt.json')]),
            dict(id='65-cross-parent-seams-02-analyze-'+ds,action='analyze',dataset=ds,
            seconds=240,threads=2,memory=3,disk=.006,gpu=False,fit=False,outputs=[str(study.directory(ds)/'seams.json')])]
    return inputs,paths,jobs


def inspect():
    _,paths,jobs = draft()
    f = budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    start = resource.getrusage(resource.RUSAGE_SELF)
    assert not study.REG.exists()
    inputs,paths,jobs = draft()
    inherited = [bind(study.frames.QUAL),bind(study.fine.QUAL),bind(study.coarse.QUAL)]
    assert all(read(checked(b))['status']=='passed' for b in inherited)
    with admission_lock(ROOT):
        f = budgets.forecast(jobs)
        assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],inputs=inputs,
            parent=bind(study.frames.REG),inherited_qualifications=inherited,stages=jobs,forecasts=f,
            question='Does parent alignment move fine-chart disagreement to boundaries between different3D parents?',
            hypothesis='The within-parent agreement gain in H29 may coexist with cross-parent disagreement inherited from independently aligned parent charts. Proper rigid frames and positive similarity frames may have different tradeoffs. Both datasets, both adjacency classes and all3 frozen frame versions are retained regardless of direction.',
            adjacency='Use the existing64 axis-aligned2D KD-tree leaf rectangles. Two leaves are adjacent only when they share a finite-coordinate face with positive length in the other axis; corner contacts excluded, unbounded outer intervals retained. For each query and class, choose the adjacent chart with minimum Euclidean distance from its unchanged overview point to the shared face segment, ties by chart label. Class is same coarse owner (fine owner//4) or different coarse owner. Eligibility and missing classes reported explicitly; no selection using frame discrepancy or retrieval outcomes.',
            roles='Exactly the original1024 exposed family queries and their original source/overview boundary cohorts; no reference arrivals or new queries. Geometry-only lower/upper face-distance quartiles provide registered descriptive near/far cohorts within each class. Existing262k source support is reread; no additional source population, confirmation/fresh-reserve exposure or seed/draw replication.',
            intervention='No fit or changed mapping recipe. Place the same existing query in its frozen owner and a named adjacent chart using unchanged H24native3D262k anchors/32-step attraction; cross-parent control uses unchanged H20native3Dparent function. Recomputed own fine/parent coordinates must equal retained snapshots byteexact. Frame versions are old overview-aligned baseline and exact H29proper rigid/similarity transforms, applied to the stored-styleFP32 baseline display inFP64.',
            identifiability='Within-parent and cross-parent effects are separate. Measure finejump, parentjump, own/alternate child-parent residuals, overview discrepancies and frame-version movement. The exact vector identity finejump=parentjump+childresidual_difference is checked; norms are not additive causal effects. This is a same-point counterfactual off-owner view, not a path, refit, changed retrieval, learned scale sharing or trivial consistency-training objective.',
            qualification='CPU grid adjacency against independent Manhattan-neighbor oracle, positiveface/corner/T-junction/unbounded cases, nearestface projection/stabletie/noeligible behavior and request reordering. Existing H24/H20insertion andH29frame algebra qualifications required. Real owner/parent replay, singleton/reverse/duplicate/reload exactness and unchanged source/fit/frame identities checked before comparison.',
            measurements=list(study.METRICS),
            evaluation='Full conditional mean intervals,0/.1/.5/.9/.95/.99/1 quantiles, originalcohorts, face-distance cohorts and parentgroups with>=30families. Exact pairing across frames on identical eligible rows, similarity-minus-rigid, paircounts and eligiblefraction. Finejump fractions above.05/.1/.25/.5/1 overview RMS are descriptive thresholds, not new acceptance gates. All intervals use existing2000family bootstrap; no simultaneous/fit uncertainty.',
            utility='Frozen raw owner-window lookup, density, coverage and full H24quality profiles remain unchanged and linked. No mixed-chart retrieval claim. No new perceptual/promotion threshold; a seam tradeoff does not reject hierarchy or learnedsharing.',
            cost='One60sCPUqualification; eachdataset300sGPUplacement plus240sCPUanalysis. All source/PCA reads, repeated timing/qualification requests, failed attempts and analysis charged. Forecast4*warm64request*(1024/64)+60 must fit remaining300s; first timing alsocharged. Analysis is separate from GPU execution. No whole-request latency or performance speedup claim from cached roots.',
            stopping='Five stages admitted together under actualclosedcharges+fullpendingbounds and actualstorage+all reservations+.2GiBcloseout. No futurecleanupcredit. Qualification/cost/worker failures leave only affected comparisons unresolved; no automaticretry or changed gate. No fit, all numerics complete before existinghour35 cutoff, finalcloseouthour36.',
            promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.cross_parent_seams',args,threads=d['threads'],memory=d['memory'],
                seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],fit=False,outputs=d['outputs'],
                card='U8',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['priority']=14
            j['research_phase']='larger_followup'
            deps=[dict(path=str(study.ENROLLED),status='complete')]
            if d['action']=='project':
                deps.append(dict(path=str(ROOT/'jobs/65-cross-parent-seams-00-qualify/receipt.json')))
            elif d['action']=='analyze':
                deps.append(dict(path=str(ROOT/'jobs'/('65-cross-parent-seams-01-project-'+d['dataset'])/'receipt.json')))
            enqueue(j,deps)
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),
            jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/cross-parent-seams-preparation-v1.json',dict(card='U8',category='preparation',
        cpu_seconds=max(20.,u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1),gpu_stage_seconds=0.,
        scope='Prospective source/role/boundary design review and registration; queued numerical qualification charged separately.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':
    globals()[sys.argv[1]]()
