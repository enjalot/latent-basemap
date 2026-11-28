"""Prospective registration and whole-roster admission for H34."""
from .common import *
from . import parent_group_offsets as study, parent_group_offsets_evaluate as evaluation
from . import chart_capacity_work_register as budgets
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
import resource
import sys


def draft():
    parent = read(study.seam_execution.REG)
    inputs = {}
    for ds in ('openalex', 'monet'):
        inp = dict(parent['inputs'][ds])
        folder = study.prior.directory(ds)
        corrected = study.seam_execution.directory(ds)
        for name, path in [('seam_projection', folder/'projection.json'), ('seam_result', corrected/'seams.json')]:
            v = read(path)
            assert v['status']=='complete' and v.get('scientific_status','complete')=='complete'
            inp[name] = bind(path)
        inp['seam_projection_arrays'] = read(folder/'projection.json')['arrays']
        inp['seam_measurements'] = read(corrected/'seams.json')['per_query']
        inp['family_repair'] = bind(corrected/'identity-repair.json')
        for b in inp.values():
            checked(b)
        inputs[ds] = inp
    paths = list(dict.fromkeys([__file__, study.__file__, evaluation.__file__, budgets.__file__,
        *[str(RUNTIME/p) for p in ('jobs.py', 'scheduler_v3.py', 'operational.py')],
        *[b['path'] for b in parent['sources']]]))
    jobs = []
    def add(step, action, ds='shared', seconds=60, memory=3, disk=.001, gpu=False, fit=False, output=''):
        jobs.append(dict(id=f'71-parent-group-offsets-{step:02d}-{action}-{ds}', action=action, dataset=ds,
            seconds=seconds, threads=2, memory=memory, disk=disk, gpu=gpu, fit=fit,
            outputs=[str(output if ds=='shared' else study.directory(ds)/output)]))
    add(0, 'qualify', output=study.QUAL)
    for ds in inputs:
        add(1, 'prepare', ds, output='prepare-attempt.json')
        add(2, 'project', ds, seconds=600, memory=8, disk=.002, gpu=True, output='projection-attempt.json')
        add(3, 'fit', ds, seconds=120, disk=.002, fit=True, output='fit-attempt.json')
        add(4, 'analyze', ds, seconds=300, disk=.004, output='seams.json')
    return inputs, paths, jobs


def forecast(jobs):
    f = budgets.forecast(jobs)
    f['fit_cutoff_seconds'] += sum(j['seconds']+20 for j in jobs if j['action'] in ('prepare', 'project'))
    f['prospective_storage_plus_largest_stage_materialization_gib'] = f['prospective_storage_with_all_reservations_and_closeout_gib']+max(j['disk'] for j in jobs)
    return f


def failures(f):
    return budgets.failures(f)+(['storage_partial_materialization'] if f['prospective_storage_plus_largest_stage_materialization_gib']>=6 else [])


def inspect():
    _, paths, jobs = draft()
    f = forecast(jobs)
    print(json.dumps(dict(sources=len(paths), stages=len(jobs), forecast=f, failures=failures(f)), indent=2))


def register():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    assert not study.REG.exists()
    inputs, paths, jobs = draft()
    source_roles = study.prior.fine.registry()['source_roles']
    components = {ds:bind(PREV/'data'/ds/'components.u32.npy') for ds in inputs}
    quals = [bind(study.prior.QUAL), bind(study.frames.QUAL), bind(study.prior.fine.QUAL), bind(study.prior.coarse.QUAL)]
    assert all(read(checked(b))['status']=='passed' for b in quals)
    review = ROOT/'audits/parent-group-offsets-prospective-review-v1.json'
    assert read(review)['status']=='passed'
    assert read(review)['numerical_sources']==[bind(p) for p in (study.__file__, evaluation.__file__, __file__)]
    with admission_lock(ROOT):
        f = forecast(jobs)
        assert not failures(f), failures(f)
        immutable(study.REG, dict(status='registered', experiment_id=study.EXPERIMENT, created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'), sources=[bind(p) for p in paths],
            inputs=inputs, source_roles=source_roles, components=components, inherited_qualifications=quals,
            parent=bind(study.seam_execution.REG), original_seam_study=bind(study.prior.REG), earlier_translation_study=bind(ROOT/'registrations/hierarchy-frame-translations-v1.json'),
            prospective_review=bind(review), stages=jobs, forecasts=f,
            question='How much cross-parent disagreement is removable by translating each native3D parent and all four children together?',
            hypotheses='Parent-aligned children inherit some disagreement between parent frames. A common group translation may reduce it while preserving all within-parent and child-parent vectors; residual within-edge variance and graph-cycle inconsistency may limit this remedy. Parent-target and fine-target optima can differ.',
            distinction_from_H10='H10 fit independent2D chart translations on weaker65k support and barycentric insertion. H34 uses fixed262k native3D geometry and attraction,64fine/16parent charts with exactH29rigid frames. It constrains fourchildren and theirparent to one translation and distinguishes parent versus fine boundary objectives. No repeated old2D recipe or new geometry fit.',
            roles='Before new placements, freeze every positive-length fine face crossing a parent boundary. Select64 original65536 training points from each incident fine leaf nearest the shared overview face, stable-ID ties;128 peredge, equalface weights. Verify training families disjoint from all5120 existing dev/calqueryfamilies. Existing1024exposedfamilies, existingH30 nearest-face eligibility and exactplacements are evaluation. No confirmation, freshdraw, new source data or seed replication.',
            intervention='For each training correspondence, independently insert the same point into each incident finechart and parent using inheritedqualified source15self-IDexclusion and32step attraction. Apply oldFP32 overview frames then exactH29FP64proper rigid fineframes. Fit16FP64 translations withzero-mean gauge by exactquadratic optimum. Parentarm uses parentdifferences; finearm uses childdifferences. No ridge, tunable penalty, rotation, scale or sweep. Apply eachtranslation to itsparent andallfourchildren.',
            identifiability='Root overview, routing, raw coordinates, source anchors, quality targets and visibility unchanged. Same within-parent translation preserves every child-parent and within-parent vector, up to checked FP64arithmetic. Overview placement and cross-parent seams may trade off. Displaycoordinates never feed raw-owner lookup. This is frame sharing, not genuine learned-scale sharing or a consistency-training objective.',
            qualification='Before placements: planted3Doffset recovery; independent augmented least-squares oracle; exact variance-plus-cycle MSE identity; group-preservation and integerdistance/tie fixtures; singleton/order/duplicate/reload invariance. InheritedH30adjacency andH24/H20insertion qualification required. ActualH30rigid metrics replayexact; allbound identities rechecked.',
            measurements=list(evaluation.METRICS),
            evaluation='Both datasets and both fit objectives independent. Reuse exactH30within/crossparent face choices/placements. Conditional2000family meanintervals, fulltails, originalsource/overview cohorts, nearest/farthestfacequartiles andparentgroups with>=30families. Exactbaselinepairedchanges and fine-minus-parent, eligibility/paircounts, rootRMS normalization. Trainingequalface weighting differs from evaluationquery weighting. Descriptivethresholds.05/.1/.25/.5/1RMS are not acceptance gates.',
            mechanism='Trainingresidual MSE decomposes exactly into within-edge variation and graph-cycle inconsistency. This lowerbound applies only to the constant grouptranslation class, notrigid/nonlinear/joint training families. Crossparent vector identity preserved; norms are not additivecausal effects.',
            utility='ExistingH24fullquality/tail/coverage/density profiles remain exactlinked evidence because raw owner-chart lookup is unchanged. No newmixed-chart retrieval, continuousseam, productionnavigation orlatencyclaim. No newscientificacceptancegate orpromotion.',
            costs='One60sCPUqual; eachdataset60sCPUprepare,600sGPUtrainingcorrespondenceplacement,120sCPUfit and300sCPUanalysis,threads2. Source/PCAreads,pilotrequests,failures,fit and analysis charged. Fourfold warm384placement forecast plus60s mustfit remaining600s. Fullplots/reportingcharged separately. Smallrosters/coords/offsets/perqueryprofilesretained; no newreferencecache.',
            stopping='All9stages admitted together using actualcharges plus allunfinishedfullbounds, actualallocatedstorage plusallreservations+.2GiBcloseout andoneextra largeststage materialization. Both complete fittingpaths finish beforehour32; allnumerics beforehour35; closeouthour36. Invalid/costlimited dependentcellsremainunresolved; no unchangedautomaticretry or gatechange.',
            uncertainty='Exploratory conditionalfamily intervals onfixedmaps; no fit/draw variation or simultaneous inference.', promotion='Not assessed'))
        previous = {}
        for d in jobs:
            module = MODULE+('.parent_group_offsets_evaluate' if d['action']=='analyze' else '.parent_group_offsets')
            args = [d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j = spec(d['id'], module, args, threads=d['threads'], memory=d['memory'], seconds=d['seconds'],
                disk=d['disk'], gpu=d['gpu'], fit=d['fit'], outputs=d['outputs'], card='U8',
                experiment=study.EXPERIMENT, registration=study.REG, sources=paths, category='diagnostic')
            j['priority'], j['research_phase'] = 18, 'larger_followup'
            deps = [dict(path=str(study.ENROLLED), status='complete')]
            if d['action']=='prepare':
                deps.append(dict(path=str(ROOT/'jobs/71-parent-group-offsets-00-qualify-shared/receipt.json')))
            elif d['action']!='qualify':
                deps.append(dict(path=str(previous[d['dataset']])))
            enqueue(j, deps)
            previous[d['dataset']] = ROOT/'jobs'/d['id']/'receipt.json'
        immutable(study.ENROLLED, dict(status='complete', registration=bind(study.REG),
            jobs=[d['id'] for d in jobs], forecasts=f, created_utc=now()))
    u = resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/parent-group-offsets-preparation-v1.json', dict(card='U8', category='preparation',
        cpu_seconds=max(300., u.ru_utime+u.ru_stime-usage.ru_utime-usage.ru_stime+1), gpu_stage_seconds=0.,
        scope='Prospective design, implementation, source/role/identity review and registration; all queued numerical work charged separately.', created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG), forecast=f), indent=2))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
