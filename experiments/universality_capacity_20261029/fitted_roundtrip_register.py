"""Prospective bounded H32 roster, roles, targets and diagnostic limits."""
from .common import *
from . import fitted_roundtrip as study,fitted_roundtrip_evaluate as evaluation
from . import chart_capacity_work_register as budgets
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import resource,sys


def draft():
    parent=study.teacher.registry();inputs={}
    for ds in ('openalex','monet'):
        out=study.teacher.directory(ds);pre=read(out/'prepare.json')
        support=read(study.teacher.native_support.directory(ds)/'prepare.json')
        inputs[ds]=dict(prepare=bind(out/'prepare.json'),state=pre['state'],support_roles=support['roles'],
            graph=bind(out/'graphs.json'),graph_arrays=read(out/'graphs.json')['graphs'],
            fit_d2=bind(out/'fit-d2.json'),fit_d3=bind(out/'fit-d3.json'),
            coordinates_d2=read(out/'fit-d2.json')['coordinates'],coordinates_d3=read(out/'fit-d3.json')['coordinates'])
        for b in inputs[ds].values():checked(b)
    inherited=read(study.affine.REG)
    paths=list(dict.fromkeys([__file__,study.__file__,evaluation.__file__,study.truth_gpu.__file__,
        budgets.__file__,*[b['path'] for b in inherited['sources']]]))
    jobs=[]
    def add(step,action,ds='shared',seconds=180,threads=2,memory=4,disk=.002,gpu=False,outputs=(),deps=()):
        jid=f'68-fitted-roundtrip-{step:02d}-{action}-{ds}'
        jobs.append(dict(id=jid,action=action,dataset=ds,seconds=seconds,threads=threads,memory=memory,disk=disk,
            gpu=gpu,fit=False,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return dict(path=str(ROOT/'jobs'/jid/'receipt.json'))
    qual=add(0,'qualify',seconds=180,threads=4,memory=6,gpu=True,outputs=[study.QUAL])
    for ds in inputs:
        out=study.directory(ds)
        prep=add(0,'prepare',ds,seconds=60,memory=2,disk=.001,outputs=[out/'prepare.json'])
        project=add(1,'project',ds,seconds=900,threads=4,memory=12,disk=.003,gpu=True,
            outputs=[out/'projection-attempt.json'],deps=[qual,prep])
        score=add(2,'score',ds,seconds=900,memory=8,disk=.006,outputs=[out/'score-attempt.json'],deps=[project])
        add(3,'compare',ds,seconds=300,memory=4,disk=.002,outputs=[out/'contrasts.json'],deps=[score])
    return parent,inputs,paths,jobs


def inspect():
    _,_,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecasts=f,failures=budgets.failures(f)),indent=2))


def register():
    start=resource.getrusage(resource.RUSAGE_SELF);assert not study.REG.exists()
    parent,inputs,paths,jobs=draft();prior=read(study.affine.REG)
    quals=[bind(study.affine.QUAL),bind(study.teacher.QUAL),bind(ROOT/'reports/hierarchy-finer-full-population-qualification-v1.json')]
    for b in quals:assert read(checked(b))['status']=='passed'
    review=ROOT/'audits/fitted-roundtrip-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    triggers={ds:{m:bind(study.affine.directory(ds)/('1000000-'+m+'.json')) for m in study.affine.MODELS} for ds in inputs}
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],parent=bind(study.teacher.REG),
            affine_parent=bind(study.affine.REG),inputs=inputs,source_roles=prior['source_roles'],kernel=parent['kernel'],
            inherited_qualifications=quals,prospective_review=bind(review),development_trigger_profiles=triggers,stages=jobs,forecasts=f,
            question='Does a fixed insertion function reconstruct the geometry of the very points used to fit the existing native2D/3D charts?',
            hypothesis='Poor source-local affine unseen quality may reflect an insertion rule incompatible with native geometry rather than only sparsity or new-point distribution. Self-excluded training-point reinsertion can expose that incompatibility. Agreement here would leave unseen generalization and reference competition unresolved.',
            relation_to_prior='H1 used65k support, a source router and a different fitted reference contract. H32 uses the strong H20 fixed-overview16-window262k native2D/3D fits, matched query identities and fitted reference coordinates across insertion methods. It does not repeat a scientific seed/draw or extend a parameter sweep.',
            roster='Both OpenAlex and MONET; both native dimensions; fitted/bary/attraction/affine query coordinates. Prepare freezes512 training probes,32 per owner, plus32 cost-only probes,2 per owner. Owner order0..15; RNG301032+owner permutes its training positions; select first34 families absent from previously selected owners; first32 development,last2 calibration. All544 families distinct. Insufficient families stops that dataset; no substituted roster.',
            roles='Only the already fitted262144 nested train_A rows and existing embeddings. All reference coordinates are the saved fitted native coordinates. Every query influenced the original fit. Only its stable ID is excluded from source-anchor selection, source truth and map retrieval; other same-family candidates may remain. This is an equal-window training diagnostic, not family-disjoint unseen evaluation or population weighting. No predecessor fresh outcomes, confirmation or sealed reserve.',
            targets='New exhaustive global-source15 targets on all262144 fitted support rows, CUDA FP32 GEMM withTF32 disabled, query tile256/reference tile65536, all exact cutoff ties fractionally retained. Complete source denominator includes out-of-window targets.16 subset scalar audits and4 full-reference scalar witnesses per construction; near-cutoff disagreement stops validity. Reuse these exact targets across all8 dimension/method cells. More than2MiB target array storage stops the dataset without dropping ties.',
            controls='Same fixed fitted native references, overview owners, source15 local anchors and original H20 attraction parameters. Query coordinate switches from direct fitted position to self-excluded barycentric, attraction or H31v2 affine placement. Native2D is padded with an exactzero third axis only for the qualified affine solver, then sliced back; weights must be identical in2D/3D. Actual local neighbors/distances must exactly match existing training graph rows.',
            identifiability='The intervention changes query placement while reference geometry stays fitted. It is not an unseen-reference population, not a heldout teacher gap, not a rotated-head causal fitted advantage and not learned sharing. Native dimension also changes the original fitted geometry. Dimension contrasts remain descriptive; no equal-work or universal-capacity claim.',
            qualification='Inherited H31 solver/H20 insertion/H27 rank qualifications plus new synthetic self-query exclusion/full-cutoff-tie fixtures,2D zero-axis exactness, CPU affine oracle, canonical single/reordered/duplicated request invariance and all16-owner dense map-rank oracles. Production adds exact source graph replay and16 CPU affine witnesses per dimension.',
            evaluation='Allsix budgets, tails, zero recovery, full coverage, inverse reachability, source excess, fitted-reference density/collisions and owner cohorts. Paired each insertion minus fitted, affine-minus-bary, attraction-minus-bary within each dimension;3D-minus2D for each method. Native displacement, displacement/windowRMS, displacement/fitted-map15th radius with zero-radius scope, stable-ID fitted-map top15 overlap, source affine reconstruction/weight diagnostics retained.',
            gates='No promotion or unseen utility gate. Descriptive signed paired intervals for these fixed training probes; no retrospective threshold. Numerical/cost failures remain unresolved. No technique-family rejection from this diagnostic.',
            uncertainty='Conditional2000family bootstrap on a fixed equal-window512-family probe set, with32-row owner summaries. No fit/draw variability, population weighting, confirmation or simultaneous inference. Source distance is not semantic truth.',
            costs='One180s GPU qualification; each dataset60s CPU roster,900s GPU targets+placement,900s CPU8-cell scoring and300s CPU contrasts. GPU target gate4*32-cost-probe full-truth seconds*544/32+90 <remaining900s. Each score gate4*32-cost-probe ranks*512/32+30 <remaining shared900s. All scalar audits, failed attempts, reads and repeated calibration work charged. No whole-serving latency claim; H31 handles serving cost.',
            storage='Only frozen probe IDs/roles, complete CSR targets,544 query placements/statistics and per-query quality/mechanism profiles. Existing native references reused; no new full coordinate export, graph, fit, source cache or inherited-resource credit.',
            stopping='All9 stages admitted together under full reservations and existing36h cutoffs. Missing qualification/target/projection affects only its dependents; other dataset and CPU work stay independent. No unchanged retry, parameter sweep, new dataset, replication or silent extension.',promotion='Not assessed'))
        for d in jobs:
            module=MODULE+('.fitted_roundtrip_evaluate' if d['action'] in ('score','compare') else '.fitted_roundtrip')
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],module,args,threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=d['gpu'],
                outputs=d['outputs'],card='U4',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['priority']={'qualify':10,'project':20}.get(d['action'],20);j['research_phase']='larger_followup'
            enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/fitted-roundtrip-preparation-v1.json',dict(card='U4',category='preparation',
        cpu_seconds=max(30.,u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1),gpu_stage_seconds=0.,
        scope='Prospective implementation, identity, role and resource review; numerical qualification queued separately.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecasts=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
