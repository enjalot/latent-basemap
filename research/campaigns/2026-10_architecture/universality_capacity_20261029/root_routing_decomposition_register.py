"""Freeze the CPU-only visibility/ranking diagnosis after the root repair."""
from .common import *
from . import root_routing_decomposition as study,chart_capacity_work_register as budgets
from .scheduler_v3 import admission_lock
from .jobs import spec,enqueue
import ast
import sys


def stages():
    jobs=[]
    for action,ds,seconds,memory,disk in [('qualify','shared',120,2,.001),('run','openalex',180,6,.004),('run','monet',180,6,.004)]:
        jobs.append(dict(id=f'87-root-routing-{action}-{ds}',action=action,dataset=ds,seconds=seconds,threads=2,memory=memory,disk=disk,gpu=False,fit=False,
            outputs=[str(study.QUAL if action=='qualify' else study.directory(ds)/'analysis.json')]))
    return jobs


def draft():
    p=study.parent.registry();inputs={}
    for ds,inp in p['inputs'].items():
        out=study.parent.directory(ds);assert read(out/'contrasts.json')['scientific_status']=='complete'
        inputs[ds]={k:inp[k] for k in ('prepare_16','root_projection','state_64','retained')}
        inputs[ds]['projection']=bind(out/'projection.json')
        inputs[ds]['profiles']={str(n):dict(before=inp['baseline_profiles'][str(n)],after=bind(out/f'profile-{n}.json')) for n in (16,64)}
        for pair in inputs[ds]['profiles'].values():
            for binding in pair.values():
                r=read(checked(binding));assert r['queries']==1024 and r['references']==1000000;checked(r['per_query'])
    paths=list(dict.fromkeys([__file__,study.__file__,budgets.__file__,*[b['path'] for b in p['sources']]]))
    for path in paths:ast.parse(Path(path).read_text())
    return inputs,paths,stages()


def inspect():
    inputs,paths,jobs=draft();f=budgets.forecast(jobs)
    print(json.dumps(dict(sources=len(paths),stages=len(jobs),forecast=f,failures=budgets.failures(f)),indent=2))


def register():
    assert not study.REG.exists();inputs,paths,jobs=draft();review=ROOT/'audits/root-routing-decomposition-prospective-review-v1.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            sources=[bind(p) for p in paths],inputs=inputs,stages=jobs,forecasts=f,prospective_review=bind(review),parent=bind(study.parent.REG),
            trigger='The first completed H48 MONET profiles show broad recovery gains with many owner changes, while tight effects remain unresolved. At registration allfour source-quality contrasts are exposed: broad gains in MONET16/64 and OpenAlex64, unresolved OpenAlex16. Fix the same two-dataset,16/64-window analysis before any decomposition outcomes; no outcome-based cell selection.',
            hypothesis='Changed ownership may improve recovery by making different true neighbors visible, by changing competition among common visible targets, or by changing local placement when a query changes owner. The decomposition distinguishes these accounting explanations without asserting a unique causal geometry effect.',
            roster='Both datasets, both16/64 native maps, exact H48 versus original profiles, same1024 exposed density families and1M clean references. Use stored exact ranks, source target IDs/weights, frozen owners and coordinates only. No new source distances, ranks, fit, queries, data, embeddings or replication.',
            analysis='At every original fixed/proportional budget, net recovery equals newly visible target recovery minus removed-target recovery plus common-target positive changes minus common-target negative changes. Explicit mass partitions common/new/removed/neither sum to1. Use each arm actual clipped budget and original fractional map-tie credit; full source mass denominator15 is unchanged.',
            controls='Reconstruct all original recall/coverage and every net change within1e-12. Source visibility must equal frozen query/reference owner identities. For unchanged-owner queries, verify exact native query and common-target coordinates, so common-target rank changes reflect only the changed eligible competitor pool. Changed-owner effects retain a geometry/competition bundle.',
            qualification='Two weighted-target fixtures with entry, removal, common/absent targets, fractional map ties and different actual budget clipping; independent tie-position enumeration reconstructs expected recall. Identity comparison has zero recovery terms. Qualifier precedes every dataset analysis.',
            uncertainty='Inherited2000-family intervals for all queries, unchanged/changed owner and original source/overview boundary cohorts with at least30rows. Owner-change cohorts are post-intervention descriptive subsets, not randomized comparisons or natural-arrival frequencies. All six budgets and both datasets retained.',
            gates='No new utility/promotion gate and no retrospective amendment to H48. This explains existing outcomes; original quality and zero-tail preservation gates remain authoritative.',
            stopping='One120s qualifier and one180s analysis per dataset, zeroGPU. Identity or algebra failure invalidates that analysis. No automatic retry, reranking, sweep or extension. Every stage and metadata allowance fits existing caps/floors/cutoffs.',
            promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.root_routing_decomposition',args,threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],gpu=False,fit=False,
                outputs=d['outputs'],card='U6',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['research_phase']='larger_followup';j['priority']=25
            deps=[dict(path=str(study.ENROLLED),status='complete')]
            if d['action']=='run':deps.append(dict(path=str(study.QUAL),status='passed'))
            enqueue(j,deps)
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecast=f,created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecast=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
