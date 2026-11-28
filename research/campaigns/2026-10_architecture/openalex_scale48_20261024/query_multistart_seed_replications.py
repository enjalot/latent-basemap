"""Extend the existing local-seed roster with unchanged R19 query placement.

Only names, paths, provenance and dispatch change. The qualified composition
adapter, placement/scoring functions and original gates are reused verbatim.
"""
from .common import *
from . import query_multistart_composition as composition
from . import query_multistart as original
from . import stage_reference_replications as seeds
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import types
import numpy as np
import sys

MASTER=ROOT/'registrations/query-multistart-local-seed-replication-v1.json'
QUAL=ROOT/'reports/query-multistart-local-seed-qualification-v1.json'
BASE=ROOT/'reports/query-multistart-local-seeds'
FUNCTIONS=['case','stage_paths','validate','validate_case','adapted_stage',
           'install','stage_case','place','score','readout']


def roster():
    r=read(seeds.REG)
    assert r['new_seeds']==[43,44] and r['control_seed']==42
    return [dict(key=f'local-seed{s}',name=r['names'][str(s)]['occupancy'],
        seed=s,source_support_rows=2000000,root_recipe='256 coarse owners subdivided to512',
        map_kind='occupancy',map_registration=bind(seeds.REG),query_admission=None) for s in [43,44]]


def case_paths(key):
    assert key in ['local-seed43','local-seed44']
    prefix='round19-'+key
    return '4m',prefix,ROOT/'registrations'/(prefix+'-v1.json'),BASE/(key+'-gate.json')


def route_job(identifier,argv,**kwargs):
    argv=list(map(str,argv))
    if argv[2]==MODULE+'.query_multistart_composition':
        argv[2]=MODULE+'.query_multistart_seed_replications'
    return job(identifier,argv,**kwargs)


def adapter():
    namespace=dict(composition.__dict__,MASTER=MASTER,QUAL=QUAL,BASE=BASE,
        __file__=__file__,case_paths=case_paths,job=route_job)
    for name in FUNCTIONS:
        f=getattr(composition,name)
        namespace[name]=types.FunctionType(f.__code__,namespace,f.__name__,f.__defaults__,f.__closure__)
        assert namespace[name].__code__ is f.__code__
    return namespace


def qualify():
    composition.validate();rows=roster();seedreg=read(seeds.REG)
    producers={str(o) for p in (ROOT/'queue').glob('*.json')
        if not (ROOT/'queue-cancelled'/p.name).exists()
        for o in read(read(p)['job']['path'])['expected_outputs']}
    assert read(original.paths(4000000)[3])['four_million_replication_gate']
    audits=[]
    for row in rows:
        assert not (ROOT/'fits'/row['name']/'fit.json').exists()
        baseline=seeds.score(row['name'],original.BASELINE)
        assert str(baseline) in producers
        for method in original.METHODS:assert not seeds.score(row['name'],method).exists()
        # Exercise the actual dispatch and registration adapter without writing
        # files or reading any new-seed outcome. Future fit metadata is a stub.
        namespace=adapter();published={};submitted=[]
        fp=ROOT/'fits'/row['name']/'fit.json'
        control=ROOT/'fits'/seedreg['names']['42']['occupancy']/'fit.json'
        future={fp,baseline,MASTER,QUAL}
        def fixture_read(path):
            path=Path(path)
            if path==fp:return read(control)
            if path==baseline:return dict(status='complete')
            return read(path)
        def fixture_bind(path):
            path=Path(path)
            return dict(path=str(path),sha256='0'*64) if path in future or path in published else bind(path)
        def publish(path,value):
            path=Path(path);assert path not in published;published[path]=value
        def submit(identifier,argv,**kwargs):
            argv=list(map(str,argv))
            if argv[2]==MODULE+'.query_multistart_composition':
                argv[2]=MODULE+'.query_multistart_seed_replications'
            submitted.append(dict(id=identifier,argv=argv,**kwargs))
        namespace.update(validate=lambda:None,case=lambda key:row,read=fixture_read,
            bind=fixture_bind,immutable=publish,job=submit)
        factory=namespace['adapted_stage']
        def dry_stage(key,job_hook,publish_hook):
            function,changed=factory(key,job_hook,publish_hook)
            return composition.injected(function,read=fixture_read,bind=fixture_bind),changed
        namespace['adapted_stage']=dry_stage
        namespace['stage_case'](row['key'])
        rp=case_paths(row['key'])[2];reg=published[rp]
        assert reg['parent_name']==row['name'] and reg['composition_case']==row
        assert reg['source']==bind(Path(__file__))
        assert reg['gates']==read(original.paths(1000000)[2])['gates']
        assert len(submitted)==9 and all(len(x['id'])<=120 for x in submitted)
        assert not any(x.get('fit',False) for x in submitted)
        assert sum(x.get('gpu',False) for x in submitted)==2
        commands=[x['argv'][2:4] for x in submitted]
        target=MODULE+'.query_multistart_seed_replications'
        assert commands.count([target,'place'])==commands.count([target,'readout'])==1
        assert commands.count([target,'score'])==2
        assert all(MODULE+'.query_multistart_composition' not in x['argv'] for x in submitted)
        audits.append(dict(seed=row['seed'],jobs=len(submitted),new_fit_jobs=0,
            exact_parent_and_gate_replay=True,dispatch_rewritten=True))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [composition,original,composition.repair,
            composition.scorer,seeds]]+[bind(composition.QUAL),bind(composition.repair.core.QUAL)],
        unchanged_code_objects=FUNCTIONS,dry_run_fixtures=audits,
        same_qualified_numerical_kernels=True,new_seed_results_opened=False,
        existing_baseline_producers_verified=True,completed_utc=now()))
    print('Two seed dispatch fixtures passed; numerical kernels and gates unchanged.',flush=True)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    seedreg=read(seeds.REG);science=original.paths(1000000)[2]
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        existing_seed_registration=bind(seeds.REG),original_registration=bind(science),
        original_four_million_gate=bind(original.paths(4000000)[3]),cases=roster(),
        seeds=[42,43,44],control_name=seedreg['names']['42']['occupancy'],
        query_methods=original.METHODS,primary_method=original.PRIMARY,baseline=original.BASELINE,
        gates=read(science)['gates'],reference_count=4000000,source_support_rows=2000000,
        reference_panel='projection-4000000',
        admission='Reuse both already registered seed43/44 occupancy fits and their unchanged canonical-neural start barrier. No new fit or earlier fit admission.',
        comparisons='Two/four starts versus each seed\'s own two-sweep line baseline; four-start seed43/44 versus seed42. Retain every seed and all six budgets regardless of gates.',
        reference_metrics='Reuse each seed\'s fixed reference density/shape/tissue. Query-dependent metrics receive their own score artifacts.',
        interpretation=seedreg['interpretation'],
        no_seed_selection=True,no_automatic_eight_million=True,
        resource_policy='Two existing 600-second four-thread placements, four 300-second GPU scores and bounded paired/diagnostic jobs. Original campaign caps and deadlines apply.',
        protected_roles_opened=False,registered_utc=now()))
    namespace=adapter();namespace['validate']()
    outputs=[]
    for row in roster():
        namespace['install'](row['key']);outputs.append(BASE/(row['key']+'-staged.json'))
    job('query-multistart-seeds-aggregate-install',
        [PYTHON,'-m',MODULE+'.query_multistart_seed_replications','aggregate_install'],
        seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'aggregate-installed.json'],
        dependencies=[MASTER,QUAL,*outputs],priority=89)
    for p in (ROOT/'queue').glob('*.json'):
        q=read(p)
        if q['id'].startswith(('round19-composition-stage-local-seed','query-multistart-seeds-')):
            validate_job(read(q['job']['path']),read(ROOT/'campaign.json'))
    print('Winning query method registered on both existing local-seed replications.',flush=True)


def aggregate_install():
    adapter()['validate']();r=read(MASTER)
    baseline=seeds.score(r['control_name'],original.PRIMARY)
    candidates={str(row['seed']):str(seeds.score(row['name'],original.PRIMARY)) for row in r['cases']}
    cr=ROOT/'registrations/query-multistart-local-seed-contrasts-v1.json'
    output=BASE/'seed-contrasts.json'
    immutable(cr,dict(control=str(baseline),candidates=candidates,output=str(output),parent_registration=bind(MASTER)))
    job('query-multistart-seeds-compare',[PYTHON,'-m',MODULE+'.reference_comparison',cr],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[output],
        dependencies=[cr,baseline,*candidates.values()],priority=89)
    gates=[case_paths(row['key'])[3] for row in r['cases']]
    job('query-multistart-seeds-summary',[PYTHON,'-m',MODULE+'.query_multistart_seed_replications','summarize'],
        seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'summary.json'],
        dependencies=[MASTER,QUAL,output,*gates],priority=90)
    immutable(BASE/'aggregate-installed.json',dict(status='complete',registration=bind(MASTER),
        comparisons=bind(cr),completed_utc=now()))


def summarize():
    adapter()['validate']();r=read(MASTER);records=[]
    for seed,name in [(42,r['control_name']),*[(v['seed'],v['name']) for v in r['cases']]]:
        for method in [original.BASELINE,*original.METHODS]:
            sp=seeds.score(name,method);s=read(sp);fp=ROOT/'fits'/name/'fit.json';fit=read(fp)
            assert s['status']=='complete' and s['scalar_ranks_and_top15_passed']
            assert fit['seed']==seed and fit['reference_count']==4000000
            records.append(dict(seed=seed,method=method,means=s['global_recall'],score=bind(sp),fit=bind(fp)))
    dispersion=[]
    for method in [original.BASELINE,*original.METHODS]:
        a=np.asarray([r['means'] for r in records if r['method']==method]);assert a.shape==(3,6)
        dispersion.append(dict(method=method,seeds=3,mean=a.mean(0).tolist(),
            standard_deviation=a.std(0,ddof=1).tolist(),minimum=a.min(0).tolist(),maximum=a.max(0).tolist()))
    immutable(BASE/'summary.json',dict(status='complete',registration=bind(MASTER),records=records,
        descriptive_local_seed_dispersion=dispersion,seed_comparisons=bind(BASE/'seed-contrasts.json'),
        within_seed_gates=[bind(original.paths(4000000)[3])]+[bind(case_paths(v['key'])[3]) for v in r['cases']],
        interpretation=r['interpretation'],source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    action=sys.argv[1];args=sys.argv[2:]
    if action in ['qualify','stage','aggregate_install','summarize']:globals()[action](*args)
    else:adapter()[action](*args)
