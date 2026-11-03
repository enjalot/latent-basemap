"""Reuse qualified R30 search on the already registered local-seed maps."""
from .common import *
from . import query_racing_reference_ladder as ladder
from . import query_racing as parent
from . import query_racing_shards as shards
from . import stage_reference_replications as seeds
from . import query_multistart_seed_replications as multistart
from .stage_benchmarks import job
from types import FunctionType
import numpy as np
import sys

INTENT=ROOT/'registrations/query-racing-local-seed-intent-v1.json'
QUAL=ROOT/'reports/query-racing-local-seed-qualification-v1.json'
MASTER=ROOT/'registrations/query-racing-local-seed-replication-v1.json'
BASE=ROOT/'reports/query-racing-local-seeds'
DECISION=BASE/'admission.json'
GATE=ladder.case(4000000)['gate']
COUNT=4000000
NEW_SEEDS=[43,44]
FUNCTIONS=['source_inputs','shard','assemble','score','readout','comparison_job','stage_count']


def case(seed):
    seed=int(seed);assert seed in [42,*NEW_SEEDS]
    name=read(seeds.REG)['names'][str(seed)]['occupancy'];key=f'local-seed{seed}'
    folder=BASE/key
    return dict(support=2,count=COUNT,key=key,name=name,panel='projection-4000000',seed=seed,
        fit=ROOT/'fits'/name/'fit.json',folder=folder,gate=folder/'gate.json',prefix='r30-'+key,
        registration=ROOT/'registrations/query-racing-local-seeds'/(key+'.json'),
        admission=folder/'inputs.json',staged=folder/'staged.json')


def placement(seed,method):
    return ROOT/'placements'/case(seed)['name']/method/'dev_queries.00000000-4096.json'


def score_path(seed,method):return seeds.score(case(seed)['name'],method)
def tile_path(seed,method):return ROOT/'tile-scores'/case(seed)['name']/method/'projection-4000000/summary.json'


def validate():
    ladder.validate();multistart.adapter()['validate']()
    q=read(QUAL);assert q['status']=='passed' and q['producer']==bind(__file__) and q['intent']==bind(INTENT)
    assert q['source']==bind(q['source']['path'])
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL) and r['intent']==bind(INTENT)


def route_job(seed,submit,identifier,argv,**kwargs):
    argv=list(map(str,argv))
    if argv[2]==MODULE+'.query_racing_reference_ladder':
        argv[2]=MODULE+'.query_racing_seed_replications';argv.insert(4,str(seed))
    kwargs['priority']=89
    return submit(identifier,argv,**kwargs)


def adapter(seed):
    seed=int(seed);assert seed in NEW_SEEDS;c=case(seed)
    namespace=dict(ladder.__dict__,INTENT=INTENT,QUAL=QUAL,MASTER=c['admission'],BASE=BASE,__file__=__file__)
    def checked_case(count):
        assert int(count)==COUNT;return c
    def scientific_case(support,count):
        assert int(support)==2;checked_case(count);r=read(c['registration'])
        assert r['intent']==bind(INTENT) and r['parent_fit']==bind(c['fit'])
        assert r['query_methods']==list(parent.METHODS.values()) and r['gates']==parent.GATES
        assert r['seed']==seed and r['replication_registration']==bind(MASTER)
        return c,r
    def validate_case(support,count):
        validate();row,r=scientific_case(support,count);a=read(c['admission'])
        assert read(DECISION)['replication_admitted']
        assert a['replication_registration']==bind(MASTER)
        assert a['case_registrations'][c['key']]==bind(c['registration'])
        return row,r
    namespace.update(case=checked_case,scientific_case=scientific_case,validate_case=validate_case,
        validate=validate,placement=lambda count,method:placement(seed,method),
        score_path=lambda count,method:score_path(seed,method),tile_path=lambda count,method:tile_path(seed,method),
        part_path=lambda count,index:c['folder']/f'part-{int(index):02d}.json',
        job=lambda identifier,argv,**kwargs:route_job(seed,job,identifier,argv,**kwargs))
    for name in FUNCTIONS:
        f=getattr(ladder,name)
        namespace[name]=FunctionType(f.__code__,namespace,f.__name__,f.__defaults__,f.__closure__)
        assert namespace[name].__code__ is f.__code__
    return namespace


def stage():
    validate();intent=read(INTENT)
    assert intent['new_seeds']==NEW_SEEDS and intent['gates']==parent.GATES
    immutable(MASTER,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),
        prior_ladder=bind(ladder.MASTER),existing_seed_registration=bind(seeds.REG),
        existing_multistart_replication=bind(multistart.MASTER),new_seeds=NEW_SEEDS,control_seed=42,
        query_methods=parent.METHODS,primary_arm='halving8to4',baseline=parent.BASELINE,gates=parent.GATES,
        cases=[{k:str(v) if isinstance(v,Path) else v for k,v in case(s).items()} for s in NEW_SEEDS],
        no_new_fits=True,unchanged_canonical_neural_start_barrier=True,
        interpretation=read(seeds.REG)['interpretation'],registered_utc=now()))
    job('r30-local-seeds-dispatch',[PYTHON,'-m',MODULE+'.query_racing_seed_replications','dispatch'],
        seconds=120,threads=1,memory=2,disk=.01,outputs=[DECISION],dependencies=[MASTER,QUAL,GATE],priority=88)
    print('R30 local-seed replication registered conditionally; no new fit.',flush=True)


def dispatch():
    validate();g=read(GATE)
    assert g['master']==bind(ladder.MASTER) and g['registration']==bind(ladder.case(COUNT)['registration'])
    admitted=next(r['gate_passed'] for r in g['records'] if r['arm']=='halving8to4')
    if admitted:
        for seed in NEW_SEEDS:
            c=case(seed)
            job(c['prefix']+'-stage',[PYTHON,'-m',MODULE+'.query_racing_seed_replications','stage_case',seed],
                seconds=180,threads=1,memory=8,disk=.02,outputs=[c['staged']],
                dependencies=[MASTER,QUAL,DECISION,c['fit'],placement(seed,parent.INITIAL),
                    multistart.BASE/(c['key']+'-staged.json')],priority=89)
        job('r30-local-seeds-aggregate-install',[PYTHON,'-m',MODULE+'.query_racing_seed_replications','aggregate_install'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'aggregate-installed.json'],
            dependencies=[MASTER,QUAL,DECISION,*[case(s)['staged'] for s in NEW_SEEDS]],priority=90)
    immutable(DECISION,dict(status='complete',replication_admitted=bool(admitted),gate=bind(GATE),
        master=bind(MASTER),new_seeds=NEW_SEEDS if admitted else [],all_query_arms_retained=True,
        no_new_fit_or_barrier_change=True,completed_utc=now()))


def stage_case(seed):
    seed=int(seed);validate();assert read(DECISION)['replication_admitted'];c=case(seed);fit=read(c['fit'])
    assert fit['status']=='complete' and fit['seed']==seed and fit['reference_count']==COUNT
    assert fit['reference_role']=='proj_8m' and fit['dimension']==2
    partition=read(fit['partition']['path']);teacher=read(partition['original_teacher']['path'])
    assert partition['realized_leaves']==512 and teacher['training_rows']==2000000
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    immutable(c['registration'],dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
        query_methods=list(parent.METHODS.values()),primary_method=parent.METHODS['halving8to4'],
        baseline=parent.BASELINE,initial=parent.INITIAL,gates=parent.GATES,reference_count=COUNT,
        source_support_rows=2000000,panel=c['panel'],seed=seed,intent=bind(INTENT),
        replication_registration=bind(MASTER),registered_utc=now()))
    namespace=adapter(seed);x=namespace['source_inputs'](COUNT,np.array([0,2048,4095],np.int64))
    immutable(c['admission'],dict(status='registered',source=bind(__file__),qualification=bind(QUAL),
        intent=bind(INTENT),replication_registration=bind(MASTER),seed=seed,
        case_registrations={c['key']:bind(c['registration'])},source_inputs={c['key']:x['inputs']},registered_utc=now()))
    namespace['stage_count'](COUNT)
    immutable(c['staged'],dict(status='complete',registration=bind(MASTER),case=bind(c['registration']),
        inputs=bind(c['admission']),seed=seed,completed_utc=now()))


def aggregate_install():
    validate();assert read(DECISION)['replication_admitted'];outputs=[]
    for arm,method in parent.METHODS.items():
        cr=ROOT/'registrations/query-racing-local-seeds'/(arm+'-seed-contrasts.json');out=BASE/(arm+'-seed-contrasts.json')
        baseline=score_path(42,method);candidates={str(s):str(score_path(s,method)) for s in NEW_SEEDS}
        immutable(cr,dict(control=str(baseline),candidates=candidates,output=str(out),parent_registration=bind(MASTER)))
        job('r30-local-seeds-'+arm+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',cr],
            seconds=300,threads=2,memory=6,disk=.02,outputs=[out],dependencies=[cr,baseline,*candidates.values()],priority=90)
        outputs.append(out)
    job('r30-local-seeds-summary',[PYTHON,'-m',MODULE+'.query_racing_seed_replications','summarize'],
        seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'summary.json'],
        dependencies=[MASTER,QUAL,*outputs,*[case(s)['gate'] for s in NEW_SEEDS]],priority=91)
    immutable(BASE/'aggregate-installed.json',dict(status='complete',registration=bind(MASTER),completed_utc=now()))


def summarize():
    validate();records=[];dispersion=[];effects=[]
    for seed in [42,*NEW_SEEDS]:
        fit=read(case(seed)['fit']);assert fit['seed']==seed and fit['reference_count']==COUNT
        gate=GATE if seed==42 else case(seed)['gate']
        effects.append(dict(seed=seed,gate=bind(gate),records=read(gate)['records']))
        for method in [parent.BASELINE,*parent.METHODS.values()]:
            sp=score_path(seed,method);s=read(sp)
            assert s['status']=='complete' and s['scalar_ranks_and_top15_passed']
            records.append(dict(seed=seed,method=method,means=s['global_recall'],score=bind(sp),fit=bind(case(seed)['fit'])))
    for method in [parent.BASELINE,*parent.METHODS.values()]:
        values=np.asarray([r['means'] for r in records if r['method']==method]);assert values.shape==(3,6)
        dispersion.append(dict(method=method,seeds=3,mean=values.mean(0).tolist(),standard_deviation=values.std(0,ddof=1).tolist(),
            minimum=values.min(0).tolist(),maximum=values.max(0).tolist()))
    immutable(BASE/'summary.json',dict(status='complete',registration=bind(MASTER),records=records,
        within_seed_effects=effects,descriptive_local_seed_dispersion=dispersion,
        seed_comparisons=[bind(BASE/(arm+'-seed-contrasts.json')) for arm in parent.ARMS],
        interpretation=read(MASTER)['interpretation'],no_seed_selection=True,
        source=bind(__file__),completed_utc=now()))


if __name__=='__main__':
    action=sys.argv[1];args=sys.argv[2:]
    if action in ['stage','dispatch','stage_case','aggregate_install','summarize']:globals()[action](*args)
    else:adapter(args[0])[action](*args[1:])
