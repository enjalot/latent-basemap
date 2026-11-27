"""Qualified endpoint-convention repair; the R19 scientific contract stays fixed."""
from .common import *
from . import query_multistart as original
from . import query_multistart_core_v2 as core
from . import reference_query_extension_score_v2 as scorer
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import sys


REG=ROOT/'registrations/round19-query-multistart-bounds-admission-v2.json'


def validate():
    reg=read(REG);assert reg['status']=='admitted' and reg['adapter']==bind(Path(__file__))
    for key in ['original_producer','original_core','corrected_core','corrected_qualification','scoring_core']:
        assert bind(reg[key]['path'])==reg[key]
    q=read(core.QUAL);assert q['status']=='passed'
    for key in ['core','line_core','score_core','inherited_qualification','original_core','bounds_core']:
        assert bind(q[key]['path'])==q[key]


def task(args):
    function=injected(original.task,optimize=core.optimize)
    assert function.__code__ is original.task.__code__
    return function(args)


def publish(path,value):
    if Path(path).parent.name in original.METHODS and Path(path).name=='dev_queries.00000000-4096.json':
        value=dict(value,original_qualification=value['qualification'],qualification=bind(core.QUAL),
            core=bind(core.__file__),adapter=bind(Path(__file__)),implementation_admission=bind(REG),
            bounds_semantics='Inclusive FP32-safe query endpoints inside the unchanged physical half-open tile',
            original_numeric_orchestration=bind(original.__file__))
    write(path,value)


def place(count):
    validate();function=injected(original.place,task=task,write=publish)
    assert function.__code__ is original.place.__code__
    function(count)


def score(registration,name,method):
    validate()
    path=ROOT/'placements'/name/method/'dev_queries.00000000-4096.json';p=read(path)
    assert p['implementation_admission']==bind(REG) and p['qualification']==bind(core.QUAL)
    assert p['core']==bind(core.__file__) and p['adapter']==bind(Path(__file__))
    scorer.run(registration,name,method)


def stage_job(identifier,argv,**kwargs):
    argv=list(map(str,argv))
    if argv[2:4]==[MODULE+'.query_multistart','place']:
        identifier+='-bounds-v2';argv[2]=MODULE+'.query_multistart_v2'
        kwargs['dependencies']=[*kwargs['dependencies'],REG,core.QUAL]
    elif argv[2]==MODULE+'.reference_query_extension_score_v2':
        identifier+='-bounds-v2';argv=[*argv[:2],MODULE+'.query_multistart_v2','score',*argv[3:]]
        kwargs['dependencies']=[*kwargs['dependencies'],REG,core.QUAL]
    return job(identifier,argv,**kwargs)


def stage(count):
    validate();injected(original.stage,job=stage_job)(count)


def admit():
    q=read(core.QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__)
    failed=ROOT/'jobs/round19-query-multistart-1m-place/receipt.json';f=read(failed)
    assert f['status']=='failed' and 'AssertionError' in Path(f['log']).read_text()
    rp=original.paths(1000000)[2];science=read(rp);name=science['parent_name']
    assert not any((ROOT/'placements'/name/m/'dev_queries.00000000-4096.json').exists() for m in original.METHODS)
    assert not any((ROOT/'scores'/name/m/science['panel']/'summary.json').exists() for m in original.METHODS)
    immutable(REG,dict(status='admitted',adapter=bind(Path(__file__)),original_producer=bind(original.__file__),
        original_core=bind(Path(__file__).with_name('query_multistart_core.py')),
        corrected_core=bind(core.__file__),corrected_qualification=bind(core.QUAL),
        scoring_core=bind(scorer.__file__),original_scientific_registration=bind(rp),failed_attempt=bind(failed),
        same_task_and_placement_orchestration_code_objects=True,
        numerical_change='Four strict upper-endpoint comparisons become inclusive and the redundant nextafter inset is removed. The saved query endpoints are already inside the physical half-open tile. The line optimizer, seed selection, objectives and thresholds remain unchanged.',
        no_placement_or_query_score_completed_before_repair=True,
        metadata_adds_explicit_original_and_corrected_core_provenance=True,registered_utc=now()))
    identifiers=['round19-query-multistart-1m-place',
        *['round19-query-multistart-1m-'+m+'-score' for m in original.METHODS],
        'round19-query-multistart-4m-admission']
    successors=[]
    for identifier in identifiers:
        qp=ROOT/'queue'/(identifier+'.json');entry=read(qp);spec=read(entry['job']['path'])
        assert bind(entry['job']['path'])==entry['job']
        if identifier!=identifiers[0]:assert not (ROOT/'jobs'/identifier/'state.json').exists()
        new=identifier+'-bounds-v2';argv=list(spec['argv'])
        if argv[2]==MODULE+'.reference_query_extension_score_v2':
            argv=[*argv[:2],MODULE+'.query_multistart_v2','score',*argv[3:]]
        else:
            assert argv[2]==MODULE+'.query_multistart';argv[2]=MODULE+'.query_multistart_v2'
        immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(successor=new,
            reason='Qualified inclusive query-box endpoint repair; failed attempt and original scientific contract retained.',
            implementation_admission=bind(REG),cancelled_utc=now()))
        job(new,argv,gpu=spec['gpu'],fit=spec['is_fit'],seconds=spec['seconds'],threads=spec['threads'],
            memory=spec['memory_gib'],disk=spec['disk_gib'],outputs=spec['expected_outputs'],
            dependencies=[*entry['dependencies'],REG,core.QUAL],priority=entry['priority'],env=spec.get('env'))
        successors.append(dict(original=bind(qp),successor=bind(ROOT/'queue'/(new+'.json'))))
    immutable(ROOT/'reports/round19-query-multistart-bounds-successors-v2.json',dict(status='complete',
        admission=bind(REG),successors=successors,completed_utc=now()))
    print('R19 endpoint repair admitted; original failure retained and four successors staged')


if __name__=='__main__':{'admit':admit,'stage':stage,'place':place,'score':score}[sys.argv[1]](*sys.argv[2:])
