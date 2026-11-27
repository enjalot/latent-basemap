"""Recover R32's omitted registration method list from its frozen fit metadata."""
from .common import *
from . import linear_density_flow_full as experiment
from . import reference_queries as queries
from . import reference_score_v2 as scorer
from . import support_reference_evaluation as evaluation
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import copy
import sys

QUAL=ROOT/'reports/linear-density-flow-query-metadata-qualification-v2.json'
REG=ROOT/'registrations/linear-density-flow-query-metadata-admission-v2.json'
NUMERICAL_SCORE=scorer.run


def normalized(registration,fit):
    assert 'query_methods' not in registration
    assert fit['registration']==fit['master']==bind(experiment.MASTER)
    assert fit['query_methods']==experiment.heat_full.METHODS
    assert fit['query_methods'][:len(evaluation.METHODS)]==evaluation.METHODS
    return dict(registration,query_methods=copy.deepcopy(fit['query_methods']))


def reader(name):
    assert name in experiment.NAMES.values()
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp)
    assert read(experiment.ASSEMBLED)['fits'][fit['arm']]==bind(fp)
    assert fit['registration']==bind(experiment.MASTER)
    def adapted(path):
        value=read(path)
        return normalized(value,fit) if Path(path)==experiment.MASTER else value
    return adapted


def publish(path,value):
    write(path,dict(value,query_method_metadata_adapter=bind(Path(__file__)),
        query_method_metadata_qualification=bind(QUAL),query_method_metadata_admission=bind(REG)))


def validate():
    experiment.validate();evaluation.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bindings']:assert bind(b['path'])==b
    assert read(REG)['qualification']==bind(QUAL)


def place(name,method):
    validate();assert method in evaluation.METHODS[:2]
    context=injected(queries.context,read=reader(name))
    function=injected(queries.place,context=context,write=publish)
    assert context.__code__ is queries.context.__code__ and function.__code__ is queries.place.__code__
    function(name,method)


def score(name,method):
    validate();assert method in evaluation.METHODS
    # The original annotation wrapper imports this module at call time. Its
    # exact scorer retains the original code object and every numerical global.
    previous=scorer.run;scorer.run=injected(NUMERICAL_SCORE,read=reader(name))
    try:
        function=injected(evaluation.score,write=publish)
        assert scorer.run.__code__ is NUMERICAL_SCORE.__code__
        assert function.__code__ is evaluation.score.__code__
        function(name,method)
    finally:scorer.run=previous


def replacements():
    for name in experiment.NAMES.values():
        for method in evaluation.METHODS:
            if method in evaluation.METHODS[:2]:
                yield 'matched-'+name+'-'+method,'place',name,method
            yield 'matched-'+name+'-'+method+'-score','score',name,method


def successor(identifier,action,name,method,submit=job):
    item=read(ROOT/'queue'/(identifier+'.json'));spec=read(item['job']['path'])
    assert item['job']==bind(item['job']['path'])
    if action=='place':
        assert spec['argv'][2:]==[MODULE+'.reference_queries',method,name]
    else:assert spec['argv'][2:]==[MODULE+'.support_reference_evaluation','score',name,method]
    submit(identifier+'-metadata-v2',[*spec['argv'][:2],MODULE+'.linear_density_flow_query_metadata_v2',action,name,method],
        gpu=spec['gpu'],fit=spec['is_fit'],seconds=spec['seconds'],threads=spec['threads'],
        memory=spec['memory_gib'],disk=spec['disk_gib'],outputs=spec['expected_outputs'],
        dependencies=[*item['dependencies'],QUAL,REG],priority=item['priority'],env=spec['env'])


def qualify():
    experiment.validate();evaluation.validate();before=bind(experiment.MASTER);bindings=[before,
        bind(experiment.ASSEMBLED),bind(experiment.__file__),bind(queries.__file__),
        bind(scorer.__file__),bind(evaluation.__file__),bind(experiment.heat_full.__file__)]
    contexts=[]
    for name in experiment.NAMES.values():
        fp=ROOT/'fits'/name/'fit.json';fit=read(fp);bindings.append(bind(fp))
        registration=read(experiment.MASTER);snapshot=copy.deepcopy(registration)
        adapter=reader(name);fixed=adapter(experiment.MASTER)
        assert fixed==dict(registration,query_methods=fit['query_methods'])
        assert registration==snapshot and adapter(fp)==fit
        for bad in [dict(fit,query_methods=['unexpected']),dict(fit,master={})]:
            try:normalized(registration,bad)
            except AssertionError:pass
            else:raise AssertionError('Mismatched method source accepted')
        try:normalized(fixed,fit)
        except AssertionError:pass
        else:raise AssertionError('Existing registration method list overwritten')
        function=injected(queries.context,read=adapter)
        assert function.__code__ is queries.context.__code__
        # Loads immutable reference context, never a new query placement or truth.
        actual=function(name);assert actual[1]==fixed and actual[3]==fit
        assert injected(queries.place,context=function,write=publish).__code__ is queries.place.__code__
        numeric=injected(NUMERICAL_SCORE,read=adapter)
        assert numeric.__code__ is NUMERICAL_SCORE.__code__
        assert set(numeric.__globals__)==set(NUMERICAL_SCORE.__globals__)
        assert all(numeric.__globals__[k] is v for k,v in NUMERICAL_SCORE.__globals__.items() if k!='read')
        contexts.append(dict(name=name,fit=bind(fp),methods=fixed['query_methods'],only_in_memory_method_list_added=True))
    captured=[];failures=[]
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs['gpu'],is_fit=kwargs['fit'],
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],
            disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env=kwargs['env'])
        validate_job(spec,read(ROOT/'campaign.json'));captured.append(spec)
    for identifier,action,name,method in replacements():
        rp=ROOT/'jobs'/identifier/'receipt.json';spec=read(ROOT/'specs'/(identifier+'.job.json'))
        if rp.exists():
            assert action=='place' and method=='micro_source10' and read(rp)['status']=='failed'
            failures.append(bind(rp))
        assert not any(Path(p).exists() for p in spec['expected_outputs'])
        successor(identifier,action,name,method,submit=capture)
        newer=captured[-1]
        for key in ['gpu','is_fit','seconds','threads','memory_gib','disk_gib','expected_outputs','env']:
            assert newer[key]==spec[key]
    assert len(captured)==14 and len(failures)==2 and bind(experiment.MASTER)==before
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),bindings=bindings,
        actual_contexts=contexts,failed_attempts=failures,virtual_jobs=len(captured),
        new_query_coordinates_or_truth_not_opened=True,original_registration_and_fits_unchanged=True,
        placement_context_and_numeric_score_code_objects_unchanged=True,
        only_numeric_global_change='read: adds only query_methods when reading the exact R32 full source registration; methods must equal frozen fit metadata and heat transport methods, with the unchanged base-evaluator methods as their exact prefix.',
        score_annotation_wrapper_code_object_unchanged=True,invalid_metadata_rejected=True,
        successor_outputs_resources_and_numerical_parameters_unchanged=True,completed_utc=now()))
    print('R32 method metadata adapter qualified: two contexts, two retained failures, fourteen successors.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_master=bind(experiment.MASTER),failed_attempts=q['failed_attempts'],
        correction='In-memory method-list recovery from the existing bound fit metadata, only for this exact source registration. No fit, coordinates, original registration, numerical method, resource cap, evaluation truth or gate changed.',registered_utc=now()))
    validate()
    for identifier,action,name,method in replacements():
        immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(successor=identifier+'-metadata-v2',
            admission=bind(REG),reason='R32 source registration omitted query_methods; recover the identical list from frozen fit metadata.',cancelled_utc=now()))
        successor(identifier,action,name,method)
    print('R32 metadata successors admitted; original two failures retained.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
