"""Publish complete identities around the frozen R47 scorer without changing numbers."""
from .common import *
from . import query_window_fusion as original
from .queue_phase_v11 import injected
import sys

QUAL=ROOT/'reports/query-window-fusion-publication-qualification-v1.json'
SHARED=['fit','query_ids_sha256','reference_ids_set_sha256','truth']
INHERITED=['dataset','model','query_role','reference_panel','condition',
    'all_evaluated_queries_fitted','training_rows','training_rows_field_semantics','root_hierarchy_recipe']


def enrich(value,control):
    """Add only identity/provenance fields; leave every numerical field untouched."""
    baseline=control['identity'];identity=value['identity'];policy=value['ranking_policy']
    assert all(identity[k]==baseline[k] for k in SHARED)
    assert all(k in baseline for k in INHERITED)
    assert baseline['source_support_rows']==identity['source_support_rows']
    assert baseline['fitted_reference_count']==identity['fitted_reference_count']==value['reference_count']
    assert value['arm']==policy['arm'] and identity['query_ranking_policy']==policy['arm']
    assert baseline.get('dimension',2)==2
    complete=dict(baseline,**identity)
    complete['dimension']=2
    complete['placement']='query_window_fusion_'+policy['arm']
    return dict(value,identity=complete,publication_adapter=bind(__file__),publication_qualification=bind(QUAL))


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['adapter']==bind(__file__)
    assert q['source']==bind(q['source']['path']) and q['original_qualification']==bind(original.QUAL)
    assert q['original_scorer']==bind(original.__file__)
    if original.MASTER.exists():
        m=read(original.MASTER)
        assert m['publication_adapter']==bind(__file__) and m['publication_qualification']==bind(QUAL)


def score_function(support,count):
    c=original.case(support,count);control=read(c['fine_control'])
    def publication(path,value):
        if 'ranking_policy' in value and 'arrays' in value:value=enrich(value,control)
        immutable(path,value)
    return injected(original.score,immutable=publication)


def score(support,count):
    validate();f=score_function(support,count)
    assert f.__code__ is original.score.__code__
    f(support,count)


def route(support,count):validate();original.route(support,count)
def readout(support,count):validate();original.readout(support,count)
def diagnostics(support,count):validate();original.diagnostics(support,count)
def close_initial():validate();original.close_initial()


def adapted_job(identifier,argv,**kwargs):
    argv=list(argv);assert argv[2]==MODULE+'.query_window_fusion'
    argv[2]=MODULE+'.query_window_fusion_publication'
    kwargs['dependencies']=[*kwargs['dependencies'],QUAL]
    original.job(identifier,argv,**kwargs)


def stage(support,count):
    validate();injected(original.stage,job=adapted_job)(support,count)


def admit():
    validate()
    def publication(path,value):
        assert Path(path)==original.MASTER
        immutable(path,dict(value,publication_adapter=bind(__file__),publication_qualification=bind(QUAL)))
    injected(original.admit,immutable=publication,stage=stage)()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
