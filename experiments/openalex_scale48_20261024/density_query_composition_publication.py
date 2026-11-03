"""Add complete identities in new sidecars; retain immutable R57 score originals."""
from .common import *
from . import density_query_composition as original
import copy
import numpy as np

QUAL=ROOT/'reports/density-query-composition-publication-qualification-v1.json'
SHARED=['fit','query_ids_sha256','reference_ids_set_sha256','truth']
INHERITED=['dataset','model','query_role','reference_panel','condition','all_evaluated_queries_fitted','training_rows','training_rows_field_semantics','root_hierarchy_recipe']


def enrich(value,control):
    baseline=control['identity'];identity=value['identity'];policy=value['ranking_policy']
    assert all(identity[k]==baseline[k] for k in SHARED) and all(k in baseline for k in INHERITED)
    assert baseline['source_support_rows']==identity['source_support_rows']
    assert baseline['fitted_reference_count']==identity['fitted_reference_count']==value['reference_count']
    assert baseline.get('dimension',2)==2 and value['arm']==policy['arm']==identity['query_ranking_policy']
    complete=dict(baseline,**identity,dimension=2,placement='density_query_composition_'+policy['arm'])
    return dict(value,identity=complete,publication_adapter=bind(__file__),publication_qualification=bind(QUAL))


def qualify():
    original.validate();cases=[]
    for support,count in original.CASES:
        c=original.case(support,count);x=original.context(support,count);control=read(c['controls'][original.ARMS[0]])
        assert original.inputs.array(x['inputs']['reference_coordinates']).shape==(count,2)
        for policy in original.core.POLICIES:
            value=dict(identity=dict(x['identity'],source_support_rows=support*1000000,fitted_reference_count=count,query_ranking_policy=policy['arm']),
                ranking_policy=policy,reference_count=count,arm=policy['arm'],arrays={'sentinel':'unchanged'},means=[.1,.2,.3,.4,.5,.6])
            before=copy.deepcopy(value)
            # Qualification binding is not yet present. Test the identical
            # transformation with a deterministic synthetic bind for that file.
            from .queue_phase_v11 import injected
            transform=injected(enrich,bind=lambda p:dict(path=str(p),sha256='qualification-fixture') if Path(p)==QUAL else bind(p))
            result=transform(value,control);assert value==before
            assert {k:v for k,v in result.items() if k not in ['identity','publication_adapter','publication_qualification']}=={k:v for k,v in value.items() if k!='identity'}
            assert all(result['identity'][k]==control['identity'][k] for k in INHERITED)
            assert result['identity']['dimension']==2
        cases.append(dict(key=c['key'],control=bind(c['controls'][original.ARMS[0]]),reference_coordinates=x['inputs']['reference_coordinates']))
    immutable(QUAL,dict(status='passed',source=bind(__file__),producer=bind(original.__file__),original_qualification=bind(original.QUAL),
        all32_policy_cell_metadata_transformations=True,original_numeric_payload_unchanged=True,all_four_dimensions_verified=True,cases=cases,completed_utc=now()))


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(__file__) and q['producer']==bind(original.__file__) and q['original_qualification']==bind(original.QUAL)


def publish(support,count):
    validate();c=original.case(support,count);index=read(c['scores']);control=read(c['controls'][original.ARMS[0]]);scores={}
    for arm,b in index['scores'].items():
        assert bind(b['path'])==b;value=enrich(read(b['path']),control)
        path=Path(b['path']).with_name('published-summary-v1.json');immutable(path,dict(value,original_score=b));scores[arm]=bind(path)
    out=c['folder']/'published-scores-v1.json'
    immutable(out,dict(index,scores=scores,original_scores=bind(c['scores']),publication_adapter=bind(__file__),publication_qualification=bind(QUAL)))
    return out


if __name__=='__main__':
    import sys
    globals()[sys.argv[1]](*sys.argv[2:])
