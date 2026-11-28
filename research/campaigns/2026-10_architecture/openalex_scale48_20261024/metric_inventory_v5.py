"""Recover audited source-support counts separately from fitted references."""
from .common import *
from . import metric_inventory as base
from . import metric_inventory_v4 as previous
from types import FunctionType
from contextlib import redirect_stdout
import csv
import io
import sys

QUAL=ROOT/'reports/metric-inventory-support-axis-qualification-v5.json'


def annotate(record,score,fit,partition,teacher,teacher_binding):
    r=dict(record)
    if r['family']!='reference_refitted':return r
    n=fit['reference_count'];assert fit['fitted_rows']==n==r['reference_fitted_rows']==r['reference_count']
    assert not fit['query_interactions'] and fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    m=teacher.get('training_rows')
    assert isinstance(m,int) and m>0
    for obj in [score.get('identity',{}),fit,partition]:
        if 'source_support_rows' in obj:assert obj['source_support_rows']==m
    if 'fitted_reference_count' in score.get('identity',{}):assert score['identity']['fitted_reference_count']==n
    r.update(training_support_rows=m,source_support_provenance=teacher_binding,
        root_hierarchy_recipe=score.get('identity',{}).get('root_hierarchy_recipe'),
        training_reference_axes_distinct=True)
    return r


def score_records():
    records=base.score_records();result=[]
    for r in records:
        if r['family']!='reference_refitted':result.append(r);continue
        s=read(r['summary']['path']);f=read(r['fit']['path']);assert bind(r['fit']['path'])==r['fit']
        assert bind(f['partition']['path'])==f['partition'];p=read(f['partition']['path'])
        if 'original_teacher' not in p:
            result.append(dict(r,source_support_axis_status='unresolved_original_teacher'));continue
        b=p['original_teacher'];assert bind(b['path'])==b;teacher=read(b['path'])
        result.append(annotate(r,s,f,p,teacher,b))
    return result


def qualify():
    record=dict(family='reference_refitted',reference_fitted_rows=4000000,reference_count=4000000,training_support_rows=None)
    fit=dict(reference_count=4000000,fitted_rows=4000000,query_interactions=False,query_rows_in_affinities=0,query_rows_in_repulsion=0)
    score=dict(identity=dict(source_support_rows=2000000,fitted_reference_count=4000000))
    result=annotate(record,score,fit,{},dict(training_rows=2000000),dict(path='/teacher',sha256='fixture'))
    assert result['training_support_rows']==2000000 and result['reference_fitted_rows']==4000000
    try:annotate(record,score,fit,dict(source_support_rows=4000000),dict(training_rows=2000000),{})
    except AssertionError:pass
    else:raise AssertionError('Conflicting support counts accepted')
    all_records=score_records();resolved=[r for r in all_records if r.get('training_reference_axes_distinct')]
    assert resolved and any(r['reference_fitted_rows']==4000000 and r['training_support_rows']==2000000 for r in resolved)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),base=bind(base.__file__),previous=bind(previous.__file__),
        synthetic_2m_support_4m_references_separated=True,conflicting_axis_rejected=True,
        actual_reference_maps_resolved=len(resolved),teacher_provenance=list({b['path']:b for b in [r['source_support_provenance'] for r in resolved]}.values()),
        arithmetic_unchanged=True,completed_utc=now()))


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['base']==bind(base.__file__) and q['previous']==bind(previous.__file__)


def diagnostics():
    from . import global_structure_maps,region_purity_maps_v2
    validate()
    for module in [global_structure_maps,region_purity_maps_v2]:
        namespace=dict(module.sweep.__globals__);namespace['score_records']=score_records
        f=FunctionType(module.sweep.__code__,namespace);assert f.__code__ is module.sweep.__code__;f()


def run():
    validate()
    with redirect_stdout(io.StringIO()):previous.run()
    prior=read(ROOT/'reports/metric-inventory-v4-latest.json');result=read(prior['inventory']['path'])
    enriched={r['summary']['path']:r for r in score_records()}
    for r in result['scores']:
        e=enriched[r['summary']['path']]
        assert e['summary']==r['summary'] and e['retrieval']==r['retrieval']
        for key in ['training_support_rows','reference_fitted_rows','source_support_provenance',
                    'root_hierarchy_recipe','training_reference_axes_distinct','source_support_axis_status']:
            if key in e:r[key]=e[key]
    with Path(prior['comparison_csv']['path']).open() as handle:rows=list(csv.DictReader(handle))
    for r in rows:
        e=enriched[r['score_path']]
        r['training_support_rows']=e.get('training_support_rows')
        r['reference_fitted_rows']=e.get('reference_fitted_rows')
        r['root_hierarchy_recipe']=e.get('root_hierarchy_recipe')
        r['source_support_teacher_path']=e.get('source_support_provenance',{}).get('path')
        r['source_support_teacher_sha256']=e.get('source_support_provenance',{}).get('sha256')
    result['coverage']['reference_maps_with_audited_source_support']=sum(bool(r.get('training_reference_axes_distinct')) for r in result['scores'])
    result.update(source=bind(Path(__file__)),qualification=bind(QUAL),previous_inventory=prior['inventory'],
        support_axis_interpretation='Training/support counts are recovered from the hash-bound original teacher. Fitted reference count is a distinct axis. Numerical retrieval,density,purity andgeometry joins remain unchanged; no cross-population scaling slope is introduced.')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/metric-inventories-v5'/(stamp+'.json');immutable(out,result)
    cp=ROOT/'delivery/metric-comparison-v5-latest.csv'
    with cp.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)
    write(ROOT/'reports/metric-inventory-v5-latest.json',dict(inventory=bind(out),comparison_csv=bind(cp),observed_utc=now()))
    print(json.dumps(dict(path=str(out),csv=str(cp),coverage=result['coverage'])),flush=True)


if __name__=='__main__':{'qualify':qualify,'diagnostics':diagnostics,'run':run}[sys.argv[1]]()
