"""Recognize R31 per-policy score summaries written beside its declared index."""
from .common import *
from . import queue_preflight_v10 as previous
from . import bulk_window_routing as routing
from .queue_phase_v11 import injected
from contextlib import redirect_stdout
import copy
import inspect
import io


def run():
    routing.validate();entries=[]
    source=inspect.getsource(routing.score)
    assert "folder=ROOT/'window-scores/bulk-window-routing'/c['key']/arm" in source
    assert "arrays=save_arrays(folder,v);summary=folder/'summary.json'" in source
    assert 'records[arm]=bind(summary)' in source and "immutable(c['scores']" in source
    for support,count in routing.CASES:
        c=routing.case(support,count);target=ROOT/'window-scores/bulk-window-routing'/c['key']/'bulk12/summary.json'
        if target.exists():
            if c['scores'].exists():assert read(c['scores'])['scores']['bulk12']==bind(target)
            continue
        parents=[]
        for p in (ROOT/'queue').glob('r31-'+c['key']+'-score*.json'):
            if (ROOT/'queue-cancelled'/p.name).exists():continue
            item=read(p);spec=read(item['job']['path'])
            assert item['job']==bind(item['job']['path'])
            if (ROOT/'jobs'/item['id']/'receipt.json').exists():continue
            if spec['argv']==[PYTHON,'-m',MODULE+'.bulk_window_routing','score',str(support),str(count)]:parents.append((item,spec))
        if not parents:continue
        assert len(parents)==1;item,spec=parents[0]
        assert str(c['scores']) in spec['expected_outputs']
        assert str(c['routes']) in item['dependencies'] and str(c['global_score']) in item['dependencies']
        entries.append(dict(kind='R31_per_policy_score_summary',artifact=str(target),producer_job=item['id'],producer_spec=item['job'],
            producer_core=bind(routing.__file__),registration=bind(routing.MASTER),qualification=bind(routing.QUAL),
            declared_index=str(c['scores']),deferred=False,direct_numerical_export=True,
            proof='The qualified exact score function writes each policy summary at this fixed path and binds it into the declared scores index after all array checks. Existing completed cases replay the same path rule. This identifies an output producer only; the score is not considered complete.'))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    audit=ROOT/'reports'/('queue-r31-policy-score-exports-'+stamp+'-v1.json')
    immutable(audit,dict(status='audited',entries=entries,source=bind(Path(__file__)),observed_utc=now()))
    prior=ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    def adapted_read(path):
        result=read(path)
        if Path(path)==prior:
            result=copy.deepcopy(result);result['implicit_exports_resolved']+=entries
        return result
    outputs=[]
    def adapted_write(path,value):
        path=Path(str(path).removesuffix('-v10.json')+'-v11.json')
        value=dict(value,r31_policy_score_export_audit=bind(audit),previous_adapter_v10=value['adapter'],adapter=bind(Path(__file__)))
        write(path,value);outputs.append((path,value))
    function=injected(previous.run,read=adapted_read,write=adapted_write)
    assert function.__code__ is previous.run.__code__
    with redirect_stdout(io.StringIO()):function()
    assert len(outputs)==1;path,r=outputs[0]
    print(json.dumps(dict(path=str(path),status=r['status'],pending_jobs=r['pending_jobs'],
        missing=len(r['missing_producers']),invalid_specs=len(r['active_spec_validation_errors']),
        failed_dependencies=len(r['pending_dependencies_on_failed_json']),duplicates=len(r['duplicate_pending_producers']),
        cycles=len(r['dependency_cycles']),deferred_admissions=sum(e.get('deferred',False) for e in r['implicit_exports_resolved']))),flush=True)


if __name__=='__main__':run()
