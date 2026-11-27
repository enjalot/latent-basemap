"""Resolve the frozen R28 source-admission to transfer-decision chain."""
from .common import *
from . import queue_preflight_v9 as previous
from . import dimensional_annealing_evaluation as evaluation
from .queue_phase_v11 import injected
from contextlib import redirect_stdout
import copy
import io


def run():
    evaluation.validate();pending=[];produced=set();dependencies=set()
    for p in (ROOT/'queue').glob('*.json'):
        e=read(p)
        if (ROOT/'queue-cancelled'/p.name).exists() or (ROOT/'jobs'/e['id']/'receipt.json').exists():continue
        assert e['job']==bind(e['job']['path']);s=read(e['job']['path'])
        pending.append((e,s));produced.update(s['expected_outputs']);dependencies.update(e['dependencies'])
    entries=[];target=str(evaluation.TRANSFER)
    if target in dependencies-produced and not evaluation.TRANSFER.exists():
        parents=[(e,s) for e,s in pending if s['argv']==[PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','admit']]
        assert len(parents)==1;e,s=parents[0]
        initial=evaluation.BASE/'initial-source-admission.json'
        assert str(initial) in s['expected_outputs']
        source=evaluation.experiment.case(*evaluation.experiment.CASES[0])['source_report']
        assert str(source) in e['dependencies'] and str(evaluation.REG) in e['dependencies'] and str(evaluation.QUAL) in e['dependencies']
        entries.append(dict(kind='deferred_R28_transfer_decision',artifact=target,producer_job=e['id'],producer_spec=e['job'],
            producer_core=bind(evaluation.__file__),registration=bind(evaluation.REG),qualification=bind(evaluation.QUAL),
            eventual_job='r28-transfer-admit',eventual_admission_output=str(initial),deferred=True,direct_numerical_export=False,
            proof='The bound admit function directly writes a closed transfer decision if the source gate fails. Otherwise its unchanged stage_case registers all candidate query gates and it registers r28-transfer-admit, which writes exactly this decision after both candidate gates. This resolves a producer chain only; no fit, query, score or decision is considered complete.'))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    audit=ROOT/'reports'/('queue-r28-deferred-transfer-'+stamp+'-v1.json')
    immutable(audit,dict(status='audited',entries=entries,source=bind(Path(__file__)),observed_utc=now()))
    prior=ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    def adapted_read(path):
        result=read(path)
        if Path(path)==prior:
            result=copy.deepcopy(result);result['implicit_exports_resolved']+=entries
        return result
    outputs=[]
    def adapted_write(path,value):
        path=Path(str(path).removesuffix('-v9.json')+'-v10.json')
        value=dict(value,r28_transfer_admission_audit=bind(audit),previous_adapter_v9=value['adapter'],adapter=bind(Path(__file__)))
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
