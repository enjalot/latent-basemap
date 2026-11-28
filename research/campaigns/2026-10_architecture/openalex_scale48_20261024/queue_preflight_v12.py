"""Resolve the preserved canonical fit receipt through its resource-only retry."""
from .common import *
from . import queue_preflight_v11 as previous
from . import dino_allocator_retry as retry
from . import dino_allocator_retry_admission_v2 as admission
from .queue_phase_v11 import injected
from contextlib import redirect_stdout
import copy
import io


def run():
    entries=[]
    if admission.REG.exists():
        r=read(admission.REG);assert r['status']=='admitted' and r['source']==bind(admission.__file__)
        for key in ['qualification','resource_qualification','previous_partial_admission','failed_attempt','preserved_failed_fit','failed_review_execution']:
            assert bind(r[key]['path'])==r[key]
        q=read(retry.QUAL);assert q['source']==bind(retry.__file__)
        specpath=ROOT/'specs'/(retry.NEW+'.job.json');spec=read(specpath);queue=read(ROOT/'queue'/(retry.NEW+'.json'))
        assert queue['job']==bind(specpath) and spec==q['revised_job_spec']
        fit=read(retry.READY);assert fit==q['revised_fit_spec']
        target=Path(fit['output_dir'])/'fit_receipt.json';complete=target.with_name('complete.json')
        assert str(complete) in spec['expected_outputs']
        assert str(admission.REG) in queue['dependencies'] and str(retry.READY) in queue['dependencies']
        runner=Path(spec['argv'][1]);assert bind(runner)==q['runner']
        code=runner.read_text();assert 'receipt_path = out / "fit_receipt.json"' in code
        assert 'write(receipt_path, result)' in code and 'write(out / "complete.json", result)' in code
        if not target.exists() and not (ROOT/'jobs'/retry.NEW/'receipt.json').exists():
            entries.append(dict(kind='canonical_parametric_fit_receipt_after_resource_retry',artifact=str(target),
                producer_job=retry.NEW,producer_spec=bind(specpath),producer_core=bind(runner),
                registration=bind(admission.REG),qualification=bind(admission.QUAL),declared_index=str(complete),
                deferred=False,direct_numerical_export=True,
                proof='The unchanged canonical runner writes fit_receipt.json and complete.json in this bound output directory. The failed original fit receipt is retained at its separately hashed archive path. The new review waits for the new controller receipt, completion marker and the original forecast barrier. This identifies a producer only and asserts no completion or quality.'))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    audit=ROOT/'reports'/('queue-canonical-retry-export-'+stamp+'-v1.json')
    immutable(audit,dict(status='audited',entries=entries,source=bind(__file__),observed_utc=now()))
    prior=ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    def adapted_read(path):
        value=read(path)
        if Path(path)==prior:
            value=copy.deepcopy(value);value['implicit_exports_resolved']+=entries
        return value
    outputs=[]
    def adapted_write(path,value):
        path=Path(str(path).removesuffix('-v11.json')+'-v12.json')
        value=dict(value,canonical_retry_export_audit=bind(audit),previous_adapter_v11=value['adapter'],adapter=bind(__file__))
        write(path,value);outputs.append((path,value))
    f=injected(previous.run,read=adapted_read,write=adapted_write)
    assert f.__code__ is previous.run.__code__
    with redirect_stdout(io.StringIO()):f()
    assert len(outputs)==1;path,r=outputs[0]
    print(json.dumps(dict(path=str(path),status=r['status'],pending_jobs=r['pending_jobs'],
        missing=len(r['missing_producers']),invalid_specs=len(r['active_spec_validation_errors']),
        failed_dependencies=len(r['pending_dependencies_on_failed_json']),duplicates=len(r['duplicate_pending_producers']),
        cycles=len(r['dependency_cycles']))),flush=True)


if __name__=='__main__':run()
