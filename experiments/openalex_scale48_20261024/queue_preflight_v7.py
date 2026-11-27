"""Audit the conditional R17 query-gate producer before actual-support transfer."""
from .common import *
from . import queue_preflight_v6 as previous
from . import union_window_transfer as union
from .queue_phase_v11 import injected
import copy
import io
from contextlib import redirect_stdout


def run():
    entries = []
    if not union.OUT.exists() and not (ROOT/'specs/r17-union-4m-readout.job.json').exists():
        candidates = [('r17-union-4m-stage-evaluation', 'stage', union.EVAL),
                      ('r17-union-4m-transfer-admission', 'stage4m', union.SOURCE_REG)]
        for identifier, action, output in candidates:
            qp = ROOT/'queue'/(identifier+'.json')
            if not qp.exists() or (ROOT/'jobs'/identifier/'receipt.json').exists(): continue
            assert not (ROOT/'queue-cancelled'/(identifier+'.json')).exists()
            queue = read(qp); spec = read(queue['job']['path'])
            assert queue['job'] == bind(queue['job']['path']) and spec['id'] == identifier
            assert spec['argv'] == [PYTHON, '-m', MODULE+'.union_window_transfer', action]
            assert str(output) in spec['expected_outputs']
            union.validate_adapter()
            entries.append(dict(kind='deferred_union_query_gate_admission', artifact=str(union.OUT),
                producer_job=identifier, producer_spec=queue['job'], producer_core=bind(union.__file__),
                eventual_core=bind(union.evaluator.__file__), qualification=bind(union.QUAL),
                deferred=True, direct_numerical_export=False,
                eventual_admission_output=str(output), eventual_job='r17-union-4m-readout',
                proof='The qualified stage4m writes the empty closed gate or registers stage evaluation; the qualified stage evaluation registers the exact readout output. This resolves only the conditional producer chain and does not mark any score or gate complete.'))
            break
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    audit = ROOT/'reports'/('queue-deferred-union-gate-'+stamp+'-v1.json')
    immutable(audit, dict(status='audited', entries=entries, source=bind(Path(__file__)), observed_utc=now()))
    prior = ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    def adapted_read(path):
        result = read(path)
        if Path(path) == prior:
            result = copy.deepcopy(result); result['implicit_exports_resolved'] += entries
        return result
    produced = []
    def adapted_write(path, value):
        path = Path(str(path).removesuffix('-v6.json')+'-v7.json')
        write(path, dict(value, conditional_union_gate_audit=bind(audit),
            previous_adapter=value['adapter'], adapter=bind(Path(__file__))))
        produced.append((path, value))
    function = injected(previous.run, read=adapted_read, write=adapted_write)
    assert function.__code__ is previous.run.__code__
    with redirect_stdout(io.StringIO()): function()
    assert len(produced) == 1
    path, result = produced[0]
    print(json.dumps(dict(path=str(path), status=result['status'], pending_jobs=result['pending_jobs'],
        missing=len(result['missing_producers']), invalid_specs=len(result['active_spec_validation_errors']),
        failed_dependencies=len(result['pending_dependencies_on_failed_json']),
        duplicates=len(result['duplicate_pending_producers']), cycles=len(result['dependency_cycles']),
        deferred_admissions=sum(x.get('deferred',False) for x in result['implicit_exports_resolved']))), flush=True)


if __name__ == '__main__': run()
