"""Audit matched portfolio registration/probe producers before their admission."""
from .common import *
from . import queue_preflight_v7 as previous
from . import support_reference_evaluation as matched
from .queue_phase_v11 import injected
from contextlib import redirect_stdout
import copy
import io


def run():
    matched.validate()
    entries = []
    for support, count in matched.CASES:
        c = matched.paths(support, count)
        registration, _, probe = matched.family_paths(c)
        identifier = c['tag']+'-stage-portfolio'
        qp = ROOT/'queue'/(identifier+'.json')
        if not qp.exists() or (ROOT/'jobs'/identifier/'receipt.json').exists():
            continue
        assert not (ROOT/'queue-cancelled'/qp.name).exists()
        queue = read(qp); spec = read(queue['job']['path'])
        assert queue['job'] == bind(queue['job']['path']) and spec['id'] == identifier
        assert spec['argv'] == [PYTHON, '-m', MODULE+'.support_reference_evaluation',
                                'stage_portfolio', str(support), str(count)]
        output = c['folder']/'portfolio-staged.json'
        assert str(output) in spec['expected_outputs']
        for artifact, suffix in [(registration, '-portfolio-admit'), (probe, '-portfolio-probe')]:
            eventual = c['tag']+suffix
            if artifact.exists() or (ROOT/'specs'/(eventual+'.job.json')).exists():
                continue
            entries.append(dict(kind='deferred_matched_portfolio_source_admission',
                artifact=str(artifact), producer_job=identifier, producer_spec=queue['job'],
                producer_core=bind(matched.__file__), qualification=bind(matched.QUAL),
                eventual_core=bind(matched.__file__), eventual_job=eventual,
                eventual_admission_output=str(output), deferred=True, direct_numerical_export=False,
                proof='The unchanged qualified stage_portfolio registers portfolio-admit with both registration and admission outputs, then portfolio-probe with the exact probe output. Once staged, ordinary producer checks apply. This proves only the producer chain, not numerical completion.'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    audit = ROOT/'reports'/('queue-deferred-portfolio-source-'+stamp+'-v1.json')
    immutable(audit, dict(status='audited', entries=entries, source=bind(Path(__file__)), observed_utc=now()))
    prior = ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    def adapted_read(path):
        result = read(path)
        if Path(path) == prior:
            result = copy.deepcopy(result); result['implicit_exports_resolved'] += entries
        return result
    produced = []
    def adapted_write(path, value):
        path = Path(str(path).removesuffix('-v7.json')+'-v8.json')
        value = dict(value, matched_portfolio_source_audit=bind(audit),
                     previous_adapter_v7=value['adapter'], adapter=bind(Path(__file__)))
        write(path, value); produced.append((path, value))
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
