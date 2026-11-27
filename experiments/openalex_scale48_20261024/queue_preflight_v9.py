"""Resolve exact future score/tile jobs behind qualified query admissions."""
from .common import *
from . import queue_preflight_v8 as previous
from . import support_reference_admission_v2 as admission
from .queue_phase_v11 import injected
from contextlib import redirect_stdout
import copy
import io


def run():
    q = read(admission.QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(admission.__file__)
    assert q['original'] == bind(admission.original.__file__) and admission.adapted()[1] == 1
    admission.original.validate()
    pending = []; produced = set(); dependencies = set()
    for path in (ROOT/'queue').glob('*.json'):
        e = read(path)
        if (ROOT/'queue-cancelled'/path.name).exists() or (ROOT/'jobs'/e['id']/'receipt.json').exists(): continue
        assert e['job'] == bind(e['job']['path'])
        s = read(e['job']['path']); pending.append((e,s))
        produced.update(s['expected_outputs']);dependencies.update(e['dependencies'])
    admissions = {}
    for e,s in pending:
        if len(s['argv']) == 5 and s['argv'][:4] == [PYTHON,'-m',MODULE+'.support_reference_admission_v2','run']:
            name = s['argv'][4]
            expected = ROOT/'reports/support-reference-query-admissions'/(name+'.json')
            assert str(expected) in s['expected_outputs']
            assert str(ROOT/'fits'/name/'fit.json') in e['dependencies']
            assert name not in admissions
            admissions[name] = (e,s,expected)
    entries = []
    for value in sorted(dependencies-produced):
        path = Path(value)
        if path.exists(): continue
        try: parts = path.relative_to(ROOT).parts
        except ValueError: continue
        if len(parts) != 5 or parts[0] not in ['scores','tile-scores'] or parts[-1] != 'summary.json': continue
        category,name,method,panel,_ = parts
        if name not in admissions or method not in admission.original.METHODS: continue
        assert panel in ['heldout-1000000','projection-4000000']
        e,s,expected = admissions[name]
        fit = ROOT/'fits'/name/'fit.json'
        if fit.exists(): assert read(fit)['panel'] == panel
        eventual = 'matched-'+name+'-'+method+('-score' if category=='scores' else '-tile')
        entries.append(dict(kind='deferred_qualified_reference_query_admission', artifact=value,
            producer_job=e['id'],producer_spec=e['job'],producer_core=bind(admission.__file__),
            eventual_core=bind(admission.original.__file__),qualification=bind(admission.QUAL),
            eventual_job=eventual,eventual_admission_output=str(expected),
            deferred=True,direct_numerical_export=False,
            proof='The bound density-prefix-only adapter executes the unchanged stage_queries code. For every declared method it registers exactly the named global score and tile score. After admission, ordinary producer checks apply; no score is treated as complete.'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    audit = ROOT/'reports'/('queue-deferred-query-metrics-'+stamp+'-v1.json')
    immutable(audit,dict(status='audited',entries=entries,source=bind(Path(__file__)),observed_utc=now()))
    prior = ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    def adapted_read(path):
        result = read(path)
        if Path(path) == prior:
            result = copy.deepcopy(result);result['implicit_exports_resolved'] += entries
        return result
    outputs = []
    def adapted_write(path,value):
        path = Path(str(path).removesuffix('-v8.json')+'-v9.json')
        value = dict(value,reference_query_metric_admission_audit=bind(audit),
            previous_adapter_v8=value['adapter'],adapter=bind(Path(__file__)))
        write(path,value);outputs.append((path,value))
    function = injected(previous.run,read=adapted_read,write=adapted_write)
    assert function.__code__ is previous.run.__code__
    with redirect_stdout(io.StringIO()):function()
    assert len(outputs) == 1
    path,r = outputs[0]
    print(json.dumps(dict(path=str(path),status=r['status'],pending_jobs=r['pending_jobs'],
        missing=len(r['missing_producers']),invalid_specs=len(r['active_spec_validation_errors']),
        failed_dependencies=len(r['pending_dependencies_on_failed_json']),
        duplicates=len(r['duplicate_pending_producers']),cycles=len(r['dependency_cycles']),
        deferred_admissions=sum(e.get('deferred',False) for e in r['implicit_exports_resolved']))),flush=True)


if __name__ == '__main__':run()
