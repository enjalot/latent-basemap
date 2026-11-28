"""Retain the strict producer audit with explicitly bound deferred admissions."""
from .common import *
from . import queue_preflight_v5 as previous
from .support_reference_admission_v2 import DEFERRED
from types import FunctionType
from contextlib import redirect_stdout
import copy
import io


def run():
    extension=read(DEFERRED);assert extension['status']=='audited'
    entries=extension['entries'];assert len(entries)==8
    for entry in entries:
        assert entry['deferred'] and not entry['direct_numerical_export']
        for key in ['producer_spec','producer_core','eventual_core']:
            assert bind(entry[key]['path'])==entry[key]
        spec=read(entry['producer_spec']['path'])
        assert spec['id']==entry['producer_job']
        assert spec['argv'][2:4]==[MODULE+'.support_reference_evaluation','stage_portfolio']
        assert entry['eventual_admission_output'] in spec['expected_outputs']
    prior=ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    def adapted_read(path):
        result=read(path)
        if Path(path)==prior:
            result=copy.deepcopy(result);result['implicit_exports_resolved']+=entries
        return result
    produced=[]
    def adapted_write(path,value):
        path=Path(str(path).removesuffix('-v5.json')+'-v6.json')
        value=dict(value,deferred_export_audit=bind(DEFERRED),adapter=bind(Path(__file__)),
            deferred_semantics='An audited admission job registers the exact future fit producer. No numerical completion is inferred; after admission, ordinary producer checks must resolve it.')
        write(path,value);produced.append((path,value))
    namespace=dict(previous.run.__globals__);namespace.update(read=adapted_read,write=adapted_write)
    fn=FunctionType(previous.run.__code__,namespace)
    assert fn.__code__ is previous.run.__code__
    with redirect_stdout(io.StringIO()):fn()
    assert len(produced)==1;p,r=produced[0]
    print(json.dumps(dict(path=str(p),status=r['status'],pending_jobs=r['pending_jobs'],
        invalid_specs=len(r['active_spec_validation_errors']),missing=len(r['missing_producers']),
        failed_dependencies=len(r['pending_dependencies_on_failed_json']),duplicates=len(r['duplicate_pending_producers']),
        cycles=len(r['dependency_cycles']),deferred_admissions=sum(x.get('deferred',False) for x in r['implicit_exports_resolved']))),flush=True)


if __name__=='__main__':run()
